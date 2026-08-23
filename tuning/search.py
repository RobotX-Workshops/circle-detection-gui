"""Per-image parameter search.

The expensive axis is ``param2``: enumerating its 200 values for every structural
combination would dominate the run. But circle count is *near*-monotone in
``param2`` (a higher accumulator threshold admits fewer circles), so each
structural combination is handled in three stages instead:

1. **Bracket** at the loosest ``param2``. If even that finds fewer circles than
   the target, no threshold can reach it — prune after one detector call. Most
   of the grid dies here.
2. **Bisect** for the threshold where the count crosses the target (~8 calls).
3. **Scan** the integers around the crossing, because the monotonicity is only
   approximate and bisection can step over an exact hit.

Contiguous ``param2`` values that all hit the target form a *run*. A run is the
real operating point — a config that only works at exactly one threshold is
usually a coincidence — so a run, not an individual value, is what gets recorded.
"""

import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from gui.utils import detect_circles, preprocess_for_circles
from tuning.labels import LabeledImage, read_image
from tuning.space import PARAM2_MAX, PARAM2_MIN, Config, SearchSpace, Structural

# How far either side of the bisection crossing to scan exhaustively.
DEFAULT_SCAN_WINDOW = 4
# Cap on how far a matching run is extended outwards. Without it, a target that
# is satisfied across most of the param2 range costs ~200 detector calls.
MAX_RUN_PROBE = 40
# A run this wide is treated as maximally stable; wider gains no extra credit.
RUN_WIDTH_SATURATION = 20
# How many top candidates get the (more expensive) structural stability check.
STABILITY_CANDIDATES = 10


@dataclass(frozen=True)
class Match:
    """A run of ``param2`` values, all of which hit the target count.

    ``config`` sits at the centre of the run, which is the most defensible point
    to record: it is the furthest from the thresholds where behaviour changes.
    """

    config: Config
    run_low: int
    run_high: int
    stability: float = -1.0

    @property
    def run_width(self) -> int:
        return self.run_high - self.run_low + 1

    @property
    def run_score(self) -> float:
        """Run width normalised to 0..1."""
        return min(self.run_width, RUN_WIDTH_SATURATION) / RUN_WIDTH_SATURATION

    @property
    def score(self) -> float:
        """Combined robustness score.

        Structural stability is weighted above run width because it varies the
        *kind* of question asked of the detector, not just how strictly the
        votes are counted, and so is the stronger evidence that a match is real.
        Before the stability pass runs, ``stability`` is -1 and only run width
        contributes.
        """
        stability = max(self.stability, 0.0)
        return 0.6 * stability + 0.4 * self.run_score

    def sort_key(self) -> tuple[Any, ...]:
        """Deterministic ranking: best first, ties broken reproducibly."""
        return (-self.score, -self.run_width, self.config)


@dataclass
class ImageResult:
    """Outcome of searching one image."""

    image: LabeledImage
    search_min_dimension: int
    scale: float
    matches: list[Match] = field(default_factory=list)
    evaluations: int = 0
    truncated_matches: int = 0

    @property
    def best(self) -> Match | None:
        return self.matches[0] if self.matches else None

    @property
    def matched(self) -> bool:
        return bool(self.matches)


class Evaluator:
    """Runs the detector on one image, caching the per-kernel blur.

    ``preprocess_for_circles`` is called once per ``blur_kernel_size`` and its
    result reused across every combination sharing that kernel — with the default
    grid that is 256 combinations per blur.
    """

    def __init__(self, image: npt.NDArray[np.uint8], min_dimension: int) -> None:
        self._image = image
        self._min_dimension = min_dimension
        self._blur_cache: dict[int, npt.NDArray[np.uint8]] = {}
        self.evaluations = 0

    def blurred(self, blur_kernel_size: int) -> npt.NDArray[np.uint8]:
        cached = self._blur_cache.get(blur_kernel_size)
        if cached is None:
            _, cached = preprocess_for_circles(self._image, blur_kernel_size)
            self._blur_cache[blur_kernel_size] = cached
        return cached

    def circles(self, config: Config) -> npt.NDArray[np.int32] | None:
        params = config.resolve(self._min_dimension)
        self.evaluations += 1
        try:
            return detect_circles(
                self.blurred(params["blur_kernel_size"]),
                dp=params["dp"],
                min_dist=params["min_dist"],
                param1=params["param1"],
                param2=params["param2"],
                min_radius=params["min_radius"],
                max_radius=params["max_radius"],
            )
        except cv2.error:
            # Defensive: Structural.is_valid() filters the combinations OpenCV is
            # known to reject, but a bad combo should skip a candidate, not kill
            # the whole run.
            return None

    def count(self, structural: Structural, param2: int) -> int:
        circles = self.circles(Config(structural, param2))
        return 0 if circles is None else len(circles)


def find_runs(
    count_at: Callable[[int], int],
    target: int,
    low: int = PARAM2_MIN,
    high: int = PARAM2_MAX,
    scan_window: int = DEFAULT_SCAN_WINDOW,
) -> list[tuple[int, int]]:
    """Find the ``param2`` ranges that yield exactly ``target`` circles.

    ``count_at`` maps a ``param2`` value to a circle count. Returns a list of
    inclusive ``(low, high)`` runs, empty when the target is unreachable.
    """
    cache: dict[int, int] = {}

    def count(param2: int) -> int:
        if param2 not in cache:
            cache[param2] = count_at(param2)
        return cache[param2]

    # Stage 1 — bracket. The loosest threshold gives the most circles this
    # structural combination can ever produce; if that is short of the target,
    # nothing else will reach it.
    if count(low) < target:
        return []

    # Stage 2 — bisect for the smallest param2 whose count has dropped to or
    # below the target. Counts are non-increasing in param2 overall, so this
    # lands on or beside any exact hit.
    if count(low) == target:
        crossing = low
    elif count(high) > target:
        crossing = high
    else:
        lower, upper = low, high
        while lower < upper:
            middle = (lower + upper) // 2
            if count(middle) > target:
                lower = middle + 1
            else:
                upper = middle
        crossing = lower

    # Stage 3 — scan around the crossing, since the monotonicity is approximate
    # and an exact hit can sit a value or two off where bisection landed.
    scan_low = max(low, crossing - scan_window)
    scan_high = min(high, crossing + scan_window)
    hits = sorted(p for p in range(scan_low, scan_high + 1) if count(p) == target)
    if not hits:
        return []

    runs: list[tuple[int, int]] = []
    for param2 in hits:
        if runs and param2 == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], param2)
        else:
            runs.append((param2, param2))

    # Extend each run past the scanned window so its true width is known. The
    # probe budget is shared across runs to bound the worst case.
    budget = MAX_RUN_PROBE
    extended: list[tuple[int, int]] = []
    for run_low, run_high in runs:
        while budget > 0 and run_low > low and count(run_low - 1) == target:
            run_low -= 1
            budget -= 1
        while budget > 0 and run_high < high and count(run_high + 1) == target:
            run_high += 1
            budget -= 1
        extended.append((run_low, run_high))
    return extended


def search_structural(
    evaluator: Evaluator,
    structural: Structural,
    target: int,
    scan_window: int = DEFAULT_SCAN_WINDOW,
) -> list[Match]:
    """Find every ``param2`` run hitting ``target`` for one structural combination."""
    runs = find_runs(
        lambda param2: evaluator.count(structural, param2),
        target,
        scan_window=scan_window,
    )
    matches: list[Match] = []
    for run_low, run_high in runs:
        centre = (run_low + run_high) // 2
        matches.append(Match(Config(structural, centre), run_low, run_high))
    return matches


def score_stability(
    evaluator: Evaluator,
    match: Match,
    space: SearchSpace,
    target: int,
) -> float:
    """Fraction of grid neighbours that still hit the target at the same ``param2``.

    A genuine operating point survives a nudge to ``dp``, ``minDist`` or
    ``param1``; a coincidence usually does not. One detector call per neighbour,
    so this stays cheap enough to run on the top candidates.
    """
    neighbours = space.neighbours(match.config.structural)
    if not neighbours:
        return 0.0
    hits = sum(
        1
        for neighbour in neighbours
        if evaluator.count(neighbour, match.config.param2) == target
    )
    return hits / len(neighbours)


def downscale(
    image: npt.NDArray[np.uint8], max_dim: int | None
) -> tuple[npt.NDArray[np.uint8], float]:
    """Shrink ``image`` so its longest side is at most ``max_dim``.

    Returns ``(image, scale)`` where ``scale`` is 1.0 when nothing was resized.
    Downscaling is opt-in because ``param2`` counts accumulator votes and a
    circle drawn at half the size casts roughly half as many, so a threshold
    tuned at a reduced scale does not transfer back to full resolution.
    """
    if max_dim is None:
        return image, 1.0
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return image, 1.0
    scale = max_dim / longest
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized.astype(np.uint8, copy=False), scale


# --- Parallel execution -----------------------------------------------------
#
# Workers receive the image once via the pool initializer rather than once per
# task, so a large array is pickled a handful of times instead of thousands.

_WORKER: dict[str, Any] = {}


def _init_worker(
    image: npt.NDArray[np.uint8],
    min_dimension: int,
    target: int,
    scan_window: int,
) -> None:
    # OpenCV parallelises internally; leaving that on inside a process pool
    # oversubscribes the CPU and makes the whole run slower.
    cv2.setNumThreads(1)
    _WORKER["evaluator"] = Evaluator(image, min_dimension)
    _WORKER["target"] = target
    _WORKER["scan_window"] = scan_window


def _search_chunk(chunk: list[Structural]) -> tuple[list[Match], int]:
    evaluator: Evaluator = _WORKER["evaluator"]
    before = evaluator.evaluations
    matches: list[Match] = []
    for structural in chunk:
        matches.extend(
            search_structural(
                evaluator, structural, _WORKER["target"], _WORKER["scan_window"]
            )
        )
    return matches, evaluator.evaluations - before


def _chunked(items: list[Structural], chunk_count: int) -> list[list[Structural]]:
    """Split ``items`` into at most ``chunk_count`` contiguous chunks.

    Contiguous (not round-robin) so that combinations sharing a blur kernel land
    in the same chunk and hit the worker's blur cache — ``SearchSpace``
    enumerates kernel-major for exactly this reason.
    """
    if chunk_count <= 1 or not items:
        return [items]
    size = math.ceil(len(items) / chunk_count)
    return [items[i : i + size] for i in range(0, len(items), size)]


@dataclass(frozen=True)
class SearchOptions:
    """Knobs for a search run."""

    space: SearchSpace
    jobs: int = 1
    max_dim: int | None = None
    max_matches: int = 200
    scan_window: int = DEFAULT_SCAN_WINDOW


def search_image(labeled: LabeledImage, options: SearchOptions) -> ImageResult:
    """Search the whole grid for ``labeled`` and rank the matches found."""
    image = read_image(labeled.path)
    if image is None:
        raise OSError(f"Could not read image: {labeled.path}")

    image, scale = downscale(image, options.max_dim)
    height, width = image.shape[:2]
    min_dimension = min(height, width)
    combos = options.space.combinations()

    result = ImageResult(
        image=labeled, search_min_dimension=min_dimension, scale=scale
    )

    # Kept outside the branch so the stability pass below can reuse it: its
    # blur cache is already warm for the kernels the candidates use.
    evaluator = Evaluator(image, min_dimension)

    if options.jobs > 1 and len(combos) > 1:
        chunks = _chunked(combos, options.jobs * 4)
        with ProcessPoolExecutor(
            max_workers=options.jobs,
            initializer=_init_worker,
            initargs=(image, min_dimension, labeled.target_count, options.scan_window),
        ) as executor:
            for matches, evaluations in executor.map(_search_chunk, chunks):
                result.matches.extend(matches)
                result.evaluations += evaluations
    else:
        for structural in combos:
            result.matches.extend(
                search_structural(
                    evaluator,
                    structural,
                    labeled.target_count,
                    options.scan_window,
                )
            )
        result.evaluations = evaluator.evaluations

    result.matches.sort(key=Match.sort_key)

    # Stability is measured only for the leading candidates: it costs a detector
    # call per neighbour, and anything far down the run-width ranking is not
    # going to win regardless of how stable it turns out to be.
    if result.matches:
        counted = evaluator.evaluations
        head = result.matches[:STABILITY_CANDIDATES]
        scored = [
            Match(
                config=match.config,
                run_low=match.run_low,
                run_high=match.run_high,
                stability=score_stability(
                    evaluator, match, options.space, labeled.target_count
                ),
            )
            for match in head
        ]
        result.matches = scored + result.matches[STABILITY_CANDIDATES:]
        result.matches.sort(key=Match.sort_key)
        result.evaluations += evaluator.evaluations - counted

    if len(result.matches) > options.max_matches:
        result.truncated_matches = len(result.matches) - options.max_matches
        result.matches = result.matches[: options.max_matches]

    return result


def count_for_config(
    image_path: Path, config: Config, max_dim: int | None = None
) -> int | None:
    """Circle count for ``config`` on the image at ``image_path``.

    Used by the global-config search to re-check a candidate against images it
    was not derived from. Returns ``None`` if the image cannot be read.
    """
    image = read_image(image_path)
    if image is None:
        return None
    image, _ = downscale(image, max_dim)
    height, width = image.shape[:2]
    evaluator = Evaluator(image, min(height, width))
    return evaluator.count(config.structural, config.param2)
