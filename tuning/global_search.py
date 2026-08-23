"""Finding one parameter set that works across the whole image set.

The per-image search answers "what settings work for *this* image". This module
answers the follow-up: if you have to ship a single configuration, which one gets
the most images right?

Candidates are drawn from the per-image winners — a config that already succeeds
somewhere is a far better starting point than an arbitrary grid point — and each
is then re-scored against *every* image. Because lengths are stored as fractions
of the short side, a candidate resolves sensibly even on images of a different
size to the one it came from.
"""

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from tuning.labels import LabeledImage, read_image
from tuning.search import Config, Evaluator, ImageResult, downscale

# Per-image matches considered as global candidates. Deeper than the single
# winner because the runner-up on one image is often the config that also
# happens to work on the others.
CANDIDATES_PER_IMAGE = 10
# Ceiling on candidates carried into the (n_candidates x n_images) scoring pass.
MAX_CANDIDATES = 100


@dataclass(frozen=True)
class ImageOutcome:
    """How one config fared on one image."""

    name: str
    target_count: int
    achieved_count: int

    @property
    def hit(self) -> bool:
        return self.achieved_count == self.target_count


@dataclass
class GlobalResult:
    """The best single config, and its per-image breakdown."""

    config: Config | None
    outcomes: list[ImageOutcome] = field(default_factory=list)
    candidates_considered: int = 0

    @property
    def hits(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.hit)

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def misses(self) -> list[ImageOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.hit]


def collect_candidates(
    results: Sequence[ImageResult],
    per_image: int = CANDIDATES_PER_IMAGE,
    limit: int = MAX_CANDIDATES,
    extra: Sequence[Config] = (),
) -> list[Config]:
    """Gather and rank candidate configs from per-image search results.

    Ranked by how many images already like a config, then by the best robustness
    score it achieved anywhere. Configs that generalise therefore get scored
    first, and the ``limit`` truncation removes the least promising.

    ``extra`` seeds the pool with configs that have no ``ImageResult`` in this
    run — the winners recorded for images skipped as already-tuned. Without
    them, re-running on one new image would search for a global config as though
    the rest of the set did not exist.
    """
    appearances: dict[Config, int] = defaultdict(int)
    best_score: dict[Config, float] = defaultdict(float)

    for result in results:
        for match in result.matches[:per_image]:
            appearances[match.config] += 1
            best_score[match.config] = max(best_score[match.config], match.score)

    for config in extra:
        appearances[config] += 1

    ranked = sorted(
        appearances,
        key=lambda config: (-appearances[config], -best_score[config], config),
    )
    return ranked[:limit]


def _counts_for_image(
    path: Path,
    candidates: Sequence[Config],
    max_dim: int | None,
) -> list[int]:
    """Circle count for every candidate on a single image.

    The image is loaded once and the blur cached per kernel, so this is much
    cheaper than evaluating configs one at a time.
    """
    cv2.setNumThreads(1)
    image = read_image(path)
    if image is None:
        return [-1] * len(candidates)
    image, _ = downscale(image, max_dim)
    height, width = image.shape[:2]
    evaluator = Evaluator(image, min(height, width))
    return [
        evaluator.count(candidate.structural, candidate.param2)
        for candidate in candidates
    ]


def search_global(
    images: Sequence[LabeledImage],
    results: Sequence[ImageResult],
    jobs: int = 1,
    max_dim: int | None = None,
    per_image: int = CANDIDATES_PER_IMAGE,
    limit: int = MAX_CANDIDATES,
    extra: Sequence[Config] = (),
) -> GlobalResult:
    """Pick the single config that satisfies the most images."""
    candidates = collect_candidates(
        results, per_image=per_image, limit=limit, extra=extra
    )
    if not candidates or not images:
        return GlobalResult(config=None, candidates_considered=len(candidates))

    # counts[image_index][candidate_index]
    if jobs > 1 and len(images) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            counts = list(
                executor.map(
                    _counts_for_image,
                    [image.path for image in images],
                    [candidates] * len(images),
                    [max_dim] * len(images),
                )
            )
    else:
        counts = [
            _counts_for_image(image.path, candidates, max_dim) for image in images
        ]

    def candidate_key(index: int) -> tuple[float, float, Config]:
        hits = sum(
            1
            for image_index, image in enumerate(images)
            if counts[image_index][index] == image.target_count
        )
        # Tie-break on how far off the misses are: a config that finds 11 of 12
        # circles is a better fallback than one that finds none.
        error = sum(
            abs(counts[image_index][index] - image.target_count)
            for image_index, image in enumerate(images)
        )
        return (-hits, error, candidates[index])

    best_index = min(range(len(candidates)), key=candidate_key)
    outcomes = [
        ImageOutcome(
            name=image.name,
            target_count=image.target_count,
            achieved_count=counts[image_index][best_index],
        )
        for image_index, image in enumerate(images)
    ]
    return GlobalResult(
        config=candidates[best_index],
        outcomes=outcomes,
        candidates_considered=len(candidates),
    )
