"""The parameter space the tuner searches.

Two ideas shape this module:

1. **Fractional lengths.** ``minDist`` and the radius range are stored as
   fractions of the image's shorter side, not pixels. A config found on a
   1024 px image then means the same thing on a 4096 px one, which is what makes
   the cross-image "global config" search meaningful.
2. **``param2`` is not on the grid.** It is searched per structural combination
   (see :mod:`tuning.search`), because circle count is near-monotone in it and a
   bisection costs far fewer detector calls than enumerating 200 values.
"""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# cv2 rejects param2 <= 0. The upper bound is the GUI slider's maximum; beyond
# it the accumulator threshold is high enough that nothing is ever detected.
PARAM2_MIN = 1
PARAM2_MAX = 200


@dataclass(frozen=True, order=True)
class Structural:
    """Everything except ``param2``, with lengths as fractions of the short side.

    ``min_radius_frac``/``max_radius_frac`` of ``0.0`` mean "unbounded", matching
    the ``0`` sentinel ``cv2.HoughCircles`` uses for ``minRadius``/``maxRadius``.
    """

    blur_kernel_size: int
    dp: float
    min_dist_frac: float
    param1: int
    min_radius_frac: float
    max_radius_frac: float

    def resolve(self, min_dimension: int) -> dict[str, Any]:
        """Convert to the pixel-valued keyword arguments the detector takes.

        The returned keys match both ``gui.utils.detect_circles`` and the
        ``DEFAULT_PARAMS`` keys in ``gui.main``, so a resolved config can be
        typed straight into the GUI sliders.
        """
        return {
            "blur_kernel_size": self.blur_kernel_size,
            "dp": self.dp,
            "min_dist": _to_pixels(self.min_dist_frac, min_dimension, minimum=1),
            "param1": self.param1,
            "min_radius": _to_pixels(self.min_radius_frac, min_dimension),
            "max_radius": _to_pixels(self.max_radius_frac, min_dimension),
        }

    def is_valid(self) -> bool:
        """Reject combinations OpenCV would raise on, or that can never match."""
        if self.blur_kernel_size < 1 or self.blur_kernel_size % 2 == 0:
            return False
        # A hand-written --grid can carry NaN or inf through JSON, and every
        # comparison below would silently pass them straight to OpenCV.
        if not all(
            math.isfinite(value)
            for value in (
                self.dp,
                self.param1,
                self.min_dist_frac,
                self.min_radius_frac,
                self.max_radius_frac,
            )
        ):
            return False
        if self.dp < 1.0 or self.param1 < 1:
            return False
        if self.min_dist_frac <= 0.0:
            return False
        if self.min_radius_frac < 0.0 or self.max_radius_frac < 0.0:
            return False
        # max_radius_frac == 0 means unbounded, so only compare when it is set.
        if self.max_radius_frac > 0.0 and self.min_radius_frac >= self.max_radius_frac:
            return False
        return True


@dataclass(frozen=True, order=True)
class Config:
    """A complete, runnable parameter set: a :class:`Structural` plus ``param2``."""

    structural: Structural
    param2: int

    def resolve(self, min_dimension: int) -> dict[str, Any]:
        return {**self.structural.resolve(min_dimension), "param2": self.param2}

    def to_dict(self) -> dict[str, Any]:
        """Fractional (image-size independent) form, for JSON output."""
        return {
            "blur_kernel_size": self.structural.blur_kernel_size,
            "dp": self.structural.dp,
            "min_dist_frac": self.structural.min_dist_frac,
            "param1": self.structural.param1,
            "param2": self.param2,
            "min_radius_frac": self.structural.min_radius_frac,
            "max_radius_frac": self.structural.max_radius_frac,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        return cls(
            structural=Structural(
                blur_kernel_size=int(data["blur_kernel_size"]),
                dp=float(data["dp"]),
                min_dist_frac=float(data["min_dist_frac"]),
                param1=int(data["param1"]),
                min_radius_frac=float(data["min_radius_frac"]),
                max_radius_frac=float(data["max_radius_frac"]),
            ),
            param2=int(data["param2"]),
        )


def _to_pixels(fraction: float, min_dimension: int, minimum: int = 0) -> int:
    """Scale a fraction of the short side to pixels, preserving the 0 sentinel."""
    if fraction <= 0.0:
        return 0
    return max(minimum, round(fraction * min_dimension))


@dataclass(frozen=True)
class SearchSpace:
    """The grid of structural combinations to try.

    Axis ordering matters: :meth:`neighbours` walks one step along an axis, so
    each list should be sorted from loosest to tightest.
    """

    blur_kernel_sizes: tuple[int, ...]
    dps: tuple[float, ...]
    min_dist_fracs: tuple[float, ...]
    param1s: tuple[int, ...]
    radius_bands: tuple[tuple[float, float], ...]

    def combinations(self) -> list[Structural]:
        """Every valid structural combination, in a deterministic order.

        Ordered by ``blur_kernel_size`` first so the caller can group by kernel
        and reuse a single blurred image across the combos that share it.
        """
        combos: list[Structural] = []
        for blur in self.blur_kernel_sizes:
            for dp in self.dps:
                for min_dist in self.min_dist_fracs:
                    for param1 in self.param1s:
                        for min_radius, max_radius in self.radius_bands:
                            candidate = Structural(
                                blur_kernel_size=blur,
                                dp=dp,
                                min_dist_frac=min_dist,
                                param1=param1,
                                min_radius_frac=min_radius,
                                max_radius_frac=max_radius,
                            )
                            if candidate.is_valid():
                                combos.append(candidate)
        return combos

    def neighbours(self, structural: Structural) -> list[Structural]:
        """Structural combos one grid step away along ``dp``, ``minDist`` or ``param1``.

        Used to score robustness: a config whose neighbours also hit the target
        count sits in a stable region, rather than being a knife-edge fluke.
        The radius band and blur kernel are held fixed — stepping those changes
        what is being looked for, not how tightly it is being looked for.
        """
        neighbours: list[Structural] = []
        axes: tuple[tuple[str, tuple[Any, ...]], ...] = (
            ("dp", self.dps),
            ("min_dist_frac", self.min_dist_fracs),
            ("param1", self.param1s),
        )
        for field, values in axes:
            current = getattr(structural, field)
            if current not in values:
                continue
            index = values.index(current)
            for offset in (-1, 1):
                position = index + offset
                if 0 <= position < len(values):
                    candidate = replace(structural, **{field: values[position]})
                    if candidate.is_valid():
                        neighbours.append(candidate)
        return neighbours

    def to_dict(self) -> dict[str, Any]:
        return {
            "blur_kernel_sizes": list(self.blur_kernel_sizes),
            "dps": list(self.dps),
            "min_dist_fracs": list(self.min_dist_fracs),
            "param1s": list(self.param1s),
            "radius_bands": [list(band) for band in self.radius_bands],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SearchSpace":
        return cls(
            blur_kernel_sizes=tuple(int(v) for v in data["blur_kernel_sizes"]),
            dps=tuple(float(v) for v in data["dps"]),
            min_dist_fracs=tuple(float(v) for v in data["min_dist_fracs"]),
            param1s=tuple(int(v) for v in data["param1s"]),
            radius_bands=tuple(
                (float(band[0]), float(band[1])) for band in data["radius_bands"]
            ),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> "SearchSpace":
        return cls.from_dict(json.loads(path.read_text()))


# 4 x 4 x 4 x 4 x 4 = 1024 combinations before validity filtering. Wide enough
# to cover the usual failure modes (too-noisy, too-smooth, wrong scale) without
# the run taking hours.
DEFAULT_SPACE = SearchSpace(
    blur_kernel_sizes=(3, 5, 7, 9),
    dps=(1.0, 1.2, 1.5, 2.0),
    min_dist_fracs=(0.02, 0.05, 0.10, 0.20),
    param1s=(50, 100, 150, 200),
    radius_bands=((0.0, 0.0), (0.01, 0.15), (0.05, 0.30), (0.10, 0.50)),
)

# A first-pass grid for checking the plumbing or triaging a large folder.
QUICK_SPACE = SearchSpace(
    blur_kernel_sizes=(3, 5),
    dps=(1.0, 1.5),
    min_dist_fracs=(0.02, 0.05, 0.10),
    param1s=(100, 200),
    radius_bands=((0.0, 0.0), (0.05, 0.30)),
)


def iter_param2(low: int = PARAM2_MIN, high: int = PARAM2_MAX) -> Iterator[int]:
    """All integer ``param2`` values in the searched range."""
    return iter(range(low, high + 1))
