"""Generate synthetic images with known circle counts.

The point is to be able to exercise the whole tuning pipeline — labelling,
search, scoring, reporting, overlays — before any real images exist, and to give
the tests fixtures whose correct answer is known by construction rather than by
assertion.

    python tools/make_synthetic.py                  # -> data/samples/
    python tools/make_synthetic.py --with-unlabeled # adds a badly-named file

Circles are placed by rejection sampling so they never overlap, which keeps the
"true" count unambiguous.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

DEFAULT_OUTPUT_DIR = Path("data/samples")


@dataclass(frozen=True)
class Spec:
    """Recipe for one synthetic image."""

    label: str
    count: int
    width: int = 640
    height: int = 480
    min_radius: int = 22
    max_radius: int = 52
    noise: float = 6.0
    background: int = 235
    seed: int = 0


# A spread of counts, sizes and noise levels, so a run over these exercises more
# than one corner of the search space.
SPECS = (
    Spec(label="a", count=3, seed=1, min_radius=40, max_radius=60),
    Spec(label="b", count=5, seed=2),
    Spec(label="c", count=8, seed=3, min_radius=18, max_radius=34),
    Spec(label="d", count=12, seed=4, min_radius=14, max_radius=26, noise=10.0),
    Spec(label="e", count=6, seed=5, width=800, height=800, noise=3.0),
    Spec(label="f", count=4, seed=6, background=60, noise=8.0),
)


def _place_circles(
    rng: np.random.Generator, spec: Spec
) -> list[tuple[int, int, int]]:
    """Pick non-overlapping circle positions, largest first.

    Largest first because a big circle is the hardest to fit once the canvas is
    busy; placing it last tends to exhaust the attempt budget.
    """
    margin = 6
    placed: list[tuple[int, int, int]] = []
    radii = sorted(
        rng.integers(spec.min_radius, spec.max_radius + 1, size=spec.count),
        reverse=True,
    )

    for radius in radii:
        # rng.integers raises an opaque "low >= high" if a circle cannot fit at
        # all, which is the same problem as failing to place it 4000 times.
        if (
            radius + margin >= spec.width - radius - margin
            or radius + margin >= spec.height - radius - margin
        ):
            raise RuntimeError(
                f"A radius of {radius} does not fit in the "
                f"{spec.width}x{spec.height} canvas for '{spec.label}' — "
                "reduce the radii or enlarge the image."
            )
        for _ in range(4000):
            x = int(rng.integers(radius + margin, spec.width - radius - margin))
            y = int(rng.integers(radius + margin, spec.height - radius - margin))
            # A clear gap between circles keeps them individually detectable and
            # stops minDist from having to be tuned unrealistically small.
            if all(
                (x - px) ** 2 + (y - py) ** 2 > (radius + pr + 14) ** 2
                for px, py, pr in placed
            ):
                placed.append((x, y, int(radius)))
                break
        else:
            raise RuntimeError(
                f"Could not place {spec.count} circles for '{spec.label}' — "
                "reduce the count or the radii."
            )
    return placed


def render(spec: Spec) -> tuple[npt.NDArray[np.uint8], list[tuple[int, int, int]]]:
    """Render one synthetic image and return it with its circle positions."""
    rng = np.random.default_rng(spec.seed)
    image = np.full((spec.height, spec.width, 3), spec.background, dtype=np.uint8)

    circles = _place_circles(rng, spec)
    for x, y, radius in circles:
        # Fill colour is pushed well away from the background so the edge is
        # unambiguous; the exact shade varies to avoid a uniform, unrealistic look.
        offset = int(rng.integers(90, 150))
        direction = -1 if spec.background > 127 else 1
        colour = int(np.clip(spec.background + direction * offset, 0, 255))
        cv2.circle(image, (x, y), radius, (colour, colour, colour), -1)

    if spec.noise > 0:
        noise = rng.normal(0.0, spec.noise, image.shape)
        image = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    # A light blur softens the hard anti-alias-free edges into something closer
    # to a photographed circle.
    return cv2.GaussianBlur(image, (3, 3), 0), circles


def save(path: Path, image: npt.NDArray[np.uint8]) -> Path:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    path.write_bytes(encoded.tobytes())
    return path


def write(output_dir: Path, spec: Spec) -> Path:
    image, _ = render(spec)
    return save(output_dir / f"synth_{spec.label}_n{spec.count}.png", image)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT_DIR), help="destination folder"
    )
    parser.add_argument(
        "--with-unlabeled",
        action="store_true",
        help="also write a file with no count in its name, to check that the "
        "tuner reports it instead of silently skipping it",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for spec in SPECS:
        path = write(output_dir, spec)
        print(f"{path}  ({spec.count} circles, {spec.width}x{spec.height})")

    if args.with_unlabeled:
        image, _ = render(Spec(label="x", count=5, seed=99))
        # Deliberately not write(): the whole point is a name with no count.
        path = save(output_dir / "synth_no_count.png", image)
        print(f"{path}  (deliberately unlabelled)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
