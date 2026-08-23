"""Ground-truth circle counts encoded in image filenames.

The count for an image is written into its name rather than a side-car file, so
there is nothing to keep in sync when images are added, renamed or removed. The
trade-off is that a typo is silent, which is why :func:`discover` always returns
the unlabeled files too — the CLI reports them rather than quietly skipping.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

# Image extensions we attempt to read. Matches what the GUI's uploader accepts,
# plus the lossless formats that are convenient for synthetic fixtures.
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})

# The count is an "n<digits>" token preceded by a separator or the start of the
# stem, and followed by a separator or the end of it. The leading boundary stops
# it matching the "n7" inside "carbon7"; the trailing one stops "n7draft".
_COUNT_PATTERN = re.compile(r"(?:^|[_-])n(\d+)(?![0-9A-Za-z])", re.IGNORECASE)


@dataclass(frozen=True)
class LabeledImage:
    """An image on disk together with its ground-truth circle count."""

    path: Path
    target_count: int
    height: int
    width: int

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def min_dimension(self) -> int:
        """Shorter side in pixels — the reference length for fractional params."""
        return min(self.height, self.width)


@dataclass(frozen=True)
class UnlabeledImage:
    """An image file whose name carries no parseable count."""

    path: Path
    reason: str

    @property
    def name(self) -> str:
        return self.path.name


def parse_count(filename: str) -> int | None:
    """Extract the circle count encoded in ``filename``.

    The count is the **last** ``_n<digits>`` or ``-n<digits>`` token in the
    stem, case-insensitive. Taking the last match means leading numbers in a
    name are harmless::

        coins_n7.jpg       -> 7
        wafer-N12.png      -> 12
        2024_batch_n3.jpg  -> 3
        IMG_0042.jpg       -> None

    Returns ``None`` when no token is present.
    """
    stem = Path(filename).stem
    matches = _COUNT_PATTERN.findall(stem)
    if not matches:
        return None
    return int(matches[-1])


def read_image(path: Path) -> npt.NDArray[np.uint8] | None:
    """Read ``path`` as a BGR image, or ``None`` if OpenCV cannot decode it.

    ``cv2.imread`` chokes on non-ASCII paths on some platforms, so the bytes are
    read in Python and decoded from memory.
    """
    try:
        buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return image.astype(np.uint8, copy=False)


def discover(directory: Path) -> tuple[list[LabeledImage], list[UnlabeledImage]]:
    """Scan ``directory`` for images, splitting them by whether they carry a count.

    Returns ``(labeled, unlabeled)``, each sorted by filename so that runs are
    reproducible. Sub-directories are not searched: a flat folder keeps the
    naming convention easy to eyeball.
    """
    labeled: list[LabeledImage] = []
    unlabeled: list[UnlabeledImage] = []

    if not directory.is_dir():
        return labeled, unlabeled

    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        count = parse_count(path.name)
        if count is None:
            unlabeled.append(UnlabeledImage(path, "no _n<count> token in filename"))
            continue

        image = read_image(path)
        if image is None:
            unlabeled.append(UnlabeledImage(path, "unreadable image"))
            continue

        height, width = image.shape[:2]
        labeled.append(LabeledImage(path, count, height, width))

    return labeled, unlabeled
