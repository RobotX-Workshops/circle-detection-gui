"""Writing search results to disk.

Three artefacts, each answering a different question:

* ``best_params.json`` — "what settings work for this image?" Merged across runs
  so a later batch of images does not discard earlier work.
* ``global_params.json`` — "what single setting works best overall?"
* ``search_log.csv`` — "what else worked, and how close were the alternatives?"

Plus an overlay PNG per image, because a matching *count* is not proof the right
circles were found — that needs an eyeball.
"""

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from gui.utils import draw_circles
from tuning.global_search import GlobalResult
from tuning.labels import read_image
from tuning.search import Config, Evaluator, ImageResult, downscale
from tuning.space import SearchSpace

BEST_PARAMS_FILENAME = "best_params.json"
GLOBAL_PARAMS_FILENAME = "global_params.json"
SEARCH_LOG_FILENAME = "search_log.csv"
OVERLAY_DIRNAME = "overlays"

LOG_COLUMNS = [
    "image",
    "target_count",
    "rank",
    "blur_kernel_size",
    "dp",
    "min_dist_frac",
    "param1",
    "param2",
    "min_radius_frac",
    "max_radius_frac",
    "min_dist_px",
    "min_radius_px",
    "max_radius_px",
    "param2_run_low",
    "param2_run_high",
    "run_width",
    "stability",
    "score",
]


@dataclass(frozen=True)
class Written:
    """What a call to :func:`write_all` put on disk."""

    paths: dict[str, Path]
    overlays: list[Path]


@dataclass(frozen=True)
class RunMeta:
    """Provenance for a search run, stamped into every output file."""

    image_dir: Path
    space: SearchSpace
    max_dim: int | None
    jobs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_dir": str(self.image_dir),
            "search_max_dim": self.max_dim,
            "jobs": self.jobs,
            "space": self.space.to_dict(),
        }


def _pixel_config(config: Config, min_dimension: int) -> dict[str, Any]:
    """Config in the exact key/value form the GUI sliders use."""
    resolved = config.resolve(min_dimension)
    return {
        "blur_kernel_size": int(resolved["blur_kernel_size"]),
        "dp": float(resolved["dp"]),
        "min_dist": int(resolved["min_dist"]),
        "param1": int(resolved["param1"]),
        "param2": int(resolved["param2"]),
        "min_radius": int(resolved["min_radius"]),
        "max_radius": int(resolved["max_radius"]),
    }


def result_entry(result: ImageResult) -> dict[str, Any]:
    """The ``best_params.json`` record for one image."""
    entry: dict[str, Any] = {
        "target_count": result.image.target_count,
        "matched": result.matched,
        "image_size": {"height": result.image.height, "width": result.image.width},
        "search_min_dimension": result.search_min_dimension,
        "search_scale": result.scale,
        "match_count": len(result.matches),
        "truncated_matches": result.truncated_matches,
        "evaluations": result.evaluations,
    }

    best = result.best
    if best is None:
        entry["achieved_count"] = None
        entry["config_fractional"] = None
        entry["config_pixels"] = None
        return entry

    entry["achieved_count"] = result.image.target_count
    entry["config_fractional"] = best.config.to_dict()
    entry["config_pixels"] = _pixel_config(best.config, result.search_min_dimension)
    entry["param2_run"] = [best.run_low, best.run_high]
    entry["run_width"] = best.run_width
    entry["stability"] = round(best.stability, 4)
    entry["score"] = round(best.score, 4)
    return entry


def write_best_params(
    results_dir: Path, results: Sequence[ImageResult], meta: RunMeta
) -> Path:
    """Merge ``results`` into ``best_params.json``, preserving untouched images."""
    path = results_dir / BEST_PARAMS_FILENAME
    document: dict[str, Any] = {"meta": meta.to_dict(), "images": {}}
    if path.exists():
        try:
            existing = json.loads(path.read_text())
            document["images"] = existing.get("images", {})
        except json.JSONDecodeError:
            # A corrupt file should not abort a run that just did the work; the
            # results being written now are the more valuable of the two.
            pass

    for result in results:
        document["images"][result.image.name] = result_entry(result)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def load_best_params(results_dir: Path) -> dict[str, Any]:
    """Existing per-image records, keyed by filename. Empty if none/unreadable."""
    path = results_dir / BEST_PARAMS_FILENAME
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text()).get("images", {})
    except json.JSONDecodeError:
        return {}


def write_global_params(
    results_dir: Path, global_result: GlobalResult, meta: RunMeta
) -> Path:
    """Write ``global_params.json`` with the per-image hit/miss breakdown."""
    path = results_dir / GLOBAL_PARAMS_FILENAME
    document: dict[str, Any] = {
        "meta": meta.to_dict(),
        "candidates_considered": global_result.candidates_considered,
        "images_matched": global_result.hits,
        "images_total": global_result.total,
        "config_fractional": (
            global_result.config.to_dict() if global_result.config else None
        ),
        "images": [
            {
                "image": outcome.name,
                "target_count": outcome.target_count,
                "achieved_count": outcome.achieved_count,
                "hit": outcome.hit,
            }
            for outcome in global_result.outcomes
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def write_search_log(
    results_dir: Path, results: Sequence[ImageResult]
) -> Path:
    """Rewrite the rows for the images in ``results``, keeping every other row."""
    path = results_dir / SEARCH_LOG_FILENAME
    refreshed = {result.image.name for result in results}

    kept: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="") as handle:
            kept = [
                # Projected onto the current columns so a log written by an
                # older version of this module can still be carried forward.
                {column: row.get(column, "") for column in LOG_COLUMNS}
                for row in csv.DictReader(handle)
                if row.get("image") not in refreshed
            ]

    rows: list[dict[str, Any]] = []
    for result in results:
        for rank, match in enumerate(result.matches, start=1):
            fractional = match.config.to_dict()
            pixels = _pixel_config(match.config, result.search_min_dimension)
            rows.append(
                {
                    "image": result.image.name,
                    "target_count": result.image.target_count,
                    "rank": rank,
                    "blur_kernel_size": fractional["blur_kernel_size"],
                    "dp": fractional["dp"],
                    "min_dist_frac": fractional["min_dist_frac"],
                    "param1": fractional["param1"],
                    "param2": fractional["param2"],
                    "min_radius_frac": fractional["min_radius_frac"],
                    "max_radius_frac": fractional["max_radius_frac"],
                    "min_dist_px": pixels["min_dist"],
                    "min_radius_px": pixels["min_radius"],
                    "max_radius_px": pixels["max_radius"],
                    "param2_run_low": match.run_low,
                    "param2_run_high": match.run_high,
                    "run_width": match.run_width,
                    "stability": round(match.stability, 4),
                    "score": round(match.score, 4),
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)
        writer.writerows(rows)
    return path


def _overlay_path(results_dir: Path, image_name: str) -> Path:
    """Where the overlay for ``image_name`` lives.

    The full filename is kept, extension and all, so ``coins_n7.png`` and
    ``coins_n7.jpg`` in the same folder do not overwrite each other's overlay.
    """
    return results_dir / OVERLAY_DIRNAME / f"{image_name}.png"


def write_overlay(
    results_dir: Path, result: ImageResult, max_dim: int | None
) -> Path | None:
    """Render the winning config's detections onto the image and save a PNG.

    Drawn on the same (possibly downscaled) image the search ran against, so the
    picture shows exactly what the recorded numbers produced.
    """
    path = _overlay_path(results_dir, result.image.name)

    best = result.best
    image = None if best is None else read_image(result.image.path)
    if best is None or image is None:
        # A re-search that no longer matches must not leave the previous run's
        # overlay sitting next to a ``matched: false`` record.
        path.unlink(missing_ok=True)
        return None
    image, _ = downscale(image, max_dim)
    height, width = image.shape[:2]

    evaluator = Evaluator(image, min(height, width))
    circles = evaluator.circles(best.config)
    overlay = draw_circles(image, circles)

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", overlay)
    if not ok:
        return None
    path.write_bytes(encoded.tobytes())
    return path


def write_all(
    results_dir: Path,
    results: Sequence[ImageResult],
    global_result: GlobalResult | None,
    meta: RunMeta,
) -> "Written":
    """Write every artefact for a completed run; returns what was written."""
    written: dict[str, Path] = {
        "best_params": write_best_params(results_dir, results, meta),
        "search_log": write_search_log(results_dir, results),
    }
    if global_result is not None:
        written["global_params"] = write_global_params(
            results_dir, global_result, meta
        )
    overlays = [
        path
        for result in results
        if (path := write_overlay(results_dir, result, meta.max_dim)) is not None
    ]
    return Written(paths=written, overlays=overlays)
