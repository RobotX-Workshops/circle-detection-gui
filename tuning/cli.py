"""Command line interface: ``python -m tuning <command>``.

Two commands:

* ``labels`` — show what count the tuner parsed out of each filename. Worth
  running before a search, since a mistyped ``_n7`` is otherwise invisible.
* ``search`` — tune every labelled image and write the results.
"""

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from tuning.global_search import GlobalResult, search_global
from tuning.labels import LabeledImage, UnlabeledImage, discover
from tuning.report import RunMeta, load_best_params, write_all
from tuning.search import ImageResult, SearchOptions, search_image
from tuning.space import DEFAULT_SPACE, QUICK_SPACE, Config, SearchSpace

DEFAULT_IMAGE_DIR = Path("data/images")
DEFAULT_RESULTS_DIR = Path("results")


def default_jobs() -> int:
    """Leave a core free so the machine stays usable during a long search."""
    return max(1, (os.cpu_count() or 2) - 1)


def print_label_table(
    labeled: Sequence[LabeledImage], unlabeled: Sequence[UnlabeledImage]
) -> None:
    """Show the parsed count for every image, so typos surface before a run."""
    if not labeled and not unlabeled:
        print("No images found.")
        return

    width = max(len(image.name) for image in [*labeled, *unlabeled])
    print(f"{'image'.ljust(width)}  {'count':>5}  size")
    print(f"{'-' * width}  {'-' * 5}  {'-' * 12}")
    for image in labeled:
        size = f"{image.width}x{image.height}"
        print(f"{image.name.ljust(width)}  {image.target_count:>5}  {size}")
    for missing in unlabeled:
        print(f"{missing.name.ljust(width)}  {'-':>5}  {missing.reason}")

    print(f"\n{len(labeled)} labelled, {len(unlabeled)} unlabelled.")


def stored_configs(results_dir: Path, exclude: set[str]) -> list[Config]:
    """Winning configs already on disk for images not being re-searched."""
    configs: list[Config] = []
    for name, entry in load_best_params(results_dir).items():
        if name in exclude:
            continue
        fractional = entry.get("config_fractional")
        if fractional:
            configs.append(Config.from_dict(fractional))
    return configs


def resolve_space(args: argparse.Namespace) -> SearchSpace:
    if args.grid:
        return SearchSpace.from_json_file(Path(args.grid))
    return QUICK_SPACE if args.quick else DEFAULT_SPACE


def run_labels(args: argparse.Namespace) -> int:
    labeled, unlabeled = discover(Path(args.dir))
    print_label_table(labeled, unlabeled)
    return 0


def tuned_image_names(results_dir: Path) -> set[str]:
    """Names of images already searched *successfully*.

    A recorded miss does not count: the grid may well have changed since, so
    those are worth searching again rather than skipping forever.
    """
    return {
        name
        for name, entry in load_best_params(results_dir).items()
        if isinstance(entry, dict) and entry.get("matched")
    }


def run_search(args: argparse.Namespace) -> int:
    image_dir = Path(args.dir)
    results_dir = Path(args.results)
    labeled, unlabeled = discover(image_dir)

    print(f"Scanning {image_dir}\n")
    print_label_table(labeled, unlabeled)
    print()

    if not labeled:
        print(f"Nothing to do: no labelled images in {image_dir}.", file=sys.stderr)
        print(
            "Name files so the count is in the name, e.g. coins_n7.jpg.",
            file=sys.stderr,
        )
        return 1

    if unlabeled and not args.skip_unlabeled:
        print(
            f"Refusing to run: {len(unlabeled)} image(s) have no count in their "
            "filename. Rename them, or pass --skip-unlabeled to ignore them.",
            file=sys.stderr,
        )
        return 1

    targets = list(labeled)
    if args.image:
        wanted = set(args.image)
        targets = [image for image in targets if image.name in wanted]
        missing = wanted - {image.name for image in targets}
        if missing:
            print(f"No such labelled image(s): {', '.join(sorted(missing))}",
                  file=sys.stderr)
            return 1

    if not args.force:
        already = tuned_image_names(results_dir)
        skipped = [image for image in targets if image.name in already]
        targets = [image for image in targets if image.name not in already]
        if skipped:
            print(
                f"Skipping {len(skipped)} already-tuned image(s); "
                "pass --force to re-search them."
            )

    space = resolve_space(args)
    combos = len(space.combinations())
    options = SearchOptions(
        space=space,
        jobs=args.jobs,
        max_dim=args.max_dim,
        max_matches=args.max_matches,
    )

    if args.max_dim:
        print(
            f"WARNING: searching at max dimension {args.max_dim}px. param2 counts "
            "accumulator votes and does not survive rescaling, so the recorded "
            "configs are only valid on images downscaled the same way.\n"
        )

    if not targets:
        print("No images need searching.")
        results: list[ImageResult] = []
    else:
        print(
            f"Searching {len(targets)} image(s) over {combos} structural "
            f"combinations using {args.jobs} job(s).\n"
        )
        results = []
        for index, image in enumerate(targets, start=1):
            started = time.perf_counter()
            result = search_image(image, options)
            elapsed = time.perf_counter() - started
            results.append(result)

            prefix = f"[{index}/{len(targets)}] {image.name}"
            if result.best is not None:
                best = result.best
                pixels = best.config.resolve(result.search_min_dimension)
                print(
                    f"{prefix}: MATCH {image.target_count} circles  "
                    f"blur={pixels['blur_kernel_size']} dp={pixels['dp']} "
                    f"minDist={pixels['min_dist']} param1={pixels['param1']} "
                    f"param2={best.config.param2} "
                    f"r=[{pixels['min_radius']},{pixels['max_radius']}]"
                )
                print(
                    f"    {len(result.matches)} matching configs, "
                    f"param2 run {best.run_low}-{best.run_high}, "
                    f"stability {best.stability:.2f}, score {best.score:.2f}, "
                    f"{result.evaluations} detector calls in {elapsed:.1f}s"
                )
                if result.truncated_matches:
                    print(
                        f"    ({result.truncated_matches} further matches "
                        "dropped by --max-matches)"
                    )
            else:
                print(
                    f"{prefix}: NO MATCH for {image.target_count} circles  "
                    f"({result.evaluations} detector calls in {elapsed:.1f}s)"
                )
                print(
                    "    Try a wider grid (--grid), or check the count in the "
                    "filename is right."
                )

    global_result: GlobalResult | None = None
    if not args.no_global:
        print("\nSearching for a single config that fits every image…")
        global_result = search_global(
            labeled,
            results,
            jobs=args.jobs,
            max_dim=args.max_dim,
            extra=stored_configs(results_dir, {r.image.name for r in results}),
        )
        if global_result.config is None:
            print("No global candidate available (no per-image matches yet).")
        else:
            print(
                f"Global config matches {global_result.hits}/{global_result.total} "
                f"images (from {global_result.candidates_considered} candidates)."
            )
            for outcome in global_result.misses:
                print(
                    f"    miss: {outcome.name} "
                    f"wanted {outcome.target_count}, got {outcome.achieved_count}"
                )

    meta = RunMeta(
        image_dir=image_dir, space=space, max_dim=args.max_dim, jobs=args.jobs
    )
    written = write_all(results_dir, results, global_result, meta)

    print("\nWrote:")
    for path in written.paths.values():
        print(f"  {path}")
    if written.overlays:
        count = len(written.overlays)
        print(f"  {results_dir / 'overlays'}/ ({count} overlay(s))")
    if results:
        matched = sum(1 for result in results if result.matched)
        print(f"\n{matched}/{len(results)} image(s) matched this run.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tuning",
        description="Tune cv2.HoughCircles against images with known circle counts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    labels = subparsers.add_parser(
        "labels", help="show the circle count parsed from each filename"
    )
    labels.add_argument("--dir", default=str(DEFAULT_IMAGE_DIR), help="image folder")
    labels.set_defaults(handler=run_labels)

    search = subparsers.add_parser(
        "search", help="find parameters that reproduce each image's circle count"
    )
    search.add_argument("--dir", default=str(DEFAULT_IMAGE_DIR), help="image folder")
    search.add_argument(
        "--results", default=str(DEFAULT_RESULTS_DIR), help="output folder"
    )
    search.add_argument(
        "--image",
        action="append",
        help="only search this filename (repeatable)",
    )
    search.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="parallel worker processes (default: CPU count - 1)",
    )
    search.add_argument(
        "--quick", action="store_true", help="use the small triage grid"
    )
    search.add_argument("--grid", help="JSON file describing a custom search space")
    search.add_argument(
        "--max-dim",
        type=int,
        help="downscale images to this longest side before searching "
        "(faster, but the resulting param2 only applies at that scale)",
    )
    search.add_argument(
        "--max-matches",
        type=int,
        default=200,
        help="cap on matches recorded per image (default: 200)",
    )
    search.add_argument(
        "--force", action="store_true", help="re-search images already recorded"
    )
    search.add_argument(
        "--skip-unlabeled",
        action="store_true",
        help="ignore images with no count in their filename instead of aborting",
    )
    search.add_argument(
        "--no-global", action="store_true", help="skip the global config search"
    )
    search.set_defaults(handler=run_search)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
