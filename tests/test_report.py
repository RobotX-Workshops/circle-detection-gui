"""Results accumulate across runs — a later batch of images must not wipe out
what an earlier one recorded."""

import ast
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tools.make_synthetic import Spec, render
from tuning.labels import LabeledImage, discover
from tuning.report import (
    BEST_PARAMS_FILENAME,
    SEARCH_LOG_FILENAME,
    RunMeta,
    load_best_params,
    result_entry,
    write_best_params,
    write_overlay,
    write_search_log,
)
from tuning.search import Config, ImageResult, Match
from tuning.space import QUICK_SPACE, Structural


def make_meta(tmp_path) -> RunMeta:
    return RunMeta(image_dir=tmp_path, space=QUICK_SPACE, max_dim=None, jobs=1)


def make_result(name: str, target: int = 5, matched: bool = True) -> ImageResult:
    image = LabeledImage(
        path=Path(f"/nowhere/{name}"), target_count=target, height=480, width=640
    )
    result = ImageResult(image=image, search_min_dimension=480, scale=1.0)
    if matched:
        structural = Structural(5, 1.2, 0.05, 100, 0.0, 0.0)
        result.matches = [Match(Config(structural, 40), 35, 45, stability=0.5)]
    return result


def test_best_params_records_both_pixel_and_fractional_forms():
    entry = result_entry(make_result("coins_n5.png"))

    assert entry["config_fractional"]["min_dist_frac"] == 0.05
    # 0.05 of the 480px short side.
    assert entry["config_pixels"]["min_dist"] == 24
    assert entry["achieved_count"] == 5
    assert entry["matched"] is True


def test_best_params_entry_for_an_unmatched_image_is_explicit():
    entry = result_entry(make_result("coins_n5.png", matched=False))

    assert entry["matched"] is False
    assert entry["achieved_count"] is None
    assert entry["config_pixels"] is None


def gui_default_param_keys() -> set[str]:
    """Keys of ``DEFAULT_PARAMS`` in gui/main.py, read without importing it.

    ``gui/main.py`` does a flat ``from utils import ...`` that only resolves
    under Streamlit, so the file is parsed rather than imported.
    """
    source = Path(__file__).resolve().parents[1] / "gui" / "main.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == (
            "DEFAULT_PARAMS"
        ):
            assert isinstance(node.value, ast.Dict)
            return {ast.literal_eval(key) for key in node.value.keys}
    raise AssertionError("DEFAULT_PARAMS not found in gui/main.py")


def test_pixel_config_keys_match_the_gui_sliders():
    # The whole point of config_pixels is that it can be typed straight into the
    # sliders, so a rename on either side should fail here.
    entry = result_entry(make_result("coins_n5.png"))

    assert set(entry["config_pixels"]) == gui_default_param_keys() | {"param2"}


def test_a_later_run_does_not_discard_earlier_images(tmp_path):
    meta = make_meta(tmp_path)
    write_best_params(tmp_path, [make_result("first_n5.png")], meta)

    write_best_params(tmp_path, [make_result("second_n8.png", target=8)], meta)

    stored = load_best_params(tmp_path)
    assert set(stored) == {"first_n5.png", "second_n8.png"}


def test_re_searching_an_image_overwrites_its_record(tmp_path):
    meta = make_meta(tmp_path)
    write_best_params(tmp_path, [make_result("first_n5.png")], meta)

    write_best_params(tmp_path, [make_result("first_n5.png", matched=False)], meta)

    assert load_best_params(tmp_path)["first_n5.png"]["matched"] is False


def test_a_corrupt_results_file_does_not_lose_the_current_run(tmp_path):
    (tmp_path / BEST_PARAMS_FILENAME).write_text("{ not json")

    write_best_params(tmp_path, [make_result("first_n5.png")], make_meta(tmp_path))

    assert "first_n5.png" in load_best_params(tmp_path)


def test_load_best_params_tolerates_a_missing_file(tmp_path):
    assert load_best_params(tmp_path) == {}


def test_search_log_replaces_only_the_rows_for_this_run(tmp_path):
    write_search_log(tmp_path, [make_result("first_n5.png")])
    write_search_log(tmp_path, [make_result("second_n8.png", target=8)])

    with (tmp_path / SEARCH_LOG_FILENAME).open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["image"] for row in rows] == ["first_n5.png", "second_n8.png"]

    write_search_log(tmp_path, [make_result("first_n5.png", matched=False)])

    with (tmp_path / SEARCH_LOG_FILENAME).open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    # first_n5 found nothing this time, so its old rows go and none replace them.
    assert [row["image"] for row in rows] == ["second_n8.png"]


def test_meta_is_json_serialisable(tmp_path):
    write_best_params(tmp_path, [make_result("first_n5.png")], make_meta(tmp_path))

    document = json.loads((tmp_path / BEST_PARAMS_FILENAME).read_text())

    assert document["meta"]["space"]["dps"] == list(QUICK_SPACE.dps)
    assert document["meta"]["search_max_dim"] is None


def test_overlay_is_written_for_a_match(tmp_path):
    image, _ = render(Spec(label="o", count=3, seed=21))
    path = tmp_path / "synth_o_n3.png"
    _, encoded = cv2.imencode(".png", image)
    path.write_bytes(encoded.tobytes())
    labeled, _ = discover(tmp_path)

    result = ImageResult(image=labeled[0], search_min_dimension=480, scale=1.0)
    result.matches = [
        Match(Config(Structural(5, 1.2, 0.05, 100, 0.0, 0.0), 40), 35, 45, 0.5)
    ]

    written = write_overlay(tmp_path, result, max_dim=None)

    assert written is not None and written.exists()
    overlay = cv2.imdecode(
        np.frombuffer(written.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert overlay.shape == image.shape


def test_no_overlay_without_a_match(tmp_path):
    assert write_overlay(tmp_path, make_result("x_n5.png", matched=False), None) is None
