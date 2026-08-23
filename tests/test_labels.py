"""Filename labels are the only ground truth the tuner has, so parsing them
wrong is the one failure that would silently invalidate every result."""

import cv2
import numpy as np
import pytest

from tuning.labels import discover, parse_count, read_image


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("coins_n7.jpg", 7),
        ("wafer-n12.png", 12),
        ("WAFER-N12.PNG", 12),
        ("n3.png", 3),
        ("2024_batch_n3.jpg", 3),
        ("run_n2_take_n9.png", 9),  # last token wins
        ("plate_n0.png", 0),
        ("plate_n100.png", 100),
        ("nested/dir/coins_n5.jpg", 5),
    ],
)
def test_parse_count_extracts_the_label(filename, expected):
    assert parse_count(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "IMG_0042.jpg",
        "coins.png",
        "carbon7.png",  # "n7" without a separator is part of a word
        "coins_n.png",  # no digits
        "coins_7.png",  # no "n" prefix
        "coins_n7draft.png",  # the token runs into the rest of the word
    ],
)
def test_parse_count_rejects_unlabelled_names(filename):
    assert parse_count(filename) is None


def _write_image(path, width=40, height=30):
    image = np.full((height, width, 3), 200, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", image)
    path.write_bytes(encoded.tobytes())


def test_discover_splits_labelled_from_unlabelled(tmp_path):
    _write_image(tmp_path / "shapes_n4.png")
    _write_image(tmp_path / "shapes_n11.png")
    _write_image(tmp_path / "IMG_0001.png")
    (tmp_path / "notes.txt").write_text("ignored")

    labeled, unlabeled = discover(tmp_path)

    assert [(image.name, image.target_count) for image in labeled] == [
        ("shapes_n11.png", 11),
        ("shapes_n4.png", 4),
    ]
    assert [missing.name for missing in unlabeled] == ["IMG_0001.png"]


def test_discover_records_dimensions(tmp_path):
    _write_image(tmp_path / "wide_n2.png", width=64, height=48)

    labeled, _ = discover(tmp_path)

    assert (labeled[0].width, labeled[0].height) == (64, 48)
    assert labeled[0].min_dimension == 48


def test_discover_reports_undecodable_files_rather_than_crashing(tmp_path):
    (tmp_path / "broken_n3.png").write_bytes(b"not a png")

    labeled, unlabeled = discover(tmp_path)

    assert labeled == []
    assert unlabeled[0].reason == "unreadable image"


def test_discover_on_missing_directory_is_empty(tmp_path):
    assert discover(tmp_path / "nope") == ([], [])


def test_read_image_returns_none_for_garbage(tmp_path):
    path = tmp_path / "junk.png"
    path.write_bytes(b"\x00\x01\x02")
    assert read_image(path) is None
