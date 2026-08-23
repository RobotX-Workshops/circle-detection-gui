"""The search space stores lengths as fractions of the image's short side, which
is what lets one config be compared across differently sized images."""

import json

import pytest

from tuning.space import (
    DEFAULT_SPACE,
    QUICK_SPACE,
    Config,
    SearchSpace,
    Structural,
)


def make_structural(**overrides) -> Structural:
    defaults = {
        "blur_kernel_size": 5,
        "dp": 1.2,
        "min_dist_frac": 0.05,
        "param1": 100,
        "min_radius_frac": 0.0,
        "max_radius_frac": 0.0,
    }
    return Structural(**{**defaults, **overrides})


def test_fractions_resolve_against_the_short_side():
    structural = make_structural(
        min_dist_frac=0.1, min_radius_frac=0.05, max_radius_frac=0.25
    )

    resolved = structural.resolve(min_dimension=480)

    assert resolved["min_dist"] == 48
    assert resolved["min_radius"] == 24
    assert resolved["max_radius"] == 120


def test_same_config_scales_with_the_image():
    structural = make_structural(min_dist_frac=0.1)

    assert structural.resolve(480)["min_dist"] == 48
    assert structural.resolve(960)["min_dist"] == 96


def test_zero_fraction_stays_the_unbounded_sentinel():
    resolved = make_structural(min_radius_frac=0.0, max_radius_frac=0.0).resolve(1000)

    assert resolved["min_radius"] == 0
    assert resolved["max_radius"] == 0


def test_min_dist_never_resolves_to_zero():
    # cv2 raises on minDist <= 0, which a small fraction on a small image would
    # otherwise produce.
    assert make_structural(min_dist_frac=0.001).resolve(50)["min_dist"] == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"blur_kernel_size": 4},  # medianBlur needs an odd kernel
        {"blur_kernel_size": 0},
        {"dp": 0.5},
        {"param1": 0},
        {"min_dist_frac": 0.0},
        {"min_radius_frac": 0.3, "max_radius_frac": 0.2},  # inverted band
        {"min_radius_frac": 0.2, "max_radius_frac": 0.2},  # empty band
        # A hand-written --grid can smuggle these in through JSON, and every
        # ordinary comparison lets NaN through.
        {"dp": float("nan")},
        {"dp": float("inf")},
        {"param1": float("nan")},
        {"min_dist_frac": float("nan")},
        {"min_radius_frac": float("nan")},
        {"max_radius_frac": float("nan")},
    ],
)
def test_invalid_combinations_are_rejected(overrides):
    assert not make_structural(**overrides).is_valid()


def test_unbounded_max_radius_does_not_count_as_inverted():
    assert make_structural(min_radius_frac=0.1, max_radius_frac=0.0).is_valid()


def test_combinations_are_kernel_major():
    # Chunking relies on this ordering so combinations sharing a blur kernel land
    # in the same worker and reuse its cached blur.
    kernels = [combo.blur_kernel_size for combo in QUICK_SPACE.combinations()]

    assert kernels == sorted(kernels)


def test_combinations_are_all_valid_and_unique():
    combos = DEFAULT_SPACE.combinations()

    assert all(combo.is_valid() for combo in combos)
    assert len(set(combos)) == len(combos)


def test_neighbours_step_one_axis_at_a_time():
    space = SearchSpace(
        blur_kernel_sizes=(5,),
        dps=(1.0, 1.2, 1.5),
        min_dist_fracs=(0.05, 0.10),
        param1s=(50, 100, 150),
        radius_bands=((0.0, 0.0),),
    )
    centre = make_structural(dp=1.2, min_dist_frac=0.05, param1=100)

    neighbours = space.neighbours(centre)

    assert len(neighbours) == 5  # 2 dp, 1 minDist, 2 param1
    for neighbour in neighbours:
        differences = [
            field
            for field in ("dp", "min_dist_frac", "param1")
            if getattr(neighbour, field) != getattr(centre, field)
        ]
        assert len(differences) == 1
    # The radius band and blur kernel change *what* is looked for, not how
    # strictly, so they are held fixed.
    assert all(n.blur_kernel_size == 5 for n in neighbours)
    assert all(n.max_radius_frac == 0.0 for n in neighbours)


def test_off_grid_axes_contribute_no_neighbours():
    # A config loaded from an old results file may sit off the current grid.
    # Axes that are off-grid are simply skipped; the rest still step normally.
    off_grid = make_structural(dp=1.234, param1=7, min_dist_frac=0.05)

    neighbours = DEFAULT_SPACE.neighbours(off_grid)

    assert all(n.dp == 1.234 and n.param1 == 7 for n in neighbours)
    assert {n.min_dist_frac for n in neighbours} == {0.02, 0.10}


def test_a_wholly_off_grid_config_has_no_neighbours():
    stranded = make_structural(dp=1.234, min_dist_frac=0.077, param1=7)

    assert DEFAULT_SPACE.neighbours(stranded) == []


def test_config_round_trips_through_json():
    config = Config(make_structural(min_radius_frac=0.05, max_radius_frac=0.3), 42)

    restored = Config.from_dict(json.loads(json.dumps(config.to_dict())))

    assert restored == config


def test_search_space_round_trips_through_json():
    restored = SearchSpace.from_dict(json.loads(json.dumps(DEFAULT_SPACE.to_dict())))

    assert restored == DEFAULT_SPACE
