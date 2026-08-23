"""The search leans on circle count being near-monotone in ``param2``.

These tests pin down what the three stages must do — especially that the cheap
pruning never throws away a reachable target, since that would turn a tunable
image into a silent "no match".
"""

import cv2
import numpy as np
import pytest

from tools.make_synthetic import Spec, render
from tuning.labels import discover
from tuning.search import (
    MAX_RUN_PROBE,
    Config,
    Match,
    SearchOptions,
    count_for_config,
    downscale,
    find_runs,
    search_image,
)
from tuning.space import SearchSpace, Structural


class CountingOracle:
    """A stand-in for the detector that records how often it was asked."""

    def __init__(self, counts):
        self._counts = counts
        self.calls = 0

    def __call__(self, param2: int) -> int:
        self.calls += 1
        return self._counts(param2)


def linear_counts(param2: int) -> int:
    """A clean, strictly decreasing count — the ideal the search assumes."""
    return max(0, 100 - param2)


def test_finds_the_run_for_a_reachable_target():
    assert find_runs(linear_counts, target=5) == [(95, 95)]


def test_prunes_after_one_call_when_the_target_is_unreachable():
    oracle = CountingOracle(lambda param2: 2)

    assert find_runs(oracle, target=10) == []
    # The loosest threshold already finds fewer circles than the target, so no
    # stricter threshold can help and nothing else needs evaluating.
    assert oracle.calls == 1


def test_pruning_does_not_discard_a_target_reachable_only_at_the_loosest_setting():
    oracle = CountingOracle(lambda param2: 7 if param2 == 1 else 0)

    assert find_runs(oracle, target=7) == [(1, 1)]


def test_bisection_is_cheap_on_a_clean_curve():
    oracle = CountingOracle(linear_counts)

    find_runs(oracle, target=5)

    # Bracket + bisect + a 9-wide scan + run extension, not 200 evaluations.
    assert oracle.calls < 30


def test_scan_catches_a_hit_bisection_steps_over():
    # Monotonicity is only approximate: here the count skips 5 at the crossing
    # and only lands on it two values later.
    table = {95: 6, 96: 4, 97: 5}

    def counts(param2: int) -> int:
        return table.get(param2, max(0, 100 - param2))

    assert (97, 97) in find_runs(counts, target=5)


def test_returns_nothing_when_the_count_steps_over_the_target():
    # Counts go 6 -> 4, so a target of 5 is genuinely unreachable.
    assert find_runs(lambda param2: max(0, 100 - 2 * param2), target=5) == []


def test_contiguous_hits_collapse_into_one_run():
    def counts(param2: int) -> int:
        if param2 < 40:
            return 9
        if param2 <= 50:
            return 5
        return 1

    assert find_runs(counts, target=5) == [(40, 50)]


def test_run_extension_is_bounded():
    # A target satisfied across the whole range would otherwise cost ~200 calls.
    oracle = CountingOracle(lambda param2: 5)

    runs = find_runs(oracle, target=5)

    assert runs[0][0] == 1
    assert runs[0][1] <= 5 + MAX_RUN_PROBE
    assert oracle.calls <= MAX_RUN_PROBE + 2 * 4 + 4


def make_match(run_low, run_high, stability):
    structural = Structural(5, 1.2, 0.05, 100, 0.0, 0.0)
    return Match(Config(structural, 40), run_low, run_high, stability)


def test_a_wide_run_outranks_a_knife_edge_one():
    wide = make_match(30, 50, stability=0.0)
    narrow = make_match(52, 52, stability=0.0)

    assert wide.score > narrow.score


def test_structural_stability_outweighs_run_width():
    stable = make_match(52, 52, stability=1.0)
    wide_but_fragile = make_match(30, 50, stability=0.0)

    assert stable.score > wide_but_fragile.score
    assert sorted([wide_but_fragile, stable], key=Match.sort_key)[0] is stable


def test_downscale_is_a_no_op_below_the_limit():
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    resized, scale = downscale(image, max_dim=400)

    assert scale == 1.0
    assert resized.shape == image.shape


def test_downscale_caps_the_longest_side():
    image = np.zeros((600, 1200, 3), dtype=np.uint8)

    resized, scale = downscale(image, max_dim=300)

    assert scale == pytest.approx(0.25)
    assert resized.shape[:2] == (150, 300)


def test_downscale_without_a_limit_returns_the_original():
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    resized, scale = downscale(image, max_dim=None)

    assert scale == 1.0
    assert resized is image


# A two-combination space keeps the end-to-end test fast while still exercising
# the real detector rather than a stand-in.
TINY_SPACE = SearchSpace(
    blur_kernel_sizes=(5,),
    dps=(1.2,),
    min_dist_fracs=(0.05, 0.10),
    param1s=(100,),
    radius_bands=((0.0, 0.0),),
)


@pytest.fixture
def synthetic_image(tmp_path):
    """A five-circle image on disk, named so the tuner can read its count."""
    spec = Spec(label="t", count=5, seed=11)
    image, _ = render(spec)
    path = tmp_path / f"synth_t_n{spec.count}.png"
    _, encoded = cv2.imencode(".png", image)
    path.write_bytes(encoded.tobytes())
    labeled, _ = discover(tmp_path)
    return labeled[0]


def test_search_finds_a_config_reproducing_the_labelled_count(synthetic_image):
    result = search_image(synthetic_image, SearchOptions(space=TINY_SPACE, jobs=1))

    assert result.matched
    assert result.best is not None
    assert result.evaluations > 0


def test_the_winning_config_actually_finds_the_labelled_circles(synthetic_image):
    result = search_image(synthetic_image, SearchOptions(space=TINY_SPACE, jobs=1))

    assert result.best is not None
    count = count_for_config(synthetic_image.path, result.best.config)
    assert count == synthetic_image.target_count


def test_parallel_and_serial_searches_agree(synthetic_image):
    # The worker-process path builds its own evaluators and accumulates their
    # counts separately, so it is worth checking it lands in the same place.
    serial = search_image(synthetic_image, SearchOptions(space=TINY_SPACE, jobs=1))
    parallel = search_image(synthetic_image, SearchOptions(space=TINY_SPACE, jobs=2))

    assert parallel.matched == serial.matched
    assert parallel.best is not None and serial.best is not None
    assert parallel.best.config == serial.best.config
    assert parallel.evaluations == serial.evaluations


def test_an_impossible_target_reports_no_match(tmp_path):
    image, _ = render(Spec(label="u", count=3, seed=12))
    # Deliberately mislabelled: no parameter set can find 99 circles here.
    path = tmp_path / "synth_u_n99.png"
    _, encoded = cv2.imencode(".png", image)
    path.write_bytes(encoded.tobytes())
    labeled, _ = discover(tmp_path)

    result = search_image(labeled[0], SearchOptions(space=TINY_SPACE, jobs=1))

    assert not result.matched
    assert result.best is None


def test_matches_are_capped_and_the_drop_is_recorded(synthetic_image):
    uncapped = search_image(synthetic_image, SearchOptions(space=TINY_SPACE, jobs=1))
    assert len(uncapped.matches) > 1, "need >1 match for the cap to bite"

    capped = search_image(
        synthetic_image, SearchOptions(space=TINY_SPACE, jobs=1, max_matches=1)
    )

    assert len(capped.matches) == 1
    # Truncation is reported rather than silent, so a run never looks more
    # conclusive than it was.
    assert capped.truncated_matches == len(uncapped.matches) - 1
    assert capped.best == uncapped.best
