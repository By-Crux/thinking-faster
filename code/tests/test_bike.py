import numpy as np
import pytest

from thinking_faster import bike, bike_checks, rider, whipple


@pytest.fixture(scope="module")
def sim():
    return bike.make("benchmark")


def test_benchmark_stable_band():
    # The paper's weave and capsize speeds: 4.292 and 6.024 m/s.
    assert not whipple.is_self_stable(4.25)
    assert whipple.is_self_stable(4.35)
    assert whipple.is_self_stable(6.0)
    assert not whipple.is_self_stable(6.05)


def test_benchmark_eigenvalues_at_5ms():
    # Table 2 of the paper.
    eigs = whipple.eigenvalues(5.0)
    assert bike_checks.weave(eigs) == pytest.approx(-0.7753 + 4.4649j, abs=1e-3)
    assert bike_checks.capsize(eigs) == pytest.approx(-0.3229, abs=1e-3)


# Below ~5 m/s the capsize root is no longer the slowest mode, and a lean push
# barely excites it, so the fit can't pin it down; compare it from 5 m/s up.
@pytest.mark.parametrize("speed", [5.0, 5.5, 6.5, 8.0])
def test_mujoco_eigenvalues_match_benchmark(sim, speed):
    eigs = bike_checks.fit_eigenvalues(*sim, speed)
    ref = whipple.eigenvalues(speed)
    assert abs(bike_checks.weave(eigs) - bike_checks.weave(ref)) < 0.02 * abs(bike_checks.weave(ref))
    assert bike_checks.capsize(eigs) == pytest.approx(bike_checks.capsize(ref), abs=0.01)


def test_mujoco_weave_turns_stable_where_the_benchmark_does(sim):
    assert bike_checks.weave(bike_checks.fit_eigenvalues(*sim, 4.0)).real > 0
    assert bike_checks.weave(bike_checks.fit_eigenvalues(*sim, 4.5)).real < 0


def test_rides_itself_inside_the_band(sim):
    assert bike_checks.ride(*sim, 5.0, controlled=False).stayed_up


def test_falls_by_itself_below_the_band(sim):
    assert not bike_checks.ride(*sim, 3.0, controlled=False).stayed_up


@pytest.mark.parametrize("speed", [2.0, 3.0, 5.0, 7.0])
def test_balance_controller_holds_it_up(sim, speed):
    r = bike_checks.ride(*sim, speed)
    assert r.stayed_up and r.max_lean < np.radians(3)


def test_small_shove_is_survived_and_big_one_is_not(sim):
    assert bike_checks.ride(*sim, 3.0, shove=800).stayed_up
    assert not bike_checks.ride(*sim, 3.0, shove=1500).stayed_up


@pytest.mark.parametrize("mount", ["bolted", "free", "pedal", "free-pedal"])
def test_the_parts_the_rider_is_meant_to_touch_have_names(mount):
    m, _ = rider.make("pin", mount)
    names = {m.geom(g).name for g in range(m.ngeom)}
    assert "saddle_look" in names
    for side in ("left", "right"):
        assert f"pedal_look_{side}" in names and f"crank_look_{side}" in names
        assert sum(n.startswith(f"bar_{side}_") for n in names) == 5
