import json

from thinking_faster import evaluate


def ride(folder, reached):
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({
        "outcome": {"reached": reached, "hit_post": False}, "gates_passed": 3, "sim_time": 8.0,
        "attempt": {"result": "reached" if reached else "fell", "late_steps": 0, "error": None}}))


def stamp(folder):
    (folder / "code.sha256").write_text("x")


def test_results_keep_every_controller_ridden_not_only_the_last_call(tmp_path):
    suite = [("plain", "plain", True, {})]
    for name in ["100M", "0.3M", "50M"]:
        ride(tmp_path / name / "plain", name != "0.3M")
        stamp(tmp_path / name)
    results = evaluate.write_results("s", "free-pedal", suite, tmp_path)
    assert list(results["controllers"]) == ["0.3M", "50M", "100M"]
    assert results["controllers"]["0.3M"]["plain"]["reached"] is False
    assert json.loads((tmp_path / "results.json").read_text()) == results


def test_rebuild_keeps_listed_unstamped_controllers_and_the_sessions_tests(tmp_path):
    ride(tmp_path / "attempt-01" / "plain", True)  # scored before stamps: listed, no stamp
    ride(tmp_path / "rule" / "plain", True)  # stale rides: neither listed nor stamped
    (tmp_path / "results.json").write_text(json.dumps({
        "tests": [{"name": "plain", "kind": "plain", "inside": True}], "controllers": {"attempt-01": {}}}))
    results = evaluate.write_results("s", "free", out_root=tmp_path)
    assert list(results["controllers"]) == ["attempt-01"]
    assert [t["name"] for t in results["tests"]] == ["plain"]


def test_final_picks_the_28_rides():
    from thinking_faster import evaluate
    assert evaluate.suite(final=False) is None
    names = [t[0] for t in evaluate.suite(final=True)]
    assert len(names) == 28 and "plain" in names and "grip-1" not in names
    assert sum(t[2] for t in evaluate.suite(final=True)) == 14


def test_every_setup_and_held_out_ride_runs_on_the_solid_bike_with_a_solid_robot():
    from thinking_faster import arm2
    from thinking_faster.arm2_server import conditions_for
    for setup in arm2.SETUPS:
        for name, _, _, args in evaluate.tests():
            c = conditions_for(setup, **args)
            assert c.solid_bike and c.self_collision, (setup, name)
