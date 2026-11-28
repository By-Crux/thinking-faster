import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))

from results_page import lands, scoreline

from thinking_faster.evaluate import final_tests, tests


def test_the_final_tests_are_14_and_14_and_land_inside_the_fastest_ride():
    suite = final_tests()
    assert len(suite) == 28 and sum(t[2] for t in suite) == 14
    assert {t[1] for t in suite} == {"plain", "shove", "backpack", "grip", "all"}
    assert max(t[3]["shove_at"] for t in suite if "shove_at" in t[3]) < 7.6  # the e-bike policies finish in 7.65 s
    assert {t[0] for t in suite} <= {t[0] for t in tests()}  # so Claude's saved rides count


def test_the_scorecard_counts_only_the_final_tests():
    ride = lambda reached, time: {"reached": reached, "time": time}
    results = {"tests": [{"name": "plain", "inside": True}, {"name": "shove-left-300N-at-5s", "inside": False},
                         {"name": "shove-left-300N-at-8s", "inside": False}],
               "controllers": {"fast": {"plain": ride(True, 7.65), "shove-left-300N-at-5s": ride(False, 6.0),
                                        "shove-left-300N-at-8s": ride(True, 7.65)}}}
    assert lands({"name": "shove-left-300N-at-5s"}) and not lands({"name": "shove-left-300N-at-8s"})
    line = scoreline(results, "fast")
    assert line["total"] == (1, 2) and line["beyond"] == (0, 1) and line["landed"] == 1 and line["shoved"] == 1
