import json
import re

import pytest

from thinking_faster import arm2
from thinking_faster.arm2_server import Session

HOLD = "def control(state):\n    return {}\n"


def session(tmp_path, code=HOLD, setup="bolted"):
    paths = {k: tmp_path / k for k in ("out", "workspace", "shared")}
    for k in ("workspace", "shared"):
        paths[k].mkdir()
    (paths["shared"] / "attempts").mkdir()
    (paths["workspace"] / "controller.py").write_text(code)
    return Session("test", setup, local=True, paths=paths)


def test_an_attempt_rides_the_controller_and_saves_everything(tmp_path):
    s = session(tmp_path, HOLD + "print('hello from the controller')\n")
    reply = s.run_attempt()
    assert reply.startswith("attempt 1: FELL") and "29 of 30 attempts" in reply and "hello from" in reply
    out = s.out / "attempts" / "attempt-01"
    assert (out / "code" / "controller.py").read_text().startswith(HOLD)
    rows = [json.loads(line) for line in (out / "states.jsonl").read_text().splitlines()]
    assert rows[0]["applied"] == "start" and {r["applied"] for r in rows[1:]} == {"controller"}
    assert len(rows) == json.loads((out / "summary.json").read_text())["steps"] + 1
    for name in ("summary.json", "states.jsonl", "controller.log"):
        assert (s.shared / "attempts" / "attempt-01" / name).exists()


def test_the_controller_sees_the_state_and_its_targets_apply(tmp_path):
    s = session(tmp_path, "def control(state):\n"
                          "    assert 'x' not in state and len(state['joints']) == 29\n"
                          "    return {'targets': {'waist_yaw_joint': 0.2}, 'throttle': 2.0}\n")
    s.run_attempt()
    rows = [json.loads(line) for line in (s.out / "attempts" / "attempt-01" / "states.jsonl").read_text().splitlines()]
    assert rows[1]["targets"]["waist_yaw_joint"] == pytest.approx(0.2) and rows[1]["throttle"] == 2.0


def test_a_slow_controller_loses_steps_to_the_old_targets(tmp_path):
    s = session(tmp_path, "import time\ndef control(state):\n    time.sleep(0.12)\n    return {}\n")
    reply = s.run_attempt()
    rows = [json.loads(line) for line in (s.out / "attempts" / "attempt-01" / "states.jsonl").read_text().splitlines()]
    applied = [r["applied"] for r in rows[1:]]
    assert applied[:3] == ["late", "late", "controller"]
    assert re.search(r"\d+ late steps", reply)


def test_a_controller_that_raises_lets_the_ride_go_on_held(tmp_path):
    s = session(tmp_path, "def control(state):\n    if state['time'] > 0.2:\n        raise ValueError('boom')\n"
                          "    return {}\n")
    reply = s.run_attempt()
    assert "ValueError: boom" in reply and "controller stopped" in reply
    rows = [json.loads(line) for line in (s.out / "attempts" / "attempt-01" / "states.jsonl").read_text().splitlines()]
    assert rows[-1]["applied"] == "held" and rows[-1]["outcome"]["done"]


def test_targets_that_arent_a_dict_stop_the_controller_not_the_tool(tmp_path):
    s = session(tmp_path, "def control(state):\n    return {'targets': [0.1, 0.2]}\n")
    reply = s.run_attempt()
    assert "targets as list" in reply and reply.startswith("attempt 1: FELL")


def test_a_controller_that_doesnt_load_costs_no_attempt(tmp_path):
    s = session(tmp_path, "def control(state:\n")
    reply = s.run_attempt()
    assert reply.startswith("Not run") and "SyntaxError" in reply and s.attempts == 0
    assert not (s.out / "attempts" / "attempt-01").exists()


def test_practice_stays_in_the_training_range(tmp_path):
    s = session(tmp_path)
    assert s.run_attempt(shove_force=400).startswith("Not run") and s.attempts == 0
    assert s.run_attempt(friction=0.3).startswith("Not run")
    assert "100 N shove to the left at 1 s, a 5 kg backpack, tire grip 1" in s.run_attempt(-100, 1.0, 5.0, 1.0)


def test_attempts_run_out(tmp_path, monkeypatch):
    monkeypatch.setattr("thinking_faster.arm2_server.ATTEMPTS", 1)
    s = session(tmp_path)
    assert "That was your last attempt" in s.run_attempt()
    (s.workspace / "controller.py").write_text("def control(state:\n")  # an untested edit after the last attempt
    assert "over" in s.run_attempt() and s.attempts == 1 and "already" in s.submit()
    assert (s.out / "submitted" / "code" / "controller.py").read_text() == HOLD
    assert "auto" in json.loads((s.out / "submitted" / "submitted.json").read_text())


def test_big_notes_never_push_the_controller_out_of_the_saved_code(tmp_path):
    s = session(tmp_path)
    for k in range(4):
        (s.workspace / f"analysis_{k}.json").write_text("x" * 3_000_000)
    assert "Submitted" in s.submit()
    saved = {f.name for f in (s.out / "submitted" / "code").iterdir()}
    assert "controller.py" in saved and len(saved) == 4  # the fourth 3 MB file is over the 10 MB


def test_data_the_controller_loads_is_saved_with_its_code(tmp_path):
    s = session(tmp_path, "import numpy as np, os\n"
                          "T = np.load(os.path.join(os.path.dirname(__file__), 'table.npy'))\n" + HOLD)
    import numpy as np
    np.save(s.workspace / "table.npy", np.arange(5.0))
    (s.workspace / "plot.png").write_bytes(b"\x89PNG not code")
    s.run_attempt()
    code = s.out / "attempts" / "attempt-01" / "code"
    assert (np.load(code / "table.npy") == np.arange(5.0)).all() and not (code / "plot.png").exists()


def test_output_from_below_python_cant_break_the_protocol(tmp_path):
    s = session(tmp_path, "import os\nos.system('echo from a shell at import')\n"
                          "def control(state):\n    os.system('echo from a shell')\n    return {}\n")
    reply = s.run_attempt()
    assert reply.startswith("attempt 1: FELL") and "controller error" not in reply and "from a shell" in reply


def test_submit_freezes_the_code_and_ends_the_session(tmp_path):
    s = session(tmp_path)
    (s.workspace / "helper.py").write_text("K = 1\n")
    assert "Submitted after 0 attempts" in s.submit()
    assert (s.out / "submitted" / "code" / "helper.py").read_text() == "K = 1\n"
    assert "over" in s.run_attempt() and "already" in s.submit()


def test_run_python_survives_output_that_isnt_text(tmp_path):
    s = session(tmp_path)
    assert s.run_python("import sys\nsys.stdout.buffer.write(b'\\xff\\xfe ok')").startswith("exit code 0")


def test_run_python_runs_in_the_folder(tmp_path):
    s = session(tmp_path)
    reply = s.run_python("import numpy, os\nprint(numpy.ones(2).sum(), sorted(os.listdir('.')))")
    assert reply.startswith("exit code 0") and "2.0 ['controller.py']" in reply


def test_read_attempt_shows_stills(tmp_path):
    s = session(tmp_path)
    s.run_attempt()
    text, *images = s.read_attempt(1, [0.0, 0.5])
    assert text.startswith("attempt 1: FELL") and len(images) == 2 and images[0].data[:4] == b"\x89PNG"


@pytest.mark.parametrize("setup", arm2.SETUPS)
def test_every_setup_has_a_prompt_and_workspace(setup):
    text = arm2.prompt_for(setup, arm2.SHARED / "arm2" / "x")
    assert not re.search(r"\{[a-z_]+\}", text) and "`observe`" not in text and "`step`" not in text
    assert "Gate 3" in text and "## Rules" in text
    files = arm2.workspace_files(setup)
    assert json.loads(files["state_example.json"])["time"] == 0.0 and files["robot.md"].count("_joint |") == 29


def test_best_is_finished_then_gates_then_time():
    from thinking_faster.arm2_videos import rank
    s = lambda n, reached, gates, t: {"outcome": {"reached": reached}, "gates_passed": gates, "sim_time": t,
                                      "attempt": {"n": n}}
    ridden = [s(1, False, 2, 9.0), s(2, False, 2, 12.0), s(3, True, 3, 20.0), s(4, True, 3, 18.0), s(5, False, 0, 30)]
    assert [r["attempt"]["n"] for r in sorted(ridden, key=rank, reverse=True)] == [4, 3, 2, 1, 5]


def test_the_held_out_suite_straddles_the_practice_range():
    from thinking_faster.evaluate import tests
    suite = tests()
    assert len(suite) == len({t[0] for t in suite}) == 51
    inside = {t[0] for t in suite if t[2]}
    assert "shove-left-150N-at-8s" in inside and "shove-left-200N-at-8s" not in inside
    assert "backpack-8kg" in inside and "backpack-12kg" not in inside and "grip-0.6" not in inside
