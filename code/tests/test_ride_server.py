import asyncio
import json

import pytest

from thinking_faster.env import Conditions, Ride, Shove
from thinking_faster.ride_server import RESTARTED, SHOVED, Recorder, build, landed


def call(server, tool, args=None):
    return asyncio.run(server.call_tool(tool, args or {}))


def ride_until_it_falls(server, ride, limit=400):
    for _ in range(limit):
        reply = call(server, "step", {"throttle": 0.0}).content[0].text
        if ride.steps == 0 or ride.outcome.done:
            return reply
    raise AssertionError("it never fell")


def slow():  # a bike this slow falls within a few seconds
    return Conditions(start_speed=0.5)


def test_a_shove_lands_in_the_step_that_spans_it():
    shove = Shove(at=5.0, force=150.0)
    assert landed(shove, 4.95, 5.0) is False
    assert landed(shove, 5.0, 5.05) is True
    assert landed(shove, 5.05, 5.1) is False
    assert landed(Shove(at=5.0, force=0.0), 5.0, 5.05) is False


def test_the_shove_is_announced_once_and_only_when_asked(tmp_path):
    c = Conditions(shove=Shove(at=0.1, force=50.0))
    for announce, times in ((True, 1), (False, 0)):
        ride = Ride(c)
        recorder = Recorder(ride, tmp_path / str(announce))
        server = build(ride, recorder, announce_shove=announce)
        for _ in range(6):
            call(server, "step")
        assert sum(bool(e["args"].get("shove_announced")) for e in recorder.calls) == times


def test_a_fall_restarts_the_ride_once_and_keeps_both_rides(tmp_path):
    ride = Ride(slow())
    server = build(ride, Recorder(ride, tmp_path), restart_once=True)
    ride_until_it_falls(server, ride)
    assert ride.steps == 0 and not ride.outcome.done  # back at the start, riding
    first = json.loads((tmp_path / "summary.json").read_text())
    assert first["outcome"]["fallen"] and first["restarted"] is True
    ride_until_it_falls(server, ride)
    assert ride.outcome.fallen  # the second fall stands
    call(server, "step")
    second = json.loads((tmp_path / "restart" / "summary.json").read_text())
    assert second["outcome"]["fallen"] and second["restarted"] is False


def test_only_the_fall_that_ends_the_ride_says_the_ride_is_over(tmp_path):
    ride = Ride(slow())
    server = build(ride, Recorder(ride, tmp_path), restart_once=True)
    restart = ride_until_it_falls(server, ride)
    assert ride.steps == 0
    assert "FELL" in restart.splitlines()[0] and RESTARTED in restart and "the ride is over" not in restart
    assert json.loads((tmp_path / "calls.json").read_text())[-1]["reply_chars"] == len(restart)
    assert "FELL  (the ride is over)" in ride_until_it_falls(server, ride)
    plain = Ride(slow())
    assert "FELL  (the ride is over)" in ride_until_it_falls(build(plain, Recorder(plain, tmp_path / "plain")), plain)


def test_without_the_flag_a_fall_ends_the_ride(tmp_path):
    ride = Ride(slow())
    server = build(ride, Recorder(ride, tmp_path))
    ride_until_it_falls(server, ride)
    assert ride.outcome.fallen and not (tmp_path / "restart").exists()


def test_a_restart_needs_frozen_time(tmp_path):
    ride = Ride(slow())
    with pytest.raises(ValueError, match="frozen"):
        build(ride, Recorder(ride, tmp_path), deadline=3.0, restart_once=True)
    assert "starts again" in RESTARTED and "shoved" in SHOVED
