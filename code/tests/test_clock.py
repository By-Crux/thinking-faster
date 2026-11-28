import json
import threading

from thinking_faster.env import Ride
from thinking_faster.ride_server import Clock, Recorder


def test_the_clock_rides_on_without_claude(tmp_path):
    # Nobody steers: the clock holds the pose and the bike falls over, and the ride is saved.
    ride = Ride()
    recorder = Recorder(ride, tmp_path)
    clock = Clock(ride, recorder, threading.Lock(), pace=0.002)  # 25x faster than real time
    clock.kick()
    clock.join(timeout=10)
    assert ride.outcome.fallen and ride.steps > 20
    assert json.loads((tmp_path / "summary.json").read_text())["outcome"]["fallen"]


def test_a_missed_deadline_runs_the_step_anyway(tmp_path):
    from thinking_faster.ride_server import Deadline

    ride = Ride()
    limit = Deadline(ride, Recorder(ride, tmp_path), threading.Lock(), seconds=0.01)
    limit.kick()  # nobody calls step: every 10 ms the step runs without them
    limit.join(timeout=10)
    assert ride.outcome.fallen and limit.missed_total == ride.steps


def test_plan_first_waits_until_the_first_step(tmp_path):
    import asyncio
    import time
    from thinking_faster.ride_server import build

    ride = Ride()
    server = build(ride, Recorder(ride, tmp_path), deadline=0.02, plan_first=True)
    asyncio.run(server.call_tool("observe", {}))
    time.sleep(0.2)  # looking and planning are free: nothing moves
    assert ride.steps == 0
    asyncio.run(server.call_tool("step", {}))
    time.sleep(0.2)  # after the first step, the deadline runs steps without Claude
    assert ride.steps > 2
