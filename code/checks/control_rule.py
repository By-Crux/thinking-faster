"""The control: a two-line steering rule, no Claude, ridden on each Arm 1 task.

Each step it steers into the lean (and leans gently toward the next gate)
through the two shoulder joints, at a fixed 4 m/s. On the pedal task (no motor)
it also plays back leg poses solved round the crank circle, a little ahead of
the crank, whenever it's below 3.5 m/s. It's what Claude worked out
on its own in the first straight rides, written down once with fixed gains, so
Claude's rides have a hand-written baseline to compare with. Saved like a ride:
runs/control/rule-<task>/ and videos/control/rule-<task>-chase.mp4 / -pov.mp4.

    uv run python checks/control_rule.py
"""

import json
import shutil
from pathlib import Path

import numpy as np

from thinking_faster import arm1, rider, video
from thinking_faster.ride_server import Recorder, conditions_from
from thinking_faster.env import Ride

OUT = Path(__file__).resolve().parents[1] / "runs" / "control"
KP, KD = 2.0, 0.4  # steer per rad of lean, per rad/s of lean rate
KB, MAX_LEAN = 0.3, 0.25  # lean wanted per rad of bearing to the next gate, and its cap
STEER_PER_OFFSET = 0.65  # bar turn per rad of opposite shoulder pitch, as Claude measured
SPEED = 4.0
PEDAL_LEAD, PEDAL_BELOW = 1.0, 3.5  # rad of crank the legs aim ahead; pedal below this speed (m/s)


def pedal_legs(theta, mount="pedal"):
    """Leg targets for the pedals at crank angle theta, between the solved poses."""
    angles, poses = rider.pedal_cycle(mount=mount)
    x = (theta % (2 * np.pi)) / (2 * np.pi) * len(angles)
    i, f = int(x), x - int(x)
    a, b = poses[i % len(angles)], poses[(i + 1) % len(angles)]
    return {j: (1 - f) * a[j] + f * b[j] for j in rider.LEGS}


def ride(task):
    conditions = arm1.TASKS[task][1]
    out = OUT / f"rule-{task}"
    shutil.rmtree(out, ignore_errors=True)
    r = Ride(conditions_from(conditions))
    rec = Recorder(r, out)
    left, right = r.pose["left_shoulder_pitch_joint"], r.pose["right_shoulder_pitch_joint"]
    o = r.observe()
    while not r.outcome.done:
        want = (max(-MAX_LEAN, min(MAX_LEAN, KB * o["waypoint_bearing"])) if o["gates_total"]
                else max(-0.1, min(0.1, KB * o["waypoint_bearing"])) if r.pedaling else 0.0)
        d = (KP * (o["lean"] - want) + KD * o["lean_rate"]) / STEER_PER_OFFSET / 2
        targets = {"left_shoulder_pitch_joint": left - d, "right_shoulder_pitch_joint": right + d}
        if r.pedaling:
            crank = r.data.qpos[r.model.joint("crank").qposadr[0]]
            targets.update(pedal_legs(crank + (PEDAL_LEAD if o["speed"] < PEDAL_BELOW else 0.0), r.mount))
        o = r.step(targets, SPEED)
    rec.save()  # no tool calls to log, so the videos show no thinking time
    (out / "CONTROL").write_text("A fixed two-line steering rule (checks/control_rule.py). No Claude.\n")
    (out / "run.json").write_text(json.dumps({"code": arm1.code_hash(), "task": task, "controller": "rule",
                                              "conditions": conditions}, indent=2))
    paths, drift = video.render(out)
    o = r.outcome
    print(f"{task}: {'reached' if o.reached else 'fell' if o.fallen else 'out of time'} at {r.data.time:.2f} s; "
          f"videos {', '.join(str(p.name) for p in paths)} (replay {drift:.0e})")


if __name__ == "__main__":
    import sys
    for task in sys.argv[1:] or [t for t in arm1.TASKS if t not in arm1.PACE]:
        ride(task)
