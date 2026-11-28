"""How close a finished ride came to the gate posts: replays it and measures the
nearest gap between any part of the bike or robot and each post.

    uv run python checks/post_clearance.py runs/arm1.1/course-1 [more runs...]

A gap of 0 or less means it hit the post.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

from thinking_faster.env import Ride
from thinking_faster.video import conditions_of


def clearance(run):
    run = Path(run)
    log = np.load(run / "trajectory.npz")
    ride = Ride(conditions_of(run))
    m, d = ride.model, ride.data
    arches = [f"gate{k + 1}" for k in range(len(ride.conditions.gates))] + ["goal"]
    posts = {}  # (arch, side) -> geom id: the two tall boxes of each arch
    for a in arches:
        b = m.body(a).id
        tall = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_size[g][2] > 1.0]
        for g in tall:
            posts[(a, "left" if m.geom_pos[g][1] > 0 else "right")] = g
    riders = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).rootid[0] == m.body("frame").id
              and m.geom_rgba[g][3] > 0]
    nearest = {k: (np.inf, 0.0) for k in posts}
    fromto = np.zeros(6)
    for i in range(1, len(log["time"])):
        ride.step(log["targets"][i], float(log["throttle"][i]))
        for k, pg in posts.items():
            for g in riders:
                gap = mujoco.mj_geomDistance(m, d, pg, g, 1.0, fromto)
                if gap < nearest[k][0]:
                    nearest[k] = (gap, d.time)
        if ride.outcome.done:
            break
    return nearest


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print(Path(run).name)
        for (arch, side), (gap, t) in clearance(run).items():
            if gap < 1.0:
                flag = "  HIT" if gap <= 0 else ""
                print(f"  {arch:6s} {side:5s} post: nearest {gap * 100:6.1f} cm at t={t:.2f} s{flag}")
