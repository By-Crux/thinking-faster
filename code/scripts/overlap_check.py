"""How far does the robot pass through the bike in a saved ride?

A ride without `solid_bike` has no contact between the robot and the bike's frame, fork and wheels,
and one without `self_collision` none between the robot's own parts, so a rider can move a limb
through either. This replays a ride's trajectory.npz (read-only) and measures, at every step, how
deep each of the robot's collision shapes sits inside each drawn part of the bike, beyond where it sat
in the starting pose (the pelvis starts 4 cm into the saddle). The bike's parts are the drawn ones
plus the two tire ellipsoids. It also measures how deep the robot's shapes go into each other, again
beyond the starting pose.

    uv run python scripts/overlap_check.py runs/confirm-arm1/bolted-frozen-1 [more run folders]

Prints one JSON line per ride:
  overlap_cm       deepest new overlap at any step
  overlap_early_cm the same, leaving out the last 0.5 s (a falling robot goes through the bike)
  worst            the pair of parts and the sim time of the deepest overlap
  self_overlap_cm  deepest new overlap between two of the robot's collision shapes at any step, for
                   the pairs `self_collision` collides: shapes on bodies that are not the same body, not
                   parent and child, and not one of rider.SELF_TOUCHING's pairs
  self_worst       {"robot": body, "other": body, "t": sim time} of that overlap, or null
It lives outside src/ so that adding it does not change the ride code fingerprint.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from thinking_faster import rider
from thinking_faster.env import Ride
from thinking_faster.video import conditions_of

END = 0.5  # s at the end of a ride left out of overlap_early_cm


def parts(m):
    pelvis = m.body("pelvis").id

    def on_robot(body):
        while body != 0:
            if body == pelvis:
                return True
            body = m.body_parentid[body]
        return False

    tires = {m.geom("rear_tire").id, m.geom("front_tire").id}
    root = m.body_rootid[m.body("frame").id]
    robot = [g for g in range(m.ngeom) if m.geom_contype[g] & rider.G1_CONTYPE and on_robot(m.geom_bodyid[g])]
    bike = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and not on_robot(m.geom_bodyid[g])
            and m.body_rootid[m.geom_bodyid[g]] == root
            and (g in tires or (m.geom_group[g] in (0, 1, 2) and m.geom_rgba[g][3] > 0))]
    return robot, bike


def self_pairs(m, robot):
    """Pairs of the robot's shapes that collide with self_collision on: on different bodies that are not
    parent and child, and not a pair in rider.SELF_TOUCHING (exempt: they touch in the riding pose)."""
    body = m.geom_bodyid
    exempt = {frozenset(pair) for pair in rider.SELF_TOUCHING}
    return [(a, b) for k, a in enumerate(robot) for b in robot[k + 1:]
            if body[a] != body[b] and m.body_parentid[body[a]] != body[b] and m.body_parentid[body[b]] != body[a]
            and frozenset((m.body(body[a]).name, m.body(body[b]).name)) not in exempt]


def check(run):
    run = Path(run).resolve()
    log = np.load(run / "trajectory.npz")
    ride = Ride(conditions_of(run))
    m, d = ride.model, ride.data
    robot, bike = parts(m)
    name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
    times, start, fromto = log["time"], {}, np.zeros(6)
    deepest, early, worst = 0.0, 0.0, None
    pairs, self_start, self_deepest, self_worst = self_pairs(m, robot), {}, 0.0, None
    for i, q in enumerate(log["qpos"]):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for a in robot:
            for b in bike:
                dist = mujoco.mj_geomDistance(m, d, a, b, 0.0, fromto)
                if dist >= 0:
                    continue
                if i == 0:
                    start[a, b] = dist
                new = dist - start.get((a, b), 0.0)
                if new < deepest:
                    deepest, worst = new, {"robot": m.body(m.geom_bodyid[a]).name, "bike": name(b), "t": round(float(times[i]), 2)}
                if times[i] <= times[-1] - END:
                    early = min(early, new)
        for a, b in pairs:
            dist = mujoco.mj_geomDistance(m, d, a, b, 0.0, fromto)
            if dist >= 0:
                continue
            if i == 0:
                self_start[a, b] = dist
            new = dist - self_start.get((a, b), 0.0)
            if new < self_deepest:
                self_deepest = new
                self_worst = {"robot": m.body(m.geom_bodyid[a]).name, "other": m.body(m.geom_bodyid[b]).name,
                              "t": round(float(times[i]), 2)}
    label = f"{run.parent.name}/restart" if run.name == "restart" else run.name
    return {"ride": label, "steps": len(times), "overlap_cm": round(-deepest * 100, 1) + 0.0,
            "overlap_early_cm": round(-early * 100, 1) + 0.0, "worst": worst,
            "self_overlap_cm": round(-self_deepest * 100, 1) + 0.0, "self_worst": self_worst}


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print(json.dumps(check(run)), flush=True)
