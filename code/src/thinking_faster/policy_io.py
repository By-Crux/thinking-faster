"""What Arm 3's policy sees, and how what it outputs becomes a step. Numpy only.

Training (arm3.RideEnv) and the exported controller (arm3_controller.py, which loads a copy of
this file from its own folder) both use it, so the policy rides the evaluation exactly as it
trained. `state` is Ride.observe()'s dict, or the same after a JSON round trip, which is what
control(state) receives. The policy sees what Arm 2's controllers saw, nothing more: the state,
plus the course's layout (Arm 2's prompt wrote it out) and memory within a ride (Arm 2's module
variables lasted a ride), which Tracker uses to keep track of where the bike is.
"""

import numpy as np

JOINTS = 29
ACTIONS = JOINTS + 1  # an offset from the riding pose for each joint, then the throttle (unused when pedaling)
ACTION_SCALE = 0.75  # rad of offset at an action of 1 (the ride clips to each joint's range)
# Pedaling: the stroke swings the knee 0.80 and the ankle 0.86 rad from the riding pose, and FOLLOW
# passes on about three quarters of a swing at riding cadence, so the leg pitch joints get more room.
PEDAL_LEG_SCALE = 1.5
LEG_PITCH = ("hip_pitch", "knee", "ankle_pitch")


def scales(joints, pedaling):
    """rad of offset at an action of 1, per joint."""
    wide = lambda n: pedaling and n.startswith(("left_", "right_")) and any(k in n for k in LEG_PITCH)
    return np.array([PEDAL_LEG_SCALE if wide(n) else ACTION_SCALE for n in joints])


# Each step the joint targets go this fraction of the way from where they are to where the action
# asks: a smoothing the controller does itself (time constant about 0.14 s). Step-to-step jumps in
# the targets yank the free rider's hands off the bar; with this, 2 degrees of noise doesn't.
FOLLOW = 0.3
THROTTLE_MID = 3.0  # m/s at an action of 0: the start speed
THROTTLE_SPAN = 3.0  # so actions -1 to 1 cover 0 to 6 m/s
GATES = 4  # gates passed, 0 to 3, one-hot
MAX_DISTANCE = 20.0  # m: anything farther reads as this
TRACK = 6  # Tracker.update's numbers
FEATURES = 8 + GATES + 7 + 5 + 3 + TRACK + 3 * JOINTS
NEAR = 1.0  # m: closer than this to the next gate, its bearing says little about the heading


def _unit(v):
    return v / np.linalg.norm(v)


class Tracker:
    """Where the bike is, from the states of one ride: dead reckoning from the speed, corrected each
    step by the bearing to the next gate, whose position is known. Position is relative to the start.

    course: the gates and the finish, in order, as (x, y) from the start, x ahead. Each one is
    crossed facing the way from the one before (from the start, for the first), as env.Ride does."""

    def __init__(self, course):
        self.course = np.asarray(course, dtype=float).reshape(-1, 2)
        before = np.vstack([[0.0, 0.0], self.course[:-1]])
        self.facing = np.array([_unit(b - a) for a, b in zip(before, self.course)])
        self.reset()

    def reset(self):
        self.xy, self.heading, self.turn, self.time = None, 0.0, 0.0, None

    def update(self, state):
        """Take in the newest state; return the bike's place relative to the next gate and the one
        after it: [ahead, left] of the next gate's line, sin and cos of the heading relative to the
        way through it, and [ahead, left] for the gate after (zeros at the last one)."""
        k = min(int(state["gates_passed"]), len(self.course) - 1)
        gate, d = self.course[k], float(state["waypoint_distance"])
        to_gate = -float(state["waypoint_bearing"])  # rad to the left of the heading
        if self.xy is None:  # the start
            xy = np.zeros(2)
            heading = np.arctan2(*(gate - xy)[::-1]) - to_gate
        else:
            dt = float(state["time"]) - self.time
            mid = self.heading + 0.5 * self.turn * dt
            xy = self.xy + float(state["speed"]) * dt * np.array([np.cos(mid), np.sin(mid)])
            heading = self.heading + self.turn * dt
            if d > NEAR:  # turn the estimate so the gate sits where it's seen
                heading = np.arctan2(*(gate - xy)[::-1]) - to_gate
                xy = gate - d * np.array([np.cos(heading + to_gate), np.sin(heading + to_gate)])
            if dt > 0:
                self.turn = _wrap(heading - self.heading) / dt
        self.xy, self.heading, self.time = xy, _wrap(heading), float(state["time"])
        return self.place(k)

    def place(self, k):
        out = np.zeros(TRACK)
        f = self.facing[k]
        rel = self.xy - self.course[k]
        out[0:2] = rel @ f, rel @ [-f[1], f[0]]
        rel_heading = self.heading - np.arctan2(f[1], f[0])
        out[2:4] = np.sin(rel_heading), np.cos(rel_heading)
        if k + 1 < len(self.course):
            g = self.facing[k + 1]
            rel = self.xy - self.course[k + 1]
            out[4:6] = rel @ g, rel @ [-g[1], g[0]]
        out[[0, 1, 4, 5]] = np.clip(out[[0, 1, 4, 5]], -MAX_DISTANCE, MAX_DISTANCE)
        return out


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def features(state, joints, pose, track):
    """The flat float32 vector the policy sees. `pose`: the riding pose, in `joints` order.
    `track`: Tracker.update(state), from the tracker that has seen this ride's states in order."""
    bearing = state["waypoint_bearing"]
    gates = np.zeros(GATES)
    gates[min(int(state["gates_passed"]), GATES - 1)] = 1.0
    grips = state.get("grips", {})
    feet = state.get("feet_clipped", state.get("feet_on_pedals", {}))
    crank = state.get("crank_angle")
    q = np.array([state["joints"][n][0] for n in joints])
    qd = np.array([state["joints"][n][1] for n in joints])
    t = np.array([state["targets"][n] for n in joints])
    head = [state["speed"], state["lean"], state["lean_rate"], state["steer"], state["steer_rate"],
            np.sin(bearing), np.cos(bearing), min(state["waypoint_distance"], MAX_DISTANCE)]
    body = [state["torso_tilt_right"], state["torso_tilt_forward"], *state["torso_spin"],
            float(bool(state["touching"])), state["throttle"]]
    held = [float(state.get("seated", True)), float(grips.get("left", True)), float(grips.get("right", True)),
            float(feet.get("left", True)), float(feet.get("right", True))]  # a bolted rider is always held
    pedal = [np.sin(crank), np.cos(crank), state["cadence"]] if crank is not None else [0.0, 0.0, 0.0]
    return np.concatenate([head, gates, body, held, pedal, track, q - pose, qd, t - pose]).astype(np.float32)


def joint_targets(action, pose, current=None, scale=ACTION_SCALE):
    """The 29 joint targets, in pose's order: FOLLOW of the way from `current` (the targets now)
    to where the action asks, `scale` rad per unit. Without `current`, all the way."""
    want = pose + scale * np.clip(action[:JOINTS], -1.0, 1.0)
    return want if current is None else current + FOLLOW * (want - current)


def throttle(action, pedaling):
    """m/s, or None on the pedal bikes, whose motor is off."""
    return None if pedaling else float(THROTTLE_MID + THROTTLE_SPAN * np.clip(action[JOINTS], -1.0, 1.0))


def command(action, joints, pose, pedaling, state):
    """control()'s reply: {"targets": {joint: angle}, "throttle": m/s or None}."""
    current = np.array([state["targets"][n] for n in joints])
    want = joint_targets(action, pose, current, scales(joints, pedaling))
    return {"targets": dict(zip(joints, map(float, want))), "throttle": throttle(action, pedaling)}
