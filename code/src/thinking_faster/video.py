"""Film a finished ride: runs/<arm>/<ride>/ -> videos/<arm>/<ride>-chase.mp4 and <ride>-pov.mp4.

chase follows from behind and to the left; pov is the rider's eye. Both carry
telemetry: speed, lean, steering, distance to the goal, and the controller's
latest move (for Arm 1, also how long Claude thought before it). The ride is
re-simulated from its logged targets and throttle (smooth 30 fps, where the
log has 20 states a second) and checked against the logged states, so any
ride can be filmed again later from its few-KB trajectory.npz. About 0.1 MB
per second of ride per view.

    uv run python -m thinking_faster.video runs/arm1.1/course-1
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from thinking_faster import bike
from thinking_faster.env import CONTROL_DT, FALLEN_LEAN, Ride
from thinking_faster.ride_server import conditions_from

FPS = 30
W, H = 960, 540
AFTER_FALL = 1.5  # s of the fall to keep filming
HOLD_START, HOLD_END = 0.5, 1.0  # s of still frame at each end
MOVES_SHOWN = 4  # joint changes listed per move
SHOVE_ARROW, SHOVE_LABEL = 0.5, 1.0  # s the shove's arrow and label stay up (the push itself is 0.1 s)


def conditions_of(run):
    c = json.loads((run / "summary.json").read_text())["conditions"]
    if "motor_torque" not in c:  # recorded before the cap was a condition: the cap came in with the gates
        c["motor_torque"] = bike.MOTOR_TORQUE if "gates" in c else None
    if c.get("mount") == "free" and "regrab" not in c:  # Arm 1.2: a released grip took hold again at once
        c["regrab"] = "instant"
    if c.get("mount") == "pedal" and "chain_cap" not in c:  # the first pedal rides: soft, uncapped chain
        c["chain_stiffness"], c["chain_cap"] = 30.0, None
    return conditions_from(c)


def think_times(run):
    """Seconds of thinking before each step that moved the sim, by step number (Arm 1 only)."""
    path = run / "calls.json"
    if not path.exists():
        return {}
    out, waited, sim = {}, 0.0, 0.0
    clocked = json.loads((run / "run.json").read_text()).get("pace", 0) > 0 if (run / "run.json").exists() else False
    for c in json.loads(path.read_text()):
        waited += c["think"]
        if c["tool"] != "step":
            continue  # observe calls add up
        if clocked:  # the clock moves the sim; a step's targets apply from its next tick
            if c["args"]["targets"] or c["args"]["throttle"] is not None:
                out[round(c["sim_time"] / CONTROL_DT) + 1], waited = waited, 0.0
        elif c["sim_time"] > sim + 1e-9:  # rejected steps don't move the sim, and add up
            out[round(c["sim_time"] / CONTROL_DT)], waited, sim = waited, 0.0, c["sim_time"]
    return out


def short(joint):
    side = {"left": "L", "right": "R"}.get(joint.split("_")[0])
    words = joint.removesuffix("_joint").split("_")
    return " ".join(([side] + words[1:]) if side else words)


def moves(log):
    """For each step, the joint targets and throttle it changed: [(label, change)], biggest first."""
    out = [[]]
    names = list(log["joints"])
    for i in range(1, len(log["time"])):
        dq = log["targets"][i] - log["targets"][i - 1]
        changed = [(short(names[j]), dq[j]) for j in np.argsort(-np.abs(dq)) if abs(dq[j]) > 1e-4]
        dv = log["throttle"][i] - log["throttle"][i - 1]
        out.append(([("throttle", dv)] if abs(dv) > 1e-4 else []) + changed)
    return out


def target(o):
    n, done = o["gates_total"], o["gates_passed"]
    what = "goal " if done >= n else f"gate {done + 1}/{n}"
    return f"{what} {o['waypoint_distance']:5.1f} m"


class Telemetry:
    """Draws the chase view's panel."""

    def __init__(self, log, thinks):
        self.moves, self.thinks = moves(log), thinks
        self.font = ImageFont.load_default(size=17)
        self.big = ImageFont.load_default(size=44)

    def draw(self, frame, o, step, motor, result=None, result_y=H - 92, shove=None):
        img = Image.fromarray(frame)
        g = ImageDraw.Draw(img, "RGBA")
        L = W - 312  # the panel's left edge: top right, clear of the road ahead
        free = "seated" in o
        g.rounded_rectangle([L, 12, W - 12, 322 if free else 300], 10, fill=(15, 18, 24, 175))
        lean, steer = np.degrees(o["lean"]), np.degrees(o["steer"])
        lines = [f"t {o['time']:5.2f} s    step {step}",
                 (f"speed {o['speed']:4.2f} m/s   cranks {np.degrees(o['crank_angle']):3.0f}° {o['cadence'] * 60 / (2 * np.pi):3.0f} rpm"
                  if "crank_angle" in o else f"speed {o['speed']:4.2f} m/s   throttle {o['throttle']:.1f}"),
                 f"lean  {lean:+5.1f}°", "",
                 f"steer {steer:+5.1f}°    motor {motor:+3.0f} N·m",
                 target(o)]
        if free:  # what the unbolted rider feels
            f, gr = o.get("feet_on_pedals") or o["feet_clipped"], o["grips"]
            mark = lambda v: "on" if v else "OFF"
            lines.append(f"seat {mark(o['seated'])}  feet {mark(f['left'])}/{mark(f['right'])}  "
                         f"grips {mark(gr['left'])}/{mark(gr['right'])}")
        for k, line in enumerate(lines):
            g.text((L + 12, 22 + 22 * k), line, font=self.font, fill="white")
        # lean gauge: centre is upright, the ends are where the ride counts as a fall
        x0, x1, y = L + 12, W - 24, 22 + 22 * 3 + 9
        limit = np.degrees(FALLEN_LEAN)
        g.rectangle([x0, y - 4, x1, y + 4], fill=(255, 255, 255, 60))
        g.rectangle([x0, y - 6, x0 + 3, y + 6], fill=(230, 60, 50, 255))
        g.rectangle([x1 - 3, y - 6, x1, y + 6], fill=(230, 60, 50, 255))
        mid = (x0 + x1) / 2
        g.line([mid, y - 7, mid, y + 7], fill=(255, 255, 255, 140))
        x = mid + np.clip(lean / limit, -1, 1) * (x1 - x0) / 2
        g.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 200, 40, 255))
        # the controller's latest move
        last = next((i for i in range(min(step, len(self.moves) - 1), 0, -1) if self.moves[i]), None)
        y = 22 + 22 * len(lines) + 6
        if last is None:
            g.text((L + 12, y), "no moves yet", font=self.font, fill=(200, 200, 200))
        else:
            head = f"move at step {last}"
            if last in self.thinks:
                head += f", after {self.thinks[last]:.0f} s thinking"
            g.text((L + 12, y), head, font=self.font, fill=(255, 200, 40))
            shown = self.moves[last][:MOVES_SHOWN]
            for k, (name, dv) in enumerate(shown):
                g.text((L + 12, y + 22 * (k + 1)), f"{name:<18} {dv:+.2f}", font=self.font, fill="white")
            more = len(self.moves[last]) - len(shown)
            if more > 0:
                g.text((L + 12, y + 22 * (len(shown) + 1)), f"+{more} more", font=self.font, fill=(200, 200, 200))
        if shove:  # the hidden push, for a moment after it lands
            w = g.textlength(shove, font=self.big)
            g.rounded_rectangle([12, 56, 36 + w, 120], 10, fill=(200, 40, 35, 225))
            g.text((24, 62), shove, font=self.big, fill="white")
        if o.get("touching"):  # a hit on a gate post, while it lasts
            hit = "HIT " + ", ".join(o["touching"])
            w = g.textlength(hit, font=self.font)
            g.rounded_rectangle([12, 12, 36 + w, 48], 8, fill=(200, 40, 35, 220))
            g.text((24, 20), hit, font=self.font, fill="white")
        if result:
            w = g.textlength(result, font=self.big)
            g.rounded_rectangle([(W - w) / 2 - 20, result_y, (W + w) / 2 + 20, result_y + 62], 10,
                                fill=(15, 18, 24, 190))
            g.text(((W - w) / 2, result_y + 6), result, font=self.big, fill="white")
        return img.tobytes()


ROOT = Path(__file__).resolve().parents[2]


def cameras(m):
    chase = mujoco.MjvCamera()
    chase.type = mujoco.mjtCamera.mjCAMERA_FREE
    chase.elevation, chase.distance = -12, 3.2
    pov = mujoco.MjvCamera()
    pov.type, pov.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, m.camera("pov").id
    return {"chase": chase, "pov": pov}


def aim(chase, ride, frame_body):
    h = ride._heading()
    chase.lookat[:] = ride.data.xpos[frame_body] + [0.3 * np.cos(h), 0.3 * np.sin(h), 0.35]  # the rider's middle
    chase.azimuth = np.degrees(h) - 35  # behind and to the left, turning with the bike


def stills(run, times, view="chase"):
    """PNG frames of a finished ride at the given sim times (s), from one view, with the telemetry
    panel (Arm 2's read_attempt). Times past the end show the last state."""
    import io
    run = Path(run).resolve()
    log = np.load(run / "trajectory.npz")
    ride = Ride(conditions_of(run))
    m, d = ride.model, ride.data
    telemetry = Telemetry(log, {})
    renderer = mujoco.Renderer(m, H, W)
    cam = cameras(m)[view]
    frame_body, drive = m.body("frame").id, m.actuator("drive").id
    want, shots = sorted(times), []

    def shoot():
        if view == "chase":
            aim(cam, ride, frame_body)
        renderer.update_scene(d, cam)
        raw = telemetry.draw(renderer.render(), ride.observe(), ride.steps, d.actuator_force[drive])
        buf = io.BytesIO()
        Image.frombytes("RGB", (W, H), raw).save(buf, "PNG")
        shots.append(buf.getvalue())

    def grab():
        while want and d.time >= want[0] - 1e-9:
            want.pop(0)
            shoot()

    grab()
    for i in range(1, len(log["time"])):
        if not want:
            break
        ride.step(log["targets"][i], float(log["throttle"][i]), on_physics_step=grab)
    while want:
        want.pop(0)
        shoot()
    renderer.close()
    return shots


def render(run, out=None, views=("chase", "pov")):
    """Writes to `out` (default: videos/ mirroring the ride's place under runs/), named after the ride."""
    run = Path(run).resolve()
    out = Path(out) if out else ROOT / "videos" / run.parent.relative_to(ROOT / "runs")
    out.mkdir(parents=True, exist_ok=True)
    files = {name: out / f"{run.name}-{name}.mp4" for name in views}
    log = np.load(run / "trajectory.npz")
    ride = Ride(conditions_of(run))
    m, d = ride.model, ride.data
    assert list(log["joints"]) == ride.joints, "the ride was logged with a different robot"
    telemetry = Telemetry(log, think_times(run))

    renderer = mujoco.Renderer(m, H, W)
    cams = cameras(m)
    chase = cams["chase"]  # aimed every frame, so it must be the one the view uses
    views = {name: cam for name, cam in cams.items() if name in files}
    frame_body = m.body("frame").id
    drive = m.actuator("drive").id
    pipes = {name: subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "26", str(files[name])],
        stdin=subprocess.PIPE) for name in views}
    next_frame = [0.0]
    last = {}
    state = {"step": 0, "result": None}

    def shoot(repeat=1):
        aim(chase, ride, frame_body)
        o = ride.observe()
        for name, cam in views.items():
            renderer.update_scene(d, cam)
            label = shove_marks(renderer.scene)
            last[name] = telemetry.draw(renderer.render(), o, state["step"], d.actuator_force[drive], state["result"],
                                        shove=label,
                                        result_y=H // 2 - 31 if name == "pov" else H - 92)  # pov: off the hands
            for _ in range(repeat):
                pipes[name].stdin.write(last[name])

    push = ride.conditions.shove

    def shove_marks(scene):
        """During and just after the shove: a red arrow into the torso and the label's text."""
        since = d.time - push.at
        if not push.force or not 0 <= since < SHOVE_LABEL:
            return None
        if since < SHOVE_ARROW and scene.ngeom < scene.maxgeom:
            side = np.array([0.0, 1.0 if push.force > 0 else -1.0, 0.0])  # it pushes toward -y for force > 0
            torso = d.xpos[m.body("torso_link").id] + [0, 0, 0.1]
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.9, 0.15, 0.1, 1.0], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, torso + 0.6 * side, torso + 0.12 * side)
            scene.ngeom += 1
        return f"SHOVE {abs(push.force):.0f} N to the {'right' if push.force > 0 else 'left'}"

    def grab():
        if d.time >= next_frame[0] - 1e-9:
            shoot()
            next_frame[0] += 1 / FPS

    shoot(int(HOLD_START * FPS))
    drift = 0.0
    for i in range(1, len(log["time"])):
        state["step"] = i
        ride.step(log["targets"][i], float(log["throttle"][i]), on_physics_step=grab)
        drift = max(drift, float(np.abs(d.qpos - log["qpos"][i]).max()))
    o = ride.outcome
    state["result"] = (f"FELL at {d.time:.2f} s" if o.fallen else f"REACHED THE GOAL in {d.time:.1f} s" if o.reached
                       else "OUT OF TIME" if o.timed_out else f"STOPPED at {d.time:.2f} s")
    if o.fallen:  # keep filming the fall, servos holding their last targets
        for _ in range(int(AFTER_FALL / m.opt.timestep)):
            mujoco.mj_step(m, d)
            grab()
    shoot()  # the last frame carries the result
    for name, pipe in pipes.items():
        for _ in range(int(HOLD_END * FPS)):
            pipe.stdin.write(last[name])
        pipe.stdin.close()
        pipe.wait()
    renderer.close()
    return list(files.values()), drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a ride's folder, e.g. runs/arm1.1/course-1")
    ap.add_argument("--out", help="folder for the videos; videos/<arm>/ by default")
    args = ap.parse_args()
    paths, drift = render(args.run, args.out)
    for p in paths:
        print(f"{p} ({p.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
    print(f"replay matches the log to {drift:.1e}", file=sys.stderr)
    if drift > 1e-3:
        print("warning: the replay drifted from the logged ride; the video may not show exactly what happened",
              file=sys.stderr)


if __name__ == "__main__":
    main()
