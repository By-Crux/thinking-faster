"""The MCP server the tested Claude rides through (Arm 1: observe and step).

One server per ride. It holds the simulation; the sim only moves when Claude
calls step, so Claude can think as long as it likes between steps. Every
call is recorded with the wall-clock gap before it (Claude's thinking time).

    uv run python -m thinking_faster.ride_server --port 8770 --out runs/arm1.1/pilot

It listens on 127.0.0.1 only. Claude Code connects with an MCP config of
type "http" pointing at http://127.0.0.1:<port>/mcp.
"""

import argparse
import json
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from mcp.server.mcpserver import MCPServer

from thinking_faster.env import CONTROL_DT, Conditions, Ride, Shove

HISTORY = 10  # steps of recent history in observe

SHOVED = "You were just shoved sideways."
RESTARTED = ("You fell. The ride now starts again from the beginning, with everything as it was at the start. "
             "This happens once: there is no restart after this ride.")


def landed(shove, before, now):
    """Did the shove begin during the step from `before` to `now` (simulated s)?"""
    return bool(shove.force) and before - 1e-9 <= shove.at < now - 1e-9


def _f(x, digits=3):
    return f"{x:+.{digits}f}"


class Recorder:
    """The ride plus a log of every tool call, written to `out` when the ride ends."""

    def __init__(self, ride, out):
        self.ride, self.out = ride, Path(out)
        self.calls = []
        self.started = self.last = time.time()
        self.saved = False
        self.restarted = False

    def call(self, tool, args, reply):
        now = time.time()
        self.calls.append({"tool": tool, "args": args, "wall": now - self.started,
                           "think": now - self.last, "sim_time": self.ride.data.time,
                           "reply_chars": len(reply)})
        self.last = now
        if self.ride.outcome.done and not self.saved:
            self.save()

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        r = self.ride
        summary = {
            "outcome": asdict(r.outcome),
            "conditions": asdict(r.conditions),
            "sim_time": r.data.time,
            "steps": r.steps,
            "wall_time": time.time() - self.started,
            "distance_left": r.observe()["waypoint_distance"],  # to the next gate, or the finish
            "gates_passed": r.observe()["gates_passed"],
            "max_lean": max(abs(e["lean"]) for e in r.log),
            "restarted": self.restarted,
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        self.save_calls()
        np.savez_compressed(self.out / "trajectory.npz",
                            time=[e["time"] for e in r.log], qpos=np.stack([e["qpos"] for e in r.log]),
                            targets=np.stack([e["targets"] for e in r.log]),
                            throttle=[e["throttle"] for e in r.log], lean=[e["lean"] for e in r.log],
                            x=[e["x"] for e in r.log], y=[e["y"] for e in r.log], joints=r.joints)
        self.saved = True

    def save_calls(self):
        (self.out / "calls.json").write_text(json.dumps(self.calls, indent=1))


def target_line(o):
    if not o["gates_total"]:
        return f"waypoint: {o['waypoint_distance']:.2f} m, bearing {_f(o['waypoint_bearing'])} rad"
    n, done = o["gates_total"], o["gates_passed"]
    what = f"gate {done + 1} of {n}" if done < n else f"finish (all {n} gates passed)"
    return f"next: {what}, {o['waypoint_distance']:.2f} m, bearing {_f(o['waypoint_bearing'])} rad"


def touch_line(o):
    yn = lambda v: "yes" if v else "NO"
    feet, f, g = ("clipped in", o["feet_clipped"], o["grips"]) if "feet_clipped" in o else ("on pedals", o["feet_on_pedals"], o["grips"])
    return (f"touch: on the saddle {yn(o['seated'])}; feet {feet} left {yn(f['left'])}, right {yn(f['right'])}; "
            f"holding grips left {yn(g['left'])}, right {yn(g['right'])}")


def state_text(ride, full=False, final=True):
    """final=False leaves out "(the ride is over)": the fall that restarts the ride."""
    o = ride.observe()
    out = o["outcome"]
    status = ("FELL" if out["fallen"] else "REACHED THE WAYPOINT" if out["reached"]
              else "OUT OF TIME" if out["timed_out"] else "riding")
    lines = [
        f"t={o['time']:.2f}s  step {ride.steps}  {status}" + ("  (the ride is over)" if out["done"] and final else ""),
        f"bike: speed {o['speed']:.2f} m/s, lean {_f(o['lean'])} rad (rate {_f(o['lean_rate'])}), "
        f"steer {_f(o['steer'])} rad (rate {_f(o['steer_rate'])})",
        target_line(o),
        *([f"contact: touching the {', '.join(o['touching'])}"] if o.get("touching") else []),
        *([touch_line(o)] if "seated" in o else []),
        f"torso: tilt right {_f(o['torso_tilt_right'])}, forward {_f(o['torso_tilt_forward'])} rad; "
        f"spin fwd/left/up {' '.join(_f(s, 2) for s in o['torso_spin'])} rad/s",
        (f"pedals: crank angle {o['crank_angle']:.2f} rad, cadence {_f(o['cadence'], 2)} rad/s" if "crank_angle" in o
         else f"throttle {o['throttle']:.2f} m/s"),
        "joint angle: " + " ".join(f"{q:+.2f}" for q, _ in o["joints"].values()),
        "joint speed: " + " ".join(f"{v:+.2f}" for _, v in o["joints"].values()),
        "joint target: " + " ".join(f"{t:+.2f}" for t in o["targets"].values()),
    ]
    if full:
        recent = ride.log[-HISTORY:]
        lo, hi = ride._lo, ride._hi
        m = ride.model
        torque = [m.jnt_actfrcrange[m.joint(n).id][1] for n in ride.joints]
        lines += ["", "joints, in the order above, with their target ranges (rad) and torque limits:",
                  "  " + ", ".join(f"{n} [{a:+.2f}, {b:+.2f}] {t:g} N·m"
                                   for n, a, b, t in zip(ride.joints, lo, hi, torque)),
                  "", f"last {len(recent)} steps (t, lean, throttle):"]
        lines += [f"  {e['time']:.2f}  {_f(e['lean'])}  {e['throttle']:.2f}" for e in recent]
    return "\n".join(lines)


STEP_DOC = {
    "frozen": """Advance the simulation 50 ms.

        targets: joint name -> target angle (rad) for the joint's position servo. Joints you leave
        out keep their current target. Targets outside a joint's range are clipped.
        throttle: target speed for the rear-wheel motor, m/s (0 to 6). Left out, it stays the same.
        Returns the new state in the same compact form as observe, without names or history.
        """,
    "clock": """Set new targets now. The simulation doesn't wait for this call: it runs on its own clock.

        targets: joint name -> target angle (rad) for the joint's position servo. Joints you leave
        out keep their current target. Targets outside a joint's range are clipped.
        throttle: target speed for the rear-wheel motor, m/s (0 to 6). Left out, it stays the same.
        Returns the state at this moment in the same compact form as observe, without names or history.
        """,
}


class Deadline(threading.Thread):
    """Frozen time with a limit: if `seconds` pass after a reply to step without a new step
    call, the sim moves 50 ms on its own with the last targets held, and again every
    `seconds` until Claude calls step. The timer starts at Claude's first call (with
    plan_first, at the first step's reply: looking and planning before that are free)."""

    def __init__(self, ride, recorder, lock, seconds):
        super().__init__(daemon=True)
        self.ride, self.recorder, self.lock, self.seconds = ride, recorder, lock, seconds
        self.due, self.missed, self.missed_total = None, 0, 0

    def kick(self):
        if self.due is None:
            self.due = time.time() + self.seconds
            self.start()

    def answered(self):  # called under the lock when a step's reply goes out
        self.due = time.time() + self.seconds

    def run(self):
        while True:
            time.sleep(max(0.0, self.due - time.time()))
            with self.lock:
                if self.ride.outcome.done:
                    if not self.recorder.saved:
                        self.recorder.save()
                    return
                if time.time() >= self.due:
                    self.ride.step()
                    self.missed += 1
                    self.missed_total += 1
                    self.due += self.seconds


class Clock(threading.Thread):
    """Moves the sim 50 ms every `pace` seconds of wall time, whether or not Claude has acted,
    holding the last targets. It starts at Claude's first call."""

    def __init__(self, ride, recorder, lock, pace):
        super().__init__(daemon=True)
        self.ride, self.recorder, self.lock, self.pace = ride, recorder, lock, pace
        self.started_at = None

    def kick(self):
        if self.started_at is None:
            self.started_at = time.time()
            self.start()

    def run(self):
        n = 0
        while True:
            with self.lock:
                if self.ride.outcome.done:
                    if not self.recorder.saved:
                        self.recorder.save()
                    return
                self.ride.step()
            n += 1
            time.sleep(max(0.0, self.started_at + n * self.pace - time.time()))


def build(ride, recorder, pace=0.0, deadline=0.0, plan_first=False, announce_shove=False, restart_once=False):
    """pace 0: the sim is frozen between calls and step moves it 50 ms. pace > 0: it moves
    50 ms every `pace` seconds on its own (0.05 is real time) and step only sets targets.
    deadline > 0 (with pace 0): as frozen, but a step not called within `deadline` seconds
    of the last reply runs anyway with the old targets. plan_first: the deadline only starts
    once the first step is answered. announce_shove (pace 0): the reply to the step a shove
    lands in says so. restart_once (frozen, no deadline): the first fall saves that ride where
    it is and starts it again, recorded in <out>/restart/; Claude isn't told beforehand."""
    if restart_once and (pace or deadline):
        raise ValueError("a restart needs frozen time: no pace, no deadline")
    lock = threading.Lock()
    clock = Clock(ride, recorder, lock, pace) if pace > 0 else None
    limit = Deadline(ride, recorder, lock, deadline) if deadline > 0 and not clock else None
    if limit:
        timing = (f"The simulation waits for you, but only {deadline:g} s: step moves it "
                  f"{int(CONTROL_DT * 1000)} ms right away, and if {deadline:g} s pass after a reply "
                  "without a new step, it moves on its own with your last targets, and again every "
                  f"{deadline:g} s until you call step. ")
        if plan_first:
            timing += f"The {deadline:g} s limit starts with the reply to your first step; before that, take as long as you need. "
    elif clock:
        timing = ("The simulation runs on its own clock and doesn't wait for you: it moves "
                  f"{int(CONTROL_DT * 1000)} ms every {pace:g} s of real time, from your first call. "
                  "step sets new targets; between calls the joints hold their last ones. ")
    else:
        timing = ("The simulation is paused between calls: it only moves when you call step, "
                  f"which advances it {int(CONTROL_DT * 1000)} ms. ")
    server = MCPServer("ride", instructions=(
        "A humanoid robot on a bicycle. " + timing +
        "Signs: lean, steer and bearing are positive to the right. Angles in rad."))
    rec = [recorder]  # a restart swaps in a new Recorder; Clock and Deadline (never with a restart) keep the first
    restarts = [0]

    @server.tool(structured_output=False)
    def observe() -> str:
        """The full current state: bike, waypoint, torso, all 29 joints (angle, speed, target) with their names and ranges, and the last few steps. Does not move the simulation."""
        if clock:
            clock.kick()
        if limit and not plan_first:
            limit.kick()
        with lock:
            reply = state_text(ride, full=True)
            rec[0].call("observe", {}, reply)
            return reply

    def step(targets: dict[str, float] | None = None, throttle: float | None = None) -> str:
        if clock:
            clock.kick()
        if limit:
            limit.kick()
        with lock:
            args = {"targets": targets or {}, "throttle": throttle}
            if ride.outcome.done:
                reply = state_text(ride)
            else:
                bad = [n for n in (targets or {}) if n not in ride.joints]
                if bad:
                    reply = f"unknown joint(s): {', '.join(bad)}. Call observe for the names."
                    rec[0].call("step", args, reply)
                    return reply
                late = limit.missed if limit else 0
                if clock:
                    ride.command(targets or None, throttle)
                    reply = state_text(ride)
                else:
                    before = ride.data.time
                    ride.step(targets or None, throttle)
                    restart = restart_once and not restarts[0] and ride.outcome.fallen
                    reply = state_text(ride, final=not restart)
                    if announce_shove and landed(ride.conditions.shove, before, ride.data.time):
                        reply = SHOVED + "\n" + reply
                        args["shove_announced"] = True
                    if restart:
                        restarts[0] = 1
                        args["restarted"] = True
                        first = rec[0]
                        first.restarted = True
                        first.call("step", args, reply)  # the first ride is over, so this saves it
                        ride.reset(ride.conditions)
                        rec[0] = Recorder(ride, recorder.out / "restart")
                        reply += "\n\n" + RESTARTED + "\n\n" + state_text(ride, full=True)
                        first.calls[-1]["reply_chars"] = len(reply)  # all of it went out, the new ride's state too
                        first.save_calls()
                        return reply
                if late:
                    reply = (f"{late} step{'s' if late > 1 else ''} passed without you (the {deadline:g} s "
                             "deadline ran out) before this one.\n") + reply
                    args["late_by_steps"] = late
            if limit:
                limit.missed = 0
                limit.answered()
            rec[0].call("step", args, reply)
            return reply

    step.__doc__ = STEP_DOC["clock" if clock else "frozen"]
    if ride.pedaling:
        step.__doc__ = step.__doc__.replace(
            "throttle: target speed for the rear-wheel motor, m/s (0 to 6). Left out, it stays the same.",
            "throttle: does nothing: this bike has no motor. Pedal with the legs.")
    if limit:
        step.__doc__ = step.__doc__.replace(
            "Advance the simulation 50 ms.",
            f"Advance the simulation 50 ms. Call it within {deadline:g} s of the last reply, or the "
            "simulation moves on without you, holding your last targets.")
    server.tool(structured_output=False)(step)
    server.recorder = lambda: rec[0]
    return server


def conditions_from(c):
    """Conditions from JSON, as in --conditions or a summary's "conditions"."""
    c = dict(c)
    if "shove" in c:
        c["shove"] = Shove(**c["shove"])
    if "waypoint" in c:
        c["waypoint"] = tuple(c["waypoint"])
    if "gates" in c:
        c["gates"] = tuple(tuple(g) for g in c["gates"])
    return Conditions(**c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="{}", help='JSON, e.g. {"backpack": 4, "shove": {"at": 3, "force": 300}}')
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="seconds Claude has to call step before the step runs anyway (with --pace 0)")
    ap.add_argument("--plan-first", action="store_true",
                    help="with --deadline: the deadline starts at the first step's reply, not the first call")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="0: the sim waits for step (Arm 1). Else seconds of wall time per 50 ms step (0.05 is real time)")
    ap.add_argument("--announce-shove", action="store_true")
    ap.add_argument("--restart-once", action="store_true")
    args = ap.parse_args()
    ride = Ride(conditions_from(json.loads(args.conditions)))
    recorder = Recorder(ride, args.out)
    server = build(ride, recorder, args.pace, args.deadline, args.plan_first,
                   announce_shove=args.announce_shove, restart_once=args.restart_once)

    def stop(*_):  # stopped before the ride ended: keep what there is
        if not server.recorder().saved:
            server.recorder().save()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    print(f"ride server on http://127.0.0.1:{args.port}/mcp, writing to {args.out}", flush=True)
    server.run("streamable-http", host="127.0.0.1", port=args.port, session_idle_timeout=None)


if __name__ == "__main__":
    main()
