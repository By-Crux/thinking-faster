"""The MCP server for an Arm 2 session: Claude practices a controller, then submits it.

    run_attempt   one full ride of Claude's controller.py, at 20 Hz in real time
    read_attempt  stills from a past attempt, with its summary
    run_python    a script in Claude's folder
    submit        freeze the controller as the final answer

Claude's code never runs here. The controller and the scripts run as the agent
user in the sandbox (arm2.sandbox_profile) through controller_host.py, which
trades one JSON line per step with this server. A step's answer gets 50 ms of
wall time; for every 50 ms more it takes, a step runs first with the old
targets. Every attempt is saved in runs/arm2/<session>/attempts/attempt-NN/
(the ride, as Arm 1's rides are saved, plus states.jsonl, controller.log and a
copy of the code), and its log is copied where agent can read it.

    uv run python -m thinking_faster.arm2_server --port 8780 --session bolted-1 --setup bolted
"""

import argparse
import base64
import json
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from mcp.server.mcpserver import Image, MCPServer

from thinking_faster import arm1, video
from thinking_faster.arm2 import (ATTEMPTS, BACKPACK, FRICTION, HANG, HOST, HOURS, LOAD, SETUPS, SHOVE, VENV_PYTHON,
                                  as_agent, session_paths)
from thinking_faster.env import CONTROL_DT, Ride
from thinking_faster.ride_server import Recorder, conditions_from

LOCAL_HOST = Path(__file__).with_name("controller_host.py")
CPU_LIMIT = 1800  # s of CPU for anything run for Claude, so a runaway loop dies on its own
PYTHON_TIMEOUT = 120, 600  # s: run_python's default and most
OUTPUT_CHARS = 20_000
MAX_STILLS = 12
LOG_TAIL = 2000  # chars of controller.log in a summary
LOGGED_ONLY = ("x", "y", "applied", "compute_ms")  # in states.jsonl, but not in the state the controller sees


def conditions_for(setup, shove_force=0.0, shove_at=5.0, backpack=0.0, friction=FRICTION[1]):
    c = dict(arm1.TASKS[SETUPS[setup]][1])
    c.update(shove={"at": shove_at, "force": shove_force}, backpack=backpack, friction=friction)
    return conditions_from(c)


class Sandbox:
    """Runs Python for Claude: as agent in the sandbox, or (local, for tests) as us, unsandboxed."""

    def __init__(self, workspace, shared, local=False):
        self.workspace, self.shared, self.local = Path(workspace), Path(shared), local
        self.host = str(LOCAL_HOST if local else HOST)

    def argv(self, *args):
        """Python with these arguments, then a marker that stop_strays finds it by (Claude's own
        command line names the folder too, so the folder can't be the marker)."""
        if self.local:
            return [sys.executable, "-I", *args, marker(self.workspace)]
        w = shlex.quote(str(self.workspace))
        return as_agent(f"ulimit -t {CPU_LIMIT}; cd {w} && MPLCONFIGDIR=/private/tmp/mpl-{self.workspace.name} "
                        f"exec sandbox-exec -f {shlex.quote(str(self.shared / 'sandbox.sb'))} "
                        f"{shlex.quote(str(VENV_PYTHON))} -I {shlex.join(args)} {marker(self.workspace)}")


    def stop_strays(self):
        if not self.local:
            stop_strays(self.workspace)


def marker(workspace):
    return f"tf-arm2-run:{Path(workspace).name}"


def stop_strays(workspace):
    """Whatever of Claude's is still running for this session (a controller that hung, a script that timed out)."""
    subprocess.run(as_agent(f"pkill -u agent -f {shlex.quote(marker(workspace) + '$')}"), capture_output=True)


def snapshot(workspace, shared, local=False):
    """The code in Claude's folder now, as {path: text}."""
    box = Sandbox(workspace, shared, local)
    done = subprocess.run(box.argv(box.host, str(workspace), "--snapshot"), capture_output=True, text=True,
                          cwd=workspace if local else None, timeout=60)
    return json.loads(done.stdout) if done.returncode == 0 else {"SNAPSHOT_FAILED": done.stderr[-2000:]}


def save_code(files, folder):
    """Write a snapshot ({path: base64}, from controller_host) into folder."""
    folder = Path(folder)
    for name, data in files.items():
        path = (folder / name).resolve()
        if folder.resolve() in path.parents:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(data))


class Pipe:
    """A child process we trade JSON lines with, with a timeout on each answer."""

    def __init__(self, argv, log, cwd=None):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "wb"),
                                     cwd=cwd)
        self.buf = b""

    def send(self, msg):
        """False if the process is gone."""
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            self.proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def receive(self, timeout):
        """The next message, or None if none came in `timeout` s or the process ended."""
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.proc.stdout], [], [], left)[0]:
                return None
            chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except ValueError:
            msg = None
        if not isinstance(msg, dict):
            return {"error": f"the controller's process sent something that isn't the protocol: {line[:200]!r}"}
        return msg

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def describe_conditions(c):
    s = c.shove
    shove = (f"a {abs(s.force):g} N shove to the {'right' if s.force > 0 else 'left'} at {s.at:g} s"
             if s.force else "no shove")
    return f"{shove}, {'a %g kg backpack' % c.backpack if c.backpack else 'no backpack'}, tire grip {c.friction:g}"


def result_line(ride):
    o, t = ride.outcome, ride.data.time
    if o.reached:
        return f"FINISHED in {t:.2f} s"
    if o.fallen:
        return f"FELL at {t:.2f} s" + (" (came off the bike)" if o.off_bike else "")
    return f"OUT OF TIME at {t:.2f} s" if o.timed_out else f"STOPPED at {t:.2f} s"


def timeline(rows):
    """What happened when: gates, posts, and (free robot) seat, feet and grips coming and going."""
    events, last = [], rows[0]
    for r in rows[1:]:
        t = f"{r['time']:6.2f} s"
        if r["gates_passed"] > last["gates_passed"]:
            events.append(f"{t}  passed {'gate %d' % r['gates_passed'] if r['gates_passed'] <= r['gates_total'] else 'the finish'}")
        for post in sorted(set(r["touching"]) - set(last["touching"])):
            events.append(f"{t}  hit the {post}")
        if "seated" in r and r["seated"] != last["seated"]:
            events.append(f"{t}  {'back on' if r['seated'] else 'off'} the saddle")
        for key, what in (("feet_clipped", "foot clipped in"), ("feet_on_pedals", "foot on its pedal"),
                          ("grips", "hand holding its grip")):
            for side in r.get(key, {}):
                if r[key][side] != last[key][side]:
                    events.append(f"{t}  {side} {what}: {'yes' if r[key][side] else 'NO'}")
        if r["applied"] == "held" and last["applied"] != "held":
            events.append(f"{t}  controller stopped; the joints hold their last targets from here")
        last = r
    return events


def ride_controller(box, conditions, out):
    """Load the controller in box's folder and ride it once under `conditions`, its prints going to
    out/controller.log. Returns {"load_error": why}, or the ride: files (the code it ran), ride,
    rows (states.jsonl), computes (ms per answer), error (the controller's) and late (steps)."""
    box.stop_strays()
    pipe = Pipe(box.argv(box.host, str(box.workspace)), out / "controller.log", cwd=box.workspace if box.local else None)
    hello = pipe.receive(LOAD)
    if not hello or "error" in hello:
        pipe.close()
        box.stop_strays()
        return {"load_error": hello["error"] if hello else f"controller.py didn't load within {LOAD:g} s"}
    ride = Ride(conditions)
    rows, computes = [], []

    def record(applied, compute_ms=None):
        e = ride.log[-1]
        rows.append({**ride.observe(), "x": round(e["x"], 4), "y": round(e["y"], 4), "applied": applied,
                     "compute_ms": compute_ms})

    record("start")
    try:
        error, late = _ride_to_end(ride, pipe, rows, computes, record)
    except Exception as e:  # ours, not the controller's: keep what there is
        error = f"the ride stopped early on an error in the harness: {e!r}"
        late = sum(r["applied"] == "late" for r in rows)
    finally:
        pipe.close()
        box.stop_strays()
    return {"files": hello["files"], "ride": ride, "rows": rows, "computes": computes, "error": error, "late": late}


def _ride_to_end(ride, pipe, rows, computes, record):
    """Ride to the end. The controller answers each step; for every 50 ms an answer takes, a step
    runs first on the old targets. Once the controller fails, the joints hold their targets.
    Returns (the controller's error or None, late steps)."""
    error, late = None, 0
    while not ride.outcome.done:
        if error:
            ride.step()
            record("held")
            continue
        t0 = time.perf_counter()
        sent = pipe.send({k: v for k, v in rows[-1].items() if k not in LOGGED_ONLY})
        reply = pipe.receive(HANG) if sent else None
        took = time.perf_counter() - t0
        if reply is None or "error" in reply:
            error = reply["error"] if reply else (
                f"control() took more than {HANG:g} s at t={ride.data.time:.2f} s, so the ride went on without it"
                if pipe.proc.poll() is None else f"the controller process ended at t={ride.data.time:.2f} s")
            continue
        targets, throttle = reply.get("targets"), reply.get("throttle")
        number = lambda v: isinstance(v, (int, float)) and np.isfinite(v)
        if not isinstance(targets, dict):
            error = (f"control() at t={ride.data.time:.2f} s returned targets as {type(targets).__name__}, "
                     "not a dict of joint names to angles, so the ride went on without it")
            continue
        unknown = [j for j in targets if j not in ride.joints]
        bad = [j for j, v in targets.items() if j in ride.joints and not number(v)]
        if unknown or bad or (throttle is not None and not number(throttle)):
            error = (f"control() at t={ride.data.time:.2f} s returned " +
                     (f"unknown joints {unknown}" if unknown else f"a non-number target for {bad}" if bad
                      else f"throttle {throttle!r}") + ", so the ride went on without it")
            continue
        computes.append(took * 1000)
        for _ in range(int(took / CONTROL_DT)):  # steps that ran while control() was still thinking
            if ride.outcome.done:
                break
            ride.step()
            late += 1
            record("late")
        if ride.outcome.done:
            break
        ride.step(targets or None, throttle)
        record("controller", round(took * 1000, 2))
    return error, late


def save_ride(out, done, n=None):
    """The ride as Arm 1's are saved (thinking_faster.video films it), plus states.jsonl and the
    controller's record in summary.json["attempt"]. Returns the summary."""
    ride, computes = done["ride"], done["computes"]
    Recorder(ride, out).save()
    (out / "states.jsonl").write_text("".join(json.dumps(r) + "\n" for r in done["rows"]))
    summary = json.loads((out / "summary.json").read_text())
    summary["attempt"] = {"n": n, "result": result_line(ride), "late_steps": done["late"], "error": done["error"],
                          "compute_ms": {"median": float(np.median(computes)) if computes else None,
                                         "max": max(computes) if computes else None}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


class Session:
    def __init__(self, session, setup, local=False, paths=None):
        p = paths or session_paths(session)
        self.out, self.workspace, self.shared = Path(p["out"]), Path(p["workspace"]), Path(p["shared"])
        self.setup, self.local = setup, local
        self.box = Sandbox(self.workspace, self.shared, local)
        self.attempts = len(list((self.out / "attempts").glob("attempt-*")))
        self.pythons = 0
        self.started = time.time()
        self.lock = threading.Lock()

    @property
    def submitted(self):
        return (self.out / "submitted").exists()

    def left(self):
        hours = max(0.0, HOURS - (time.time() - self.started) / 3600)
        return f"{ATTEMPTS - self.attempts} of {ATTEMPTS} attempts and {hours:.1f} h left"

    def stop_strays(self):
        self.box.stop_strays()

    def attempt_dir(self, n):
        return self.out / "attempts" / f"attempt-{n:02d}"

    def run_attempt(self, shove_force=0.0, shove_at=5.0, backpack=0.0, friction=FRICTION[1]):
        if self.submitted:
            return "You've submitted. The session is over."
        if self.attempts >= ATTEMPTS:
            return f"You've used all {ATTEMPTS} attempts. The session is over."
        bad = [msg for ok, msg in (
            (abs(shove_force) <= SHOVE, f"shove_force must be within ±{SHOVE:g} N"),
            (shove_at >= 0, "shove_at must be 0 or more"),
            (0 <= backpack <= BACKPACK, f"backpack must be 0 to {BACKPACK:g} kg"),
            (FRICTION[0] <= friction <= FRICTION[1], f"friction must be {FRICTION[0]:g} to {FRICTION[1]:g}"))
            if not ok]
        if bad:
            return "Not run: " + "; ".join(bad) + ". It didn't use an attempt."
        n = self.attempts + 1
        out = self.attempt_dir(n)
        shutil.rmtree(out, ignore_errors=True)  # left by a run that never started
        out.mkdir(parents=True)
        done = ride_controller(self.box, conditions_for(self.setup, shove_force, shove_at, backpack, friction), out)
        if "load_error" in done:
            shutil.rmtree(out)
            return f"Not run: {done['load_error']}\nIt didn't use an attempt."
        self.attempts = n
        save_code(done["files"], out / "code")
        return self._finish_attempt(out, n, done)

    def _finish_attempt(self, out, n, done):
        summary = save_ride(out, done, n)
        ride, rows = done["ride"], done["rows"]
        log = (out / "controller.log").read_text(errors="replace")
        readable = self.shared / "attempts" / out.name
        readable.mkdir(exist_ok=True)
        for name in ("summary.json", "states.jsonl", "controller.log"):
            shutil.copy(out / name, readable / name)
        for f in readable.glob("*"):
            f.chmod(0o644)
        readable.chmod(0o755)
        text = self.describe(n, ride.conditions, summary, rows, log)
        if n >= ATTEMPTS:  # the last attempt's code is the answer: edits after it would be untested
            save_code(done["files"], self.out / "submitted" / "code")
            (self.out / "submitted" / "submitted.json").write_text(json.dumps(
                {"after_attempts": n, "wall_time": time.time() - self.started,
                 "auto": f"out of attempts: the code attempt {n} ran"}, indent=2))
            text += ("\n\nThat was your last attempt. The code it ran is your answer, and the session is over. "
                     "Write a few sentences on what you tried and what you learned, then stop.")
        return text

    def describe(self, n, conditions, summary, rows, log):
        a = summary["attempt"]
        c = a["compute_ms"]
        lines = [f"attempt {n}: {a['result']}", f"conditions: {describe_conditions(conditions)}",
                 f"gates passed: {summary['gates_passed']} of {len(conditions.gates)}; "
                 f"hit a post: {'yes' if summary['outcome']['hit_post'] else 'no'}; "
                 f"most lean: {summary['max_lean']:.2f} rad",
                 (f"controller: {len([r for r in rows if r['applied'] == 'controller'])} steps answered, "
                  f"control() took {c['median']:.2f} ms median, {c['max']:.2f} ms most; {a['late_steps']} late steps"
                  if c["median"] is not None else "controller: no steps answered")]
        if a["error"]:
            lines += ["", "controller error:", a["error"].rstrip()]
        events = timeline(rows)
        lines += ["", "what happened:", *(events or ["(nothing to report before the end)"])]
        if log.strip():
            lines += ["", f"controller.log (last {LOG_TAIL} characters):" if len(log) > LOG_TAIL else "controller.log:",
                      log[-LOG_TAIL:].rstrip()]
        lines += ["", f"log: {self.shared / 'attempts' / f'attempt-{n:02d}'}/", self.left()]
        return "\n".join(lines)

    def read_attempt(self, attempt, times=None, view="chase"):
        out = self.attempt_dir(attempt)
        if not (out / "summary.json").exists():
            return [f"No attempt {attempt}. You've run {self.attempts}."]
        if view not in ("chase", "pov"):
            return ['view must be "chase" (from behind the bike) or "pov" (the robot\'s eyes)']
        summary = json.loads((out / "summary.json").read_text())
        end = summary["sim_time"]
        times = list(times) if times else [round(end * k / 5, 2) for k in range(6)]
        if len(times) > MAX_STILLS:
            return [f"At most {MAX_STILLS} times at once."]
        rows = [json.loads(line) for line in (out / "states.jsonl").read_text().splitlines()]
        text = self.describe(attempt, conditions_from(summary["conditions"]), summary, rows,
                             (out / "controller.log").read_text(errors="replace"))
        shots = video.stills(out, times, view)
        return [text + f"\n\nframes ({view}) at " + ", ".join(f"{t:g} s" for t in sorted(times)) + ":",
                *(Image(data=png, format="png") for png in shots)]

    def run_python(self, code, timeout_s=PYTHON_TIMEOUT[0]):
        if self.submitted:
            return "You've submitted. The session is over."
        timeout_s = max(1, min(int(timeout_s), PYTHON_TIMEOUT[1]))
        self.pythons += 1
        folder = self.out / "python"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{self.pythons:03d}.py").write_text(code)
        try:
            done = subprocess.run(self.box.argv("-"), input=code.encode(), capture_output=True, timeout=timeout_s,
                                  cwd=self.workspace if self.local else None)
            output = (done.stdout + done.stderr).decode(errors="replace")
            status = f"exit code {done.returncode}"
        except subprocess.TimeoutExpired as e:
            output = (e.stdout or b"").decode(errors="replace") + (e.stderr or b"").decode(errors="replace")
            status = f"stopped after {timeout_s} s"
            self.stop_strays()
        (folder / f"{self.pythons:03d}.out").write_text(f"{status}\n{output}")
        if len(output) > OUTPUT_CHARS:
            output = output[:OUTPUT_CHARS // 4] + f"\n... ({len(output) - OUTPUT_CHARS} characters cut) ...\n" + \
                     output[-OUTPUT_CHARS * 3 // 4:]
        return f"{status}\n{output}"

    def submit(self):
        if self.submitted:
            return "You've already submitted."
        files = snapshot(self.workspace, self.shared, self.local)
        if "controller.py" not in files:
            return "There's no controller.py in your folder to submit."
        save_code(files, self.out / "submitted" / "code")
        (self.out / "submitted" / "submitted.json").write_text(json.dumps(
            {"after_attempts": self.attempts, "wall_time": time.time() - self.started}, indent=2))
        return (f"Submitted after {self.attempts} attempts: {', '.join(sorted(files))}. The session is over. "
                "Write a few sentences on what you tried and what you learned, then stop.")


def build(session):
    server = MCPServer("ride", instructions=(
        "Arm 2: practice a bike-riding controller (controller.py in your folder) and submit it. "
        "Signs: lean, steer and bearing are positive to the right. Angles in rad."))

    def run_attempt(shove_force: float = 0.0, shove_at: float = 5.0, backpack: float = 0.0,
                    friction: float = FRICTION[1]) -> str:
        with session.lock:
            return session.run_attempt(shove_force, shove_at, backpack, friction)

    run_attempt.__doc__ = f"""Run your current controller.py for one full ride, in real time at 20 Hz, and return what happened.

        shove_force: N, a 0.1 s sideways push on the torso, positive to the right (at most {SHOVE:g} either way).
        shove_at: s into the ride the shove comes.
        backpack: kg on the robot's back (0 to {BACKPACK:g}).
        friction: tire grip ({FRICTION[0]:g} to {FRICTION[1]:g}; {FRICTION[1]:g} is normal).
        Uses one attempt, unless controller.py fails to load.
        """
    server.tool(structured_output=False)(run_attempt)

    @server.tool(structured_output=False)
    def read_attempt(attempt: int, times: list[float] | None = None, view: str = "chase") -> list:
        """A past attempt's summary and still frames at the given times (s into the ride; default: six,
        evenly from start to end; at most 12). view: "chase" (from behind the bike) or "pov" (the robot's eyes)."""
        with session.lock:
            return session.read_attempt(attempt, times, view)

    @server.tool(structured_output=False)
    def run_python(code: str, timeout_s: int = PYTHON_TIMEOUT[0]) -> str:
        """Run a Python script in your folder, with the controller's Python (numpy, scipy, matplotlib; no
        network), and return what it printed. timeout_s: at most 600."""
        with session.lock:
            return session.run_python(code, timeout_s)

    @server.tool(structured_output=False)
    def submit() -> str:
        """Freeze your current controller.py, and the files beside it, as your final answer. Ends the session."""
        with session.lock:
            return session.submit()

    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--session", required=True)
    ap.add_argument("--setup", choices=SETUPS, required=True)
    args = ap.parse_args()
    session = Session(args.session, args.setup)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"Arm 2 server on http://127.0.0.1:{args.port}/mcp for {session.out}", flush=True)
    build(session).run("streamable-http", host="127.0.0.1", port=args.port, session_idle_timeout=None)


if __name__ == "__main__":
    main()
