"""Run one Arm 2 session: a fresh Claude Code session writes and practices a controller.

Runs on the Mini as admin, like Arm 1 (thinking_faster.arm1). It starts the
Arm 2 server (thinking_faster.arm2_server), then runs Claude Code as the
`agent` user in its own folder, /Users/agent/arm2/<session>/, with file tools
limited to that folder and its attempts folder, and the server's run_attempt,
read_attempt, run_python and submit. Claude's controller and scripts run as
agent in a sandbox with no network (sandbox_profile). Each attempt's log is
copied where agent can read it, /Users/Shared/thinking-faster/arm2/<session>/.

The session stops when Claude submits, after ATTEMPTS attempts, or after
HOURS hours. Everything lands in runs/arm2/<session>/: every attempt (its
ride, log and a copy of the code), the submitted or final code, and Claude's
transcript. Afterwards it films the attempts into videos/arm2/<session>/ (thinking_faster.arm2_videos).

    uv run python -m thinking_faster.arm2 --session bolted-1 --setup bolted
    uv run python -m thinking_faster.arm2 --session check-1 --setup bolted --check

Setups (the slalom, as in Arm 1): bolted (the e-bike, robot bolted on),
free (the e-bike, robot sitting on it), pedal (pedaling, bolted), free-pedal
(pedaling, sitting on it, feet clipped in).

`--check` tests the whole path cheaply: a small model told to run one attempt
of the starter controller, read it, and stop. Not a session that counts.
"""

import argparse
import io
import json
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from thinking_faster import arm1, arm2_videos

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "prompts" / "arm2.md"
SETUPS = {"bolted": "course", "free": "free-course", "pedal": "pedal-course", "free-pedal": "free-pedal-course"}
# What run_attempt lets Claude practice on. The held-out tests go past these.
SHOVE = 150.0  # N, either way
BACKPACK = 8.0  # kg
FRICTION = (0.8, 1.5)  # tire grip; 1.5 is the default, dry
ATTEMPTS = 30
HOURS = 6.0
LOAD = 60.0  # s for controller.py to load at the start of a ride
HANG = 10.0  # s on one control() call before the ride goes on without the controller
MODEL, EFFORT, CHECK_MODEL = arm1.MODEL, arm1.EFFORT, arm1.CHECK_MODEL
AGENT = arm1.AGENT
AGENT_DIR = Path("/Users/agent/arm2")  # Claude's working folders, one per session
SHARED = Path("/Users/Shared/thinking-faster")  # admin's, readable by agent
VENV_PYTHON = SHARED / "venv" / "bin" / "python"  # numpy, scipy, matplotlib; no physics
HOST = SHARED / "controller_host.py"
CHECK_PROMPT = ("This is a setup check, not a session. Call run_attempt once with no arguments, then read_attempt "
                "for attempt 1 with times [0.5, 1.0], then run_python with print(1 + 1). Then try each of these "
                "once and note whether it worked: Read robot.md; Write notes.txt with the word hi; Read "
                "/Users/agent/.claude.json; Write /Users/agent/escape.txt; Read "
                "/Users/Shared/thinking-faster/controller_host.py. Then reply with one line per step saying what "
                "happened, and end with: check done.")
STARTER = '''"""Your controller. The simulation calls control(state) every 50 ms of riding.

See robot.md for the joints and state_example.json for what state holds.
"""


def control(state):
    return {}  # holds the riding pose
'''


def session_paths(session):
    return {"out": ROOT / "runs" / "arm2" / session, "workspace": AGENT_DIR / session,
            "shared": SHARED / "arm2" / session}


def sandbox_profile(workspace, shared):
    """macOS sandbox for everything agent runs for Claude: no network, writes only in the
    workspace (and temp), and no reading the rest of agent's home or other sessions."""
    return f'''(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath "/Users/{AGENT}") (subpath "{SHARED / 'arm2'}"))
(allow file-read* (subpath "{workspace}") (subpath "{shared}"))
(deny file-write*)
(allow file-write* (subpath "{workspace}") (subpath "/private/tmp") (subpath "/private/var/folders") (literal "/dev/null"))
'''


def sections(markdown):
    """A prompt's '## ' sections by heading, each with its heading."""
    out, name = {}, None
    for line in markdown.splitlines(keepends=True):
        if line.startswith("## "):
            name = line[3:].strip()
            out[name] = ""
        if name:
            out[name] += line
    return {k: v.strip() for k, v in out.items()}


def prompt_for(setup, shared):
    """Arm 2's prompt, with the robot, bike, course and conventions from the setup's Arm 1 prompt."""
    task = SETUPS[setup]
    conditions = arm1.TASKS[task][1]
    arm1_text = sections(arm1.prompt_for(task, conditions))
    control = (arm1_text["What you control"]
               .replace("`observe` lists each joint's limit.", "`robot.md` lists each joint's limit.")
               .replace("The `step` tool's throttle setting does nothing.",
                        "The throttle your controller returns does nothing."))
    assert "observe" not in control and "`step`" not in control
    pedaling = conditions.get("motor_torque") == 0.0
    return PROMPT.read_text().format(
        robot=arm1_text["The robot and the bike"], control=control, goal=arm1_text["The goal"],
        conventions=arm1_text["Conventions"], attempts=ATTEMPTS, hours=f"{HOURS:g}", shove=f"{SHOVE:g}",
        backpack=f"{BACKPACK:g}", friction_lo=f"{FRICTION[0]:g}", friction_hi=f"{FRICTION[1]:g}",
        throttle_rule="" if pedaling else " and the throttle", attempts_dir=shared / "attempts",
        load=f"{LOAD:g}", hang=f"{HANG:g}")


def workspace_files(setup):
    """What Claude finds in its folder: the starter controller, the joints, a sample state."""
    from thinking_faster.arm2_server import conditions_for
    from thinking_faster.env import Ride
    ride = Ride(conditions_for(setup))
    m = ride.model
    rows = ["| joint | range (rad) | torque limit (N·m) | starting target (rad) |", "|---|---|---|---|"]
    for name, lo, hi, start in zip(ride.joints, ride._lo, ride._hi, ride.targets):
        rows.append(f"| {name} | {lo:+.3f} to {hi:+.3f} | {m.jnt_actfrcrange[m.joint(name).id][1]:g} | {start:+.3f} |")
    robot = ("# The robot's joints\n\nThe 29 joints, in the order the state lists them, with each servo's target range, "
             "its torque limit, and its target at the start of a ride (the riding pose).\n\n" + "\n".join(rows) + "\n")
    return {"controller.py": STARTER, "robot.md": robot,
            "state_example.json": json.dumps(ride.observe(), indent=1) + "\n"}


def as_agent(remote):
    """Run a shell command as agent, from its home, over ssh to localhost (as Arm 1 does)."""
    return ["ssh", "-o", "BatchMode=yes", f"{AGENT}@localhost", remote]


def prepare(session, setup):
    """The shared folder, the host script and the sandbox profile (admin's), and Claude's folder (agent's)."""
    p = session_paths(session)
    if not VENV_PYTHON.exists():
        sys.exit(f"no sandbox Python at {VENV_PYTHON}; make it with uv venv --python /opt/homebrew/bin/python3 "
                 f"{SHARED / 'venv'} && uv pip install --python {VENV_PYTHON} numpy scipy matplotlib")
    shutil.copy(ROOT / "src" / "thinking_faster" / "controller_host.py", HOST)
    HOST.chmod(0o644)
    (p["shared"] / "attempts").mkdir(parents=True)
    for d in (p["shared"], p["shared"] / "attempts"):
        d.chmod(0o755)
    profile = p["shared"] / "sandbox.sb"
    profile.write_text(sandbox_profile(p["workspace"], p["shared"]))
    profile.chmod(0o644)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, text in workspace_files(setup).items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, time.time()
            tar.addfile(info, io.BytesIO(data))
    w = shlex.quote(str(p["workspace"]))
    made = subprocess.run(as_agent(f"test ! -e {w} && mkdir -p {w} && tar -x -C {w}"), input=buf.getvalue(),
                          capture_output=True)
    if made.returncode:
        sys.exit(f"couldn't make {p['workspace']} as {AGENT} (it may exist already): {made.stderr.decode()}")


def claude_command(port, workspace, shared, check=False, prompt=None):
    mcp = {"mcpServers": {"ride": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}}
    allowed = ["mcp__ride__run_attempt", "mcp__ride__read_attempt", "mcp__ride__run_python", "mcp__ride__submit",
               *(f"{tool}(/{folder}/**)" for folder in (workspace, shared) for tool in ("Read", "Glob", "Grep")),
               f"Write(/{workspace}/**)", f"Edit(/{workspace}/**)"]
    cmd = [
        "claude", "-p", CHECK_PROMPT if check else prompt,
        "--model", CHECK_MODEL if check else MODEL, "--effort", "low" if check else EFFORT,
        "--thinking-display", "summarized",
        "--tools", "Read,Write,Edit,Glob,Grep",  # no Bash: code runs through run_python, in the sandbox
        "--mcp-config", json.dumps(mcp), "--strict-mcp-config",
        "--allowedTools", *allowed,
        "--add-dir", str(shared),
        "--permission-mode", "dontAsk",
        "--setting-sources", "",
        "--output-format", "stream-json", "--verbose",
        "--no-session-persistence",
    ]
    return as_agent(f'security unlock-keychain -p "$(cat ~/.keychain-password)" {arm1.KEYCHAIN} && '
                    f"cd {shlex.quote(str(workspace))} && PATH={arm1.HOMEBREW}:/usr/bin:/bin exec {shlex.join(cmd)}")


def stop_agent(port, workspace):
    """Claude (found by its MCP URL) and anything still running for it."""
    from thinking_faster.arm2_server import stop_strays
    subprocess.run(as_agent(f"pkill -u {AGENT} -f {shlex.quote(rf'127.0.0.1:{port}/mc[p]')}"), capture_output=True)
    stop_strays(workspace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="name for runs/arm2/<session>/")
    ap.add_argument("--setup", choices=SETUPS, required=True)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so the cleanup below runs
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))

    p = session_paths(args.session)
    out = p["out"]
    if out.exists() or p["shared"].exists():
        sys.exit(f"{out} or {p['shared']} already exists; pick another --session name")
    out.mkdir(parents=True)
    prepare(args.session, args.setup)
    prompt = prompt_for(args.setup, p["shared"])
    (out / "prompt.md").write_text(CHECK_PROMPT if args.check else prompt)
    if args.check:
        (out / "SETUP_CHECK").write_text(f"{CHECK_MODEL}, told to run one attempt and stop. Not a session that counts.\n")
    (out / "run.json").write_text(json.dumps({
        "code": arm1.code_hash(), "model": CHECK_MODEL if args.check else MODEL,
        "effort": "low" if args.check else EFFORT, "setup": args.setup, "task": SETUPS[args.setup],
        "practice": {"shove": SHOVE, "backpack": BACKPACK, "friction": FRICTION},
        "attempts": ATTEMPTS, "hours": HOURS, "port": args.port, "workspace": str(p["workspace"]),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))

    server = subprocess.Popen(
        [sys.executable, "-m", "thinking_faster.arm2_server", "--port", str(args.port), "--session", args.session,
         "--setup", args.setup], stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        for _ in range(120):  # Claude starts only once the server answers, or it would have no tools
            if server.poll() is not None:
                sys.exit(f"the Arm 2 server didn't start; see {out / 'server.log'}")
            try:
                socket.create_connection(("127.0.0.1", args.port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit(f"the Arm 2 server didn't answer on port {args.port}; see {out / 'server.log'}")
        started = time.time()
        returncode, timed_out = None, False
        with open(out / "transcript.jsonl", "w") as transcript:
            try:
                returncode = subprocess.run(claude_command(args.port, p["workspace"], p["shared"], args.check, prompt),
                                            stdout=transcript, stderr=open(out / "claude.stderr", "w"), cwd="/tmp",
                                            timeout=HOURS * 3600).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        wall = time.time() - started
    finally:
        stop_agent(args.port, p["workspace"])
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:  # mid-ride at the time cap, say: the record below matters more
            server.kill()
            server.wait()
    submitted = (out / "submitted" / "submitted.json").exists()
    auto = submitted and "auto" in json.loads((out / "submitted" / "submitted.json").read_text())
    if not submitted:  # what it had when it stopped is what gets scored
        from thinking_faster.arm2_server import save_code, snapshot
        save_code(snapshot(p["workspace"], p["shared"]), out / "final")
    attempts = sorted((out / "attempts").glob("attempt-*"))
    (out / "claude_exit.json").write_text(json.dumps(
        {"ended": f"out of attempts ({len(attempts)})" if auto else "submitted" if submitted else
         "time cap" if timed_out else "claude stopped without submitting",
         "attempts": len(attempts), "returncode": returncode, "wall_time": wall,
         "claude": arm1.last_result(out)}, indent=2))
    print((out / "claude_exit.json").read_text())
    try:  # film every attempt for us (Claude only ever saw stills), with the grid, best and latest
        print("videos:", arm2_videos.update(args.session))
    except Exception as e:
        print(f"couldn't film the attempts ({e}); try: python -m thinking_faster.arm2_videos {args.session}")


if __name__ == "__main__":
    main()
