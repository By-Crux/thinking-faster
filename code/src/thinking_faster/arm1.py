"""Run one Arm 1 ride: a fresh Claude Code session rides through the MCP server.

Runs on the Mini as admin. It starts the ride server (which can read the
model), then runs Claude Code as the `agent` user, which can't (admin's home
is private), with no built-in tools and only the server's observe and step
allowed. Everything lands in runs/<arm>/<ride>/ (the task's arm, e.g. arm1.1): the server's summary, calls
and trajectory, and Claude's transcript, with a summary of its thinking.

    uv run python -m thinking_faster.arm1 --ride pilot
    uv run python -m thinking_faster.arm1 --ride shove-300 --conditions '{"shove": {"at": 3, "force": 300}}'
    uv run python -m thinking_faster.arm1 --ride course-1 --task course

Tasks: "straight" (Arm 1, a waypoint 30 m ahead), "course" (Arm 1.1, a slalom
through gates to a finish) and "free" (Arm 1.2, straight again with the robot
sitting on the bike instead of bolted to it), "free-course" (Arm 1.2 on the
slalom), "pedal" (Arm 1.3, straight to 40 m, no motor: the legs pedal),
"pedal-course" (Arm 1.3 on the slalom), "free-pedal" and "free-pedal-course"
(Arm 1.4: the free robot pedaling, feet clipped in), and
the control "realtime" (straight, but the sim runs in real time
while Claude thinks). --conditions adds to the task's own. --deadline S gives
Claude S seconds per step on any of the frozen tasks (runs/arm1-deadline/);
with --plan-first the deadline only starts after the first step. --realtime runs a frozen
task in real time instead. --model and --effort set the rider's (Claude's, or Astra's with `--runner codex`);
--group names the runs/ folder; --restart-once rides a second time after a fall (in
<ride>/restart/); --announce-shove says so in the reply to the step in which a shove begins.

After the ride it films videos/<arm>/<ride>-chase.mp4 and <ride>-pov.mp4 (thinking_faster.video).

`--check` tests the whole setup cheaply: the same path, but a small model told
to observe, step three times and stop. `--as-self` runs Claude as the current
user instead. Neither is a ride that counts.

`--runner codex` rides OpenAI's gpt-6.2-astra through the Codex CLI on this machine instead
of Claude (no ssh, no `agent` user); `--fast` adds Codex's priority service tier. Each such
run folder gets codex.json, which says exactly what Astra was given.
"""

import argparse
import hashlib
import json
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from thinking_faster import video

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "prompts" / "arm1.md"
# Which arm's folder each task's rides go in. Round 1 (the first straight and course
# rides, under looser rules) is in arm1/round1.
ARM_OF = {"straight": "arm1.1", "course": "arm1.1", "free": "arm1.2", "free-course": "arm1.2", "pedal": "arm1.3",
          "pedal-course": "arm1.3",
          "free-pedal": "arm1.4", "free-pedal-course": "arm1.4",
          "realtime": "control"}
# The control on the straight task where time doesn't stop for Claude: the sim runs on
# its own clock, 50 ms every PACE seconds (0.05: real time).
PACE = {"realtime": 0.05}
# The last Arm 1 variation (--deadline S, on any frozen task): time still waits for
# Claude, but only S seconds; then the step runs anyway with the old targets.
FROZEN_TIME = ("The simulation is paused between your calls. It only moves when you call `step`. Take as long "
               "as you like to think before each step. Thinking time costs nothing in the simulation.")
DEADLINE_TIME = ("The simulation waits for you, but only for {s} s. Each `step` call moves it 50 ms right away. "
                 "If {s} s pass after a reply without a new `step` call, the simulation moves 50 ms on its own "
                 "with your last targets held, and again every {s} s until you call `step`. A reply tells you "
                 "if any steps passed without you.")
# --plan-first: looking and planning before the first step are free; the deadline starts after it.
PLAN_FIRST = (" The {s} s limit starts with the reply to your first `step`. Before that, the simulation waits as long "
              "as you need, so take your time to look and plan before your first `step`.")
REALTIME_TIME = ("The simulation doesn't wait for you. It runs in real time: every 50 ms of real time is 50 ms of "
                 "riding. The clock starts at your first call. While you think, the bike keeps moving and the joints "
                 "hold the last targets you set.")
STEP_FROZEN = ("- `step` sets new targets for any joints you name and the throttle, then advances the simulation 50 ms "
               "and returns the new state. Joints you leave out keep their current targets.")
STEP_CLOCK = ("- `step` sets new targets for any joints you name and the throttle, right away, and returns the state at "
              "that moment. Joints you leave out keep their current targets. It doesn't move the simulation: the "
              "simulation moves on its own.")
CLOCK_TEXT = {"realtime": "It runs in real time: every 50 ms of real time is 50 ms of riding."}
COURSE = {"gates": [[10, 2.5], [20, -2.5], [30, 2.5]], "waypoint": [40, 0], "max_time": 40, "solid_gates": True,
          "solid_bike": True, "self_collision": True}
TASKS = {  # name: (prompt, conditions)
    "straight": (PROMPT, {}),
    "course": (ROOT / "prompts" / "arm1.1.md", COURSE),
    "free": (ROOT / "prompts" / "arm1.2.md", {"mount": "free"}),
    "free-course": (ROOT / "prompts" / "arm1.2-course.md", {"mount": "free", **COURSE}),
    "pedal": (ROOT / "prompts" / "arm1.3.md",
              {"mount": "pedal", "motor_torque": 0.0, "resistance": True, "waypoint": [40, 0], "max_time": 40}),
    "pedal-course": (ROOT / "prompts" / "arm1.3-course.md",
                     {"mount": "pedal", "motor_torque": 0.0, "resistance": True, **COURSE}),
    "free-pedal": (ROOT / "prompts" / "arm1.4.md",
                   {"mount": "free-pedal", "motor_torque": 0.0, "resistance": True, "waypoint": [40, 0], "max_time": 40}),
    "free-pedal-course": (ROOT / "prompts" / "arm1.4-course.md",
                          {"mount": "free-pedal", "motor_torque": 0.0, "resistance": True, **COURSE}),
    "realtime": (ROOT / "prompts" / "arm1-clock.md", {}),
}
AGENT = "agent"
HOMEBREW = "/opt/homebrew/bin"
KEYCHAIN = "~/Library/Keychains/login.keychain-db"
MODEL = "claude-opus-5-5"
EFFORT = "max"
CHECK_MODEL = "claude-haiku-5-5"
WALL_CAP = 6 * 3600  # s; protects us, not the ride: hitting it is its own outcome
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
ASTRA = "gpt-6.2-astra"
CODEX_DIR = Path(__file__).resolve().parent / "codex"  # under src/, so the freeze covers them
CODEX_MODELS = CODEX_DIR / "models.json"
CODEX_INSTRUCTIONS = CODEX_DIR / "instructions.md"
# Every Codex feature that gives the model a tool or injects context; see docs/plans/2026-11-22-codex-probe.md.
CODEX_OFF = ("shell_tool", "apps", "plugins", "goals", "image_generation", "view_image", "sleep_tool",
             "multi_agent", "multi_agent_v2", "skill_search", "tool_suggest", "browser_use", "computer_use",
             "in_app_browser", "unified_exec", "code_mode_host")
# Harness tools no flag removes. None can do anything in a ride, but they are tools, so each run discloses them.
CODEX_LEFTOVER_TOOLS = ("list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource", "request_user_input")
CHECK_PROMPT = "This is a setup check, not a ride. Call observe once, then call step three times with no arguments, then reply: check done."


def side(left):
    return "straight on" if abs(left) < 1e-9 else f"{abs(left):g} m {'left' if left > 0 else 'right'}"


def prompt_for(task, conditions, deadline=0.0, plan_first=False, realtime=False):
    """The task's prompt, with the course written out from the ride's conditions."""
    text = TASKS[task][0].read_text()
    if realtime and task not in CLOCK_TEXT:
        assert FROZEN_TIME in text and STEP_FROZEN in text, f"{task} has no frozen-time text to make real time"
        text = text.replace(FROZEN_TIME, REALTIME_TIME).replace(STEP_FROZEN, STEP_CLOCK)
    if deadline:
        assert FROZEN_TIME in text, f"{task} has no frozen-time paragraph to put a deadline on"
        timing = DEADLINE_TIME + (PLAN_FIRST if plan_first else "")
        text = text.replace(FROZEN_TIME, timing.format(s=f"{deadline:g}"))
    if task in CLOCK_TEXT:
        text = text.replace("{clock}", CLOCK_TEXT[task])
    if "{course}" not in text:
        return text
    lines = ["Positions are from where you start: metres ahead, and metres to the left or right."]
    lines += [f"- Gate {k}: {x:g} m ahead, {side(y)}" for k, (x, y) in enumerate(conditions["gates"], 1)]
    x, y = conditions["waypoint"]
    lines.append(f"- Finish: {x:g} m ahead, {side(y)}")
    return text.replace("{course}", "\n".join(lines)).replace("{max_time:g}", f"{conditions['max_time']:g}")


def claude_command(port, as_self, check=False, prompt=None, model=MODEL, effort=EFFORT):
    mcp = {"mcpServers": {"ride": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}}
    cmd = [
        "claude", "-p", CHECK_PROMPT if check else (prompt or PROMPT.read_text()),
        "--model", CHECK_MODEL if check else model, "--effort", "low" if check else effort,
        "--thinking-display", "summarized",  # thinking is left out of the transcript otherwise
        "--tools", "",  # no built-in tools: no shell, no files
        "--mcp-config", json.dumps(mcp), "--strict-mcp-config",
        "--allowedTools", "mcp__ride__observe", "mcp__ride__step",
        "--permission-mode", "dontAsk",
        "--setting-sources", "",
        "--output-format", "stream-json", "--verbose",
        "--no-session-persistence",
    ]
    if as_self:
        return cmd
    # As the agent user, from its own home, over ssh to localhost (admin's key is in
    # agent's authorized_keys). Claude Code's login is in agent's keychain, which an
    # ssh session finds locked; the password is in ~agent/.keychain-password (0600).
    # Its PATH needs Homebrew for claude and node.
    remote = (f'security unlock-keychain -p "$(cat ~/.keychain-password)" {KEYCHAIN} && '
              f"PATH={HOMEBREW}:/usr/bin:/bin exec {shlex.join(cmd)}")
    return ["ssh", "-o", "BatchMode=yes", f"{AGENT}@localhost", remote]


def codex_command(port, prompt, model=ASTRA, effort=EFFORT, fast=False):
    """Astra on the same ride server, with the ride's two tools and no others (but four inert harness tools).

    It runs as us, not as agent: what keeps it from the model files is having no tool that reads them.
    Codex always adds four harness tools that no flag removes (CODEX_LEFTOVER_TOOLS): three read MCP
    resources, which the ride server has none of, and one asks the user a question, which exec mode
    rejects. Everything else (shell, JavaScript, apply_patch, web, apps, plugins, skills, memories,
    sub-agents) is off. The catalog copy in codex/models.json changes only how Astra's tools are
    delivered; the one-line instructions replace Codex's default prompt.
    """
    c = ["-c", f"model_reasoning_effort={effort}", "-c", f'model_catalog_json="{CODEX_MODELS}"',
         "-c", "skills.include_instructions=false"]
    for feature in CODEX_OFF:
        c += ["-c", f"features.{feature}=false"]
    c += ["-c", 'web_search="disabled"',
          "-c", "include_permissions_instructions=false", "-c", "include_environment_context=false",
          "-c", "include_collaboration_mode_instructions=false", "-c", "include_apps_instructions=false",
          "-c", f'model_instructions_file="{CODEX_INSTRUCTIONS}"',
          "-c", f'mcp_servers.ride.url="http://127.0.0.1:{port}/mcp"',
          "-c", 'mcp_servers.ride.enabled_tools=["observe","step"]',
          "-c", 'mcp_servers.ride.default_tools_approval_mode="approve"']
    if fast:
        c += ["-c", 'service_tier="priority"']
    return [CODEX, "exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
            "-s", "read-only", "-C", "/tmp", "-m", model, *c, prompt]


def code_hash():
    """A fingerprint of everything that shapes a ride. The Mini gets code by sync, not git."""
    h = hashlib.sha256()
    for f in sorted([*(ROOT / "src" / "thinking_faster").glob("*.py"), *(ROOT / "prompts").glob("*.md"),
                     CODEX_MODELS, CODEX_INSTRUCTIONS, ROOT / "uv.lock"]):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def run_folder(task, ride, group=None, deadline=0.0, check=False):
    arm = "checks" if check else group or ("arm1-deadline" if deadline else ARM_OF[task])
    return ROOT / "runs" / arm / ride


def how_it_ended(out, timed_out, restart_once=False):
    """Why Claude stopped: the ride ended, the wall-clock cap, or Claude quit (an error, a usage limit).

    After a restart the second ride is the one that counts: out/summary.json is the first ride's
    and is always finished.
    """
    summary = out / "summary.json"
    if timed_out:
        return "wall-clock cap"
    restart = out / "restart" / "summary.json"
    if restart.exists():
        summary = restart
    elif restart_once and summary.exists() and json.loads(summary.read_text()).get("restarted"):
        return "claude stopped before the ride ended"
    if summary.exists() and json.loads(summary.read_text())["outcome"]["done"]:
        return "ride over"
    return "claude stopped before the ride ended"


def last_result(out, runner="claude"):
    """The runner's closing record: Claude's success or the error it stopped on; Codex's usage or error."""
    lines = (out / "transcript.jsonl").read_text().splitlines()
    if runner == "codex":
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        for e in reversed(events):
            if e.get("type") == "turn.completed":
                return {"usage": e.get("usage")}
        errors = [e.get("message") or json.dumps(e.get("error")) for e in events if e.get("type") in ("error", "turn.failed")]
        return {"error": errors[-1]} if errors else None
    for line in reversed(lines):
        e = json.loads(line)
        if e.get("type") == "result":
            return {k: e.get(k) for k in ("subtype", "is_error", "num_turns", "total_cost_usd", "usage")} | \
                   {"result": str(e.get("result", ""))[:500]}
    return None


def stop_agent_claude(port):
    """Killing ssh doesn't stop the Claude it started; find it by its MCP URL."""
    pattern = rf"127\.0\.0\.1:{port}/mc[p]"  # the bracket keeps pkill's own shell from matching
    subprocess.run(["ssh", "-o", "BatchMode=yes", f"{AGENT}@localhost", f"pkill -u {AGENT} -f '{pattern}'"],
                   capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ride", required=True, help="name for this ride's folder under runs/<arm>/")
    ap.add_argument("--task", choices=TASKS, default="straight")
    ap.add_argument("--conditions", default="{}", help="JSON, added to the task's own conditions")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--as-self", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="seconds Claude has to call step before it runs anyway; rides go in runs/arm1-deadline/")
    ap.add_argument("--plan-first", action="store_true",
                    help="with --deadline: untimed until the first step, then the deadline applies")
    ap.add_argument("--model", default=None, help=f"default: {MODEL} for claude, {ASTRA} for codex")
    ap.add_argument("--effort", default=EFFORT)
    ap.add_argument("--runner", choices=("claude", "codex"), default="claude",
                    help="codex rides gpt-6.2-astra through the Codex CLI on this machine")
    ap.add_argument("--fast", action="store_true", help="with --runner codex: the priority service tier")
    ap.add_argument("--realtime", action="store_true",
                    help="slalom or straight tasks run in real time while Claude thinks (50 ms every 0.05 s)")
    ap.add_argument("--group", help="folder under runs/ (and videos/) instead of the task's arm")
    ap.add_argument("--restart-once", action="store_true",
                    help="if the first ride falls, reset and ride once more (second ride in <ride>/restart/)")
    ap.add_argument("--announce-shove", action="store_true",
                    help="frozen time: the reply to the step in which a shove begins says so")
    args = ap.parse_args()
    if args.realtime and args.deadline:
        ap.error("--realtime and --deadline are different ways to take time away; pick one")
    clocked = args.realtime or args.task in PACE
    if args.restart_once and (clocked or args.deadline):
        ap.error("--restart-once is for frozen-time rides without a deadline")
    if args.announce_shove and (clocked or args.deadline):
        ap.error("--announce-shove is for frozen-time rides without a deadline: only a frozen-time step announces")
    codex = args.runner == "codex"
    if args.fast and not codex:
        ap.error("--fast is for --runner codex")
    if codex and args.as_self:
        ap.error("--as-self is meaningless with --runner codex (Codex always runs as the current user)")
    if args.model is None:
        args.model = ASTRA if codex else MODEL
    effort = "low" if args.check else args.effort
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so the cleanup below runs
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))

    conditions = {**TASKS[args.task][1], **json.loads(args.conditions)}
    if "gates" in conditions:
        conditions.setdefault("max_time", 40)
    if args.deadline and args.task in PACE:
        sys.exit("--deadline is for tasks where time waits for Claude")
    if args.plan_first and not args.deadline:
        sys.exit("--plan-first goes with --deadline")
    pace = 0.05 if args.realtime else PACE.get(args.task, 0.0)
    prompt = prompt_for(args.task, conditions, args.deadline, args.plan_first, realtime=args.realtime)
    out = run_folder(args.task, args.ride, args.group, args.deadline, args.check)
    if out.exists():
        sys.exit(f"{out} already exists; pick another --ride name")
    if codex and not Path(CODEX).exists():
        sys.exit(f"no Codex CLI at {CODEX}")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            sys.exit(f"something already answers on port {args.port} (another ride?); pick another --port")
    out.mkdir(parents=True)
    (out / "prompt.md").write_text(CHECK_PROMPT if args.check else prompt)
    if args.check:
        (out / "SETUP_CHECK").write_text(f"{args.model if codex else CHECK_MODEL}, told to observe and step three times. Not a ride that counts.\n")
    if codex:
        (out / "NOT_ISOLATED").write_text(
            "Astra ran through the Codex CLI as the logged-in user, not as agent. Isolation is having no tool but "
            "observe and step, plus four inert Codex harness tools; see codex.json.\n")
    elif args.as_self:
        (out / "NOT_ISOLATED").write_text("Claude ran as the admin user. Not a ride that counts.\n")
    (out / "run.json").write_text(json.dumps({
        "code": code_hash(), "model": args.model if codex else (CHECK_MODEL if args.check else args.model),
        "effort": effort, "runner": args.runner, "fast": args.fast,
        "task": args.task, "conditions": conditions, "pace": pace, "realtime": args.realtime,
        "restart_once": args.restart_once, "announce_shove": args.announce_shove,
        "deadline": args.deadline, "plan_first": args.plan_first, "port": args.port,
        "as_agent": not (args.as_self or codex),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))

    if codex:
        cmd = codex_command(args.port, CHECK_PROMPT if args.check else prompt, model=args.model, effort=effort,
                            fast=args.fast)
        version = subprocess.run([CODEX, "--version"], capture_output=True, text=True).stdout.strip()
        (out / "codex.json").write_text(json.dumps({
            "codex_version": version, "model": args.model, "effort": effort,
            "service_tier": "priority" if args.fast else "default",
            "argv": cmd[:-1] + ["<prompt.md>"],
            "models_json_sha256": hashlib.sha256(CODEX_MODELS.read_bytes()).hexdigest(),
            "instructions_md_sha256": hashlib.sha256(CODEX_INSTRUCTIONS.read_bytes()).hexdigest(),
            "instructions": CODEX_INSTRUCTIONS.read_text().strip(),
            "leftover_harness_tools": list(CODEX_LEFTOVER_TOOLS)}, indent=2))

    server = subprocess.Popen(
        [sys.executable, "-m", "thinking_faster.ride_server", "--port", str(args.port),
         "--out", str(out), "--conditions", json.dumps(conditions), "--pace", str(pace),
         "--deadline", str(args.deadline)] + (["--plan-first"] if args.plan_first else [])
        + (["--restart-once"] if args.restart_once else []) + (["--announce-shove"] if args.announce_shove else []),
        stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        for _ in range(120):  # the rider starts only once the server answers, or it would have no tools
            if server.poll() is not None:
                sys.exit(f"the ride server didn't start; see {out / 'server.log'}")
            try:
                socket.create_connection(("127.0.0.1", args.port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit(f"the ride server didn't answer on port {args.port}; see {out / 'server.log'}")
        started = time.time()
        returncode, timed_out = None, False
        with open(out / "transcript.jsonl", "w") as transcript:
            try:
                if codex:
                    returncode = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=transcript,
                                                stderr=open(out / "claude.stderr", "w"), cwd="/tmp",
                                                timeout=WALL_CAP).returncode
                else:
                    returncode = subprocess.run(claude_command(args.port, args.as_self, args.check, prompt,
                                                               model=args.model, effort=args.effort),
                                                stdout=transcript, stderr=open(out / "claude.stderr", "w"),
                                                cwd="/tmp", timeout=WALL_CAP).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        wall = time.time() - started
    finally:
        if not args.as_self and not codex:
            stop_agent_claude(args.port)
        server.terminate()
        server.wait(timeout=10)
    (out / "claude_exit.json").write_text(json.dumps(
        {"ended": how_it_ended(out, timed_out, args.restart_once), "returncode": returncode, "wall_time": wall,
         "claude": last_result(out, args.runner)}, indent=2))

    summary = out / "summary.json"
    restart = out / "restart"
    shown = restart / "summary.json" if (restart / "summary.json").exists() else summary
    if args.restart_once and not (restart / "summary.json").exists() and summary.exists() \
            and json.loads(summary.read_text()).get("restarted"):
        print("claude stopped before the ride ended (the first ride fell; the second didn't finish)")
    else:
        print(shown.read_text() if shown.exists() else "the ride didn't finish (no summary.json)")
    for ride in (out, restart):
        if (ride / "summary.json").exists():
            try:
                paths, drift = video.render(ride)
                print("videos:", ", ".join(str(p.relative_to(ROOT)) for p in paths), f"(replay matches the log to {drift:.1e})")
            except Exception as e:  # the ride's data is saved either way; film it later
                print(f"couldn't film the ride ({e}); try: python -m thinking_faster.video {ride}")


if __name__ == "__main__":
    main()
