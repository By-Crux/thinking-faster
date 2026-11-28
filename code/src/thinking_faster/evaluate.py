"""Arm 2's score: saved controllers ridden, without Claude, on the held-out tests.

The tests (tests()) are the setup's slalom under shoves, backpacks and tire grips, some inside
Arm 2's practice range (arm2.SHOVE, BACKPACK, FRICTION) and some beyond it, the same for every
controller. A controller is a checkpoint of a session: the code an attempt ran (by default 1, 3,
10 and 30, the headline chart's log scale, and the last) and the submitted code. Each rides as
agent in the sandbox, at 20 Hz in real time, exactly as in practice (arm2_server.ride_controller).

    uv run python -m thinking_faster.evaluate bolted-1
    uv run python -m thinking_faster.evaluate bolted-1 --checkpoints 1 5 submitted
    uv run python -m thinking_faster.evaluate bolted-1 --final   # only the 28 rides the scorecard counts
    uv run python -m thinking_faster.evaluate bolted-1 --code rule=path/to/folder   # any controller
    uv run python -m thinking_faster.evaluate arm3-bolted --setup bolted --code 1M=runs/arm3/bolted/ckpt-1M/controller

Each ride lands in runs/arm2-eval/<session>/<checkpoint>/<test>/ (filmable with
thinking_faster.video; a finished one isn't ridden again), the table in
runs/arm2-eval/<session>/results.json. Runs on the Mini.
"""

import argparse
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from thinking_faster.arm2 import AGENT, BACKPACK, FRICTION, SETUPS, SHARED, SHOVE, as_agent, sandbox_profile

ROOT = Path(__file__).resolve().parents[2]
SHOVES = (50, 100, 150, 200, 300)  # N, each way
SHOVE_AT = (2.0, 5.0, 8.0, 11.0)  # s: before gate 1 to before gate 3, on the e-bike
BACKPACKS = (4, 8, 12, 16)  # kg
FRICTIONS = (1.0, 0.8, 0.6, 0.5)
CHECKPOINTS = (1, 3, 10, 30)
WORKERS = 4  # rides at once; the live sessions' controllers need their 50 ms too


def tests():
    """[(name, kind, inside the practice range, run_attempt's arguments)]"""
    out = [("plain", "plain", True, {})]
    for force in SHOVES:
        for side in (1, -1):
            for at in SHOVE_AT:
                out.append((f"shove-{'right' if side > 0 else 'left'}-{force}N-at-{at:g}s", "shove", force <= SHOVE,
                            {"shove_force": side * force, "shove_at": at}))
    out += [(f"backpack-{kg}kg", "backpack", kg <= BACKPACK, {"backpack": kg}) for kg in BACKPACKS]
    out += [(f"grip-{mu:g}", "grip", mu >= FRICTION[0], {"friction": mu}) for mu in FRICTIONS]
    out += [(f"all-{side}-200N-12kg-grip-0.6", "all", False,
             {"shove_force": (200 if side == "right" else -200), "shove_at": 5.0, "backpack": 12, "friction": 0.6})
            for side in ("right", "left")]
    return out


def suite(final):
    """The tests a scoring run rides: all of tests(), or the 28 of final_tests()."""
    return final_tests() if final else None


def final_tests():
    """28 of tests(), picked by rule, for comparing controllers that ride at different speeds: 14 inside the
    practice range (plain, 50 N at 5 s, 100 and 150 N at 2 and 5 s, 4 and 8 kg, grip 0.8) and 14 outside it (200 and
    300 N at 2 and 5 s, 12 and 16 kg, grip 0.6 and 0.5, both all-at-once rides). No shoves at 8 or 11 s: Arm 3's
    e-bike policies finish in 7.65 s, so those never land on them. The same clock times, not the same places:
    at 5 s the e-bike policies are near gate 3 and a 14 s rider is near gate 2."""
    def chosen(test):
        name, kind, _, args = test
        if kind != "shove":
            return name != "grip-1"
        return args["shove_at"] == 5.0 if abs(args["shove_force"]) == 50 else args["shove_at"] in (2.0, 5.0)
    return [t for t in tests() if chosen(t)]


def checkpoints(session, wanted):
    """{name: the code folder}, for attempts by number, "submitted" and "final" (what it had when
    it stopped without submitting). Code identical to an earlier checkpoint's is left out."""
    runs = ROOT / "runs" / "arm2" / session
    found = {int(a.name.split("-")[1]): a / "code" for a in sorted((runs / "attempts").glob("attempt-*"))}
    names = []
    for w in wanted or [*CHECKPOINTS, "last", "submitted", "final"]:
        if w == "last" and found:
            names.append(f"attempt-{max(found):02d}")
        elif str(w).isdigit() and int(w) in found:
            names.append(f"attempt-{int(w):02d}")
        elif w in ("submitted", "final") and (runs / w / "code").exists():
            names.append(w)
    out, seen = {}, {}
    for name in dict.fromkeys(names):
        folder = runs / name / "code" if name in ("submitted", "final") else runs / "attempts" / name / "code"
        digest = code_hash(folder)
        if digest in seen:
            print(f"{name}: same code as {seen[digest]}, not ridden again")
            continue
        seen[digest] = name
        out[name] = folder
    return out


def code_hash(folder):
    h = hashlib.sha256()
    for f in sorted(Path(folder).rglob("*.py")) + sorted(Path(folder).rglob("*.json")):
        h.update(str(f.relative_to(folder)).encode() + f.read_bytes())
    return h.hexdigest()


def agent_folders(session):
    """Where the controllers ride: agent's, one folder per checkpoint and test, so rides at once
    don't share files (or stray-process markers)."""
    return Path(f"/Users/{AGENT}/arm2-eval") / session, SHARED / "arm2-eval" / session


def place(session, name, code, names):
    """Copy a checkpoint's code into a folder of agent's for each test."""
    root, _ = agent_folders(session)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(code, arcname=".")
    leaves = " ".join(shlex.quote(str(root / leaf(session, name, t))) for t in names)
    script = (f"t=$(mktemp) && cat > $t && for d in {leaves}; do rm -rf $d && mkdir -p $d && tar -xf $t -C $d; done; "
              "rm -f $t")
    subprocess.run(as_agent(script), input=buf.getvalue(), check=True, capture_output=True)


def leaf(session, checkpoint, test):
    return f"{session}--{checkpoint}--{test}"


def ride_one(job):
    """One controller on one test, in a worker process."""
    from thinking_faster.arm2_server import Sandbox, conditions_for, ride_controller, save_ride
    session, setup, checkpoint, (test, kind, inside, args), out = job
    out = Path(out)
    root, shared = agent_folders(session)
    out.mkdir(parents=True, exist_ok=True)
    box = Sandbox(root / leaf(session, checkpoint, test), shared)
    done = ride_controller(box, conditions_for(setup, **args), out)
    if "load_error" in done:
        (out / "load_error.txt").write_text(done["load_error"])
        return None
    summary = save_ride(out, done)
    return summary


def row(summary):
    a = summary["attempt"]
    return {"reached": summary["outcome"]["reached"], "result": a["result"], "gates": summary["gates_passed"],
            "time": summary["sim_time"], "hit_post": summary["outcome"]["hit_post"], "late_steps": a["late_steps"],
            "error": a["error"]}


def session_setup(session, setup=None):
    """The slalom setup a session rides: from Arm 2's run.json, or given (Arm 3)."""
    run = ROOT / "runs" / "arm2" / session / "run.json"
    if run.exists():
        recorded = json.loads(run.read_text())["setup"]
        if setup and setup != recorded:
            raise SystemExit(f"{session} rode {recorded}, not {setup}")
        return recorded
    return setup or json.loads(run.read_text())["setup"]  # no run.json and no setup: FileNotFoundError


def evaluate(session, wanted=None, extra=(), workers=WORKERS, setup=None, suite=None):
    setup = session_setup(session, setup)
    out_root = ROOT / "runs" / "arm2-eval" / session
    cps = checkpoints(session, wanted)
    cps.update({name: Path(folder) for name, folder in extra})
    suite = suite or tests()
    root, shared = agent_folders(session)
    shared.mkdir(parents=True, exist_ok=True)
    shared.chmod(0o755)
    (shared / "sandbox.sb").write_text(sandbox_profile(root, shared))
    (shared / "sandbox.sb").chmod(0o644)
    jobs = []
    for name, code in cps.items():
        stamp, digest = out_root / name / "code.sha256", code_hash(code)
        if stamp.exists() and stamp.read_text().strip() != digest:
            raise SystemExit(f"{out_root / name} holds rides of different code than {code}: move it aside")
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(digest)
        todo = [t for t in suite if not (out_root / name / t[0] / "summary.json").exists()]
        if todo:
            place(session, name, code, [t[0] for t in todo])
        jobs += [(session, setup, name, t, str(out_root / name / t[0])) for t in todo]
    print(f"{len(cps)} controllers x {len(suite)} tests: {len(jobs)} rides to go, {workers} at a time", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for k, (job, _) in enumerate(zip(jobs, pool.map(ride_one, jobs)), 1):
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)
    results = write_results(session, setup, suite)
    print(table(results))
    return results


def ridden(out_root, listed=()):
    """The controllers a session has ridden: those already in its results.json (sessions scored before code.sha256
    existed have no stamp) and every stamped folder. An unstamped, unlisted folder is left out: free-1/rule holds
    rides under the old rules. Checkpoints by size (0.3M, 1M, ...), then the rest by name."""
    def key(name):
        try:
            return 0, float(name.removesuffix("M")), ""
        except ValueError:
            return 1, 0.0, name
    stamped = {f.name for f in out_root.iterdir() if (f / "code.sha256").exists()}
    return sorted(stamped | set(listed), key=key)


def write_results(session, setup, suite=None, out_root=None):
    """results.json from every controller ridden in the session so far, not only this call's, so scoring a new
    checkpoint keeps the earlier ones. With no suite, the session keeps the tests its results.json already lists."""
    out_root = out_root or ROOT / "runs" / "arm2-eval" / session
    f = out_root / "results.json"
    before = json.loads(f.read_text()) if f.exists() else {"tests": [], "controllers": {}}
    if suite is None:
        names = [t["name"] for t in before["tests"]]
        suite = [t for t in tests() if t[0] in names] if names else tests()
    results = {"session": session, "setup": setup, "tests": [{"name": n, "kind": k, "inside": i} for n, k, i, _ in suite],
               "controllers": {}}
    for name in ridden(out_root, before["controllers"]):
        results["controllers"][name] = {}
        for test, *_ in suite:
            ride = out_root / name / test / "summary.json"
            results["controllers"][name][test] = row(json.loads(ride.read_text())) if ride.exists() else None
    f.write_text(json.dumps(results, indent=1))
    return results


def table(results):
    kinds = ["plain", "shove", "backpack", "grip", "all"]
    head = f"{'controller':<12} {'inside':>9} {'beyond':>9}  " + "  ".join(f"{k:>9}" for k in kinds)
    lines = [f"{results['session']} ({results['setup']}): finished / ridden", head]
    for name, rides in results["controllers"].items():
        def rate(pick):
            got = [rides[t["name"]] for t in results["tests"] if pick(t) and rides[t["name"]]]
            return f"{sum(r['reached'] for r in got)}/{len(got)}"
        lines.append(f"{name:<12} {rate(lambda t: t['inside']):>9} {rate(lambda t: not t['inside']):>9}  " +
                     "  ".join(f"{rate(lambda t, k=k: t['kind'] == k):>9}" for k in kinds))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--checkpoints", nargs="*", help='attempt numbers, "last", "submitted", "final"')
    ap.add_argument("--code", nargs="*", default=[], help="NAME=FOLDER: also ride this controller")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--setup", choices=list(SETUPS), help="for a session that isn't Arm 2's (Arm 3): the setup it rides")
    ap.add_argument("--final", action="store_true", help="the 28 rides the scorecard counts")
    ap.add_argument("--rebuild", action="store_true", help="ride nothing: rewrite results.json from the rides on disk")
    args = ap.parse_args()
    if args.rebuild:
        print(table(write_results(args.session, session_setup(args.session, args.setup))))
        return
    evaluate(args.session, args.checkpoints, [c.split("=", 1) for c in args.code], args.workers, args.setup,
             suite=suite(args.final))


if __name__ == "__main__":
    main()
