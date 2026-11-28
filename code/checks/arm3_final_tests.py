"""Each training setup's last policy on evaluate.final_tests(), checked and filmed.

The same 28 tests for every policy, every shove landing. It rides them (runs/arm2-eval/arm3-final-<run>/),
checks that each ride got its disturbance and kept to the 50 ms rule, and films them side by side
(videos/arm3/final/<run>-<checkpoint>.mp4). Run it on the Mini with no training going: it rides there.

    uv run python checks/arm3_final_tests.py free 50M runs/arm3/free/final/controller
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from thinking_faster.arm2_videos import colour_of, describe_test, film_chase, tile_video
from thinking_faster.evaluate import evaluate, final_tests

ROOT = Path(__file__).resolve().parents[1]
HEADINGS = {True: "Inside the practice range", False: "Outside the practice range"}


def problems(session, name):
    """What's wrong with these rides, in words: a disturbance that didn't happen, a late step, a missing ride."""
    rides, found = ROOT / "runs" / "arm2-eval" / session / name, []
    for test, _, _, args in final_tests():
        f = rides / test / "summary.json"
        if not f.exists():
            found.append(f"{test}: no ride")
            continue
        s = json.loads(f.read_text())
        c = s["conditions"]
        rode = {"shove_force": c["shove"]["force"], "shove_at": c["shove"]["at"], "backpack": c["backpack"], "friction": c["friction"]}
        wrong = {k: (v, rode[k]) for k, v in args.items() if rode[k] != v}
        if wrong:
            found.append(f"{test}: asked for and rode {wrong}")
        if "shove_at" in args and s["sim_time"] < args["shove_at"]:
            found.append(f"{test}: ended at {s['sim_time']:.2f} s, before the shove")
        if s["attempt"]["error"] or s["attempt"]["late_steps"]:
            found.append(f"{test}: error {s['attempt']['error']}, {s['attempt']['late_steps']} late steps")
    return found


def grid(session, name, run):
    rides = ROOT / "runs" / "arm2-eval" / session / name
    vids = ROOT / "videos" / "arm3" / "final"
    out = vids / f"tests-{run}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    suite = final_tests()
    jobs = [(str(rides / t[0]), str(out)) for t in suite if not (out / f"{t[0]}-chase.mp4").exists()]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        list(pool.map(film_chase, jobs))
    sections = []
    for inside, heading in HEADINGS.items():
        tiles = []
        for t, _, ins, args in suite:
            if ins == inside:
                s = json.loads((rides / t / "summary.json").read_text())
                tiles.append((out / f"{t}-chase.mp4", [describe_test(args), s["attempt"]["result"]], colour_of(s), None))
        done = sum(c == colour_of({"outcome": {"reached": True}}) for _, _, c, _ in tiles)
        sections.append((f"{heading}: {done} of {len(tiles)} finished   ({run}, {name})", tiles))
    video = vids / f"{run}-{name}.mp4"
    tile_video(sections, vids / f".{video.name}", tile=(480, 270))
    (vids / f".{video.name}").replace(video)
    return video


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="runs/arm3/<run>")
    ap.add_argument("checkpoint", help="its name, like 50M")
    ap.add_argument("controller", help="the exported controller's folder")
    args = ap.parse_args()
    session = f"arm3-final-{args.run}"
    setup = json.loads((ROOT / "runs" / "arm3" / args.run / "config.json").read_text())["setup"]
    evaluate(session, extra=[(args.checkpoint, args.controller)], setup=setup, suite=final_tests())
    found = problems(session, args.checkpoint)
    print(f"{session} {args.checkpoint}: {len(found)} problems", *found, sep="\n  ")
    print(grid(session, args.checkpoint, args.run))


if __name__ == "__main__":
    main()
