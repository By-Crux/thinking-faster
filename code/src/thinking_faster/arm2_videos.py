"""Films an Arm 2 session's attempts: videos/arm2/<session>/.

    attempt-NN-chase.mp4, attempt-NN-pov.mp4   every practice attempt (thinking_faster.video)
    all-attempts-practice.mp4   every practice attempt so far side by side, from behind, each tile
                        labelled with its result; the best has a gold frame, the latest a blue one
    all-attempts-test.mp4   (--tests, after thinking_faster.evaluate) the answer's held-out test
                        rides, inside the practice range and outside it; the rides in tests/
    best-chase.mp4, best-pov.mp4, latest-chase.mp4, latest-pov.mp4   copies of those two
    attempts.txt        one line per attempt

Best: finished beats not finished, then more gates, then a faster finish or a longer ride.
Renders on the machine that rode (the Mini): replays drift across machines.

    uv run python -m thinking_faster.arm2_videos bolted-1           # bring it up to date once
    uv run python -m thinking_faster.arm2_videos bolted-1 --watch   # and keep it so until the session ends
    uv run python -m thinking_faster.arm2_videos bolted-1 --tests   # the test grid
"""

import argparse
import fcntl
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from thinking_faster import video

ROOT = Path(__file__).resolve().parents[2]
TILE_W, TILE_H = 384, 216  # 960x540 at 0.4
FPS = video.FPS
GOLD, BLUE = (255, 196, 40), (70, 150, 255)
POLL = 60  # s between checks with --watch
COLS = 4  # tiles per row
PRACTICE_GRID, TEST_GRID = "all-attempts-practice.mp4", "all-attempts-test.mp4"


def folders(session):
    return ROOT / "runs" / "arm2" / session, ROOT / "videos" / "arm2" / session


def finished_attempts(session):
    """Attempts the server has finished writing, as (number, folder, its summary)."""
    runs, _ = folders(session)
    out = []
    for a in sorted((runs / "attempts").glob("attempt-*")):
        try:
            summary = json.loads((a / "summary.json").read_text())
        except (OSError, ValueError):
            continue
        if "attempt" in summary:  # the server's last write
            out.append((summary["attempt"]["n"], a, summary))
    return out


def rank(summary):
    o, t = summary["outcome"], summary["sim_time"]
    return (o["reached"], summary["gates_passed"], -t if o["reached"] else t, summary["attempt"]["n"])


def label(n, summary):
    return f"#{n}  {summary['attempt']['result']}  ·  {summary['gates_passed']} gates"


def tile_video(sections, out, cols=None, tile=(TILE_W, TILE_H)):
    """A grid of videos, all starting together; a tile that ends holds its last frame.

    sections: [(heading or None, [(video, label lines, label colour, frame colour or None)])], each
    section starting a new row under its heading."""
    tw, th = tile
    cols = cols or COLS
    HEAD = 40
    places, y = [], 0  # (x, y) of each tile, section by section
    heads = []
    for heading, tiles in sections:
        if heading:
            heads.append((y, heading))
            y += HEAD
        places += [((k % cols) * tw, y + (k // cols) * th) for k in range(len(tiles))]
        y += math.ceil(len(tiles) / cols) * th
    W, H = cols * tw, y + y % 2
    tiles = [t for _, ts in sections for t in ts]
    font, big = ImageFont.load_default(size=13 if tw < 384 else 15), ImageFont.load_default(size=24)
    readers = [subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"scale={tw}:{th}",
                                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
               for path, *_ in tiles]
    last = [Image.new("RGB", (tw, th)) for _ in tiles]
    live = [True] * len(tiles)
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                               "-crf", "28", str(out)], stdin=subprocess.PIPE)
    size = tw * th * 3
    while any(live):
        canvas = Image.new("RGB", (W, H), (20, 22, 28))
        g = ImageDraw.Draw(canvas, "RGBA")
        for hy, heading in heads:
            g.text((12, hy + 8), heading, font=big, fill="white")
        for k, ((_, lines, colour, frame), (x, y)) in enumerate(zip(tiles, places)):
            if live[k]:
                raw = readers[k].stdout.read(size)
                if len(raw) == size:
                    last[k] = Image.frombytes("RGB", (tw, th), raw)
                else:
                    live[k] = False
            canvas.paste(last[k], (x, y))
            bar = 6 + 18 * len(lines)
            g.rectangle([x, y + th - bar, x + tw, y + th], fill=(10, 12, 16, 210))
            for j, line in enumerate(lines):
                g.text((x + 8, y + th - bar + 3 + 18 * j), line, font=font, fill=colour)
            for inset, rgb in enumerate(frame or ()):  # one or two frames, outer first
                d = 2 + 4 * inset
                g.rectangle([x + d, y + d, x + tw - 1 - d, y + th - 1 - d], outline=rgb, width=4)
        if any(live):
            writer.stdin.write(canvas.tobytes())
    for _ in range(FPS):  # a second on the final frame
        writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    writer.wait()
    for r in readers:
        r.wait()


def colour_of(summary):
    return (120, 230, 120) if summary["outcome"]["reached"] else (255, 120, 110)


def update(session):
    """Film any attempt not filmed yet, then remake the grid, best, latest and attempts.txt."""
    _, vids = folders(session)
    vids.mkdir(parents=True, exist_ok=True)
    with open(vids / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one update at a time (the watcher and the launcher)
        attempts = finished_attempts(session)
        for _, a, _ in attempts:
            if not (vids / f"{a.name}-pov.mp4").exists():  # pov is written last
                video.render(a, vids)
        if not attempts:
            return None
        best = max(attempts, key=lambda t: rank(t[2]))[0]
        latest = attempts[-1][0]
        for name, n in (("best", best), ("latest", latest)):
            for view in ("chase", "pov"):
                shutil.copy(vids / f"attempt-{n:02d}-{view}.mp4", vids / f".{name}-{view}.mp4")
                (vids / f".{name}-{view}.mp4").replace(vids / f"{name}-{view}.mp4")
        tiles = [(vids / f"{a.name}-chase.mp4", [label(n, s)], colour_of(s),
                  [c for who, c in ((best, GOLD), (latest, BLUE)) if n == who]) for n, a, s in attempts]
        tile_video([(None, tiles)], vids / ".all-attempts-practice.mp4")
        (vids / ".all-attempts-practice.mp4").replace(vids / PRACTICE_GRID)
        (vids / "all-attempts.mp4").unlink(missing_ok=True)  # its old name
        lines = [f"{label(n, s)}{'   <- best' if n == best else ''}{'   <- latest' if n == latest else ''}"
                 for n, _, s in attempts]
        (vids / "attempts.txt").write_text("\n".join(lines) + "\n")
        return len(attempts), best, latest


def answer(session):
    """The scored checkpoint whose code is the session's answer (submitted, or what it had at the end)."""
    from thinking_faster.evaluate import code_hash
    runs, _ = folders(session)
    results = json.loads((ROOT / "runs" / "arm2-eval" / session / "results.json").read_text())
    final = next(runs / w / "code" for w in ("submitted", "final") if (runs / w / "code").exists())
    for name in results["controllers"]:
        code = runs / name / "code" if name in ("submitted", "final") else runs / "attempts" / name / "code"
        if code.exists() and code_hash(code) == code_hash(final):
            return name, results
    raise LookupError(f"{session}'s answer wasn't scored; run thinking_faster.evaluate {session}")


def describe_test(args):
    parts = []
    if args.get("shove_force"):
        f = args["shove_force"]
        parts.append(f"{abs(f):g} N {'right' if f > 0 else 'left'} at {args['shove_at']:g} s")
    if args.get("backpack"):
        parts.append(f"{args['backpack']:g} kg pack")
    if "friction" in args:
        parts.append(f"grip {args['friction']:g}")
    return " + ".join(parts) or "plain, no disturbance"


def film_chase(job):
    run, out = job
    video.render(run, out, views=("chase",))


def test_grid(session, workers=6):
    """Film the answer's test rides (chase only) and lay them out: inside the practice range, then outside."""
    from thinking_faster.evaluate import tests
    name, results = answer(session)
    rides = ROOT / "runs" / "arm2-eval" / session / name
    _, vids = folders(session)
    out = vids / "tests"
    out.mkdir(parents=True, exist_ok=True)
    suite = tests()
    jobs = [(str(rides / t), str(out)) for t, *_ in suite if not (out / f"{t}-chase.mp4").exists()]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(film_chase, jobs))
    sections = []
    for inside, heading in ((True, "Inside the practice range"), (False, "Outside the practice range")):
        tiles = []
        for t, kind, ins, args in suite:
            if ins != inside:
                continue
            s = json.loads((rides / t / "summary.json").read_text())
            tiles.append((out / f"{t}-chase.mp4", [describe_test(args), s["attempt"]["result"]], colour_of(s), None))
        done = sum(c == colour_of({"outcome": {"reached": True}}) for _, _, c, _ in tiles)
        sections.append((f"{heading}: {done} of {len(tiles)} finished   ({session}, {name})", tiles))
    tile_video(sections, vids / f".{TEST_GRID}", tile=(480, 270))
    (vids / f".{TEST_GRID}").replace(vids / TEST_GRID)
    return vids / TEST_GRID


def launcher_running(session):
    return subprocess.run(["pgrep", "-f", f"thinking_faster.arm2 --session {session}( |$)"],
                          capture_output=True).returncode == 0


def watch(session):
    """Keep the folder current while the session runs; finish once the launcher (which films
    at the end too) is done."""
    runs, _ = folders(session)
    seen = None
    while True:
        over = (runs / "claude_exit.json").exists() and not launcher_running(session)
        count = len(finished_attempts(session))
        if count != seen or over:
            print(time.strftime("%H:%M:%S"), "attempts:", count, "->", update(session), flush=True)
            seen = count
        if over:
            return
        time.sleep(POLL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--tests", action="store_true", help="the test grid (after thinking_faster.evaluate)")
    args = ap.parse_args()
    if args.tests:
        print(test_grid(args.session))
    elif args.watch:
        watch(args.session)
    else:
        print(update(args.session))


if __name__ == "__main__":
    main()
