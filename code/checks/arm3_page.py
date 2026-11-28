"""Build arm3.html: Arm 3's training so far, pulled from the Mini, with a video of each checkpoint.

    uv run python checks/arm3_page.py            # pull, film new checkpoints, write the page once
    uv run python checks/arm3_page.py --watch    # and again every 10 minutes (the page reloads itself)

Pulls runs/arm3/ from the Mini (rsync; nothing there changes). Each new checkpoint is exported,
ridden once on the plain slalom and filmed here on the laptop, so the Mini keeps every core for
training: runs/arm3/<run>/rides/<checkpoint>/ and videos/arm3/<run>/<checkpoint>-chase.mp4.
Held-out scores show once thinking_faster.evaluate has scored the run (runs/arm2-eval/arm3-<run>/).
"""

import argparse
import csv
import html
import json
import math
import subprocess
import tempfile
import time
import traceback

from results_page import ROOT, TEMPLATE, arm2_rows, lands, load

HOST = "mini"
REMOTE = "Robotics/experiments/thinking-faster/runs"
RUNS = ROOT / "runs" / "arm3"
VIDEOS = ROOT / "videos" / "arm3"
OUT = ROOT / "arm3.html"
STEP_S = 0.05  # one decision
LIVE = 180  # s: a run whose last training ride ended this recently is still training
SPEED_WINDOW = 600  # s of recent rides the speed is measured over
BINS = 48  # log-spaced from 10k to 100M decisions
EVERY = 600  # s between updates with --watch
LABELS = {"bolted": "Bolted e-bike", "free": "Free e-bike", "pedal": "Bolted pedaling", "free-pedal": "Free pedaling"}
PILL = {"finished": "ok", "fell": "bad", "out of time": "warn"}


def pull():
    RUNS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-az", "--exclude", ".*", f"{HOST}:{REMOTE}/arm3/", f"{RUNS}/"], check=True)
    # Held-out scores, once there are any (rsync complains when the glob matches nothing)
    subprocess.run(["rsync", "-az", f"{HOST}:{REMOTE}/arm2-eval/arm3-*", f"{ROOT / 'runs' / 'arm2-eval'}/"],
                   capture_output=True)
    (ROOT / "videos" / "arm3" / "final").mkdir(parents=True, exist_ok=True)  # the final tests' grids
    subprocess.run(["rsync", "-az", "--exclude", "tests-*", "--exclude", ".*",
                    f"{HOST}:{REMOTE.removesuffix('runs')}videos/arm3/final/", f"{ROOT / 'videos' / 'arm3' / 'final'}/"],
                   capture_output=True)


def rides(run):
    """Every training ride in order: (decisions after it, when it ended, steps, gates, finished, fell).
    A resumed part starts where its model did, so rides the crash threw away are dropped."""
    out, n = [], 0
    parts = sorted(run.glob("part-*.monitor.csv"), key=lambda p: int(p.name.split(".")[0].split("-")[1]))
    for f in parts:
        start = load(f.with_name(f.name.replace(".monitor.csv", ".start.json")))
        if start and start["decisions"] < n:
            out, n = [r for r in out if r[0] <= start["decisions"]], start["decisions"]
        with open(f) as fh:
            t0 = json.loads(fh.readline()[1:])["t_start"]
            for r in csv.DictReader(fh):
                n += int(r["l"])
                out.append((n, t0 + float(r["t"]), int(r["l"]), int(r["gates"]), r["reached"] == "True",
                            r["fallen"] == "True"))
    return out


def curve(rs):
    """Means per log-spaced bin of decisions."""
    acc = {}
    for n, _, steps, gates, finished, _ in rs:
        k = 0 if n <= 1e4 else min(BINS - 1, int((math.log10(n) - 4) / 4 * BINS))
        a = acc.setdefault(k, [0, 0, 0, 0, 0])
        a[0] += 1
        a[1] += steps
        a[2] += gates
        a[3] += finished
        a[4] += n
    return [dict(x=a[4] / a[0], seconds=a[1] / a[0] * STEP_S, gates=a[2] / a[0], finished=100 * a[3] / a[0])
            for _, a in sorted(acc.items()) if a[0] >= 5]


def speed(rs):
    """Decisions per second over the last SPEED_WINDOW."""
    recent = [r for r in rs if r[1] >= rs[-1][1] - SPEED_WINDOW]
    return (recent[-1][0] - recent[0][0]) / (recent[-1][1] - recent[0][1]) if len(recent) > 1 else None


def checkpoints(run):
    folders = [p for p in run.glob("ckpt-*") if (p / "meta.json").exists()]
    folders.sort(key=lambda p: float(p.name[5:-1]))
    return folders + ([run / "final"] if (run / "final" / "meta.json").exists() else [])


def film(run, ckpt, setup):
    """Ride the checkpoint once on the plain slalom, here, and film it from behind."""
    from thinking_faster.arm2_server import Sandbox, conditions_for, ride_controller, save_ride
    from thinking_faster.arm3_export import export
    from thinking_faster.video import render

    video = VIDEOS / run.name / f"{ckpt.name}-chase.mp4"
    if video.exists():
        return
    folder = export(ckpt, setup)
    ride = run / "rides" / ckpt.name
    ride.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as shared:
        done = ride_controller(Sandbox(folder, shared, local=True), conditions_for(setup), ride)
    if "load_error" in done:
        raise RuntimeError(f"{ckpt}: {done['load_error']}")
    save_ride(ride, done)
    render(ride, VIDEOS / run.name, views=("chase",))
    print(f"filmed {ckpt.relative_to(ROOT)}", flush=True)


def plain_ride(run, ckpt):
    s = load(run / "rides" / ckpt.name / "summary.json")
    if not s:
        return None
    o = s["outcome"]
    result = "finished" if o["reached"] else "fell" if o["fallen"] else "out of time"
    return dict(result=result, gates=s["gates_passed"], seconds=s["sim_time"])


def held_out(run, ckpt):
    """(finished inside, of), (finished outside, of), from thinking_faster.evaluate, if it has scored this one,
    on the tests that land on every controller (results_page.lands)."""
    results = load(ROOT / "runs" / "arm2-eval" / f"arm3-{run.name}" / "results.json")
    name = ckpt.name.removeprefix("ckpt-")
    rides = results and results["controllers"].get(name)
    if not rides:
        return None
    score = lambda inside: [rides[t["name"]] for t in results["tests"] if lands(t) and t["inside"] == inside and rides[t["name"]]]
    return tuple((sum(r["reached"] for r in got), len(got)) for got in (score(True), score(False)))


def arm2_reference(setup):
    try:
        row = next((r for r in arm2_rows() if r["setup"] == LABELS[setup]), None)
    except Exception:
        return None
    if not row or not row["final_score"]:
        return None
    (i, ni), (o, no) = row["final_score"]
    return (f"Arm 2 on this setup: {row['attempts']} practice attempts, {row['finished']} finished; its final "
            f"controller scored {i}/{ni} inside the practice range and {o}/{no} outside it.")


def duration(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def chart(points, key, title, top, fmt, marks):
    w, h, left, right, up, down = 360, 190, 40, 12, 12, 26
    x = lambda n: left + (math.log10(max(n, 1e4)) - 4) / 4 * (w - left - right)
    y = lambda v: up + (1 - min(v, top) / top) * (h - up - down)
    parts = [f'<line x1="{x(10 ** e):.1f}" x2="{x(10 ** e):.1f}" y1="{up}" y2="{h - down}" class="g"/>'
             f'<text x="{x(10 ** e):.1f}" y="{h - 8}" class="t" text-anchor="middle">{label}</text>'
             for e, label in zip(range(4, 9), ("10k", "100k", "1M", "10M", "100M"))]
    parts += [f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="g"/>'
              f'<text x="{left - 6}" y="{y(v) + 4:.1f}" class="t" text-anchor="end">{fmt(v)}</text>'
              for v in (0, top / 2, top)]
    parts += [f'<line x1="{x(n):.1f}" x2="{x(n):.1f}" y1="{up}" y2="{h - down}" class="m"/>' for n in marks]
    if points:
        line = " ".join(f"{x(p['x']):.1f},{y(p[key]):.1f}" for p in points)
        last = points[-1]
        parts.append(f'<polyline points="{line}" class="l"/>'
                     f'<circle cx="{x(last["x"]):.1f}" cy="{y(last[key]):.1f}" r="3.5" class="d"/>')
    now = f"{fmt(points[-1][key])} now" if points else ""
    return (f'<figure class="chart"><figcaption><span>{title}</span><span class="muted">{now}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)} against training decisions">'
            f'{"".join(parts)}</svg></figure>')


def nice(v):
    """A round top for an axis at or above v."""
    return next(t for t in (2, 5, 10, 20, 40) if t >= v) if v <= 40 else math.ceil(v / 10) * 10


def run_section(run):
    esc = html.escape
    config = load(run / "config.json")
    rs = rides(run)
    if not config or not rs:
        return None, None
    setup, total = config["setup"], config["total"]
    done = rs[-1][0]
    ckpts = checkpoints(run)
    status = ("finished" if (run / "final" / "meta.json").exists() else
              "training" if time.time() - rs[-1][1] < LIVE else "stopped")
    rate = speed(rs) if status == "training" else None
    eta = duration((total - done) / rate) if rate else "—"
    points = curve(rs)
    marks = [load(c / "meta.json")["decisions"] for c in ckpts]
    seconds_top = nice(max(p["seconds"] for p in points))
    charts = "".join([
        chart(points, "seconds", "Seconds riding, per training ride", seconds_top, lambda v: f"{v:.1f} s", marks),
        chart(points, "gates", "Gates passed, of 3", 3, lambda v: f"{v:.2f}", marks),
        chart(points, "finished", "Rides finished", 100, lambda v: f"{v:.0f}%", marks)])

    rows, videos = [], []
    for c in ckpts:
        meta = load(c / "meta.json")
        name = c.name.removeprefix("ckpt-")
        ride = plain_ride(run, c)
        score = held_out(run, c)
        video = VIDEOS / run.name / f"{c.name}-chase.mp4"
        result = (f'<span class="pill {PILL[ride["result"]]}">{ride["result"]}</span> '
                  f'<span class="muted small">{ride["gates"]} gates · {ride["seconds"]:.1f} s</span>') if ride else ""
        rows.append(f"""<tr><td><b>{esc(name)}</b></td><td class="num">{meta['decisions']:,}</td>
<td class="num">{meta['rides']:,}</td><td class="num">{duration(meta['wall_s'])}</td><td>{result}</td>
<td class="num">{f"{score[0][0]}/{score[0][1]} · {score[1][0]}/{score[1][1]}" if score else ""}</td>
<td>{f'<a href="{video.relative_to(ROOT)}">chase</a>' if video.exists() else ""}</td></tr>""")
        if video.exists():
            videos.append(f'<figure class="clip"><video src="{video.relative_to(ROOT)}" controls muted loop playsinline '
                          f'preload="metadata"></video><figcaption><b>{esc(name)}</b> <span class="muted small">'
                          f'{meta["rides"]:,} training rides</span></figcaption></figure>')
    ref = arm2_reference(setup)
    pill = {"training": "ok", "finished": "muted", "stopped": "bad"}[status]
    facts = f"""<div class="facts">
    <div><span class="k">Status</span><span class="v"><span class="pill {pill}">{status}</span></span></div>
    <div><span class="k">Decisions</span><span class="v">{done / 1e6:.1f}M of {total / 1e6:.0f}M · {min(100, 100 * done / total):.0f}%</span></div>
    <div><span class="k">Speed · left</span><span class="v">{f"{rate:,.0f}/s · {eta}" if rate else "—"}</span></div>
    <div><span class="k">Training rides</span><span class="v">{len(rs):,}</span></div>
  </div>"""
    section = f"""<section id="{esc(run.name)}">
  <div class="stack prose"><span class="eyebrow">runs/arm3/{esc(run.name)}</span>
  <h2>{esc(LABELS.get(setup, setup))}{'' if run.name == setup else f' <span class="muted">· {esc(run.name)}</span>'}</h2>
  <p class="muted">PPO, {config['n_envs']} rides at a time, practice conditions drawn from Arm 2's range on every ride
  (shove up to ±{config['practice']['shove']:.0f} N at {config['practice']['shove_window'][0]:g}–{config['practice']['shove_window'][1]:g} s,
  backpack 0–{config['practice']['backpack']:.0f} kg, grip {config['practice']['friction'][0]:g}–{config['practice']['friction'][1]:g}).
  Started {esc(config['started'])} (Mini time), code {esc(config['code_sha'])}.</p>
  {f'<p class="muted small">{esc(ref)}</p>' if ref else ''}</div>
  {facts}
  <div class="charts">{charts}</div>
  <p class="muted small">Training rides, averaged in log-spaced bins of decisions; dashed lines are checkpoints. Training
  rides have exploration noise and random shoves, so they score below the checkpoint's own ride.</p>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Checkpoint</th><th>Decisions</th><th>Training rides</th><th>Training time</th>
    <th>Its plain ride</th><th>Held out (inside · outside)</th><th>Video</th></tr></thead>
    <tbody>{''.join(rows) or '<tr><td colspan="7" class="muted">No checkpoint yet: the first comes at 0.3M decisions.</td></tr>'}</tbody></table></div>
  {f'<div class="clips">{"".join(videos)}</div>' if videos else ''}
</section>"""
    return section, rs[-1][1]


def page():
    runs = [p for p in RUNS.iterdir() if (p / "config.json").exists()] if RUNS.exists() else []
    built = [s for s in (run_section(r) for r in runs) if s[0]]
    built.sort(key=lambda s: -s[1])  # most recently active first
    head = f"""<header class="top">
  <span class="eyebrow">Thinking faster · Arm 3 · updated {time.strftime('%b %d, %Y, %H:%M')}</span>
  <h1>Arm 3 training</h1>
  <p class="lede">A small network trained with PPO rides the slalom, the comparison for Arm 2's practice as code.
  Pulled from the Mini by <span class="mono">checks/arm3_page.py</span>; each checkpoint is ridden once on the plain
  slalom and filmed on the laptop. Held-out scores appear once <span class="mono">thinking_faster.evaluate</span> has
  run. This page reloads every 5 minutes.</p>
</header>"""
    body = head + "".join(s for s, _ in built) if built else head + "<section><p>No Arm 3 runs yet.</p></section>"
    page = TEMPLATE.replace("<title>Thinking Faster Results</title>",
                            '<title>Arm 3 Training</title>\n<meta http-equiv="refresh" content="300">')
    return page.replace("</style>", CSS + "</style>").replace("<!--BODY-->", body)


CSS = """.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
.chart { margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px 6px; }
.chart figcaption { display: flex; justify-content: space-between; gap: 8px; font-size: 0.85rem; font-weight: 600; margin-bottom: 6px; }
.chart svg { width: 100%; height: auto; display: block; }
.chart .g { stroke: var(--line); stroke-width: 1; }
.chart .m { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 4; opacity: 0.6; }
.chart .t { fill: var(--muted); font-family: var(--font-mono); font-size: 10px; }
.chart .l { fill: none; stroke: var(--accent); stroke-width: 2; stroke-linejoin: round; }
.chart .d { fill: var(--accent); }
.clips { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px; }
.clip { margin: 0; display: flex; flex-direction: column; gap: 6px; }
.clip video { width: 100%; border-radius: 8px; background: #000; }
"""


def update(skip_pull=False):
    if not skip_pull:
        pull()
    for run in (p for p in RUNS.iterdir() if (p / "config.json").exists()):
        setup = load(run / "config.json")["setup"]
        for c in checkpoints(run):
            try:  # a checkpoint that can't be filmed (say, trained with other code) mustn't stop the page
                film(run, c, setup)
            except Exception as e:
                print(f"{time.strftime('%H:%M')} couldn't film {run.name}/{c.name}: {e}", flush=True)
    OUT.write_text(page())
    print(f"{time.strftime('%H:%M')} wrote {OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build arm3.html from the Mini's Arm 3 runs.")
    ap.add_argument("--watch", action="store_true", help=f"update every {EVERY // 60} minutes")
    ap.add_argument("--no-pull", action="store_true", help="use what's already here")
    args = ap.parse_args()
    while True:
        try:
            update(args.no_pull)
        except Exception:
            if not args.watch:
                raise
            traceback.print_exc()
        if not args.watch:
            return
        time.sleep(EVERY)


if __name__ == "__main__":
    main()
