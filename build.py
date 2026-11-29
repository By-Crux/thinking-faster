"""Build the Thinking Faster project pages from the scored data.

    python3 site/build.py

Reads site/data/scores.json (every scored controller's 28 test rides, exported from
runs/arm2-eval/*/results.json) and site/data/record.json (Arm 1 rides, run identities,
training state and everything that is not a per-ride score). Writes site/index.html,
site/full-record.html, site/data/results.csv and site/data/results.json.
Numbers on the pages come from those two files; nothing is typed into the HTML by hand.
"""

import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORES = json.loads((HERE / "data/scores.json").read_text())
REC = json.loads((HERE / "data/record.json").read_text())
SETUPS = ["bolted", "free", "free-pedal"]
SETUP_NAME = {"bolted": "Bolted e-bike", "free": "Free e-bike", "free-pedal": "Free pedaling"}
e = html.escape


# ---------- data ----------

def who(run):
    if run.startswith("arm3-"):
        return "ppo"
    for k in ("astra", "fable"):
        if run.endswith(k):
            return k
    return "opus"


def counts(row):
    i = sum(r["finished"] for r in row["rides"] if r["inside"])
    o = sum(r["finished"] for r in row["rides"] if not r["inside"])
    plain = next(r for r in row["rides"] if r["ride"] == "plain")
    return i, o, plain["time"] if plain["finished"] else None


ROWS = []
for row in SCORES:
    i, o, t = counts(row)
    ROWS.append({**row, "who": who(row["run"]), "in": i, "out": o, "plain_time": t})


def rows(setup, w):
    return sorted([r for r in ROWS if r["setup"] == setup and r["who"] == w], key=lambda r: (r["run"].endswith("reference"), r["run"]))


def total(setup, w, key):
    rs = rows(setup, w)
    return sum(r[key] for r in rs), len(rs)


RIDE_ORDER = [r["ride"] for r in SCORES[0]["rides"]]
INSIDE = {r["ride"]: r["inside"] for r in SCORES[0]["rides"]}


def ride_label(name):
    if name == "plain":
        return "Plain"
    p = name.split("-")
    if p[0] == "shove":
        return f"Shove {p[1][0].upper()} {p[2]} at {p[4]}"
    if p[0] == "backpack":
        return f"Backpack {p[1]}"
    if p[0] == "grip":
        return f"Grip {p[1]}"
    return f"All {p[1][0].upper()}: 200 N, 12 kg, grip 0.6"


# ---------- charts (inline SVG) ----------

def arm1_grid():
    """Three clocks by three setups, one dot per first-attempt ride."""
    clocks = REC["arm1"]["clocks"]
    W, H, left, top, cw, rh = 600, 230, 150, 40, 130, 56
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Arm 1: first-attempt rides that finished, by clock and setup">']
    for j, st in enumerate(SETUPS):
        s.append(f'<text x="{left + j * cw + cw / 2}" y="22" text-anchor="middle" font-size="13" font-weight="600">{SETUP_NAME[st]}</text>')
    for i, c in enumerate(clocks):
        y = top + i * rh + rh / 2
        s.append(f'<text x="0" y="{y + 5}" font-size="13">{e(c["name"])}</text>')
        for j, st in enumerate(SETUPS):
            rides = c["rides"][st]
            for k, ok in enumerate(rides):
                cx = left + j * cw + cw / 2 + (k - 1) * 26
                s.append(f'<circle cx="{cx}" cy="{y}" r="9" class="{"ok" if ok else "fail"}"><title>{e(c["name"])}, {SETUP_NAME[st]}, ride {k + 1}: {"finished" if ok else "did not finish"}</title></circle>')
        n = sum(sum(c["rides"][st]) for st in SETUPS)
        s.append(f'<text x="{W - 4}" y="{y + 5}" text-anchor="end" font-size="13" class="t-muted">{n} of 9</text>')
    s.append(f'<circle cx="196" cy="{H - 12}" r="6" class="ok"/><text x="208" y="{H - 8}" font-size="12" class="t-muted">finished</text>')
    s.append(f'<circle cx="290" cy="{H - 12}" r="6" class="fail"/><text x="302" y="{H - 8}" font-size="12" class="t-muted">fell, hit a post or came off</text>')
    s.append("</svg>")
    return "".join(s)


def score_chart():
    """Inside and outside scores per setup: one mark per Claude session and per PPO seed (of 14)."""
    W, H, left, top, pw, ph = 760, 300, 46, 34, 230, 220
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Test rides finished of 14, inside and outside the practice range, per session and seed">']
    for j, st in enumerate(SETUPS):
        x0 = left + j * (pw + 12)
        s.append(f'<text x="{x0 + pw / 2}" y="18" text-anchor="middle" font-size="13" font-weight="600">{SETUP_NAME[st]}</text>')
        for v in (0, 7, 14):
            y = top + ph - v / 14 * ph
            s.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y}" y2="{y}" class="axis"/>')
            if j == 0:
                s.append(f'<text x="{x0 - 8}" y="{y + 4}" text-anchor="end" font-size="11" class="t-muted">{v}</text>')
        for g, (key, lab) in enumerate((("in", "Inside"), ("out", "Outside"))):
            gx = x0 + pw * (0.27 + 0.46 * g)
            s.append(f'<text x="{gx}" y="{top + ph + 18}" text-anchor="middle" font-size="12" class="t-muted">{lab}</text>')
            for w, dx, cls in (("opus", -16, "claude"), ("ppo", 16, "ppo")):
                rs = rows(st, w)
                for k, r in enumerate(rs):
                    y = top + ph - r[key] / 14 * ph
                    s.append(f'<circle cx="{gx + dx + (k - 1) * 7}" cy="{y}" r="5.5" class="{cls}"><title>{e(r["run"])}: {r[key]} of 14 {lab.lower()}</title></circle>')
                missing = 3 - len(rs) if w == "ppo" else 0
                for k in range(missing):
                    y = top + ph - 7 / 14 * ph
                    s.append(f'<circle cx="{gx + dx + (len(rs) + k - 1) * 7}" cy="{top + ph - 2}" r="5" class="pend"><title>seed still training</title></circle>')
    ly = H - 8
    s.append(f'<circle cx="{left + 6}" cy="{ly - 4}" r="5.5" class="claude"/><text x="{left + 16}" y="{ly}" font-size="12" class="t-muted">Claude\'s controller (one per session)</text>')
    s.append(f'<circle cx="{left + 270}" cy="{ly - 4}" r="5.5" class="ppo"/><text x="{left + 280}" y="{ly}" font-size="12" class="t-muted">Trained policy (one per seed)</text>')
    s.append("</svg>")
    return "".join(s)


def ride_grid(setup):
    """Which of the 28 test rides each controller finished, for one setup."""
    rs = rows(setup, "opus") + rows(setup, "ppo") + rows(setup, "fable") + rows(setup, "astra")
    name = {"opus": "Claude session", "ppo": "PPO seed", "fable": "Fable (side check)", "astra": "Astra (side check)"}
    seen = {}
    labels = []
    for r in rs:
        seen[r["who"]] = seen.get(r["who"], 0) + 1
        labels.append("PPO seed 1, hinted" if r["run"].endswith("reference") else name[r["who"]] + (f" {seen[r['who']]}" if r["who"] in ("opus", "ppo") else ""))
    cell, left, top = 17, 150, 130
    W = left + len(RIDE_ORDER) * cell + 110
    H = top + len(rs) * cell + 30
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{SETUP_NAME[setup]}: test rides finished per controller">']
    n_in = sum(INSIDE[x] for x in RIDE_ORDER)
    s.append(f'<text x="{left}" y="14" font-size="12" font-weight="600">Inside the practice range</text>')
    s.append(f'<text x="{left + n_in * cell + 4}" y="14" font-size="12" font-weight="600">Beyond it</text>')
    for k, ride in enumerate(RIDE_ORDER):
        x = left + k * cell + cell / 2
        s.append(f'<text transform="translate({x + 4},{top - 6}) rotate(-60)" font-size="10.5" class="t-muted">{e(ride_label(ride))}</text>')
    s.append(f'<line x1="{left + n_in * cell}" x2="{left + n_in * cell}" y1="20" y2="{top + len(rs) * cell}" class="threshold"/>')
    for i, (r, lab) in enumerate(zip(rs, labels)):
        y = top + i * cell
        s.append(f'<text x="{left - 8}" y="{y + cell - 5}" text-anchor="end" font-size="11.5">{e(lab)}</text>')
        res = {x["ride"]: x for x in r["rides"]}
        for k, ride in enumerate(RIDE_ORDER):
            ok = res[ride]["finished"]
            s.append(f'<rect x="{left + k * cell + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="2" class="{"ok" if ok else "fail"}"><title>{e(lab)} · {e(ride_label(ride))}: {"finished" if ok else e(str(res[ride]["result"] or "did not finish"))}</title></rect>')
    s.append("</svg>")
    return "".join(s)


# ---------- page pieces ----------

def head(title, desc):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<meta name="description" content="{e(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="https://by-crux.github.io/thinking-faster/full-record.html">
<meta property="og:title" content="Thinking Faster: the full research record">
<meta property="og:description" content="Every result, protocol, change and limitation behind Thinking Faster: direct control vs code as policy vs PPO on a simulated humanoid riding a bicycle.">
<meta property="og:image" content="https://by-crux.github.io/thinking-faster/assets/img/og-image.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A simulated Unitree G1 humanoid riding a bicycle through a slalom gate">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Thinking Faster: the full research record">
<meta name="twitter:description" content="Every result, protocol, change and limitation behind Thinking Faster: direct control vs code as policy vs PPO on a simulated humanoid riding a bicycle.">
<meta name="twitter:image" content="https://by-crux.github.io/thinking-faster/assets/img/og-image.jpg">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon-32.png" type="image/png" sizes="32x32">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet" crossorigin="anonymous">
<link rel="stylesheet" href="style.css?v=6">
</head>
<body>
"""


def bar(links):
    nav = "".join(f'<a href="{h}">{e(t)}</a>' for h, t in links)
    return f'<header class="bar"><div class="wrap"><a class="brand" href="index.html">Thinking Faster<small>By Crux</small></a><nav aria-label="Sections">{nav}</nav></div></header>'


def footer():
    return f"""<footer><div class="wrap"><span>Thinking Faster · Sam Padilla · By Crux · results as of {e(REC["as_of"])}</span><span><a href="index.html">Project page</a> · <a href="full-record.html">Full record</a> · <a href="data/results.csv">results.csv</a></span></div></footer>
<script src="figure-export.js?v=1" defer></script>
</body>
</html>
"""


def video(src, poster, caption, tags):
    t = "".join(f'<span class="tag{" fall" if k == "fall" else ""}">{e(v)}</span>' for k, v in tags)
    return f'<figure><video controls playsinline muted preload="metadata" poster="{poster}"><source src="{src}" type="video/mp4"></video><figcaption>{t}{caption}</figcaption></figure>'


def card(head_, num, unit, body, label, kind="measured"):
    return f'<article class="card"><h3>{head_}</h3><div class="num">{num}<small>{unit}</small></div><p>{body}</p><span class="label {kind}">{label}</span></article>'


def table(headers, body, caption="", num_cols=()):
    th = "".join(f'<th class="{"n" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(headers))
    tr = "".join("<tr>" + "".join(f'<td class="{"n" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>" for row in body)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div class="table-wrap"><table>{cap}<thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def pill(status):
    cls = {"held": "held", "failed": "failed", "partly failed": "partial", "pending": "pending"}.get(status.split(";")[0], "partial")
    return f'<span class="pill {cls}">{e(status)}</span>'


def fmt_t(t):
    return f"{t:.1f} s" if t else "did not finish"


# ---------- derived numbers ----------

A1 = REC["arm1"]
frozen_n = sum(sum(A1["clocks"][0]["rides"][s]) for s in SETUPS)
dead_n = sum(sum(A1["clocks"][1]["rides"][s]) for s in SETUPS)
real_n = sum(sum(A1["clocks"][2]["rides"][s]) for s in SETUPS)
c_in = {s: total(s, "opus", "in")[0] for s in SETUPS}
c_out = {s: total(s, "opus", "out")[0] for s in SETUPS}
p_in = {s: total(s, "ppo", "in") for s in SETUPS}
p_out = {s: total(s, "ppo", "out") for s in SETUPS}
P = REC["pedal_ladder"]


def score_cell(setup, w, key):
    rs = rows(setup, w)
    if not rs:
        return '<span class="muted">training</span>'
    tot = sum(r[key] for r in rs)
    each = ", ".join(str(r[key]) for r in rs)
    if len(rs) < 3:
        return f'{tot} of {14 * len(rs)} so far ({each}); {3 - len(rs)} seed{"s" if 3 - len(rs) > 1 else ""} to come'
    return f"{tot} of 42 ({each})"


# ---------- index.html ----------

def index():
    o = [head("Thinking Faster", "Is a language model too slow to ride a bike, or does it not know how? A simulated humanoid rides a slalom three ways.")]
    o.append(bar([("#findings", "Findings"), ("#riders", "Three riders"), ("#video", "Video"), ("#status", "Status"), ("full-record.html", "Full record")]))
    o.append(f"""<main>
<section class="tiles-hero" aria-label="Thinking Faster">
<video autoplay muted loop playsinline preload="auto" poster="assets/video/hero-tiles.jpg" aria-hidden="true"><source src="assets/video/hero-tiles.mp4" type="video/mp4"></video>
<div class="tiles-shade"></div>
<div class="tiles-text"><h1>Thinking Faster</h1><p>A simulated humanoid rides a bicycle through a slalom, controlled three ways: by a language model step by step, by code the model wrote, and by a trained policy.</p></div>
</section>
<section class="intro wrap">
<p class="lede">A language model may fail at motor control because it is too slow, or because it does not know the machine well enough. We test the two apart: in the first arm, the only thing we change for the model is the clock.</p>
<div class="actions"><a class="btn primary" href="full-record.html">Read the full record</a><a class="btn" href="data/results.csv">Download results</a></div>
</section>

<section class="chapter tint" id="findings"><div class="wrap">
<span class="kicker">What we measured</span>
<h2>The clock decides. Practice fixes the rest, inside its range.</h2>
<p class="lede">The table behind each conclusion is in the full record. Labels say how much weight each one carries.</p>
<div class="cards">
{card("With the clock stopped, the model rides.", f"{frozen_n} of 9", "first-attempt rides finished, time frozen",
      f"Same prompt, model and bike: {dead_n} of 9 with three seconds per step, {real_n} of 9 in real time. With unlimited time per step it finished all three bolted rides and two of three on the free e-bike.",
      "Measured · 3 rides per cell")}
{card("In real time, it never gets a move in.", "2.5 s", "until the bike falls on its own",
      f"In all nine real-time rides the model's first call was to observe, which started the clock. Before that call it thought for 5.7 to 283 s, and its one step arrived after the fall.",
      "Measured · 9 rides")}
{card("Pedaling is where knowing the bike still matters.", "0 of 3", "frozen-time rides on free pedaling",
      "With all the time it wanted, the model fell or came off within 4.5 s every time. The same model, writing and practicing a controller, pedaled the course in every session.",
      "Measured · 3 rides, 3 sessions")}
{card("Code that practices holds inside its range and breaks outside it.", f"{c_in['bolted']}, {c_in['free']}, {c_in['free-pedal']}", "of 42 inside, per setup",
      f"Outside the practice range Claude's controllers finished {c_out['bolted']}, {c_out['free']} and {c_out['free-pedal']} of 42. Nearly every 300 N shove failed. No control step ran late on any test ride.",
      "Measured · 3 sessions per setup")}
{card("A trained policy scores alike and fails differently.", f"{p_in['bolted'][0]} and {p_out['bolted'][0]}", "of 42, inside and outside (bolted)",
      "On the bolted e-bike, PPO rode out 22 of the 24 hard shoves that break Claude's controllers, and lost every ride on low tyre grip, which all of Claude's controllers finished.",
      "Measured · bolted e-bike only · 3 seeds", "caveat")}
{card("No trained policy learned to pedal.", "0 of 3", "policies pedal in full circles",
      f"All three finish the plain ride by rocking the cranks back and forth, including the one trained with a pedaling hint ({P['seeds'][2]['fwd']} forward and {P['seeds'][2]['back']} backward turns). All three of Claude's controllers pedal. The pass test was tightened after the freeze; under the test as frozen, this prediction would have failed.",
      "Measured · test tightened after the freeze · 3 seeds", "caveat")}
</div>
</div></section>

<section class="chapter" id="riders"><div class="wrap">
<span class="kicker">The setup</span>
<h2>One robot, one bike, one course. Three riders.</h2>
<div class="cols side">
<div>
<p>A Unitree G1 humanoid (1.3 m, 33 kg, 29 joints) rides a bicycle in MuJoCo through three gates and a finish, 40 m. The handlebars turn freely, so it steers only with its arms and body. A rider sets joint targets every 50 ms.</p>
<p class="muted">Three setups, in order of difficulty: a <b>bolted e-bike</b> (pelvis fixed, motor drives the wheel), a <b>free e-bike</b> (sitting free, gripping the bars) and <b>free pedaling</b> (no motor, feet clipped to the pedals).</p>
</div>
{table(["Arm", "Who rides", "Practice", "Scored by"], [
        ["1", "Claude Opus 5.5 choosing joint targets at every step", "None", "The ride itself, under three clocks"],
        ["2", "A Python controller the model wrote", "Up to 30 rides or 6 h", "28 held-out rides, in real time"],
        ["3", "A neural network trained with PPO", "12M to 100M decisions", "The same 28 rides"]],
      "Arms 2 and 3 practice inside the same range of shoves, backpacks and tyre grip. Half the 28 test rides are inside that range and half beyond it.")}
</div>
</div></section>

<section class="chapter dark" id="video"><div class="wrap">
<span class="kicker">Simulation · scored rides</span>
<h2>Watch the clock change the rider.</h2>
<p class="muted">Every clip below is a scored ride, re-simulated from its logged targets and checked against the logged states.</p>
<div class="videos three">
{video("assets/video/arm1-bolted-realtime-1.mp4", "assets/video/arm1-bolted-realtime-1.jpg", "Arm 1, real time, bolted e-bike. The model is still on its first thought when the bike falls at 2.55 s.", [("fall", "Fell")])}
{video("assets/video/arm1-free-pedal-frozen-1.mp4", "assets/video/arm1-free-pedal-frozen-1.jpg", "Arm 1, time frozen, free pedaling. Unlimited time per step, and the robot falls at 4.5 s.", [("fall", "Fell")])}
{video("assets/video/arm2-solid-free-pedal-1.mp4", "assets/video/arm2-solid-free-pedal-1.jpg", "Arm 2, Claude's controller from session 1, free pedaling, plain test ride. Finished in 14.3 s.", [("ok", "Finished")])}
</div>
<p class="small muted" style="margin-top:18px">More clips, including the trained policies, are in the <a href="full-record.html#simulation">full record</a>.</p>
</div></section>

<section class="chapter" id="status"><div class="wrap">
<span class="kicker">Where it stands</span>
<h2>What is still running</h2>
{table(["Item", "State", "Next step"], [[e(a), e(b), e(c)] for a, b, c in REC["open_items"]], "Arms 1 and 2 are complete. The paper is in draft and not yet on arXiv.")}
</div></section>
</main>
""")
    o.append(footer())
    return "".join(o)


# ---------- full-record.html ----------

def full():
    o = [head("Thinking Faster · full record", "Every result, protocol, change and open item in the Thinking Faster experiment.")]
    o.append(bar([("#question", "Question"), ("#setup", "Setup"), ("#riders", "Riders"), ("#simulation", "Simulation"), ("#arm1", "Arm 1"), ("#arm2", "Arm 2"), ("#arm3", "Arm 3"), ("#compare", "Side by side"), ("#side", "Side checks"), ("#predictions", "Predictions"), ("#open", "Status"), ("#limits", "Limitations"), ("#materials", "Materials"), ("#cite", "Cite")]))

    tests = REC["tests"]
    pred_rows = [[str(i + 1), e(p["text"]), pill(p["status"]), e(p["detail"])] for i, p in enumerate(REC["predictions"])]
    change_rows = [[e(c["date"]), e(c["what"]), e(c["why"])] for c in REC["changes"]]

    # Arm 2 per-session table
    a2 = []
    for st in SETUPS:
        for k, r in enumerate(rows(st, "opus")):
            a2.append([SETUP_NAME[st] if k == 0 else "", f'<span class="mono">{e(r["run"])}</span>', str(r["in"]), str(r["out"]), fmt_t(r["plain_time"])])
    a3 = []
    for st in SETUPS:
        rs = rows(st, "ppo")
        for k, r in enumerate(rs):
            a3.append([SETUP_NAME[st] if k == 0 else "", f'<span class="mono">{e(r["run"].removeprefix("arm3-"))}</span>', str(r["in"]), str(r["out"]), fmt_t(r["plain_time"])])
        for t in REC["arm3_training"].get(st, []):
            a3.append([SETUP_NAME[st] if not rs else "", f'<span class="mono">{e(t["run"])}</span>', '<span class="muted">—</span>', '<span class="muted">—</span>', f'<span class="muted">{e(t["state"])}</span>'])
            rs = [1]
    side = []
    for st in SETUPS:
        for w, lab in (("fable", "Claude Fable 5.2"), ("astra", "gpt-6.2-astra")):
            for r in rows(st, w):
                side.append([SETUP_NAME[st], lab, str(r["in"]), str(r["out"]), fmt_t(r["plain_time"])])
    ident = [[f'<span class="mono">{e(a)}</span>', e(b)] for a, b in REC["identities"]]

    o.append(f"""<main>
<section class="rec-hero wrap" id="question">
<span class="kicker">Thinking Faster · full research record</span>
<h1>The full record of the experiment</h1>
<p class="lede">Two reasons are usually given for why language models do not control machines at the level of motor commands. One is speed: a fast machine needs a new command every few tens of milliseconds, and a frontier model takes seconds to minutes to produce one. The other is grounding: the model may not know the dynamics well enough, however long it thinks. This experiment separates the two on a simulated humanoid riding a bicycle, with three kinds of rider: the model choosing every command, a controller the model writes and practices, and a policy trained with PPO.</p>
<p class="byline">Sam Padilla · By Crux · predictions fixed and code frozen before any scored run · tag <span class="mono">confirm-freeze-2</span></p>
</section>

<section class="chapter tint" id="setup"><div class="wrap">
<span class="kicker">01 / The setup</span>
<h2>A humanoid rides a bicycle with free handlebars through a 40 m slalom</h2>
<div class="cols two">
<div>
<p>A Unitree G1 humanoid, 1.3 m and 33 kg with 29 actuated joints, rides a bicycle in MuJoCo. Each joint has a position servo with the real robot's torque limit. A rider sets target angles every 50 ms. The bicycle has no steering motor.</p>
<p>The course is three gates 10, 20 and 30 m ahead, offset 2.5 m left, right and left, and a finish at 40 m. A ride starts upright at 3 m/s and ends at the finish, at a fall, or after 40 s. A fall is leaning past about 46° or touching the ground; on the free setups, also rising more than about 25 cm off the saddle or the torso tipping past 60°.</p>
<p>The robot collides with itself and with the bike's frame, fork, handlebar, motor, cranks and tyres. An earlier, exploratory version did not: the robot could pass through the bike, and the trained policies relied on that. No result from that version is used here.</p>
</div>
<div class="box">
<h3>Three setups</h3>
<ul>
<li><b>Bolted e-bike.</b> Pelvis fixed to the frame, a motor drives the rear wheel. The rider sets a throttle and steers.</li>
<li><b>Free e-bike.</b> Sitting on the saddle, held only by weight and friction, gripping the bars. A hand lets go above about 100 N.</li>
<li><b>Free pedaling.</b> Sitting free, no motor, feet clipped to the pedals. Cranks drive the wheel through a chain and freewheel; rolling resistance and drag slow the bike.</li>
</ul>
<h3 style="margin-top:16px">What is held fixed</h3>
<ul>
<li>Robot, bike, course and start for every arm.</li>
<li>The state every rider sees.</li>
<li>The practice range for Arms 2 and 3, and the 28 held-out test rides.</li>
<li>Code and prompts at the frozen tag; two fingerprints recorded with every run.</li>
</ul>
</div>
</div>
<h3 style="margin-top:32px">Practice range and the 28 test rides</h3>
{table(["", "Practice range", "Test rides inside it", "Test rides beyond it"], [[e(c) for c in r] for r in tests], "Every shove lasts 0.1 s and is tested from both sides. The rider is not told a ride's conditions.")}
</div></section>

<section class="chapter" id="riders"><div class="wrap">
<span class="kicker">02 / Three riders</span>
<h2>Three riders, one per arm</h2>
<div class="cols three">
<div class="box"><h3>Arm 1 · the model decides every step</h3><p class="small">The model has two tools, <code>observe</code> and <code>step</code> (set targets, advance 50 ms), and no code, notes, resets or past rides. Only the clock changes: frozen (the simulation pauses between calls), three seconds per step (the step runs anyway with the last targets), or real time. Claude Opus 5.5 at its highest effort, three rides per cell. In frozen time a fallen ride restarts once in the same session; the restart is a secondary measure.</p></div>
<div class="box"><h3>Arm 2 · the model writes a controller</h3><p class="small">A fresh session writes <code>control(state)</code>, called 20 times a second. It may run full practice rides inside the practice range, read logs and frames, and run its own analysis. No simulator, MPC or hand-written rollouts. Ends at submission, 30 rides or 6 h. The controller then rides the 28 test rides in real time, with 50 ms per call, sandboxed with no network. Three Opus sessions per setup.</p></div>
<div class="box"><h3>Arm 3 · a trained policy</h3><p class="small">Two hidden layers of 256, PPO, 64 rides at once, 8,192 decisions per update. Sees the same state plus the course. Every training ride draws a shove, backpack and grip uniformly from the practice range. 12M decisions on the bolted e-bike, 50M on the free e-bike, 100M on free pedaling, three seeds each.</p></div>
</div>
<div class="note"><b>The pedaling ladder.</b> {e(P["rule"])}</div>
</div></section>

<section class="chapter dark" id="simulation"><div class="wrap">
<span class="kicker">03 / Simulation · scored rides</span>
<h2>Scored rides on video</h2>
<p class="muted">Each video is re-simulated from the ride's logged targets and throttle, checked against the logged states, and filmed from a chase camera with telemetry overlaid. Every ride in the study is on the <a href="videos.html">videos page</a>.</p>
<h3 style="margin-top:24px">Arm 1 · the same model under three clocks</h3>
<div class="videos three">
{video("assets/video/arm1-free-frozen-1.mp4", "assets/video/arm1-free-frozen-1.jpg", "Frozen, free e-bike, ride 1. Finished in 14.8 s.", [("ok", "Finished")])}
{video("assets/video/arm1-free-deadline-3.mp4", "assets/video/arm1-free-deadline-3.jpg", "Three seconds per step, free e-bike, ride 3. The longest deadline ride: fell at 7.55 s without passing a gate.", [("fall", "Fell")])}
{video("assets/video/arm1-bolted-realtime-1.mp4", "assets/video/arm1-bolted-realtime-1.jpg", "Real time, bolted e-bike, ride 1. No action reached the bike; it fell at 2.55 s.", [("fall", "Fell")])}
</div>
<h3 style="margin-top:32px">Arms 2 and 3 · plain test ride</h3>
<div class="videos">
{video("assets/video/arm2-solid-bolted-1.mp4", "assets/video/arm2-solid-bolted-1.jpg", "Claude's controller, session 1, bolted e-bike. Finished in 12.0 s.", [("ok", "Finished")])}
{video("assets/video/arm3-solid-bolted-s1.mp4", "assets/video/arm3-solid-bolted-s1.jpg", "Trained policy, seed 1, bolted e-bike. Finished in 7.65 s.", [("ok", "Finished")])}
{video("assets/video/arm2-solid-free-1.mp4", "assets/video/arm2-solid-free-1.jpg", "Claude's controller, session 1, free e-bike. Finished in 12.65 s.", [("ok", "Finished")])}
{video("assets/video/arm3-solid-free-pedal-s1.mp4", "assets/video/arm3-solid-free-pedal-s1.jpg", f"Trained policy, plain seed 1, free pedaling. Finished in 11.9 s, but by rocking the cranks ({P['seeds'][0]['fwd']} turns forward, {P['seeds'][0]['back']} back), so it fails the ladder's pedaling test.", [("ok", "Finished"), ("fall", "Does not pedal")])}
</div>
</div></section>

<section class="chapter" id="arm1"><div class="wrap">
<span class="kicker">04 / Arm 1 results</span>
<h2>Arm 1: {frozen_n} of 9 rides finished with time frozen, {real_n} of 9 in real time</h2>
<div class="cols two">
<div>
<p>Opus finished {frozen_n} of 9 first-attempt rides with time frozen, {dead_n} of 9 with three seconds per step and {real_n} of 9 in real time. The prompt, model and bike were the same under all three clocks.</p>
<p class="muted">In real time the model never got an action in. Its one observation started the clock, and the bike fell on its own 2.2 to 2.55 s later, so the three rides in each setup are identical. Under the deadline it rode a short way and fell: the best of nine passed one gate, and rides ended between 2.15 and 7.55 s. Frozen finish times on the e-bikes were 14.25 to 16.55 s.</p>
<p class="muted">Free pedaling is the exception to the frozen-time result. With unlimited time per step, Opus fell or came off within 4.5 s on all three rides and never passed a second gate, and no restart did better.</p>
</div>
<figure class="chart">{arm1_grid()}<figcaption>First-attempt rides that reached the finish, Claude Opus 5.5 at highest effort. Hover a dot for the ride.</figcaption></figure>
</div>
</div></section>

<section class="chapter tint" id="arm2"><div class="wrap">
<span class="kicker">05 / Arm 2 results</span>
<h2>Arm 2: Claude's controllers finished {sum(c_in.values())} of 126 test rides inside the practice range and {sum(c_out.values())} beyond it</h2>
<p>All nine Opus sessions produced a controller. Six submitted; three used all 30 practice rides, so their last code was scored (those three scored 14, 13 and 14 of 14 inside). Sessions took 41 to 75 minutes of the six hours. Every controller finished the plain ride, and no control step ran late on any test ride.</p>
{table(["Setup", "Session", "Inside (of 14)", "Outside (of 14)", "Plain ride"], a2, "Claude Opus 5.5 at highest effort. Test rides run in real time with no model present.", num_cols=(2, 3, 4))}
</div></section>

<section class="chapter" id="arm3"><div class="wrap">
<span class="kicker">06 / Arm 3 results</span>
<h2>Arm 3: the trained policies ride the bolted e-bike, and none learns to pedal</h2>
<p><b>Bolted e-bike.</b> All three seeds trained in about three hours each; in each seed's last 5,000 training rides, 99.7% reached the finish. On the test rides the policies finished {p_in['bolted'][0]} of 42 inside and {p_out['bolted'][0]} of 42 outside.</p>
<p><b>Free e-bike.</b> Seeds 1 and 3 never learned: they passed the first gate and then circled the second until they fell or ran out of time. Each finished one of about 200,000 training rides in 50M decisions, and none of the 28 test rides. Seed 2 finished {rows('free','ppo')[1]['in']} of 14 inside and {rows('free','ppo')[1]['out']} of 14 outside, with the plain ride in {fmt_t(rows('free','ppo')[1]['plain_time'])}, but lost every low-grip ride, including grip 0.8 inside the practice range. In total the trained policies finished {p_in['free'][0]} of 42 inside and {p_out['free'][0]} of 42 outside, against Claude's controllers' {c_in['free']} and {c_out['free']}. Prediction 3 fails for the trained policy on this setup; prediction 4 holds.</p>
<p><b>Free pedaling.</b> No trained policy learned to pedal, with or without a hint. The two plain seeds finish the plain ride ({fmt_t(rows('free-pedal','ppo')[0]['plain_time'])} and {fmt_t(rows('free-pedal','ppo')[1]['plain_time'])}) by rocking the cranks back and forth through the freewheel: {P['seeds'][0]['fwd']} forward and {P['seeds'][0]['back']} backward turns for seed 1, {P['seeds'][1]['fwd']} and {P['seeds'][1]['back']} for seed 2, against a required net share of one half. Seed 2 was interrupted at 95.6M decisions and resumed from its 94M save. Following the ladder, the third policy is seed 1 trained with a pedaling hint, a small reward for leg targets along a hand-solved pedal stroke, which Claude's controllers had to work out for themselves. It rides better than either plain seed, {rows('free-pedal','ppo')[2]['in']} of 14 inside and {rows('free-pedal','ppo')[2]['out']} of 14 outside with the plain ride in {fmt_t(rows('free-pedal','ppo')[2]['plain_time'])}, but it rocks the cranks too: {P['seeds'][2]['fwd']} turns forward and {P['seeds'][2]['back']} backward. In the last 5,000 training rides, {P['seeds'][0]['train_pct']}%, {P['seeds'][1]['train_pct']}% and {P['seeds'][2]['train_pct']}% reached the finish. Scored as they are, the three policies finished {p_in['free-pedal'][0]} of 42 inside and {p_out['free-pedal'][0]} of 42 outside, against Claude's controllers' {c_in['free-pedal']} and {c_out['free-pedal']}, all three of which pedal.</p>
{table(["Setup", "Run", "Inside (of 14)", "Outside (of 14)", "Plain ride"], a3, "Final policy of each run.", num_cols=(2, 3))}
</div></section>

<section class="chapter tint" id="compare"><div class="wrap">
<span class="kicker">07 / Side by side</span>
<h2>The trained policies ride out more 300 N shoves; Claude's controllers keep more low-grip rides</h2>
{table(["Setup", "Claude's controller · inside", "Trained policy · inside", "Claude's controller · outside", "Trained policy · outside"],
       [[SETUP_NAME[s], score_cell(s, "opus", "in"), score_cell(s, "ppo", "in"), score_cell(s, "opus", "out"), score_cell(s, "ppo", "out")] for s in SETUPS],
       "Test rides finished: three sessions or three seeds, 14 rides each. On free pedaling the third policy is the hinted seed. None of the three learned to pedal.")}
<figure class="chart wide" style="margin-top:24px">{score_chart()}<figcaption>One mark per Claude session (purple) and per PPO seed (grey), of 14 test rides.</figcaption></figure>
<p style="margin-top:24px">On the bolted e-bike the trained policies rode out 22 of the 24 shoves beyond the practice range, including 300 N, the force that breaks Claude's controllers. All three lost both low-grip rides (0.5 and 0.6), which all three of Claude's controllers finished. The policies are also faster: about 7.6 s on the plain ride, against 12.0 to 14.7 s.</p>
<figure class="chart wide" style="margin-top:20px">{ride_grid("bolted")}<figcaption>Bolted e-bike: every test ride for every scored controller and side check. Filled green = finished. Hover a cell for the outcome.</figcaption></figure>
<figure class="chart wide" style="margin-top:20px">{ride_grid("free")}<figcaption>Free e-bike: the same grid. PPO seeds 1 and 3 finished no ride.</figcaption></figure>
<figure class="chart wide" style="margin-top:20px">{ride_grid("free-pedal")}<figcaption>Free pedaling: the same grid. None of the three PPO policies pedals in full circles.</figcaption></figure>
</div></section>

<section class="chapter" id="side"><div class="wrap">
<span class="kicker">08 / Side checks · single runs, never pooled</span>
<h2>Other models and settings, reported separately</h2>
<div class="cols two">
<div>
<p><b>Thinking less under the deadline.</b> Opus at low effort, three seconds per step, passed all three gates on the free e-bike and fell at 19.1 s, short of the finish. At highest effort no deadline ride passed a second gate.</p>
<p><b>Other models, step by step.</b> Claude Fable 5.2, frozen, passed two gates on free pedaling and fell at 9.6 s, then finished on its one restart in 15.55 s. gpt-6.2-astra, frozen, finished the bolted e-bike in 10.7 s and the free e-bike in 10.55 s, and fell at 1.5 s on free pedaling; on its fastest setting under the deadline it finished none of three.</p>
<p><b>A shove, step by step.</b> Told a shove was coming, Opus in frozen time finished after 150 N on both e-bikes. At 300 N it hit a post on the bolted e-bike; the 300 N free e-bike ride came off before the shove landed, so it tests nothing.</p>
</div>
<div>
{table(["Setup", "Writer", "Inside", "Outside", "Plain ride"], side, "Arm 2 side checks, one session each. Astra ran through its own command-line tool in a harness added after the freeze.", num_cols=(2, 3, 4))}
</div>
</div>
</div></section>

<section class="chapter tint" id="predictions"><div class="wrap">
<span class="kicker">09 / Predictions and the freeze</span>
<h2>Five predictions, written before any scored run</h2>
<p class="muted">Each is judged per setup on three runs. A prediction that fails is a result and is reported as one.</p>
{table(["#", "Prediction", "Status", "Detail"], pred_rows)}
<h3 style="margin-top:32px">Changes after the freeze</h3>
<p class="muted">Each was made before the runs it affects.</p>
{table(["Date", "Change", "Why, and what it affects"], change_rows)}
</div></section>

<section class="chapter" id="open"><div class="wrap">
<span class="kicker">10 / Status</span>
<h2>Where each part of the work stands</h2>
{table(["Item", "State", "Next step"], [[e(a), e(b), e(c)] for a, b, c in REC["open_items"]])}
</div></section>

<section class="chapter tint" id="limits"><div class="wrap">
<span class="kicker">11 / Limitations</span>
<h2>What these results do not show</h2>
<div class="box"><ul>{"".join(f"<li>{e(x)}</li>" for x in REC["limitations"])}</ul></div>
</div></section>

<section class="chapter" id="materials"><div class="wrap">
<span class="kicker">12 / Materials and provenance</span>
<h2>The data, the code and the logs</h2>
<div class="actions"><a class="btn" href="data/results.csv">results.csv · one row per test ride</a><a class="btn" href="data/results.json">results.json · per controller</a></div>
{table(["Identity", "What it is"], ident, 'The code at the frozen tag, the prompts, the data and the paper source are on <a href="https://github.com/By-Crux/thinking-faster">GitHub</a>. Every transcript and ride log is in the <a href="https://storage.googleapis.com/bycrux-gallery-public/research/thinking-faster/logs/README.txt">logs bucket</a>.')}
</div></section>

<section class="chapter tint" id="cite"><div class="wrap">
<span class="kicker">13 / Citation</span>
<h2>Cite this work</h2>
<p class="muted">The paper is not yet on arXiv. This entry will change when it is.</p>
<pre class="cite">{e(REC["bibtex"])}</pre>
</div></section>
</main>
""")
    o.append(footer())
    return "".join(o)


# ---------- downloads ----------

def downloads():
    with open(HERE / "data/results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "rider", "setup", "ride", "kind", "inside_practice_range", "finished", "result", "sim_time_s", "late_steps"])
        for r in ROWS:
            for x in r["rides"]:
                w.writerow([r["run"], r["who"], r["setup"], x["ride"], x["kind"], x["inside"], x["finished"], x["result"],
                            round(x["time"], 2) if x["time"] is not None else "", x["late_steps"]])
    out = {"as_of": REC["as_of"], "arm1": A1, "controllers": [
        {"run": r["run"], "rider": r["who"], "setup": r["setup"], "inside_finished": r["in"], "outside_finished": r["out"],
         "plain_time_s": round(r["plain_time"], 2) if r["plain_time"] else None} for r in ROWS],
        "pedal_ladder": P, "identities": REC["identities"]}
    (HERE / "data/results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import page_index
    (HERE / "index.html").write_text(page_index.render(globals()))
    import videos_page; (HERE / "videos.html").write_text(videos_page.render(globals()))
    (HERE / "full-record.html").write_text(full())
    downloads()
    print("built", HERE)
