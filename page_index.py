"""The project page (index.html), in a paper-like layout. Called from build.py with its globals."""

import html
import json
from pathlib import Path

e = html.escape
HERE = Path(__file__).resolve().parent
REPO = "https://github.com/By-Crux/thinking-faster"

WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
C_CLAUDE = "#4b3fd6"   # Claude's controllers
C_PPO = "#b9b9c6"      # trained policies
C_SIDE = "#d9d6f5"     # side checks
INK, MUTED, LINE = "#2e2e38", "#6b6b78", "#e6e6ec"

CRANKS = [  # plain test ride, forward / backward crank turns (crank.py on the Mini)
    ("Claude session 1", 9.8, 0.0, "claude"), ("Claude session 2", 10.3, 0.0, "claude"), ("Claude session 3", 9.0, 0.0, "claude"),
    ("Fable (side check)", 10.5, 0.0, "side"), ("Astra (side check)", 10.1, 0.0, "side"),
    ("PPO seed 1", 4.0, 4.1, "ppo"), ("PPO seed 2", 1.8, 1.6, "ppo"), ("PPO seed 1, hinted", 2.6, 2.6, "ppo"),
]


def svg_text(x, y, s, size=12, anchor="start", weight=400, fill=INK, mono=False, extra=""):
    fam = "JetBrains Mono, ui-monospace, monospace" if mono else "Archivo, Helvetica, Arial, sans-serif"
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}" font-family="{fam}" {extra}>{e(str(s))}</text>'


def hbar_chart(groups, maxv, W=760, label_w=210, unit="", title=None):
    """groups: [(group_label or None, [(label, value, color, bold)])]; horizontal bars like a results figure."""
    rowh, gap = 24, 14
    h = 10 + sum((18 if g else 0) + len(items) * rowh + gap for g, items in groups)
    bw = W - label_w - 60
    s = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{e(title or "chart")}">']
    y = 10
    for g, items in groups:
        if g:
            s.append(svg_text(0, y + 11, g.upper(), 10, fill=MUTED, mono=True, extra='letter-spacing="0.08em"'))
            y += 18
        for label, v, col, bold in items:
            s.append(svg_text(0, y + 15, label, 13, weight=600 if bold else 400, fill=col if bold else INK))
            w = max(2, bw * v / maxv)
            s.append(f'<rect x="{label_w}" y="{y + 4}" width="{w:.1f}" height="14" rx="2" fill="{col}"/>')
            s.append(svg_text(label_w + w + 8, y + 15, f"{v:g}{unit}", 12, mono=True, weight=600 if bold else 400))
            y += rowh
        y += gap
    s.append("</svg>")
    return "".join(s)


def score_figure(g):
    rows, SETUP_NAME = g["rows"], g["SETUP_NAME"]
    out = []
    for key, lab in (("in", "Inside the practice range"), ("out", "Beyond it")):
        groups = []
        for st in ("bolted", "free", "free-pedal"):
            items = []
            c = sum(r[key] for r in rows(st, "opus"))
            p = sum(r[key] for r in rows(st, "ppo"))
            items.append(("Claude's controller", c, C_CLAUDE, True))
            items.append(("Trained policy (PPO)", p, C_PPO, False))
            groups.append((SETUP_NAME[st], items))
        out.append(f'<div class="fig-col"><div class="fig-sub">{lab}</div>{hbar_chart(groups, 42, W=440, label_w=150, unit="", title=lab)}</div>')
    return '<div class="fig-cols">' + "".join(out) + "</div>"


def training_figure(g):
    data = json.loads((HERE / "data/training.json").read_text())
    panels = [("bolted", "Bolted e-bike", 12, ["solid-bolted-s1", "solid-bolted-s2", "solid-bolted-s3"]),
              ("free", "Free e-bike", 50, ["solid-free-s1", "solid-free-s2", "solid-free-s3"]),
              ("free-pedal", "Free pedaling", 100, ["solid-free-pedal-s1", "solid-free-pedal-s2", "solid-free-pedal-s1-reference"])]
    W, H, pl, pb, pt = 300, 210, 38, 34, 26
    cols = ["#2e2e38", "#8a8a99", "#c4c4cf"]
    out = []
    for key, name, xmax, runs in panels:
        s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{name}: training rides finished against decisions">']
        s.append(svg_text(pl, 14, name, 13, weight=600))
        pw, ph = W - pl - 10, H - pt - pb
        for v in (0, 50, 100):
            y = pt + ph - v / 100 * ph
            s.append(f'<line x1="{pl}" x2="{pl + pw}" y1="{y}" y2="{y}" stroke="{LINE}"/>')
            s.append(svg_text(pl - 6, y + 4, f"{v}%", 10, "end", fill=MUTED, mono=True))
        for v in (0, xmax / 2, xmax):
            x = pl + v / xmax * pw
            s.append(svg_text(x, pt + ph + 16, f"{v:g}M", 10, "middle", fill=MUTED, mono=True))
        for i, rn in enumerate(runs):
            pts = data[rn]
            scale = 100 / pts[-1][0] if pts[-1][0] > xmax * 1.005 else 1  # the resumed seed overlaps 94M-95.6M
            d = " ".join(f"{pl + min(xmax, x * scale) / xmax * pw:.1f},{pt + ph - y / 100 * ph:.1f}" for x, y in pts)
            dash = ' stroke-dasharray="5 3"' if rn.endswith("reference") else ""
            s.append(f'<polyline points="{d}" fill="none" stroke="{cols[i]}" stroke-width="2"{dash}/>')
        s.append("</svg>")
        legend = {"bolted": "Seeds 1, 2, 3", "free": "Seeds 1 and 3 stay at 0%", "free-pedal": "Plain seeds 1, 2; hinted seed dashed"}[key]
        out.append(f'<div class="fig-col">{"".join(s)}<div class="fig-note">{legend}</div></div>')
    return '<div class="fig-cols three">' + "".join(out) + "</div>"


def crank_figure():
    W, label_w, rowh = 760, 170, 26
    maxv = 11
    bw = (W - label_w - 40) / 2
    h = 34 + len(CRANKS) * rowh + 10
    s = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="Crank turns on the plain ride, forward and backward">']
    mid = label_w + bw
    s.append(svg_text(mid - 8, 14, "← backward turns", 11, "end", fill=MUTED))
    s.append(svg_text(mid + 8, 14, "forward turns →", 11, fill=MUTED))
    s.append(f'<line x1="{mid}" x2="{mid}" y1="22" y2="{h - 6}" stroke="{INK}"/>')
    y = 30
    for lab, f, b, kind in CRANKS:
        col = {"claude": C_CLAUDE, "side": "#a59ce9", "ppo": "#8a8a99"}[kind]
        s.append(svg_text(0, y + 15, lab, 13, weight=600 if kind == "claude" else 400, fill=C_CLAUDE if kind == "claude" else INK))
        wf, wb = bw * f / maxv, bw * b / maxv
        s.append(f'<rect x="{mid}" y="{y + 4}" width="{wf:.1f}" height="14" rx="2" fill="{col}"/>')
        if b:
            s.append(f'<rect x="{mid - wb:.1f}" y="{y + 4}" width="{wb:.1f}" height="14" rx="2" fill="{col}" opacity="0.55"/>')
            s.append(svg_text(mid - wb - 6, y + 15, f"{b:.1f}", 11, "end", mono=True))
        s.append(svg_text(mid + wf + 6, y + 15, f"{f:.1f}", 11, mono=True))
        y += rowh
    s.append("</svg>")
    return "".join(s)


def clock_figure(g):
    A1 = g["REC"]["arm1"]
    SET = ("bolted", "free", "free-pedal")
    groups = [(None, [(c["name"], sum(sum(c["rides"][s]) for s in SET), C_CLAUDE if i == 0 else C_PPO, i == 0)]) for i, c in enumerate(A1["clocks"])]
    return hbar_chart(groups, 9, W=380, label_w=150, title="Arm 1 rides finished of 9 by clock")


def vid(src, poster, title, pct=None, status=None, ok=True, desc=""):
    p = f'<span class="vpct">{e(pct)}</span>' if pct else ""
    st = f'<span class="vstatus {"ok" if ok else "bad"}">{e(status)}</span>' if status else ""
    return (f'<figure class="vcard"><video controls playsinline muted loop preload="metadata" poster="{poster}"><source src="{src}" type="video/mp4"></video>'
            f'<figcaption><div class="vhead"><span class="vtitle">{title}</span>{p}</div>{st}<p>{e(desc)}</p></figcaption></figure>')


def render(g):
    rows, p_in, p_out, c_in, c_out = g["rows"], g["p_in"], g["p_out"], g["c_in"], g["c_out"]
    REC, ride_grid, table, pill = g["REC"], g["ride_grid"], g["table"], g["pill"]
    A1 = REC["arm1"]
    frozen = sum(sum(A1["clocks"][0]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    dead = sum(sum(A1["clocks"][1]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    real = sum(sum(A1["clocks"][2]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    ped_frozen = sum(A1["clocks"][0]["rides"]["free-pedal"])
    n_claude_pedal = sum(1 for _, f, b, k in CRANKS if k == "claude" and f > 0 and (f - b) >= 0.5 * (f + b))
    n_ppo = len(REC["pedal_ladder"]["seeds"])
    F = iter(range(1, 100))  # figures number themselves in page order
    fmt_t = g["fmt_t"]
    t2 = lambda t: ((lambda x: x[:-1] if x.endswith("0") else x)(f"{t:.2f}") + " s") if t else "did not finish"
    a2_rows = []
    for st, name in (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling")):
        for k, r in enumerate(rows(st, "opus")):
            a2_rows.append([name if k == 0 else "", f"Session {k + 1}", str(r["in"]), str(r["out"]), t2(r["plain_time"])])
    cl = [f for _, f, b, k in CRANKS if k == "claude"]
    crank_claude = ", ".join(f"{x:.1f}" for x in cl[:-1]) + f" and {cl[-1]:.1f}"
    def fin(st, w, test):
        rs = rows(st, w)
        got = sum(x["finished"] for r in rs for x in r["rides"] if test(x["ride"]))
        n = sum(1 for r in rs for x in r["rides"] if test(x["ride"]))
        return f"{got} of {n}"
    s300 = lambda n: n.startswith("shove-") and "-300N-" in n
    lowg = lambda n: n in ("grip-0.5", "grip-0.6")
    c300 = [x["finished"] for st in ("bolted", "free", "free-pedal") for r in rows(st, "opus") for x in r["rides"] if s300(x["ride"])]
    c300_lost, c300_n = len(c300) - sum(c300), len(c300)
    profile_rows = [[name, fin(st, "opus", s300), fin(st, "ppo", s300), fin(st, "opus", lowg), fin(st, "ppo", lowg)]
                    for st, name in (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling"))]
    pred_rows = [[str(i + 1), e(p["text"]), pill(p["status"]), e(p["detail"])] for i, p in enumerate(REC["predictions"])]
    V = "assets/video/"

    score_rows = []
    for st, name in (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling")):
        def cell(w, k):
            rs = rows(st, w)
            return f'<b>{sum(r[k] for r in rs)}</b> <span class="muted">({", ".join(str(r[k]) for r in rs)})</span>'
        score_rows.append([name, cell("opus", "in"), cell("ppo", "in"), cell("opus", "out"), cell("ppo", "out")])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thinking Faster</title>
<meta name="description" content="A simulated humanoid rides a bicycle through a slalom, controlled by a language model step by step, by code the model wrote, and by a trained policy.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="paper.css?v=10">
</head>
<body>

<header class="hero">
  <video autoplay muted loop playsinline preload="auto" poster="{V}hero-tiles.jpg" aria-hidden="true"><source src="{V}hero-tiles.mp4" type="video/mp4"></video>
  <div class="hero-shade"></div>
  <div class="hero-inner">
    <h1>Thinking Faster</h1>
    <p class="hero-sub">The limits of frontier models in direct dynamics control, beyond latency.</p>
    <p class="hero-authors">Sam Padilla</p>
    <p class="hero-affil"><a href="https://bycrux.com/research"><svg class="crux-mark" viewBox="0 0 160 160" aria-hidden="true"><path d="M57 0 439 574 80 1118H328L454 914Q506 830 546 753Q560 724 576 695Q590 724 604 753Q640 830 694 914L823 1118H1067L703 566L1084 0H837L687 238Q635 321 596 396Q582 423 568 449Q555 423 542 396Q506 321 454 238L302 0Z" transform="translate(28.9714 130) scale(0.089445 -0.089445)" fill="currentColor"/><circle cx="80" cy="80" r="17" fill="#e91e8c"/></svg>By Crux</a></p>
    <nav class="ctas">
      <span class="cta disabled" title="Coming soon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h6"/></svg>Paper <small>coming soon</small></span>
      <a class="cta" href="#results"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/></svg>Results</a>
      <a class="cta" href="{REPO}"><svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.78 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.39-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z"/></svg>Repo</a>
    </nav>
  </div>
</header>

<main>
<section class="sec">
  <h2>Abstract</h2>
  <p>Two reasons are usually given for why large language models do not control machines at the level of motor commands. One is speed: a fast machine needs a new command every few tens of milliseconds, and a frontier model takes seconds to minutes to produce one. The other is grounding: the model may not know the dynamics well enough to choose those commands, however long it thinks. The two call for different remedies, and they are rarely tested apart. We test them apart on bicycle riding, a clear case of fast control that depends on the dynamics: the rider has to act every 50 milliseconds, and the bike stays up only through how the rider steers and shifts its weight. A simulated Unitree G1 humanoid rides a bicycle through a slalom in three setups. In the first arm, Claude Opus 5.5 chooses joint targets at every step, and the only thing we change is the clock. In the second, the same model writes a controller in code and practices it. In the third, a neural network is trained with reinforcement learning. The last two are scored on the same 28 held-out rides, half inside the conditions they practiced on and half beyond them.</p>
  <div class="highlights">
    <h3>Highlights</h3>
    <ul>
      <li><b>With time frozen the model rode. With the clock running it did not.</b> Opus finished {frozen} of 9 first-attempt rides when the simulation waited for it, {dead} of 9 with three seconds per step, and {real} of 9 in real time. Same model, prompt and bike.</li>
      <li><b>Pedaling took practice, not time.</b> Riding step by step with unlimited time, the model finished {ped_frozen} of 3 free pedaling rides. The controllers it wrote and practiced finished {c_in['free-pedal']} of 42 test rides inside the practice range.</li>
      <li><b>On the free e-bike, Claude's controllers beat the trained policies.</b> Inside the practice range they finished {c_in['free']} of 42 test rides, against {p_in['free'][0]} for the policies. Two of the three PPO seeds never learned the task in 50M decisions.</li>
      <li><b>No trained policy learned to pedal.</b> All {WORDS[n_claude_pedal]} of Claude's controllers turn the cranks in full circles. The {WORDS[n_ppo]} policies, including one trained with a pedaling hint, move the bike by rocking the cranks back and forth.</li>
    </ul>
  </div>
</section>

<section class="sec" id="method">
  <h2>Method</h2>
  <p>A simulated Unitree G1 humanoid (1.3 m, 33 kg, 29 actuated joints) rides a bicycle in MuJoCo through a 40 m slalom: three gates 10, 20 and 30 m ahead, offset 2.5 m to the left, right and left, then a finish. Each joint has a position servo with the real robot's torque limit, and a rider sets the joints' target angles every 50 ms. The handlebars turn freely, so the robot steers only with its arms and body. A ride starts upright at 3 m/s and ends at the finish, at a fall, or after 40 s. The robot collides with every part of the bike and with itself.</p>
  <p>The course is ridden in three setups, in order of difficulty.</p>
  <ul class="plain">
    <li><b>Bolted e-bike.</b> The robot's pelvis is fixed to the frame and a motor drives the rear wheel. The rider sets a throttle and steers.</li>
    <li><b>Free e-bike.</b> The robot sits on the saddle, held there only by its weight and friction, and grips the handlebar. A hand lets go if pulled harder than about 100 N.</li>
    <li><b>Free pedaling.</b> No motor. The feet are clipped to the pedals, and the cranks drive the rear wheel through a chain and a freewheel, so the rider has to pedal to keep moving.</li>
  </ul>
  <h3 class="sub">Three riders</h3>
  <p>We call each way of riding an arm. All three ride the same robot, bike and course and see the same state.</p>
  <div class="arms">
    <div class="arm"><span class="arm-n">Arm 1</span><h4>The model decides every step</h4>
      <p>Claude Opus 5.5, at its highest reasoning effort, is given two tools. <code>observe</code> returns the full state; <code>step</code> sets joint targets and advances the simulation 50 ms. It cannot run code, keep notes, reset or see a past ride. The only thing we change is the clock: <b>frozen</b> (the simulation waits for the model), <b>three seconds per step</b> (the step runs anyway with the last targets), or <b>real time</b>.</p>
      <dl><dt>Practice</dt><dd>None. Every ride is a first attempt.</dd><dt>Scored</dt><dd>Three rides per clock and setup.</dd></dl></div>
    <div class="arm"><span class="arm-n">Arm 2</span><h4>The model writes a controller</h4>
      <p>In a fresh session the same model writes a Python function, <code>control(state)</code>, that the simulation calls 20 times a second. It practices by running full rides under conditions it picks from the practice range, reading their logs and frames, and running its own analysis. It has no access to the simulator or its model files.</p>
      <dl><dt>Practice</dt><dd>Up to 30 rides or 6 hours.</dd><dt>Scored</dt><dd>On the 28 test rides, in real time with 50 ms per call and no model present. Three sessions per setup.</dd></dl></div>
    <div class="arm"><span class="arm-n">Arm 3</span><h4>A trained policy</h4>
      <p>A neural network with two hidden layers of 256 units is trained with PPO. It sees the same state plus the course, and every training ride draws a shove, a backpack and a tyre grip from the same practice range Arm 2 may use.</p>
      <dl><dt>Practice</dt><dd>12M decisions on the bolted e-bike, 50M on the free e-bike, 100M on free pedaling.</dd><dt>Scored</dt><dd>On the same 28 test rides. Three seeds per setup.</dd></dl></div>
  </div>
  <h3 class="sub">Practice range and test rides</h3>
  <p>A ride can be made harder with a 0.1 s sideways shove on the torso, a backpack, or lower tyre grip. Arms 2 and 3 practice only inside a fixed range of these. They are then scored on 28 held-out rides they never see: 14 inside the practice range and 14 beyond it. The rider is not told a ride's conditions.</p>
  {table(["", "Practice range", "Test rides inside it", "Test rides beyond it"], [[e(c) for c in r] for r in REC["tests"]], "Every shove is tested from both sides.")}
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm1-bolted-frozen-1.mp4", V + "arm1-bolted-frozen-1.jpg", "Arm 1 · model decides every step", None, "Finished in 14.25 s", True, "Claude Opus 5.5 sets joint targets 20 times a simulated second, with time frozen between moves. Bolted e-bike.")}
      {vid(V + "arm2-solid-free-pedal-1.mp4", V + "arm2-solid-free-pedal-1.jpg", "Arm 2 · controller the model wrote", None, "Finished in 14.3 s", True, "Python controller from session 1 on the plain test ride, running in real time with no model present. Free pedaling.")}
      {vid(V + "arm3-solid-bolted-s1.mp4", V + "arm3-solid-bolted-s1.jpg", "Arm 3 · trained policy", None, "Finished in 7.65 s", True, "PPO policy, seed 1, after 12M decisions, on the same plain test ride. Bolted e-bike.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> The three riders. Every clip is a scored ride, re-simulated from its log.</figcaption>
  </figure>
</section>

<section class="sec" id="results">
  <h2>Arm 1 · The model decides every step</h2>
  <p>With time frozen between steps, Opus finished {frozen} of 9 first-attempt rides. With three seconds per step it finished {dead}, and in real time {real}. In real time it made one observation and was still thinking when the bike fell on its own, about 2.5 s in; that first thought took {e(A1['first_thought'])} in the transcripts we opened. Under the deadline it rode a little and fell: the best of nine rides passed one gate.</p>
  <figure class="panel">
    <div class="fig-cols"><div class="fig-col"><div class="fig-sub">Rides finished, of 9</div>{clock_figure(g)}</div>
    <div class="fig-col"><div class="fig-sub">By setup, three rides each</div>{ride_dots(g)}</div></div>
    <figcaption><b>Figure {next(F)}.</b> First-attempt rides that reached the finish, Claude Opus 5.5 at its highest effort. Only the clock changes between rows.</figcaption>
  </figure>
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm1-free-frozen-1.mp4", V + "arm1-free-frozen-1.jpg", "Frozen", f"{frozen} of 9", "Finished in 14.8 s", True, "Free e-bike. The model takes as long as it likes before each step.")}
      {vid(V + "arm1-free-deadline-3.mp4", V + "arm1-free-deadline-3.jpg", "Three seconds per step", f"{dead} of 9", "Fell at 7.55 s", False, "Free e-bike. The longest deadline ride; it never passed a gate.")}
      {vid(V + "arm1-bolted-realtime-1.mp4", V + "arm1-bolted-realtime-1.jpg", "Real time", f"{real} of 9", "Fell at 2.55 s", False, "Bolted e-bike. No action reached the bike before it fell.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> The same model under the three clocks. The count is rides finished across all three setups.</figcaption>
  </figure>
  <p>Free pedaling is the exception. With unlimited time per step, Opus fell or came off within 4.5 s on all three rides. Removing the clock was not enough there.</p>
</section>

<section class="sec" id="arm2">
  <h2>Arm 2 · The model writes a controller</h2>
  <p>All nine Opus sessions produced a controller. Six submitted one; three used all 30 practice rides without submitting, so the code their last ride ran was scored. Inside the practice range the controllers finished {c_in['bolted']}, {c_in['free']} and {c_in['free-pedal']} of 42 test rides on the three setups. Beyond it they finished {c_out['bolted']}, {c_out['free']} and {c_out['free-pedal']}, and the hardest shoves did the most damage: they lost {c300_lost} of the {c300_n} rides with a 300 N shove. No control step ran late on any test ride.</p>
  {table(["Setup", "Session", "Inside (of 14)", "Beyond (of 14)", "Plain ride"], a2_rows, "Claude Opus 5.5 at its highest effort. Test rides run in real time, 50 ms per call, with no model present.", num_cols=(2, 3, 4))}
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm2-solid-bolted-1.mp4", V + "arm2-solid-bolted-1.jpg", "Bolted e-bike", f"{c_in['bolted']} of 42", "Finished in 12.0 s", True, "Session 1, plain test ride.")}
      {vid(V + "arm2-solid-free-1.mp4", V + "arm2-solid-free-1.jpg", "Free e-bike", f"{c_in['free']} of 42", "Finished in 12.65 s", True, "Session 1, plain test ride.")}
      {vid(V + "arm2-solid-free-pedal-1.mp4", V + "arm2-solid-free-pedal-1.jpg", "Free pedaling", f"{c_in['free-pedal']} of 42", "Finished in 14.3 s", True, "Session 1, plain test ride. It pedals in full circles.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> Claude's controllers, running with no model present. The count is test rides finished inside the practice range across the three sessions.</figcaption>
  </figure>
  <p>On free pedaling, where the same model riding step by step finished none of three rides, every controller pedals the course. On the plain ride they turned the cranks {crank_claude} times forward and never backward.</p>
</section>

<section class="sec" id="arm3">
  <h2>Arm 3 · A trained policy</h2>
  <p>PPO trains on the same practice range for a fixed budget per setup. On the bolted e-bike all three seeds learned within 12M decisions. On the free e-bike two of three seeds never finished a single training ride in 50M decisions, and finished none of the 28 test rides; the third finished the plain ride in 7.6 s. On free pedaling every policy finishes the course, but none pedals.</p>
  <figure class="panel">
    {training_figure(g)}
    <figcaption><b>Figure {next(F)}.</b> Share of the last 5,000 training rides that reached the finish, against decisions trained.</figcaption>
  </figure>

  <h3 class="sub">Learning to pedal</h3>
  <p>On free pedaling the rider has to turn the cranks itself. The freewheel leaves a way around that: rock the cranks back and forth, and each quick forward push drives the wheel while each backward swing slips, like a ratchet. A rider can finish the course that way without ever turning a full circle. So we count a policy as pedaling only if it finishes the plain ride and its net forward crank rotation is at least half of all crank travel. Ratcheting fails that test, because the backward swings cancel the forward ones.</p>
  <p>The first two PPO seeds, trained plainly, both ratcheted. We set the test after watching the first of them do it at 44M decisions, while both were still training; under the test as first frozen, which was only finishing the ride, they would have counted as pedaling. Following the ladder fixed in advance, a third seed was trained with a small reward for following a hand-solved pedal stroke. It ratcheted too. All of Claude's controllers turn the cranks forward only.</p>
  <figure class="panel">
    {crank_figure()}
    <figcaption><b>Figure {next(F)}.</b> Crank turns on the plain test ride. Claude's three controllers and both side-check models turn the cranks forward only; all three PPO policies turn them about as far backward as forward.</figcaption>
  </figure>
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm2-solid-free-pedal-1.mp4", V + "arm2-solid-free-pedal-1.jpg", "Claude's controller", "Pedals", "9.8 turns forward, 0 back", True, "Session 1. Finished the plain ride in 14.3 s.")}
      {vid(V + "arm3-solid-free-pedal-s1.mp4", V + "arm3-solid-free-pedal-s1.jpg", "PPO seed 1", "Ratchets", "4.0 forward, 4.1 back", False, "Plain seed, 100M decisions. Finished in 11.9 s.")}
      {vid(V + "arm3-solid-free-pedal-s1-reference.mp4", V + "arm3-solid-free-pedal-s1-reference.jpg", "PPO seed 1, hinted", "Ratchets", "2.6 forward, 2.6 back", False, "Trained with a pedal-stroke reward, 100M decisions. Finished in 9.65 s.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> Free pedaling, plain test ride. Claude's controller turns the cranks in circles; the plain and the hinted PPO policies ratchet.</figcaption>
  </figure>

  <h3 class="sub">Against Claude's controllers</h3>
  <p>Both ride the same 28 test rides. Inside the practice range the trained policies finished {p_in['bolted'][0]}, {p_in['free'][0]} and {p_in['free-pedal'][0]} of 42 on the three setups, against {c_in['bolted']}, {c_in['free']} and {c_in['free-pedal']} for Claude's controllers. Beyond it they finished {p_out['bolted'][0]}, {p_out['free'][0]} and {p_out['free-pedal'][0]}, against {c_out['bolted']}, {c_out['free']} and {c_out['free-pedal']}.</p>
  <figure class="panel">
    {score_figure(g)}
    <figcaption><b>Figure {next(F)}.</b> Test rides finished, of 42 per setup: three Claude Opus 5.5 sessions or three PPO seeds, 14 rides each.</figcaption>
  </figure>
  {table(["Setup", "Claude's controller · inside", "Trained policy · inside", "Claude's controller · beyond", "Trained policy · beyond"], score_rows, "Totals of 42, with per-session or per-seed counts of 14 in brackets. On free pedaling the third policy is the hinted seed.")}
  <p>The two kinds of controller lose different rides. On every setup the trained policies rode out more of the hardest shoves, and Claude's controllers kept more of the low-grip rides. On the e-bikes the policies that learned were also faster: about 7.6 s on the plain ride, against 12.0 to 14.7 s for Claude's controllers.</p>
  {table(["Setup", "300 N shoves · Claude", "300 N shoves · PPO", "Grip 0.5 and 0.6 · Claude", "Grip 0.5 and 0.6 · PPO"], profile_rows, "Rides finished across three sessions or three seeds: four 300 N shoves and two low-grip rides each, all beyond the practice range. On the free e-bike two of the three PPO seeds finished no test ride at all.")}
  <figure class="panel scroll">{ride_grid("bolted")}<figcaption><b>Figure {next(F)}.</b> Bolted e-bike: every test ride for every controller. Filled = finished.</figcaption></figure>
  <figure class="panel scroll">{ride_grid("free")}<figcaption><b>Figure {next(F)}.</b> Free e-bike.</figcaption></figure>
  <figure class="panel scroll">{ride_grid("free-pedal")}<figcaption><b>Figure {next(F)}.</b> Free pedaling. None of the three PPO policies pedals.</figcaption></figure>
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm2-solid-free-1.mp4", V + "arm2-solid-free-1.jpg", "Claude's controller", f"{c_in['free']} of 42", "Finished in 12.65 s", True, "Session 1 on the free e-bike, plain test ride.")}
      {vid(V + "arm3-solid-free-s2.mp4", V + "arm3-solid-free-s2.jpg", "PPO seed 2", f"{rows('free', 'ppo')[1]['in']} of 14", "Finished in 7.6 s", True, "The one free e-bike seed that learned. Fast, but it lost every grip ride.")}
      {vid(V + "arm3-solid-free-s1.mp4", V + "arm3-solid-free-s1.jpg", "PPO seed 1", f"{rows('free', 'ppo')[0]['in']} of 14", "Fell at 29.35 s", False, "Never finished a training ride in 50M decisions, and no test ride.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> Free e-bike, plain test ride. The count is test rides finished inside the practice range.</figcaption>
  </figure>
</section>

<section class="sec" id="conclusions">
  <h2>Conclusions and limitations</h2>
  <p><b>The clock is the first obstacle.</b> The same model, prompt and bike went from {frozen} of 9 rides finished to {dead} of 9 when the clock ran. In real time it never got an action in.</p>
  <p><b>Removing the clock is not enough on its own.</b> With unlimited time per step the model rode both e-bikes but fell on every free pedaling ride. Writing a controller and practicing it fixed that: every controller pedals.</p>
  <p><b>Code that practices holds up against a trained policy inside its range.</b> Claude's controllers finished {c_in['bolted']}, {c_in['free']} and {c_in['free-pedal']} of 42 test rides inside the practice range, against {p_in['bolted'][0]}, {p_in['free'][0]} and {p_in['free-pedal'][0]} for PPO, and no trained policy learned to pedal.</p>
  <p><b>Both break beyond the range, in different places.</b> Claude's controllers fall to the hardest shoves. The policies fall on low grip.</p>
  <h3 class="sub">Predictions</h3>
  <p>Five predictions were written before any scored run, each judged per setup on three runs. A prediction that fails is reported as a result.</p>
  {table(["#", "Prediction", "Status", "Detail"], pred_rows)}
  <p class="small muted">Side checks with Claude Fable 5.2 and gpt-6.2-astra are single runs and are not pooled with the scored ones. Every change made after the freeze, and why, is listed in the <a href="full-record.html#predictions">full record</a>.</p>
  <h3 class="sub">Limitations</h3>
  <ul class="plain">{"".join(f"<li>{e(x)}</li>" for x in REC["limitations"])}</ul>
  <p><a href="full-record.html">Full record</a> · <a href="data/results.csv">results.csv</a> · <a href="data/results.json">results.json</a></p>
</section>

<section class="sec">
  <h2>BibTeX</h2>
  <div class="bib"><button class="copy" onclick="navigator.clipboard.writeText(this.nextElementSibling.innerText);this.textContent='Copied'">Copy</button><pre>{e(REC["bibtex"])}</pre></div>
</section>
</main>
<footer class="foot">© 2026 Sam Padilla · By Crux</footer>
</body>
</html>
"""


def ride_dots(g):
    A1 = g["REC"]["arm1"]
    SET = (("bolted", "Bolted"), ("free", "Free e-bike"), ("free-pedal", "Pedaling"))
    W, H, left, top, cw, rh = 360, 150, 92, 30, 90, 36
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Arm 1 rides by clock and setup">']
    for j, (k, n) in enumerate(SET):
        s.append(svg_text(left + j * cw + cw / 2, 16, n, 11, "middle", fill=MUTED))
    names = ["Frozen", "3 s per step", "Real time"]
    for i, c in enumerate(A1["clocks"]):
        y = top + i * rh + rh / 2
        s.append(svg_text(0, y + 4, names[i], 12))
        for j, (k, n) in enumerate(SET):
            for q, ok in enumerate(c["rides"][k]):
                cx = left + j * cw + cw / 2 + (q - 1) * 20
                s.append(f'<circle cx="{cx}" cy="{y}" r="7" fill="{C_CLAUDE if ok else LINE}"><title>{names[i]}, {n}, ride {q + 1}: {"finished" if ok else "did not finish"}</title></circle>')
    s.append("</svg>")
    return "".join(s)
