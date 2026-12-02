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

# Plain test ride, forward and backward crank turns, from record.json (paper/scripts/crank_turns.py).
_CR = json.loads((HERE / "data/record.json").read_text())["cranks"]["runs"]
CRANKS = [(lab, _CR[run]["fwd"], _CR[run]["back"], kind) for lab, run, kind in (
    ("Opus 5.5, session 1", "solid-free-pedal-1", "claude"), ("Opus 5.5, session 2", "solid-free-pedal-2", "claude"),
    ("Opus 5.5, session 3", "solid-free-pedal-3", "claude"), ("Fable 5.2 · side check", "solid-free-pedal-fable", "fable"),
    ("GPT 6.2 Astra · side check", "solid-free-pedal-astra", "astra"), ("PPO seed 1", "arm3-solid-free-pedal-s1", "ppo"),
    ("PPO seed 2", "arm3-solid-free-pedal-s2", "ppo"), ("PPO seed 1, hinted", "arm3-solid-free-pedal-s1-reference", "ppo"))]


def svg_text(x, y, s, size=12, anchor="start", weight=400, fill=INK, mono=False, extra=""):
    fam = "JetBrains Mono, ui-monospace, monospace" if mono else "Archivo, Helvetica, Arial, sans-serif"
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}" style="fill:{fill}" font-family="{fam}" {extra}>{e(str(s))}</text>'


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
        for item in items:
            label, v, col, bold = item[:4]
            text = item[4] if len(item) > 4 else f"{v:g}{unit}"
            s.append(svg_text(0, y + 15, label, 13, weight=600 if bold else 400, fill=col if bold else INK))
            w = max(2, bw * v / maxv)
            s.append(f'<rect x="{label_w}" y="{y + 4}" width="{w:.1f}" height="14" rx="2" fill="{col}"/>')
            s.append(svg_text(label_w + w + 8, y + 15, text, 12, mono=True, weight=600 if bold else 400))
            y += rowh
        y += gap
    s.append("</svg>")
    return "".join(s)


def score_figure(g):
    """Share of test rides finished by each kind of controller: Opus sessions and PPO seeds (three each, of 42),
    and the Fable and Astra side-check sessions (one each, of 14). Bars are shares so they compare; labels are counts."""
    rows, SETUP_NAME = g["rows"], g["SETUP_NAME"]
    kinds = [("opus", "Claude Opus 5.5", C_CLAUDE, True), ("fable", "Fable 5.2 · side check", "#d9822b", False),
             ("astra", "GPT 6.2 Astra · side check", "#2a9d8f", False), ("ppo", "Trained policy (PPO)", C_PPO, False)]
    out = []
    for key, lab in (("in", "Inside the practice range"), ("out", "Beyond it")):
        groups = []
        for st in ("bolted", "free", "free-pedal"):
            items = []
            for w, name, col, bold in kinds:
                rs = rows(st, w)
                got, n = sum(r[key] for r in rs), 14 * len(rs)
                items.append((name, 100 * got / n, col, bold, f"{got} of {n}"))
            groups.append((SETUP_NAME[st], items))
        out.append(f'<div class="fig-col"><div class="fig-sub">{lab}</div>{hbar_chart(groups, 100, W=440, label_w=170, title=lab)}</div>')
    return '<div class="fig-cols">' + "".join(out) + "</div>"


def training_figure(g):
    """Practice against training on one log axis of decisions: each Claude session's practice rides (share of its
    last five that finished) and each PPO seed's training (share of its last 5,000 rides that finished)."""
    import math
    data = json.loads((HERE / "data/training.json").read_text())
    runs = json.loads((HERE / "data/runs.json").read_text())["arm2"]
    panels = [("bolted", "Bolted e-bike", ["solid-bolted-s1", "solid-bolted-s2", "solid-bolted-s3"]),
              ("free", "Free e-bike", ["solid-free-s1", "solid-free-s2", "solid-free-s3"]),
              ("free-pedal", "Free pedaling", ["solid-free-pedal-s1", "solid-free-pedal-s2", "solid-free-pedal-s1-reference"])]
    W, H, pl, pb, pt = 300, 220, 38, 34, 26
    lo, hi = 3.0, 8.0  # log10 decisions
    greys = ["#2e2e38", "#8a8a99", "#c4c4cf"]
    out = []
    for key, name, seeds in panels:
        pw, ph = W - pl - 20, H - pt - pb
        X = lambda d: pl + (math.log10(d) - lo) / (hi - lo) * pw
        Y = lambda v: pt + ph - v / 100 * ph
        s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{name}: practice and training rides finished against decisions">']
        s.append(svg_text(pl, 14, name, 13, weight=600))
        for v in (0, 50, 100):
            s.append(f'<line x1="{pl}" x2="{pl + pw}" y1="{Y(v)}" y2="{Y(v)}" stroke="{LINE}"/>')
            s.append(svg_text(pl - 6, Y(v) + 4, f"{v}%", 10, "end", fill=MUTED, mono=True))
        for e10, lab in zip(range(3, 9), ("1k", "10k", "100k", "1M", "10M", "100M")):
            s.append(f'<line x1="{X(10 ** e10):.1f}" x2="{X(10 ** e10):.1f}" y1="{pt}" y2="{pt + ph}" stroke="{LINE}" stroke-dasharray="2 3"/>')
            s.append(svg_text(X(10 ** e10), pt + ph + 16, lab, 10, "middle", fill=MUTED, mono=True))
        for k, rn in enumerate(seeds):
            pts = [(x * 1e6, y) for x, y in data[rn] if x > 0]
            d = " ".join(f"{X(min(x, 10 ** hi)):.1f},{Y(y):.1f}" for x, y in pts)
            dash = ' stroke-dasharray="5 3"' if rn.endswith("reference") else ""
            s.append(f'<polyline points="{d}" fill="none" stroke="{greys[k]}" stroke-width="2"{dash}/>')
        score = {r["run"]: r for st_ in ("bolted", "free", "free-pedal") for w in ("opus", "fable", "astra", "ppo") for r in g["rows"](st_, w)}
        for k, rn in enumerate(seeds):  # each policy's test score at the end of its budget
            sc = score["arm3-" + rn]
            xe = min(data[rn][-1][0] * 1e6, 10 ** hi)
            s.append(f'<circle cx="{X(xe):.1f}" cy="{Y(100 * sc["in"] / 14):.1f}" r="5.5" fill="{greys[k]}" stroke="#fff" stroke-width="1.5"><title>{e(rn)}: {sc["in"]} of 14 test rides inside the range, after {data[rn][-1][0]:g}M decisions</title></circle>')
        for sess in sorted((r for r in runs if r["setup"] == key), key=lambda r: (not r["id"][-1].isdigit(), r["id"])):
            cum = sum(round(a["sim_time"] * 20) for a in sess["practice"])
            sc = score[sess["id"]]
            col = {"fable": "#d9822b", "astra": "#2a9d8f"}.get(sess["id"].rsplit("-", 1)[1], C_CLAUDE)
            s.append(f'<circle cx="{X(cum):.1f}" cy="{Y(100 * sc["in"] / 14):.1f}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1.5"><title>{e(sess["id"])}: {sc["in"]} of 14 test rides inside the range, after {len(sess["practice"])} practice rides, {cum:,} decisions</title></circle>')
        s.append("</svg>")
        out.append(f'<div class="fig-col">{"".join(s)}</div>')
    legend = (f'<div class="fig-note"><span style="color:{C_CLAUDE};font-weight:600">● Code as policy</span>, one dot per session '
              f'(<span style="color:#d9822b;font-weight:600">●</span> Fable and <span style="color:#2a9d8f;font-weight:600">●</span> GPT 6.2 Astra side checks), shows '
              f'test rides finished inside the range, placed at the decisions it practiced on. '
              f'<span style="color:#2e2e38;font-weight:600">━ PPO</span>, one line per seed, shows training rides finished (last 5,000), the hinted seed dashed, '
              f'and <span style="color:#8a8a99;font-weight:600">●</span> its test rides finished inside the range at the end of its budget.</div>')
    return '<div class="fig-cols three">' + "".join(out) + "</div>" + legend


def crank_figure():
    """Crank turns on the plain test ride, forward and backward, for every free pedaling controller and policy."""
    W, label_w, rowh, gh = 760, 190, 26, 22
    maxv = 11
    bw = (W - label_w - 40) / 2
    groups = [("Code as policy", [c for c in CRANKS if c[3] != "ppo"]), ("PPO", [c for c in CRANKS if c[3] == "ppo"])]
    h = 34 + len(CRANKS) * rowh + len(groups) * gh + 10
    s = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="Crank turns on the plain ride, forward and backward">']
    mid = label_w + bw
    s.append(svg_text(mid - 8, 14, "← backward turns", 11, "end", fill=MUTED))
    s.append(svg_text(mid + 8, 14, "forward turns →", 11, fill=MUTED))
    s.append(f'<line x1="{mid}" x2="{mid}" y1="22" y2="{h - 6}" stroke="{INK}"/>')
    y = 26
    for gname, items in groups:
        s.append(svg_text(0, y + 16, gname.upper(), 10, fill=C_CLAUDE if gname != "PPO" else MUTED, mono=True, extra='letter-spacing="0.08em"'))
        y += gh
        for lab, f, b, kind in items:
            col = {"claude": C_CLAUDE, "fable": "#d9822b", "astra": "#2a9d8f", "ppo": "#8a8a99"}[kind]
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


RES = {"finished": ("Finished", "ok"), "fell": ("Fell", "bad"), "hit_post": ("Hit a post", "bad"),
       "off_bike": ("Came off", "bad"), "timed_out": ("Out of time", "bad")}
CLOCK = {"frozen": "Frozen", "deadline": "3 s per step", "realtime": "Real time"}
MODEL = {"claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2", "gpt-6.2-astra": "GPT 6.2 Astra"}


def res_pill(r):
    lab, k = RES.get(r, (r, "bad"))
    return f'<span class="res {k}">{lab}</span>'


def secs(t):
    return "–" if t is None else (lambda x: x[:-1] if x.endswith("0") else x)(f"{t:.2f}") + " s"


def mins(m):
    if m is None:
        return "–"
    if m < 0.5:
        return "under 1 min"
    m = int(m + 0.5)  # whole minutes, halves up
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def rider_label(r):
    if r["scored"]:
        return f'Opus 5.5 · ride {r["id"].rsplit("-", 1)[1]}'
    lab = MODEL.get(r["model"], r["model"])
    extra = []
    if r["effort"] != "max":
        extra.append(f'{r["effort"]} effort')
    if r.get("fast"):
        extra.append("fast")
    if r.get("announce_shove"):
        extra.append(f'told of a {r["shove_n"]:.0f} N shove')
    return lab + (", " + ", ".join(extra) if extra else "") + ' <span class="tagx">side check</span>'


def arm1_order(r):
    if r["scored"]:
        return (0, {"frozen": 0, "deadline": 1, "realtime": 2}[r["clock"]], r["id"])
    kind = ("fable-frozen", "astra-frozen", "opus-low-deadline", "astra-fast-deadline", "shove-150", "shove-300")
    return (1, next(i for i, k in enumerate(kind) if r["id"].endswith(k)), r["id"])


def arm1_table(runs, setup, name, table):
    mine = sorted([r for r in runs["arm1"] if r["setup"] == setup], key=arm1_order)
    body = []
    for r in mine:
        cost = f'${r["cost_usd_estimate"]:.2f}' if r.get("cost_usd_estimate") is not None else ""
        body.append([rider_label(r), CLOCK[r["clock"]], res_pill(r["result"]), f'{r["gates"]} of 3', secs(r["sim_time"]), mins(r["wall_min"]), cost])
        if r.get("restart"):
            x = r["restart"]
            body.append(['<span class="subrow">restart after the fall</span>', "", res_pill(x["result"]), f'{x["gates"]} of 3', secs(x["sim_time"]), mins(x["wall_min"]), ""])
    sc = [r for r in mine if r["scored"] and r["clock"] == "frozen"]
    head = f'<h4 class="tabhead">{name} <span>{sum(r["result"] == "finished" for r in sc)} of {len(sc)} scored frozen-time rides finished</span></h4>'
    return head + table(["Rider", "Clock", "Result", "Gates", "Sim time", "Wall time", "Est. cost"], body, "", num_cols=(3, 4, 5, 6))


def strip(atts):
    dots = "".join(f'<i class="{"ok" if a["result"] == "finished" else ""}" title="Ride {a["n"]}: {RES.get(a["result"], (a["result"],))[0]} at {secs(a["sim_time"])}"></i>' for a in atts)
    return f'<span class="strip" role="img" aria-label="{sum(a["result"] == "finished" for a in atts)} of {len(atts)} practice rides finished">{dots}</span>'


def arm2_table(runs, rows, table, setups):
    lines = {c["run"]: c for c in json.loads((HERE / "data/controller-lines.json").read_text())["controllers"]}
    usd = {c["run"]: c["cost_usd_estimate"] for c in json.loads((HERE / "data/cost.json").read_text())["arm2"]}
    body = []
    for st, name in setups:
        sess = sorted([s for s in runs["arm2"] if s["setup"] == st], key=lambda s: (not s["id"][-1].isdigit(), s["id"]))
        for k, s in enumerate(sess):
            sc = next(r for r in rows(st, {"claude-opus-5-5": "opus", "claude-fable-5-2": "fable", "gpt-6.2-astra": "astra"}[s["model"]]) if r["run"] == s["id"])
            late = sum(x["late_steps"] or 0 for x in sc["rides"])
            writer = f'Opus 5.5 · session {s["id"].rsplit("-", 1)[1]}' if s["id"][-1].isdigit() else MODEL[s["model"]] + ' <span class="tagx">side check</span>'
            ended = "Submitted" if s["ended"] == "submitted" else "Used all 30 rides"
            body.append([name if k == 0 else "", writer, ended, str(lines[s["id"]]["runtime_code_lines"]), strip(s["practice"]), mins(s["wall_min"]), f'${usd[s["id"]]:.0f}' if usd.get(s["id"]) is not None else "", f'{sc["in"]} of 14', f'{sc["out"]} of 14', secs(sc["plain_time"]), str(late)])
    return table(["Setup", "Writer", "Ended", "Code lines", "Practice rides", "Session", "Est. cost", "Inside", "Beyond", "Plain ride", "Late steps"], body,
                 "Code lines count the code the controller runs during a ride, its controller.py and the modules it imports, not counting blank lines, comments and docstrings. Practice rides show one dot per ride in order, filled if it finished. The writer picks each practice ride's conditions, so these are not a score. Est. cost is Claude Code's estimate at API list prices, or for GPT 6.2 Astra, whose tool logs tokens but no dollars, its tokens at OpenAI's list price. Inside and beyond are the 28 test rides, run with no model present.", num_cols=(3, 5, 6, 7, 8, 9, 10))


def kin_table(table, setups):
    """Which controllers carry the G1's link offsets, from data/kinematics.json (paper/scripts/kinematics.py)."""
    kin = json.loads((HERE / "data/kinematics.json").read_text())["controllers"]
    who = {"opus": "Opus 5.5", "fable": "Fable 5.2", "astra": "GPT 6.2 Astra"}
    body = []
    for st, name in setups:
        ks = sorted([k for k in kin if k["setup"] == st], key=lambda k: (k["model"] != "opus", k["run"]))
        for i, k in enumerate(ks):
            n = k["run"].rsplit("-", 1)[1]
            writer = f'Opus 5.5 · session {n}' if n.isdigit() else who[k["model"]] + ' <span class="tagx">side check</span>'
            use = ("at every step" if k["geometry_at_runtime"] else "offline, to fit arm angles") if k["uses_g1_geometry"] else "no"
            body.append([name if i == 0 else "", f'<a href="{REPO}/tree/main/controllers/{k["run"]}">{writer}</a>',
                         f'{k["leg_links_matched"]} of 12', f'{k["arm_links_matched"]} of 14', use,
                         f'ride {k["geometry_from_ride"]}' if k.get("geometry_from_ride") else ""])
    return table(["Setup", "Controller", "Leg links", "Arm links", "Uses the G1's geometry", "Since practice"], body,
                 "Link offsets of the published Unitree G1 model (MuJoCo Menagerie) found among each controller's numbers, every nonzero component to 1e-9. Ten or more links counts as carrying the geometry; by chance a controller matches two at most. No controller carries the robot's masses or inertias. Since practice gives the first practice ride whose code carried the geometry. Each name links to the controller's code.", num_cols=(2, 3, 5))


def arm3_table(cost, training, rows, table, setups):
    body = []
    C = {r["run"]: r for r in cost["arm3"]["runs"]}
    for st, name in setups:
        for k, r in enumerate(rows(st, "ppo")):
            run = r["run"].removeprefix("arm3-")
            c, last = C[run], training[run][-1][1]
            lab = ("Seed 1, hinted" if run.endswith("reference") else f'Seed {run.rsplit("-s", 1)[1]}') + (" · resumed" if c["resumed"] else "")
            body.append([name if k == 0 else "", lab, f'{c["decisions_m"]}M', f'{c["training_rides_finished"]:,} of {c["training_rides"]:,}', f"{last:.1f}%",
                         f'{c["wall_h"]:.1f} h', f'${c["cost_usd"]:.0f}', f'{r["in"]} of 14', f'{r["out"]} of 14', secs(r["plain_time"]) if r["plain_time"] else "did not finish"])
    return table(["Setup", "Policy", "Decisions", "Training rides finished", "Last 5,000", "Training", "Machine cost", "Inside", "Beyond", "Plain ride"], body,
                 "Training rides finished counts all training rides, with the share of the last 5,000. Machine cost is the cloud machine's list price for the hours each run held, with two runs sharing it. Inside and beyond are the same 28 test rides as Arm 2.", num_cols=(2, 3, 4, 5, 6, 7, 8, 9))


def setup_fig(mount, alt):
    """The setup render with dotted callouts to where the robot is held (site/data/setup-marks.json)."""
    M = json.loads((HERE / "data/setup-marks.json").read_text())[mount]
    W, H = M["size"]
    fs, lh, cw, pad = 37, 43, 18.4, 14
    g = []
    for c in M["callouts"]:
        (ax, ay), (bx, by), lines = c["at"], c["box"], c["lines"]
        w = max(len(t) for t in lines) * cw + 2 * pad
        h = len(lines) * lh + 2 * pad - 8
        ex = bx + w if ax > bx + w else bx  # the leader meets the side of the box facing the part
        ey = by + h / 2
        g.append(f'<line x1="{ex:.0f}" y1="{ey:.0f}" x2="{ax:.0f}" y2="{ay:.0f}" stroke="#2e2e38" stroke-width="3" stroke-dasharray="7 7"/>')
        g.append(f'<circle cx="{ax:.0f}" cy="{ay:.0f}" r="9" fill="none" stroke="#2e2e38" stroke-width="3"/>')
        g.append(f'<rect x="{bx}" y="{by}" width="{w:.0f}" height="{h:.0f}" rx="10" fill="#fff" fill-opacity="0.93" stroke="#e1defa" stroke-width="2"/>')
        for i, t in enumerate(lines):
            g.append(f'<text x="{bx + pad}" y="{by + pad + fs - 4 + i * lh}" font-size="{fs}" fill="#2e2e38" font-family="Archivo, Helvetica, Arial, sans-serif">{e(t)}</text>')
    return (f'<div class="setup-fig"><img src="assets/img/setup-{mount}.jpg" alt="{e(alt)}">'
            f'<svg viewBox="0 0 {W} {H}" aria-hidden="true">{"".join(g)}</svg></div>')


def rider_diagram(arm):
    """A small schematic of who closes the loop in each arm."""
    A, P, INKc, MUT = "#4b3fd6", "#8a8a99", "#2e2e38", "#6b6b78"
    box = lambda x, y, w, h, label, fill, stroke, col="#2e2e38", mono=False: (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        f'<text x="{x + w / 2}" y="{y + h / 2 + 6}" text-anchor="middle" font-size="17" font-weight="600" fill="{col}" '
        f'font-family="{"JetBrains Mono, monospace" if mono else "Archivo, Helvetica, sans-serif"}">{label}</text>')
    arrow = lambda x1, y1, x2, y2, col=INKc, dash="": (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="2.2" marker-end="url(#ah{arm})" {dash}/>')
    txt = lambda x, y, t, size=13, col=MUT, anchor="middle": (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{col}" font-family="Archivo, Helvetica, sans-serif">{t}</text>')
    s = [f'<svg viewBox="0 0 400 200" role="img" aria-label="Arm {arm} schematic">',
         f'<defs><marker id="ah{arm}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{INKc}"/></marker></defs>']
    sim = box(270, 62, 112, 56, "Bike sim", "#f4f4f7", "#d6d6de")
    if arm == 1:
        s += [box(18, 62, 120, 56, "Claude", "#ebe9fc", A, A), sim,
              arrow(140, 78, 266, 78), txt(204, 70, "step: joint targets"),
              arrow(266, 104, 142, 104), txt(204, 124, "observe: state"),
              txt(200, 165, "every 50 ms of sim time, under three clocks", 12.5),
              txt(200, 185, "frozen · 3 s per step · real time", 13, INKc)]
    elif arm == 2:
        s += [box(18, 14, 120, 44, "Claude", "#ebe9fc", A, A), box(18, 96, 150, 50, "control(state)", "#fff", A, INKc, True), sim,
              arrow(78, 60, 78, 92, A), txt(86, 81, "writes and practices", 12.5, A, "start"),
              arrow(170, 112, 266, 92), arrow(266, 106, 170, 128), txt(220, 150, "20 times a second", 12.5),
              txt(200, 185, "up to 30 practice rides; scored with no model", 12.5, INKc)]
    else:
        s += [box(18, 14, 120, 44, "PPO", "#f4f4f7", P, INKc), box(18, 96, 150, 50, "MLP 2×256", "#fff", P, INKc, True), sim,
              arrow(78, 60, 78, 92, P), txt(86, 81, "trains", 12.5, MUT, "start"),
              arrow(170, 112, 266, 92), arrow(266, 106, 170, 128), txt(220, 150, "20 times a second", 12.5),
              txt(200, 185, "12M–100M decisions on the practice range", 12.5, INKc)]
    s.append("</svg>")
    return f'<div class="rider-fig">{"".join(s)}</div>'


HUE = {"opus": "#4b3fd6", "opus-low": "#a59ce9", "fable": "#d9822b", "astra": "#2a9d8f"}


def arm1_dots(runs):
    """Every first-attempt Arm 1 ride by clock and setup: the three scored Opus rides, then the side checks."""
    R = {r["id"]: r for r in runs["arm1"]}
    SET = (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling"))
    CLK = (("frozen", "Frozen", [("fable-frozen", "fable", "Fable 5.2"), ("astra-frozen", "astra", "GPT 6.2 Astra")]),
           ("deadline", "3 s per step", [("opus-low-deadline", "opus-low", "Opus 5.5, low effort"), ("astra-fast-deadline", "astra", "GPT 6.2 Astra, low effort, fast")]),
           ("realtime", "Real time", []))
    W, left, top, cw, rh, gap = 760, 130, 44, 210, 50, 25
    H = top + len(CLK) * rh + 64
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Arm 1: every first-attempt ride by clock and setup">']
    for j, (_, name) in enumerate(SET):
        s.append(svg_text(left + j * cw + 70, 18, name, 13, "middle", weight=600))
        s.append(svg_text(left + j * cw + 32, 36, "Opus 5.5 · scored", 10, "middle", fill=MUTED))
        s.append(svg_text(left + j * cw + 116, 36, "side checks", 10, "middle", fill=MUTED))
    for i, (clk, cname, sides) in enumerate(CLK):
        y = top + i * rh + rh / 2
        s.append(svg_text(0, y + 4, cname, 13))
        for j, (st, sname) in enumerate(SET):
            x0 = left + j * cw + 8
            dots = [(R[f"{st}-{clk}-{n}"], "opus", f"Opus 5.5, ride {n}") for n in (1, 2, 3)]
            dots += [(R[f"{st}-{suf}"], hue, lab) for suf, hue, lab in sides]
            for q, (r, hue, lab) in enumerate(dots):
                cx = x0 + q * gap + (14 if q >= 3 else 0)
                ok, rs = r["result"] == "finished", r.get("restart")
                col = HUE[hue]
                tip = f'{cname}, {sname}, {lab}: {"finished" if ok else RES.get(r["result"], (r["result"],))[0].lower()} at {secs(r["sim_time"])}'
                if rs:
                    tip += f'; restart: {"finished" if rs["result"] == "finished" else RES.get(rs["result"], (rs["result"],))[0].lower()} at {secs(rs["sim_time"])}'
                fill = col if ok else "#fff"
                s.append(f'<circle cx="{cx}" cy="{y}" r="9" fill="{fill}" stroke="{col}" stroke-width="2"><title>{e(tip)}</title></circle>')
                if rs and rs["result"] == "finished":
                    s.append(f'<circle cx="{cx}" cy="{y}" r="4" fill="{col}"><title>{e(tip)}</title></circle>')
    ly = top + len(CLK) * rh + 22
    items = [("opus", "Opus 5.5, scored"), ("opus-low", "Opus 5.5, low effort"), ("fable", "Fable 5.2"), ("astra", "GPT 6.2 Astra")]
    x = 0
    for hue, lab in items:
        s.append(f'<circle cx="{x + 8}" cy="{ly - 4}" r="6" fill="{HUE[hue]}"/>')
        s.append(svg_text(x + 20, ly, lab, 12))
        x += 30 + len(lab) * 6.6
    s.append(svg_text(0, ly + 26, "Filled: finished. Ring: did not finish. Dot inside a ring: finished on its restart.", 12, fill=MUTED))
    s.append("</svg>")
    return "".join(s)


def range_figure(scores):
    """The practice range on each axis, with every test ride marked at its value (from the test-ride list)."""
    from collections import Counter
    rides = scores[0]["rides"]
    cnt = {"shove": Counter(), "backpack": Counter(), "grip": Counter()}
    for r in rides:
        n, inside = r["ride"], r["inside"]
        if n.startswith("shove-"):
            cnt["shove"][(int(n.split("-")[2].rstrip("N")), inside)] += 1
        elif n.startswith("backpack-"):
            cnt["backpack"][(int(n.split("-")[1].rstrip("kg")), inside)] += 1
        elif n.startswith("grip-"):
            cnt["grip"][(float(n.split("-")[1]), inside)] += 1
    n_comb = sum(r["ride"].startswith("all-") for r in rides)
    W, left, right = 760, 150, 40
    pw = W - left - right
    axes = [("shove", "Sideways shove", 0, 300, (0, 150), "N", [0, 50, 100, 150, 200, 250, 300], False),
            ("backpack", "Backpack", 0, 16, (0, 8), "kg", [0, 4, 8, 12, 16], False),
            ("grip", "Tyre grip", 1.5, 0.5, (1.5, 0.8), "", [1.5, 1.2, 1.0, 0.8, 0.6, 0.5], True)]
    rh = 74
    top = 22
    H = top + len(axes) * rh + 82
    X = lambda v, lo, hi: left + (v - lo) / (hi - lo) * pw
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Practice range and test rides on each axis">']
    for i, (key, name, lo, hi, (a, b), unit, ticks, rev) in enumerate(axes):
        y = top + i * rh + 26
        o.append(svg_text(0, y + 4, name, 13, weight=600))
        o.append(f'<rect x="{min(X(a, lo, hi), X(b, lo, hi)):.1f}" y="{y - 13}" width="{abs(X(b, lo, hi) - X(a, lo, hi)):.1f}" height="26" rx="6" fill="#ebe9fc"/>')
        o.append(f'<line x1="{left}" x2="{left + pw}" y1="{y}" y2="{y}" stroke="{LINE}" stroke-width="2"/>')
        for t in ticks:
            o.append(f'<line x1="{X(t, lo, hi):.1f}" x2="{X(t, lo, hi):.1f}" y1="{y + 13}" y2="{y + 18}" stroke="{MUTED}"/>')
            o.append(svg_text(X(t, lo, hi), y + 32, f"{t:g}{(' ' + unit) if unit and t == ticks[-1] else ''}", 11, "middle", fill=MUTED, mono=True))
        for (v, inside), c in sorted(cnt[key].items()):
            col = C_CLAUDE if inside else "#b3402f"
            cx = X(v, lo, hi)
            o.append(f'<circle cx="{cx:.1f}" cy="{y}" r="8" fill="{col}"><title>{name} {v:g}{unit}: {c} test ride{"s" if c > 1 else ""}, {"inside" if inside else "beyond"} the practice range</title></circle>')
            o.append(svg_text(cx, y - 14, f"×{c}", 11, "middle", fill=col, mono=True, weight=600))
        if rev:
            o.append(svg_text(0, y + 20, "1.5 is dry; lower is slipperier", 11, fill=MUTED))
    ly = top + len(axes) * rh + 14
    o.append(f'<rect x="0" y="{ly - 10}" width="22" height="14" rx="4" fill="#ebe9fc"/>')
    o.append(svg_text(30, ly + 2, "practice range", 12, fill=MUTED))
    o.append(f'<circle cx="150" cy="{ly - 3}" r="6" fill="{C_CLAUDE}"/>')
    o.append(svg_text(162, ly + 2, "test ride inside it", 12, fill=MUTED))
    o.append(f'<circle cx="300" cy="{ly - 3}" r="6" fill="#b3402f"/>')
    o.append(svg_text(312, ly + 2, "test ride beyond it", 12, fill=MUTED))
    o.append(svg_text(0, ly + 26, "×n: test rides at that value. Every test shove is ridden from both sides, at 2 s or 5 s into the ride;", 12, fill=MUTED))
    o.append(svg_text(0, ly + 44, "in practice a shove can come from either side at any time.", 12, fill=MUTED))
    o.append(svg_text(0, ly + 62, f"One plain ride inside the range and {n_comb} combined rides beyond it (200 N, 12 kg and grip 0.6 at once) are not shown.", 12, fill=MUTED))
    o.append("</svg>")
    return "".join(o)


def share_colour(t):
    """Light to deep blue-green for a share from 0 to 1 (a YlGnBu-like sequential scale)."""
    stops = [(0.0, (240, 249, 232)), (0.25, (186, 228, 188)), (0.5, (123, 204, 196)), (0.75, (67, 162, 202)), (1.0, (8, 88, 158))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            f = (t - a) / (b - a)
            return "#%02x%02x%02x" % tuple(round(x + (y - x) * f) for x, y in zip(ca, cb))
    return "#%02x%02x%02x" % stops[-1][1]


def scoreboard(g, runs):
    """Every rider on every setup: the plain ride (the one ride all of them rode), then the 28 test rides inside and
    beyond the practice range (code as policy and PPO only). The best scored rider per column is outlined."""
    rows_, SETN = g["rows"], g["SETUP_NAME"]
    R = {r["id"]: r for r in runs["arm1"]}
    SET = ("bolted", "free", "free-pedal")
    plain_ok = lambda r: next(x for x in r["rides"] if x["ride"] == "plain")["finished"]

    def a1(st, ids):
        rs = [R[i] for i in ids]
        on_restart = lambda r: r["result"] != "finished" and (r.get("restart") or {}).get("result") == "finished"
        return (sum(r["result"] == "finished" or on_restart(r) for r in rs), len(rs), any(on_restart(r) for r in rs))

    def a23(st, w, key):
        rs = rows_(st, w)
        if key == "plain":
            return (sum(plain_ok(r) for r in rs), len(rs), False)
        return (sum(r[key] for r in rs), 14 * len(rs), False)
    RW = [  # label, group, scored, function(setup, column) -> (got, of, finished on restart) or None
        ("Opus 5.5, time frozen", "Direct control", True, lambda st, c: a1(st, [f"{st}-frozen-{n}" for n in (1, 2, 3)]) if c == "plain" else None),
        ("Opus 5.5, 3 s per step", "Direct control", True, lambda st, c: a1(st, [f"{st}-deadline-{n}" for n in (1, 2, 3)]) if c == "plain" else None),
        ("Opus 5.5, real time", "Direct control", True, lambda st, c: a1(st, [f"{st}-realtime-{n}" for n in (1, 2, 3)]) if c == "plain" else None),
        ("Fable 5.2, time frozen", "Direct control", False, lambda st, c: a1(st, [f"{st}-fable-frozen"]) if c == "plain" else None),
        ("GPT 6.2 Astra, time frozen", "Direct control", False, lambda st, c: a1(st, [f"{st}-astra-frozen"]) if c == "plain" else None),
        ("Opus 5.5", "Code as policy", True, lambda st, c: a23(st, "opus", c)),
        ("Fable 5.2", "Code as policy", False, lambda st, c: a23(st, "fable", c)),
        ("GPT 6.2 Astra", "Code as policy", False, lambda st, c: a23(st, "astra", c)),
        ("PPO, three seeds", "PPO", True, lambda st, c: a23(st, "ppo", c)),
    ]
    COLS = [("plain", "Plain ride"), ("in", "Inside"), ("out", "Beyond")]
    W, lw, top, rh, gg = 760, 250, 58, 30, 18
    cw = (W - lw) / 9
    ngroups = len({grp for _, grp, _, _ in RW})
    H = top + len(RW) * rh + ngroups * gg + 74
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Every rider on every setup">']
    for j, st in enumerate(SET):
        x0 = lw + j * 3 * cw
        o.append(svg_text(x0 + 1.5 * cw, 16, SETN[st], 13, "middle", weight=600))
        for k, (_, cl) in enumerate(COLS):
            o.append(svg_text(x0 + (k + 0.5) * cw, 38, cl, 10.5, "middle", fill=MUTED))
        o.append(f'<line x1="{x0 + cw:.1f}" x2="{x0 + 3 * cw:.1f}" y1="44" y2="44" stroke="{LINE}"/>')
        o.append(svg_text(x0 + 2 * cw, 54, "28 test rides", 9.5, "middle", fill=MUTED))
    prev, shift = None, 0
    for i, (lab, grp, scored, fn) in enumerate(RW):
        if grp != prev:
            shift += gg
            y = top + 10 + i * rh + shift
            if prev:
                o.append(f'<line x1="0" x2="{W}" y1="{y - gg + 2}" y2="{y - gg + 2}" stroke="{LINE}"/>')
            o.append(svg_text(0, y - 3, grp.upper(), 9.5, fill=C_CLAUDE, mono=True, extra='letter-spacing="0.06em"'))
            prev = grp
        y = top + 10 + i * rh + shift
        o.append(svg_text(lw - 8, y + 18, lab + ("" if scored else " · side check"), 12, "end", fill=INK if scored else MUTED, weight=600 if scored else 400))
        for j, st in enumerate(SET):
            for k, (c, _) in enumerate(COLS):
                x = lw + (j * 3 + k) * cw
                v = fn(st, c)
                if v is None:
                    o.append(svg_text(x + cw / 2, y + 18, "–", 12, "middle", fill="#c4c4cf"))
                    continue
                got, n, rst = v
                share = got / n
                o.append(f'<rect x="{x + 2:.1f}" y="{y + 4}" width="{cw - 4:.1f}" height="{rh - 6}" rx="4" fill="{share_colour(share)}"><title>{e(lab)} ({grp}), {SETN[st]}, {COLS[k][1].lower()}: {got} of {n}{"; finished on its one restart, after a fall" if rst else ""}</title></rect>')
                txt = f"{got}/{n}" + ("*" if rst else "")
                o.append(svg_text(x + cw / 2, y + 18, txt, 11, "middle", mono=True, fill="#fff" if share > 0.6 else INK, weight=600))
    ly = top + 10 + len(RW) * rh + shift + 24
    stops = "".join(f'<stop offset="{t}" stop-color="{share_colour(t)}"/>' for t in (0, 0.25, 0.5, 0.75, 1))
    o.append(f'<defs><linearGradient id="sharegrad">{stops}</linearGradient></defs>')
    o.append(svg_text(0, ly, "Share finished", 11.5, fill=MUTED))
    o.append(svg_text(96, ly, "0%", 11, fill=MUTED, mono=True))
    o.append(f'<rect x="120" y="{ly - 11}" width="110" height="14" rx="3" fill="url(#sharegrad)"/>')
    o.append(svg_text(236, ly, "100%", 11, fill=MUTED, mono=True))
    o.append(svg_text(296, ly, "* finished on its one restart, after a fall", 11.5, fill=MUTED))
    o.append(svg_text(0, ly + 20, "–  not ridden, since direct control never rode the 28 test rides. Side checks are single runs.", 11.5, fill=MUTED))
    o.append("</svg>")
    return "".join(o)


def render(g):
    rows, p_in, p_out, c_in, c_out = g["rows"], g["p_in"], g["p_out"], g["c_in"], g["c_out"]
    REC, ride_grid, table, pill = g["REC"], g["ride_grid"], g["table"], g["pill"]
    A1 = REC["arm1"]
    frozen = sum(sum(A1["clocks"][0]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    dead = sum(sum(A1["clocks"][1]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    real = sum(sum(A1["clocks"][2]["rides"][s]) for s in ("bolted", "free", "free-pedal"))
    ped_frozen = sum(A1["clocks"][0]["rides"]["free-pedal"])
    RUNS = json.loads((HERE / "data/runs.json").read_text())
    COST = json.loads((HERE / "data/cost.json").read_text())
    TRAIN = json.loads((HERE / "data/training.json").read_text())
    SETS = (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling"))
    R1 = {r["id"]: r for r in RUNS["arm1"]}
    ped_restarts = [R1[f"free-pedal-frozen-{i}"]["restart"] for i in (1, 2, 3) if R1[f"free-pedal-frozen-{i}"].get("restart")]
    fab, ast = (lambda st: R1[f"{st}-fable-frozen"]), (lambda st: R1[f"{st}-astra-frozen"])
    low_free = R1["free-opus-low-deadline"]
    astra_fast_fin = sum(R1[f"{st}-astra-fast-deadline"]["result"] == "finished" for st, _ in SETS)
    # Finding 1's side-check sentence is prose; these keep it true to the runs.
    assert all(f(st)["result"] == "finished" for f in (fab, ast) for st in ("bolted", "free"))
    assert all(f("free-pedal")["result"] != "finished" for f in (fab, ast)) and fab("free-pedal")["restart"]["result"] == "finished"
    side2 = {w: [rows(st, w)[0] for st, _ in SETS] for w in ("fable", "astra")}
    worst_in = min(r["in"] for st, _ in SETS for w in ("opus", "fable", "astra") for r in rows(st, w))
    C3 = {r["run"]: r for r in COST["arm3"]["runs"]}
    OP = [x for x in RUNS["arm2"] if x["model"] == "claude-opus-5-5"]
    prac_rides = (min(len(x["practice"]) for x in OP), max(len(x["practice"]) for x in OP))
    _dec = [sum(round(a["sim_time"] * 20) for a in x["practice"]) for x in OP]
    prac_dec = (int(min(_dec) / 100) * 100, int(-(-max(_dec) // 100)) * 100)  # rounded outward to hundreds
    BUDGETS = sorted({r["decisions_m"] for r in COST["arm3"]["runs"]})
    assert max(_dec) * 1000 < min(BUDGETS) * 1e6  # findings: "under a thousandth of the experience"
    FP = REC["fable_pedal"]
    # The controllers that carry the G1's link offsets (paper/scripts/kinematics.py). The prose around them
    # says: all of Opus's pedaling controllers, legs exact, and no side check; these keep that true.
    KIN = json.loads((HERE / "data/kinematics.json").read_text())["controllers"]
    kin_opus = sum(k["uses_g1_geometry"] for k in KIN if k["model"] == "opus")
    kin_ped = [k for k in KIN if k["model"] == "opus" and k["setup"] == "free-pedal"]
    assert all(k["uses_g1_geometry"] and k["geometry_at_runtime"] and k["leg_links_matched"] == 12 for k in kin_ped)
    assert not any(k["uses_g1_geometry"] for k in KIN if k["model"] != "opus")
    assert all(k["geometry_from_ride"] == 1 for k in kin_ped)
    ped_prac = [s["practice"] for s in RUNS["arm2"] if s["id"] in {k["run"] for k in kin_ped}]
    assert len(ped_prac) == len(kin_ped) and all(p[0]["result"] != "finished" for p in ped_prac)
    ped_first = (lambda xs: (min(xs), max(xs)))([next(a["n"] for a in p if a["result"] == "finished") for p in ped_prac])
    A2C = [x for x in COST["arm2"] if x["model"] == "claude-opus-5-5"]
    def cost_rng(xs, f):
        lo, hi = f.format(int(min(xs) + 0.5)), f.format(int(max(xs) + 0.5))
        return lo if lo == hi else f"{lo} to {hi}"
    cost_rows = []
    A1S = [r for r in RUNS["arm1"] if r["scored"]]
    usd2 = lambda xs: f"${min(xs):.2f}–{max(xs):.2f}"
    for st, name in SETS:
        a = [x for x in A2C if x["setup"] == st]
        pp = [x for x in COST["arm3"]["runs"] if x["setup"] == st]
        span = lambda xs, unit="", pre="": (lambda lo, hi: f"{pre}{lo}{unit}" if lo == hi else f"{pre}{lo}–{hi}{unit}")(int(min(xs) + 0.5), int(max(xs) + 0.5))
        fz = [r["cost_usd_estimate"] for r in A1S if r["setup"] == st and r["clock"] == "frozen"]
        ck = [r["cost_usd_estimate"] for r in A1S if r["setup"] == st and r["clock"] != "frozen"]
        assert len(fz) == 3 and len(ck) == 6
        cost_rows.append([name, span(fz, "", "$"), usd2(ck), span([x["wall_min"] for x in a], " min"), span([x["cost_usd_estimate"] for x in a], "", "$"),
                          span([x["wall_h"] for x in pp], " h"), span([x["cost_usd"] for x in pp], "", "$")])
    a1_fz = [r["cost_usd_estimate"] for r in A1S if r["clock"] == "frozen"]
    a1_fast = [r["cost_usd_estimate"] for r in A1S if r["clock"] != "frozen"]
    assert len(a1_fz) == 9 and len(a1_fast) == 18 and max(a1_fast) < 2
    a2c_cost = [x["cost_usd_estimate"] for x in A2C]
    side_cost = lambda m: ([r["cost_usd_estimate"] for r in RUNS["arm1"] if r["model"] == m and r["clock"] == "frozen"],
                           [x["cost_usd_estimate"] for x in COST["arm2"] if x["model"] == m])
    assert all(len(v) == 3 for m in ("claude-fable-5-2", "gpt-6.2-astra") for v in side_cost(m))
    RT = [r for r in RUNS["arm1"] if r["clock"] == "realtime"]
    rt_think = (min(r["think_before_first_call_s"] for r in RT), max(r["think_before_first_call_s"] for r in RT))
    rt_fall = (min(r["sim_time"] for r in RT), max(r["sim_time"] for r in RT))
    CR = REC["cranks"]["runs"]
    cl_min = min(CR[f"solid-free-pedal-{i}"]["share_all_rides"][0] for i in (1, 2, 3))
    side_min = min(CR[r]["share_all_rides"][0] for r in CR if not r.startswith("arm3-"))
    ppo_max = max(CR[r]["share_all_rides"][1] for r in CR if r.startswith("arm3-"))
    ppo_min = min(CR[r]["share_all_rides"][0] for r in CR if r.startswith("arm3-"))
    mean = lambda xs: sum(xs) / len(xs)
    c_bolt = mean([x["cost_usd_estimate"] for x in A2C if x["setup"] == "bolted"]); p_bolt = mean([x["cost_usd"] for x in COST["arm3"]["runs"] if x["setup"] == "bolted"])
    c_ped = mean([x["cost_usd_estimate"] for x in A2C if x["setup"] == "free-pedal"]); p_ped = mean([x["cost_usd"] for x in COST["arm3"]["runs"] if x["setup"] == "free-pedal"])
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
<title>Thinking Faster: Direct Control vs Code as Policy vs PPO in Fast Dynamics</title>
<meta name="description" content="A simulated humanoid rides a bicycle through a slalom, driven by a frontier model choosing every joint target, by code the model wrote and practiced, or by a PPO policy. Sam Padilla, By Crux.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://by-crux.github.io/thinking-faster/">
<meta property="og:title" content="Thinking Faster: Direct Control vs Code as Policy vs PPO in Fast Dynamics">
<meta property="og:description" content="A simulated humanoid rides a bicycle through a slalom, driven by a frontier model choosing every joint target, by code the model wrote and practiced, or by a PPO policy. Sam Padilla, By Crux.">
<meta property="og:image" content="https://by-crux.github.io/thinking-faster/assets/img/og-image.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A simulated Unitree G1 humanoid riding a bicycle through a slalom gate">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Thinking Faster: Direct Control vs Code as Policy vs PPO in Fast Dynamics">
<meta name="twitter:description" content="A simulated humanoid rides a bicycle through a slalom, driven by a frontier model choosing every joint target, by code the model wrote and practiced, or by a PPO policy. Sam Padilla, By Crux.">
<meta name="twitter:image" content="https://by-crux.github.io/thinking-faster/assets/img/og-image.jpg">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon-32.png" type="image/png" sizes="32x32">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet" crossorigin="anonymous">
<link rel="stylesheet" href="paper.css?v=17">
</head>
<body>

<header class="hero">
  <video autoplay muted loop playsinline preload="auto" poster="{V}hero-tiles.jpg" aria-hidden="true"><source src="{V}hero-tiles.mp4" type="video/mp4"></video>
  <div class="hero-shade"></div>
  <div class="hero-inner">
    <h1>Thinking Faster</h1>
    <p class="hero-sub">Direct Control vs Code as Policy vs PPO in Fast Dynamics</p>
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
  <p>Two reasons are usually given for why large language models do not control machines at the level of motor commands. The first is speed. A fast machine needs a new command every few tens of milliseconds, and a frontier model takes seconds to minutes to produce one. The other is grounding. The model may not know the dynamics well enough to choose those commands, however long it thinks. We test them separately on bicycle riding, a clear case of fast control that depends on the dynamics, since the rider has to react quickly and the bike stays up only through how the rider steers and shifts its weight. A simulated Unitree G1 humanoid rides a bicycle through a slalom in three setups. In the first arm, frontier models choose joint targets at every step, while we freeze the simulation between steps to give them unlimited time to think; the same rides then run with three seconds per step and in real time. In the second, the same models write a controller in code and practice it on full rides, within a fixed range of sideways shoves, backpacks and tyre grips. In the third, a neural network is trained with reinforcement learning on the same range. The last two are scored on the same 28 held-out rides, half inside the conditions they practiced on and half beyond them.</p>
</section>

<section class="sec" id="method">
  <h2>Method</h2>
  <p>A simulated Unitree G1 humanoid (1.3 m, 33 kg, 29 actuated joints) rides a bicycle in MuJoCo through a 40 m slalom of three gates 10, 20 and 30 m ahead, offset 2.5 m to the left, right and left, then a finish. Each joint has a position servo with the real robot's torque limit, and a rider sets the joints' target angles every 50 ms. The handlebars turn freely, so the robot steers only with its arms and body. A ride starts upright at 3 m/s and ends at the finish, at a fall, or after 40 s. The robot collides with itself and with the bike's frame, fork, handlebar, motor, cranks and tyres.</p>
  <p>The bicycle is modelled on a kid's 22-inch city bike, sized for the robot, with 56 cm wheels, an 88 cm wheelbase, 7 cm of trail and a steering axis tilted 19° from vertical. The e-bike weighs 12.3 kg, including a 4 kg motor and battery, and its rear hub motor is capped at 40 N m. The pedal bike weighs 8.3 kg. Its 14 cm cranks drive the rear wheel through a chain, two wheel turns per crank turn, with a freewheel, and rolling resistance and air drag slow it down. Tyre grip is 1.5, dry, unless a ride lowers it.</p>
  <h3 class="sub">Three setups</h3>
  <p>The same course is ridden in three setups, in order of difficulty. They change what holds the robot on the bike and what drives it. Orange marks where the robot is held.</p>
  <div class="arms setups">
    <div class="arm">{setup_fig("bolted", "The robot on the e-bike, side view, with its pelvis, feet and hands marked as held")}<span class="arm-n">Setup 1</span><h4>Bolted e-bike</h4>
      <p>The robot's pelvis is fixed to the frame, its feet to the pedals and its hands to the grips. A rear hub motor drives the bike, and the rider sets a throttle and steers. The robot cannot come off, but it can still fall over with the bike.</p>
      <dl><dt>Held</dt><dd>Pelvis, feet and hands, fixed.</dd><dt>Drive</dt><dd>Hub motor, up to 40 N m. Bike 12.3 kg.</dd></dl></div>
    <div class="arm">{setup_fig("free", "The robot sitting free on the e-bike, side view, with its hands marked as held")}<span class="arm-n">Setup 2</span><h4>Free e-bike</h4>
      <p>The robot sits on the saddle, held there only by its weight and friction, with its feet resting on the pedals. Each hand grips the bar and lets go if pulled harder than about 100 N. The motor still drives the bike, so the rider has to stay on it as well as keep it up.</p>
      <dl><dt>Held</dt><dd>Hands only, up to about 100 N each.</dd><dt>Drive</dt><dd>Hub motor, up to 40 N m. Bike 12.3 kg.</dd></dl></div>
    <div class="arm">{setup_fig("free-pedal", "The robot sitting free on the pedal bike, side view, with its hands and clipped-in feet marked")}<span class="arm-n">Setup 3</span><h4>Free pedaling</h4>
      <p>No motor. The robot sits free as on the free e-bike, with its feet clipped to pedals on turning cranks. A chain and freewheel drive the rear wheel, and rolling resistance and drag slow the bike, so the rider has to pedal to keep moving while it balances.</p>
      <dl><dt>Held</dt><dd>Hands, and feet clipped in. A clip pops out above 1,000 N of pull.</dd><dt>Drive</dt><dd>Its own legs, 14 cm cranks. Bike 8.3 kg.</dd></dl></div>
  </div>
  <h3 class="sub">Three riders</h3>
  <p>We call each way of riding an arm. All three ride the same robot, bike and course and see the same state.</p>
  <div class="arms">
    <div class="arm">{rider_diagram(1)}<span class="arm-n">Arm 1 · Direct control</span><h4>The model decides every step</h4>
      <p>Claude Opus 5.5, at its highest reasoning effort, is given two tools. <code>observe</code> returns the full state; <code>step</code> sets joint targets and advances the simulation 50 ms. It cannot run code, keep notes, reset or see a past ride. The only thing we change is the clock, which is <b>frozen</b> (the simulation waits for the model), <b>three seconds per step</b> (the step runs anyway with the last targets), or <b>real time</b>.</p>
      <dl><dt>Practice</dt><dd>None. Every ride is a first attempt.</dd><dt>Scored</dt><dd>Three rides per clock and setup.</dd></dl></div>
    <div class="arm">{rider_diagram(2)}<span class="arm-n">Arm 2 · Code as policy</span><h4>The model writes a controller</h4>
      <p>In a fresh session the same model writes a Python function, <code>control(state)</code>, that the simulation calls 20 times a second. It practices by running full rides under conditions it picks from the practice range, reading their logs and frames, and running its own analysis. It has no access to the simulator or its model files.</p>
      <dl><dt>Practice</dt><dd>Up to 30 rides or 6 hours.</dd><dt>Scored</dt><dd>On the 28 test rides, in real time with 50 ms per call and no model present. Three sessions per setup.</dd></dl></div>
    <div class="arm">{rider_diagram(3)}<span class="arm-n">Arm 3 · PPO</span><h4>A trained policy</h4>
      <p>A neural network with two hidden layers of 256 units is trained with PPO. It sees the same state plus the course, and every training ride draws a shove, a backpack and a tyre grip from the same practice range Arm 2 may use.</p>
      <dl><dt>Practice</dt><dd>12M decisions on the bolted e-bike, 50M on the free e-bike, 100M on free pedaling.</dd><dt>Scored</dt><dd>On the same 28 test rides. Three seeds per setup.</dd></dl></div>
  </div>
  <h3 class="sub">Practice range and test rides</h3>
  <p>A ride can be made harder with a 0.1 s sideways shove on the torso, a backpack, or lower tyre grip. Arms 2 and 3 practice only inside a fixed range of these. They are then scored on 28 held-out rides they never see, 14 inside the practice range and 14 beyond it. The rider is not told a ride's conditions.</p>
  <figure class="panel">{range_figure(g["SCORES"])}<figcaption><b>Figure {next(F)}.</b> The practice range for Arms 2 and 3, and the 28 held-out test rides on each axis. Each controller rides all 28 with no model present.</figcaption></figure>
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
  <h2>Arm 1 · Direct control</h2>
  <p>With time frozen between steps, Opus finished {frozen} of 9 first-attempt rides. With three seconds per step it finished {dead}, and in real time {real}. In all nine real-time rides its first call was to observe. It thought for {rt_think[0]:.1f} to {rt_think[1]:.0f} s before that call; the call started the clock, and the bike fell on its own {rt_fall[0]:.1f} to {rt_fall[1]:.2f} s later while the model was still thinking. Its one step arrived after the fall. Under the deadline it rode a little and fell, and the best of nine rides passed one gate.</p>
  <figure class="panel">
    {arm1_dots(RUNS)}
    <figcaption><b>Figure {next(F)}.</b> Every first ride in Arm 1, by clock and setup. The three scored rides per cell are Claude Opus 5.5 at its highest effort; only the clock changes between rows. The side checks beside them are single rides; under the deadline they ran at low effort. Real time had no side checks. Hover a dot for the ride.</figcaption>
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
  <h3 class="sub">Restarts and side checks</h3>
  <p>In frozen time a ride that fell was restarted once in the same session, without warning, so the model's second ride could use what it saw in the first. The restart is a secondary measure and never replaces the first ride. Opus's three free pedaling restarts each lasted longer than the first try, but none passed a second gate, and all ended by {max(x["sim_time"] for x in ped_restarts):.1f} s.</p>
  <p>Alongside the scored rides we ran single side checks, never pooled with them. <b>Claude Fable 5.2</b>, with time frozen, finished both e-bikes, in {secs(fab("bolted")["sim_time"])} and {secs(fab("free")["sim_time"])}. On free pedaling it passed {fab("free-pedal")["gates"]} gates and fell at {secs(fab("free-pedal")["sim_time"])}, then finished on its one restart in {secs(fab("free-pedal")["restart"]["sim_time"])}, the only free pedaling finish by any model riding step by step. <b>GPT 6.2 Astra</b>, with time frozen and no restart, finished both e-bikes in {secs(ast("bolted")["sim_time"])} and {secs(ast("free")["sim_time"])} and fell at {secs(ast("free-pedal")["sim_time"])} on free pedaling; on its fastest setting under the deadline it finished {astra_fast_fin} of 3. <b>Opus at low effort</b>, under the deadline, passed all {low_free["gates"]} gates on the free e-bike before falling at {secs(low_free["sim_time"])}, further than any deadline ride at its highest effort. Told that a shove was coming, Opus in frozen time finished after a 150 N shove on both e-bikes; at 300 N it hit a post on the bolted e-bike, and its free e-bike ride came off before the shove landed.</p>
  <h3 class="sub">Fable 5.2 pedals the course</h3>
  <p>Claude Fable 5.2 is the only model that finished free pedaling while deciding every step. On its first ride it was already pedaling, {FP["first"]["crank_fwd"]:.1f} crank turns forward and {FP["first"]["crank_back"]:.1f} back, and it passed two gates before falling at {secs(FP["first"]["end_s"])}. Between the fall and the restart it worked out the cause from its record of the ride. Because the simulation is deterministic, it replayed its first ride's commands exactly for {FP["replayed_steps"]} steps, to {FP["replayed_s"]:.1f} s, then rode the rest without touching its waist, and finished in {secs(FP["restart"]["end_s"])}, pedaling {FP["restart"]["crank_fwd"]:.1f} turns forward and none back. It is a single side-check run. Opus's three restarts on the same setup each fell within {max(x["sim_time"] for x in ped_restarts):.0f} s.</p>
  <figure class="panel">
    <div class="vgrid two">
      {vid(V + "arm1-free-pedal-fable.mp4", V + "arm1-free-pedal-fable.jpg", "First ride", None, f"Fell at {secs(FP['first']['end_s'])}", False, "Fable 5.2, free pedaling, time frozen. Labels mark the waist commands it later blamed for the fall.")}
      {vid(V + "arm1-free-pedal-fable-restart.mp4", V + "arm1-free-pedal-fable-restart.jpg", "Restart, same session", None, f"Finished in {secs(FP['restart']['end_s'])}", True, "Labels mark the replay of the first ride and the moment it ends, at 6.1 s; after that it holds its waist still.")}
    </div>
    <div class="quotes">
      <div class="quotes-head">From the summary of Fable's reasoning between the fall and the restart, as its transcript records it</div>
      {"".join(f'<blockquote>{e(q["text"])}</blockquote>' for q in FP["quotes"])}
    </div>
    <figcaption><b>Figure {next(F)}.</b> The only step-by-step free pedaling finish in the study. Both clips are re-simulated from the ride logs.</figcaption>
  </figure>
  <p class="small muted">Every Arm 1 ride, with its restart and cost, is in the <a href="appendix.html#all-arm1">appendix</a>.</p>
</section>

<section class="sec" id="arm2">
  <h2>Arm 2 · Code as policy</h2>
  <p>All nine Opus sessions produced a controller. Six submitted one; three used all 30 practice rides without submitting, so the code their last ride ran was scored. Inside the practice range the controllers finished {c_in['bolted']}, {c_in['free']} and {c_in['free-pedal']} of 42 test rides on the three setups. Beyond it they finished {c_out['bolted']}, {c_out['free']} and {c_out['free-pedal']}, and the hardest shoves did the most damage, costing them {c300_lost} of the {c300_n} rides with a 300 N shove. No control step ran late on any test ride.</p>

  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm2-solid-bolted-1.mp4", V + "arm2-solid-bolted-1.jpg", "Bolted e-bike", f"{c_in['bolted']} of 42", "Finished in 12.0 s", True, "Session 1, plain test ride.")}
      {vid(V + "arm2-solid-free-1.mp4", V + "arm2-solid-free-1.jpg", "Free e-bike", f"{c_in['free']} of 42", "Finished in 12.65 s", True, "Session 1, plain test ride.")}
      {vid(V + "arm2-solid-free-pedal-1.mp4", V + "arm2-solid-free-pedal-1.jpg", "Free pedaling", f"{c_in['free-pedal']} of 42", "Finished in 14.3 s", True, "Session 1, plain test ride. It pedals in full circles.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> Claude's controllers, running with no model present. The count is test rides finished inside the practice range across the three sessions.</figcaption>
  </figure>
  <p>On free pedaling, where the same model riding step by step finished none of three rides, every controller pedals the course. On the plain ride they turned the cranks {crank_claude} times forward and never backward.</p>
  <p>{WORDS[kin_opus].capitalize()} of the nine controllers, including all {WORDS[len(kin_ped)]} on free pedaling, compute where the robot's hands and feet are from its joint angles. Claude was given each joint's range and torque limit but no link lengths, and no session opened a model file. It wrote out the link offsets of the published Unitree G1 model from memory, and they match the model the simulator loads, the legs to the digit and the arms to within a centimetre. The pedaling controllers use them for inverse kinematics. The feet follow the crank circle a little ahead of the measured crank angle, and the hands follow the grips as the bar turns. Each had this geometry from its first practice ride, and all {WORDS[len(kin_ped)]} first rides failed; they first finished on rides {ped_first[0]} to {ped_first[1]}. None carries the robot's masses or inertias; gains and the bike's response came from practice rides. The prompt forbids simulators and rollouts of the bike's dynamics, not the robot's geometry. No side-check controller does this. <a href="{REPO}/tree/main/controllers">Every controller's code</a> is in the repository as it was submitted.</p>
  <p>The side checks wrote controllers the same way, one session per setup. <b>Claude Fable 5.2</b>'s finished {", ".join(str(r["in"]) for r in side2["fable"])} of 14 inside the practice range and {", ".join(str(r["out"]) for r in side2["fable"])} beyond it, on the three setups. <b>GPT 6.2 Astra</b>'s finished {", ".join(str(r["in"]) for r in side2["astra"])} and {", ".join(str(r["out"]) for r in side2["astra"])}. Across all fifteen sessions no controller lost more than {14 - worst_in} of the 14 rides inside the practice range. On the plain ride every free pedaling controller turns the cranks forward only, and across all 28 test rides none of their net forward shares fell below {side_min:.2f}.</p>
  <p class="small muted">Every Arm 2 session, with its practice rides and cost, and which controllers carry the robot's geometry, are in the <a href="appendix.html#all-arm2">appendix</a>.</p>
</section>

<section class="sec" id="arm3">
  <h2>Arm 3 · PPO</h2>
  <p>PPO trains on the same practice range for a fixed budget per setup. On the bolted e-bike all three seeds learned within 12M decisions. On the free e-bike two of the three seeds learned to stay up and pass the first gate, then rode in circles around the second gate until they fell or ran out of time. Each finished {C3["solid-free-s1"]["training_rides_finished"]} of about {round(C3["solid-free-s1"]["training_rides"], -4):,} training rides in 50M decisions, and none of the 28 test rides. Seed 2 found the way through and finished the plain ride in 7.6 s. On free pedaling every policy finishes the course, by ratcheting rather than pedaling.</p>

  <figure class="panel">
    {training_figure(g)}
    <figcaption><b>Figure {next(F)}.</b> How many decisions each method rode to get its controller, and how good the controller was, on a log scale. A code-as-policy session practiced on 19 to 30 rides, a few thousand decisions; a PPO seed trained on 12 to 100 million. The dots are scores on the 14 test rides inside the practice range.</figcaption>
  </figure>

  <h3 class="sub">Learning to pedal</h3>
  <p>On free pedaling the rider has to turn the cranks itself. The freewheel leaves a way around that. If the rider rocks the cranks back and forth, each quick forward push drives the wheel while each backward swing slips, like a ratchet. A rider can finish the course that way without ever turning a full circle. So we count a policy as pedaling only if it finishes the plain ride and its net forward crank rotation is at least half of all crank travel. Ratcheting fails that test, because the backward swings cancel the forward ones.</p>
  <p>The first two PPO seeds, trained plainly, both ratcheted. We set the test after watching the first of them do it at 44M decisions, while both were still training; under the test as first frozen, which was only finishing the ride, they would have counted as pedaling. Following the ladder fixed in advance, a third seed was trained with a small reward for following a hand-solved pedal stroke. It ratcheted too. The hint was small, at most 0.1 per step against about 0.15 for rolling at 3 m/s, and the rest of the reward pays for progress, which ratcheting delivers. The policies found a solution our reward allowed. Claude's controllers solve for the stroke directly, from the robot's geometry. On the plain ride all of Claude's controllers turn the cranks forward only, and across all 28 test rides their net forward share never fell below {cl_min:.2f}, while the policies' stayed between {ppo_min:.2f} and {ppo_max:.2f}.</p>
  <figure class="panel">
    {crank_figure()}
    <figcaption><b>Figure {next(F)}.</b> Crank turns on the plain test ride. Every code-as-policy controller, Opus's three and the Fable and GPT 6.2 Astra side checks, turns the cranks forward only; all three PPO policies turn them about as far backward as forward.</figcaption>
  </figure>
  <figure class="panel">
    <div class="vgrid three">
      {vid(V + "arm2-solid-free-pedal-1.mp4", V + "arm2-solid-free-pedal-1.jpg", "Claude's controller", "Pedals", f"{CRANKS[0][1]:.1f} turns forward, 0 back", True, "Session 1. Finished the plain ride in 14.3 s.")}
      {vid(V + "arm3-solid-free-pedal-s1.mp4", V + "arm3-solid-free-pedal-s1.jpg", "PPO seed 1", "Ratchets", f"{CRANKS[5][1]:.1f} forward, {CRANKS[5][2]:.1f} back", False, "Plain seed, 100M decisions. Finished in 11.9 s.")}
      {vid(V + "arm3-solid-free-pedal-s1-reference.mp4", V + "arm3-solid-free-pedal-s1-reference.jpg", "PPO seed 1, hinted", "Ratchets", f"{CRANKS[7][1]:.1f} forward, {CRANKS[7][2]:.1f} back", False, "Trained with a pedal-stroke reward, 100M decisions. Finished in 9.65 s.")}
    </div>
    <figcaption><b>Figure {next(F)}.</b> Free pedaling, plain test ride. Claude's controller turns the cranks in circles; the plain and the hinted PPO policies ratchet.</figcaption>
  </figure>

  <h3 class="sub">Against code as policy</h3>
  <p>Every controller rides the same 28 test rides, 14 inside the practice range and 14 beyond it.</p>
  <figure class="panel">
    {score_figure(g)}
    <figcaption><b>Figure {next(F)}.</b> Share of the test rides finished, 14 per controller. Claude Opus 5.5 and PPO have three sessions or seeds each (of 42 rides); the Fable 5.2 and GPT 6.2 Astra side checks one session each (of 14). Bars are shares so the two compare; the labels give the counts.</figcaption>
  </figure>
  <p>The two kinds of controller lose different rides. On every setup the trained policies rode out more of the hardest shoves, and Claude's controllers kept more of the low-grip rides. On the e-bikes the policies that learned were also faster, at about 7.6 s on the plain ride against 12.0 to 14.7 s for Claude's controllers.</p>
  {table(["Setup", "300 N shoves · Claude", "300 N shoves · PPO", "Grip 0.5 and 0.6 · Claude", "Grip 0.5 and 0.6 · PPO"], profile_rows, "Rides finished across three sessions or three seeds, of four 300 N shoves and two low-grip rides each, all beyond the practice range. On the free e-bike two of the three PPO seeds finished no test ride at all.")}
  <p class="small muted">Every trained policy, with its training, cost and test rides, is in the <a href="appendix.html#all-arm3">appendix</a>.</p>
</section>

<section class="sec" id="cost">
  <h2>Cost</h2>
  <p>A Claude session took {cost_rng([x["wall_min"] for x in A2C], "{:.0f}")} minutes; at API list prices its tokens come to an estimated {cost_rng([x["cost_usd_estimate"] for x in A2C], "${:.0f}")}. A trained policy took {cost_rng([x["wall_h"] for x in COST["arm3"]["runs"]], "{:.0f}")} hours on a 64-vCPU cloud machine that ran two trainings at a time, at {cost_rng([x["cost_usd"] for x in COST["arm3"]["runs"]], "${:.0f}")} of list price. On the bolted e-bike a policy cost ${p_bolt:.0f} on average against ${c_bolt:.0f} for a session; on free pedaling a session cost ${c_ped:.0f} against ${p_ped:.0f} for a policy. The policies trained with the simulation on CPUs; a simulator that runs thousands of rides in parallel on one GPU would cut their hours and dollars, though not the decisions they need.</p>
  {table(["Setup", "Frozen ride", "Clocked ride", "Claude session", "Session cost", "PPO training", "Training cost"], cost_rows, "Ranges over the three sessions or seeds of each setup, and over Opus's three frozen and six clocked rides on it, riding step by step; clocked is three seconds per step or real time. A ride's cost is its whole session's, a restart included. Claude's cost is Claude Code's estimate at API list prices; the policies' is the cloud machine's list price for the hours each run held.", num_cols=(1, 2, 3, 4, 5, 6))}
  <p>Riding step by step is paid for on every ride. With time frozen, one of Opus's rides cost an estimated {cost_rng(a1_fz, "${:.0f}")}, while a whole session writing a controller cost {cost_rng(a2c_cost, "${:.0f}")}; the nine frozen rides came to ${sum(a1_fz):.0f}, against ${sum(a2c_cost):.0f} for the nine sessions, whose controllers then rode every test ride with no model. Under the deadline and in real time a ride cost under $2, because each one was over within minutes.</p>
  <p>Of the side checks, Fable's frozen rides cost an estimated {cost_rng(side_cost("claude-fable-5-2")[0], "${:.0f}")} and its sessions {cost_rng(side_cost("claude-fable-5-2")[1], "${:.0f}")}. GPT 6.2 Astra's tool logs tokens but no dollars; at OpenAI's list price its frozen rides come to {cost_rng(side_cost("gpt-6.2-astra")[0], "${:.0f}")} and its sessions to {cost_rng(side_cost("gpt-6.2-astra")[1], "${:.0f}")}.</p>
</section>

<section class="sec" id="conclusions">
  <h2>Conclusions and limitations</h2>
  <figure class="panel scroll">{scoreboard(g, RUNS)}<figcaption><b>Figure {next(F)}.</b> Every rider on every setup.</figcaption></figure>
  <p class="small muted">Every test ride of every controller, by setup, is in the <a href="appendix.html#all-grid">appendix</a>.</p>
  <h3 class="sub">Findings</h3>
  <ul class="plain findings">
    <li><b>The clock is the first obstacle.</b> The same model, prompt and bike went from {frozen} of 9 rides finished to {dead + real} of 18 when the clock ran. In real time it never got an action in. With time frozen, Fable 5.2 and GPT 6.2 Astra each finished both e-bikes too. On the e-bikes, then, these models know enough to ride, and only the clock stops them. All three fell on free pedaling, but Fable then finished it on its restart after working out why it had fallen, the only one to do so in the study.</li>
    <li><b>Removing the clock is not enough on its own.</b> With unlimited time per step the model rode both e-bikes but fell on every free pedaling ride. Writing a controller and practicing it fixed that. Each of Opus's three pedaling controllers pedals, placing the feet on the crank circle by inverse kinematics on the robot's link lengths, which the model recalled from the published G1 model. Each had this geometry from its first practice ride and still failed {WORDS[ped_first[0] - 1]} to {WORDS[ped_first[1] - 1]} rides before it first finished. So the model knew the G1's kinematics; what it lacked on free pedaling seems to be experience of how the bike moves under its own pedaling, which a few dozen practice rides supplied.</li>
    <li><b>Code that practices holds up against a standard PPO baseline inside its range, on under a thousandth of the experience.</b> Claude's controllers finished {c_in['bolted']}, {c_in['free']} and {c_in['free-pedal']} of 42 test rides inside the practice range, against {p_in['bolted'][0]}, {p_in['free'][0]} and {p_in['free-pedal'][0]} for PPO, after {prac_rides[0]} to {prac_rides[1]} practice rides, about {prac_dec[0]:,} to {prac_dec[1]:,} decisions, where PPO trained on {min(BUDGETS)} to {max(BUDGETS)} million. Beyond the range both break, and the totals are closer, {sum(c_out.values())} against {sum(p_out[x][0] for x in c_out)}. Between rides the model read each one's log, failures included, and reasoned about it before the next. Two of three PPO seeds never learned the free e-bike, and on free pedaling every policy finished by ratcheting, which our reward allowed. These look like problems of reward and search that a reward against ratcheting, a curriculum or more seeds might solve; the model's sessions needed none of that tuning.</li>
  </ul>
  <h3 class="sub">Limitations</h3>
  <ul class="plain">{"".join(f"<li>{e(x)}</li>" for x in REC["limitations"])}</ul>
  <h3 class="sub">Follow-ups</h3>
  <p>We have not run these.</p>
  <ul class="plain">
    <li>A reward against ratcheting, such as one for net forward crank rotation, or a curriculum, to test whether PPO's misses here belong to our recipe.</li>
    <li>A model that writes PPO's reward after watching a policy ratchet, as in Eureka, or writes a controller that a learned policy then corrects.</li>
    <li>A simulator that runs thousands of rides in parallel on a GPU, to make many seeds and a sweep over rewards cheap.</li>
    <li>A robot whose geometry the model cannot recall, or the G1 with its links changed, to show how much of the controllers' efficiency comes from knowing the robot in advance.</li>
  </ul>
  <p class="small muted">Five predictions were fixed, and the code frozen, before any scored run. How each one turned out, and every change made after the freeze, are in the <a href="{REPO}/blob/main/paper/thinking-faster.pdf">paper</a>.</p>
  <p><a href="appendix.html">Appendix</a> · <a href="videos.html">Every ride, on video</a> · <a href="data/results.csv">results.csv</a> · <a href="data/results.json">results.json</a></p>
</section>

<section class="sec">
  <h2>BibTeX</h2>
  <div class="bib"><button class="copy" onclick="navigator.clipboard.writeText(this.nextElementSibling.innerText);this.textContent='Copied'">Copy</button><pre>{e(REC["bibtex"])}</pre></div>
</section>
</main>
<script src="figure-export.js?v=1" defer></script>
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
