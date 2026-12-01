"""The appendix page (appendix.html), in the order of the paper's appendices.

Called from build.py: appendix_page.render(globals()).
A. Prompts: the two prompts printed in the paper (paper/prompts/), and the clock sentences from the frozen src/thinking_faster/arm1.py.
B. Pilots and C. The first, exploratory study: site/data/record.json, "appendix", taken from the paper's appendix sections.
D. Every ride, session and policy: the tables and grids built from site/data/, as on the main page before they moved here.
"""

import ast
import html
import json
from pathlib import Path

import page_index as P

HERE = Path(__file__).resolve().parent
e = html.escape


def first(*paths):
    """The site builds from the study repo (site/ beside paper/ and src/) and from the public repo (paper/ and code/ inside it)."""
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(paths[0])


PROMPTS = first(HERE.parent / "paper/prompts", HERE / "paper/prompts")
ARM1_SRC = first(HERE.parent / "src/thinking_faster/arm1.py", HERE / "code/src/thinking_faster/arm1.py")


def constants(path, names):
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def listing(name):
    lines = (PROMPTS / name).read_text().rstrip("\n").split("\n")
    body = "".join(f'<span class="l"><i>{n}</i>{e(t)}</span>' for n, t in enumerate(lines, 1))
    return lines, f'<pre class="prompt numbered">{body}</pre>'


def quote(text):
    return f'<pre class="prompt">{e(text)}</pre>'


def render(g):
    table, ride_grid, REC = g["table"], g["ride_grid"], g["REC"]
    rows = g["rows"]
    RUNS = json.loads((HERE / "data/runs.json").read_text())
    COST = json.loads((HERE / "data/cost.json").read_text())
    TRAIN = json.loads((HERE / "data/training.json").read_text())
    SETS = (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling"))
    A = REC["appendix"]

    # A. Prompts: the line numbers the text names are checked against the files.
    l1, arm1 = listing("arm1-free-frozen.md")
    l2, arm2 = listing("arm2-free.md")
    C = constants(ARM1_SRC, {"FROZEN_TIME", "DEADLINE_TIME", "REALTIME_TIME", "STEP_FROZEN", "STEP_CLOCK"})
    assert l1[26] == C["FROZEN_TIME"] and l1[22] == C["STEP_FROZEN"], "clock lines moved in the Arm 1 prompt"
    assert "/arm2/solid-free-1/" in l2[43], "the folder line moved in the Arm 2 prompt"
    deadline = C["DEADLINE_TIME"].format(s=3)

    # D. Every ride, session and policy.
    ap = COST["astra_price_usd_per_m"]
    arm1_note = ("Sim time is how far into the 40 s limit the ride ended. Wall time is how long the model took. "
                 "Est. cost is the whole session's, a restart included. For Claude it is Claude Code's estimate at API list prices, and "
                 "for GPT 6.2 Astra, whose command-line tool logs tokens but no dollars, its tokens at OpenAI's list price "
                 f"(${ap['input']:.2f} per million input tokens, ${ap['cached_input']:.2f} cached, ${ap['output']:.2f} output). "
                 "Astra ran in a harness added after the freeze.")
    fig = iter(range(1, 10))
    KIN = json.loads((HERE / "data/kinematics.json").read_text())["controllers"]
    opus = [k for k in KIN if k["model"] == "opus"]
    n_opus, n_geo = len(opus), sum(k["uses_g1_geometry"] for k in opus)
    ped = [k for k in opus if k["setup"] == "free-pedal"]
    n_ped = len(ped)
    assert all(k["uses_g1_geometry"] and k["geometry_at_runtime"] for k in ped)
    assert not any(k["uses_g1_geometry"] for k in KIN if k["model"] != "opus")
    fs = A["first_study"]

    toc = ('<ol class="toc" type="A">'
           '<li><a href="#prompts">Prompts</a></li>'
           '<li><a href="#pilots">Pilots</a></li>'
           '<li><a href="#first-study">The first, exploratory study</a></li>'
           '<li><a href="#all">Every ride, session and policy</a>: '
           '<a href="#all-arm1">Arm 1 rides</a> · <a href="#all-arm2">Arm 2 sessions</a> · <a href="#geometry">the robot\'s geometry</a> · '
           '<a href="#all-arm3">trained policies</a> · <a href="#all-grid">every test ride</a></li></ol>')

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon-32.png" type="image/png" sizes="32x32">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<title>Appendix | Thinking Faster</title>
<meta name="description" content="Appendix to Thinking Faster: the prompts, the pilots, the first study, and every ride, session and policy.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="paper.css?v=17">
<style>
.top {{ max-width: 1080px; margin: 0 auto; padding: 40px 24px 0; }}
.top .back {{ font-size: 14px; }}
.top h1 {{ font-size: 48px; font-weight: 600; letter-spacing: -.02em; line-height: 1.1; margin: 14px 0 10px; }}
.top p {{ font-size: 18px; margin: 0 0 14px; max-width: 42em; }}
.toc {{ padding-left: 1.4em; margin: 14px 0 0; }}
.toc li {{ margin: 6px 0; }}
.prompt {{ background: #f1f1f5; border-radius: 12px; padding: 16px 18px; margin: 12px 0 18px; font: 12.5px/1.6 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere; }}
.prompt.numbered .l {{ display: block; position: relative; padding-left: 3em; min-height: 1.6em; }}
.prompt.numbered .l i {{ position: absolute; left: 0; width: 2.2em; text-align: right; font-style: normal; color: var(--muted); user-select: none; }}
.steps {{ padding-left: 1.4em; }}
.steps li {{ margin: 8px 0; }}
@media (max-width: 600px) {{ .top {{ padding: 32px 16px 0; }} .top h1 {{ font-size: 36px; }} }}
</style>
</head>
<body>
<div class="top">
<a class="back" href="index.html">&larr; Back to the project page</a>
<h1>Appendix</h1>
<p>Material behind the results, in the order of the <a href="{P.REPO}/blob/main/paper/thinking-faster.pdf">paper</a>'s appendices. The tables and figures are generated from the same data files as the project page.</p>
{toc}
</div>
<main>
<section class="sec" id="prompts">
  <h2>A · Prompts</h2>
  <p>Two prompts as the scored runs received them, Arm 1's for the free e-bike with time frozen and Arm 2's for the free e-bike. Each is the <code>prompt.md</code> that the launcher wrote into the run folder, so the text is exactly what was sent. The prompt names neither the model nor its effort. The templates are in the frozen <a href="{P.REPO}/tree/main/code/prompts"><code>prompts/</code></a> folder, and every run's own prompt is in its run folder in the released logs.</p>
  <h3 class="sub">What varies</h3>
  <p>Within a cell every run has the same prompt. The three Arm 1 runs of a setup and clock are byte-identical, and the three Arm 2 sessions of a setup differ only in the folder name in line 44 of the Arm 2 prompt. The other setups change only the description of the robot and the bike, the throttle, the start and the notes on the state. For the bolted e-bike, the pelvis is fixed to the frame, the feet to pedals that do not turn, and a motor drives the rear wheel. For free pedaling, the feet are clipped into the pedals, there is no motor or throttle, the chain, freewheel and slowing of the bike are described, and the state notes add the crank angle and cadence.</p>
  <p>The side checks received the same prompts. In Arm 1 they were byte-identical for Opus at low effort, Fable and GPT 6.2 Astra. In Arm 2, Fable's differ only in the folder name, and GPT 6.2 Astra's also have one line added at the end naming its working folder.</p>
  <h3 class="sub">The clock</h3>
  <p>In Arm 1 the clock changes one sentence, in the <i>Time</i> section (line 27 of the Arm 1 prompt), and in real time also the description of <code>step</code> (line 23). Nothing else changes. With three seconds per step, line 27 reads:</p>
  {quote(deadline)}
  <p>In real time, it reads:</p>
  {quote(C["REALTIME_TIME"])}
  <p>and line 23 becomes:</p>
  {quote(C["STEP_CLOCK"])}
  <h3 class="sub">Not in the prompt</h3>
  <p>The restart after a fall in frozen time is not announced beforehand. When the first ride ends in a fall, the reply to that <code>step</code> carries, between the fallen ride's last state and the new ride's start: "You fell. The ride now starts again from the beginning, with everything as it was at the start. This happens once: there is no restart after this ride." In the announced-shove runs, whose prompt is otherwise the frozen-time prompt of the setup, the reply to the <code>step</code> in which the shove lands begins with "You were just shoved sideways."</p>
  <h3 class="sub">Arm 1 prompt, free e-bike, time frozen</h3>
  {arm1}
  <h3 class="sub">Arm 2 prompt, free e-bike</h3>
  <p class="small muted">Line 44 names the session's own folder.</p>
  {arm2}
</section>

<section class="sec" id="pilots">
  <h2>B · Pilots</h2>
  <p>{e(A["pilots"]["intro"])}</p>
  <ol class="steps">{"".join(f"<li>{e(x)}</li>" for x in A["pilots"]["items"])}</ol>
  <p>{e(A["pilots"]["outro"])}</p>
</section>

<section class="sec" id="first-study">
  <h2>C · The first, exploratory study</h2>
  {"".join(f"<p>{e(x)}</p>" for x in fs["what"])}
  <h3 class="sub">The check</h3>
  {"".join(f"<p>{e(x)}</p>" for x in fs["check"])}
  {table(fs["table"]["headers"], [[e(c) for c in r] for r in fs["table"]["rows"]], e(fs["table"]["caption"]))}
  <h3 class="sub">What was rerun</h3>
  <p>{e(fs["rerun"])}</p>
</section>

<section class="sec" id="all">
  <h2>D · Every ride, session and policy</h2>
  <p>Every scored run and every side check of the study, generated from the run folders. Side checks are single runs.</p>
  <h3 class="sub" id="all-arm1">Every Arm 1 ride</h3>
  {P.arm1_table(RUNS, "bolted", "Bolted e-bike", table)}
  {P.arm1_table(RUNS, "free", "Free e-bike", table)}
  {P.arm1_table(RUNS, "free-pedal", "Free pedaling", table)}
  <p class="small muted">{e(arm1_note)}</p>
  <h3 class="sub" id="all-arm2">Every Arm 2 session</h3>
  {P.arm2_table(RUNS, rows, table, SETS)}
  <h3 class="sub" id="geometry">The robot's geometry in the Arm 2 controllers</h3>
  <p>The model was given each joint's range and torque limit but no link lengths, and no session opened a model file. {P.WORDS[n_geo].capitalize()} of Opus's {P.WORDS[n_opus]} controllers carry the link offsets of the published Unitree G1 model, written out from memory; the {P.WORDS[n_ped]} on free pedaling use them for inverse kinematics at every step. No side-check controller does.</p>
  {P.kin_table(table, SETS)}
  <h3 class="sub" id="all-arm3">Every trained Arm 3 policy</h3>
  {P.arm3_table(COST, TRAIN, rows, table, SETS)}
  <h3 class="sub" id="all-grid">Every test ride for every controller</h3>
  <figure class="panel scroll">{ride_grid("bolted")}<figcaption><b>Figure D{next(fig)}.</b> Every test ride for every controller on the bolted e-bike. Filled = finished.</figcaption></figure>
  <figure class="panel scroll">{ride_grid("free")}<figcaption><b>Figure D{next(fig)}.</b> Free e-bike.</figcaption></figure>
  <figure class="panel scroll">{ride_grid("free-pedal")}<figcaption><b>Figure D{next(fig)}.</b> Free pedaling. None of the three PPO policies pedals.</figcaption></figure>
</section>
</main>
<footer class="foot"><a href="index.html">Back to the project page</a> · © 2026 Sam Padilla · By Crux</footer>
</body>
</html>
"""
