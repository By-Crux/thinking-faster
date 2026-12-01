"""The "Every ride" page (videos.html): one card per clip, hosted in the public gallery bucket.

The clip list is built from data/runs.json and data/scores.json (outcomes are never typed by hand) and written
to data/videos.json. Each clip has an "uploaded" flag; a clip that is not uploaded yet shows a "Clip coming"
card. upload_videos.py fetches or films the clips, uploads them and flips the flags, then the page is rebuilt.
Called from build.py: videos_page.render(globals()).
"""

import html
import json
import re
from pathlib import Path

e = html.escape
HERE = Path(__file__).resolve().parent
BASE = "https://storage.googleapis.com/bycrux-gallery-public/research/thinking-faster/videos/"
PREFIX = "research/thinking-faster/videos/"
SETUPS = ["bolted", "free", "free-pedal"]
SETUP_NAME = {"bolted": "Bolted e-bike", "free": "Free e-bike", "free-pedal": "Free pedaling"}
CLOCKS = ["frozen", "deadline", "realtime"]
CLOCK_NAME = {"frozen": "Frozen clock", "deadline": "Step deadline", "realtime": "Real time"}
RIDERS = {"claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2", "gpt-6.2-astra": "GPT 6.2 Astra"}
OUTCOME = {"finished": "Finished in", "fell": "Fell at", "hit_post": "Hit a post at", "off_bike": "Came off at",
           "timed_out": "Out of time at"}
SCORE_WORD = {"FINISHED in": "Finished in", "FELL at": "Fell at", "OUT OF TIME at": "Out of time at",
              "HIT POST at": "Hit a post at", "OFF BIKE at": "Came off at"}


def outcome(code, t):
    return f"{OUTCOME[code]} {t:g} s"


def score_outcome(s):
    """'FELL at 29.35 s' (scores.json) -> 'Fell at 29.35 s'."""
    for k, v in SCORE_WORD.items():
        if s.startswith(k):
            return v + s[len(k):]
    return s.capitalize()


def _clip(key, group, arm, setup, rider, title, result, order, **extra):
    c = {"key": key, "group": group, "arm": arm, "setup": setup, "rider": rider, "title": title, "result": result,
         "url": BASE + key, "poster": BASE + key[:-4] + ".jpg", "uploaded": False, "order": order}
    c.update(extra)
    return c


def build_clips():
    runs = json.loads((HERE / "data/runs.json").read_text())
    scores = json.loads((HERE / "data/scores.json").read_text())
    clips = []

    # Arm 1: every ride and every restart (chase camera)
    for a in runs["arm1"]:
        st, ck = a["setup"], a["clock"]
        rider = RIDERS.get(a["model"], a["model"])
        eff = a["effort"]
        rider_full = f"{rider}, {eff} effort"
        extra = ""
        m = re.search(r"shove-(\d+)", a["id"])
        if m:
            extra = f", {m.group(1)} N shove"
        n = re.search(r"-(\d)$", a["id"])
        run_n = f", ride {n.group(1)}" if n else ""
        clock = CLOCK_NAME[ck] + (f" ({a['deadline_s']:g} s per step)" if ck == "deadline" and a.get("deadline_s") else "")
        side = not a.get("scored")
        title = f"{rider_full}{run_n}{extra}"
        order = (0, SETUPS.index(st), CLOCKS.index(ck), 1 if side else 0, a["model"] != "claude-opus-5-5", a["id"])
        meta = f"{a['gates']} gates passed"
        clips.append(_clip(f"arm1/{a['id']}.mp4", "arm1", 1, st, rider, title, outcome(a["result"], a["sim_time"]), order,
                           clock=ck, clock_label=clock, side_check=side, meta=meta, id=a["id"],
                           mini=f"videos/solid-arm1/{a['id']}-chase.mp4",
                           local=f"videos/solid-arm1/{a['id']}-chase.mp4" if "astra" in a["id"] else None))
        r = a.get("restart")
        if r:
            clips.append(_clip(f"arm1/{a['id']}-restart.mp4", "arm1", 1, st, rider, title + ", after the restart",
                               outcome(r["result"], r["sim_time"]), order[:-1] + (a["id"] + "~",),
                               clock=ck, clock_label=clock, side_check=side, restart=True,
                               meta=f"{r['gates']} gates passed", id=a["id"] + "-restart",
                               mini=f"videos/solid-arm1/{a['id']}/restart-chase.mp4", local=None))

    # Arm 2: one practice clip per session
    for s in runs["arm2"]:
        sid, st = s["id"], s["setup"]
        who = sid.rsplit("-", 1)[1]
        rider = {"astra": "GPT 6.2 Astra", "fable": "Fable 5.2"}.get(who, "Opus 5.5")
        title = f"{rider}" + ("" if who in ("astra", "fable") else f", session {who}")
        fin = sum(1 for p in s["practice"] if p["result"] == "finished")
        order = (1, SETUPS.index(st), 1 if who in ("astra", "fable") else 0, who)
        clips.append(_clip(f"arm2-practice/{sid}.mp4", "practice", 2, st, rider, title,
                           f"{len(s['practice'])} practice attempts, {fin} finished", order,
                           session=sid, side_check=who in ("astra", "fable"), id=sid,
                           meta="All practice attempts side by side",
                           mini=f"videos/arm2/{sid}/all-attempts-practice.mp4", local=None))

    # Plain test ride of every scored controller
    for sc in scores:
        run, st = sc["run"], sc["setup"]
        plain = next(r for r in sc["rides"] if r["ride"] == "plain")
        if run.startswith("arm3-"):
            s = re.search(r"-s(\d)(-reference)?$", run)
            rider = f"PPO seed {s.group(1)}" + (", hinted" if s.group(2) else "")
            kind, side = 1, False
            order = (2, SETUPS.index(st), 1, int(s.group(1)), bool(s.group(2)))
            local = f"site/assets/video/{run}.mp4"
        else:
            who = run.rsplit("-", 1)[1]
            rider = {"astra": "GPT 6.2 Astra", "fable": "Fable 5.2"}.get(who, f"Opus 5.5, session {who}")
            side = who in ("astra", "fable")
            order = (2, SETUPS.index(st), 0, who in ("astra", "fable"), who)
            local = f"site/assets/video/arm2-{run}.mp4"
        clips.append(_clip(f"test-plain/{run}.mp4", "test", 2 if not run.startswith("arm3-") else 3, st, rider, rider,
                           score_outcome(plain["result"]), order, run=run, controller=sc["controller"],
                           ppo=run.startswith("arm3-"), side_check=side, id=run,
                           meta="Plain test ride", mini=f"runs/arm2-eval/{run}/{sc['controller']}/plain", local=local))
    clips.sort(key=lambda c: c["order"])
    return clips


def clips_with_flags():
    """build_clips() with the uploaded flags kept from the existing videos.json; local files that exist are noted."""
    old = {}
    p = HERE / "data/videos.json"
    if p.exists():
        old = {c["key"]: c for c in json.loads(p.read_text())["clips"]}
    clips = build_clips()
    for c in clips:
        c["uploaded"] = bool(old.get(c["key"], {}).get("uploaded"))
        c.pop("order")
    return clips


def write_json(clips):
    (HERE / "data/videos.json").write_text(json.dumps({"prefix": PREFIX, "base": BASE, "clips": clips}, indent=1))


def card(c):
    tag = ' <span class="vside">side check</span>' if c.get("side_check") and c["group"] == "arm1" else ""
    if c["group"] == "arm1" and c.get("restart"):
        tag += ' <span class="vside">restart</span>'
    ok = c["result"].startswith("Finished") or c["group"] == "practice"
    pill = f'<span class="vstatus {"ok" if ok else "bad"}">{e(c["result"])}</span>'
    if c["uploaded"]:
        media = (f'<video controls preload="none" playsinline muted poster="{e(c["poster"])}">'
                 f'<source src="{e(c["url"])}" type="video/mp4"></video>')
    else:
        media = '<div class="vsoon"><span>Clip coming</span></div>'
    meta = f'<p>{e(c["meta"])}</p>' if c.get("meta") else ""
    return (f'<figure class="vcard" id="{e(c["id"])}">{media}<figcaption><div class="vhead"><span class="vtitle">'
            f'{e(c["title"])}{tag}</span></div>{pill}{meta}</figcaption></figure>')


def grid(cs):
    return '<div class="vgrid three">' + "".join(card(c) for c in cs) + "</div>"


def render(g):
    clips = clips_with_flags()
    write_json(clips)
    n_up = sum(c["uploaded"] for c in clips)
    arm1 = [c for c in clips if c["group"] == "arm1"]
    prac = [c for c in clips if c["group"] == "practice"]
    test = [c for c in clips if c["group"] == "test"]

    s1 = []
    for st in SETUPS:
        s1.append(f'<h3 class="sub" id="arm1-{st}">{SETUP_NAME[st]}</h3>')
        for ck in CLOCKS:
            cs = [c for c in arm1 if c["setup"] == st and c["clock"] == ck]
            if not cs:
                continue
            s1.append(f'<div class="tabhead">{CLOCK_NAME[ck]}<span>{len(cs)} clips</span></div>' + grid(cs))
    s2 = "".join(f'<h3 class="sub" id="practice-{st}">{SETUP_NAME[st]}</h3>' + grid([c for c in prac if c["setup"] == st])
                 for st in SETUPS)
    s3 = []
    for st in SETUPS:
        s3.append(f'<h3 class="sub" id="test-{st}">{SETUP_NAME[st]}</h3>')
        s3.append('<div class="tabhead">Code as policy<span>controllers the model wrote</span></div>'
                  + grid([c for c in test if c["setup"] == st and not c["ppo"]]))
        s3.append('<div class="tabhead">PPO<span>trained policies</span></div>'
                  + grid([c for c in test if c["setup"] == st and c["ppo"]]))

    toc = ('<ul class="plain toc">'
           f'<li><a href="#arm1">Arm 1 · Direct control</a> <span class="muted">({len(arm1)} clips, every ride and restart)</span></li>'
           f'<li><a href="#practice">Arm 2 · Practice</a> <span class="muted">({len(prac)} clips, one per session)</span></li>'
           f'<li><a href="#test">Plain test rides</a> <span class="muted">({len(test)} clips, one per scored controller)</span></li></ul>')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon-32.png" type="image/png" sizes="32x32">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<title>Every ride | Thinking Faster</title>
<meta name="description" content="Every ride of the Thinking Faster study, filmed from behind the rider.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="paper.css?v=15">
<style>
.top {{ max-width: 1080px; margin: 0 auto; padding: 40px 24px 0; }}
.top .back {{ font-size: 14px; }}
.top h1 {{ font-size: 48px; font-weight: 600; letter-spacing: -.02em; line-height: 1.1; margin: 14px 0 10px; }}
.top p {{ font-size: 18px; margin: 0 0 14px; max-width: 42em; }}
.toc {{ list-style: none; padding: 0; margin: 14px 0 0; }}
.toc li {{ margin: 6px 0; }}
.vside {{ display: inline-block; font: 600 10.5px/1 var(--mono); letter-spacing: .05em; text-transform: uppercase; color: var(--muted); border: 1px solid var(--line); border-radius: 999px; padding: 3px 7px; margin-left: 6px; vertical-align: 2px; white-space: nowrap; }}
.vsoon {{ aspect-ratio: 16 / 9; border-radius: 10px; background: #efeff4; border: 1px dashed #cfcfdb; display: flex; align-items: center; justify-content: center; color: var(--muted); font: 500 13px var(--mono); }}
.vcard {{ min-width: 0; }}
.sec .tabhead {{ margin: 22px 0 12px; }}
@media (max-width: 600px) {{ .top {{ padding: 32px 16px 0; }} .top h1 {{ font-size: 36px; }} }}
</style>
</head>
<body>
<div class="top">
<a class="back" href="index.html">&larr; Back to the project page</a>
<h1>Every ride</h1>
<p>Each ride of the study, filmed from behind the rider{"." if n_up == len(clips) else f': {n_up} of {len(clips)} clips are up so far, the rest are marked "Clip coming".'}</p>
{toc}
</div>
<main>
<section class="sec" id="arm1"><h2>Arm 1 · Direct control</h2>
<p class="muted small">Every ride and every restart, by setup and clock. Scored rides first, then the side checks.</p>
{"".join(s1)}
</section>
<section class="sec" id="practice"><h2>Arm 2 · Practice</h2>
<p class="muted small">One clip per session, with every practice attempt side by side.</p>
{s2}
</section>
<section class="sec" id="test"><h2>Plain test rides</h2>
<p class="muted small">The plain test ride of every scored controller.</p>
{"".join(s3)}
</section>
</main>
<footer class="foot"><a href="index.html">Back to the project page</a> · © 2026 Sam Padilla · By Crux</footer>
</body>
</html>
"""
