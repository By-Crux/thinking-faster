"""Build results.html: every ride so far, read from runs/, with links to its videos.

    uv run python checks/results_page.py

Re-run after new rides (and scripts/sync pull) to bring the page up to date.
"""

import html
import json
import re
import statistics
import time
from pathlib import Path

from thinking_faster.evaluate import final_tests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results.html"

# Each group: its folder under runs/, the rides in order, how it was set up, and what to know.
GROUPS = [
    dict(key="r1", title="Round 1: first attempts", folder="arm1/round1",
         rides=["plain-1", "plain-2", "plain-3", "plain-4", "course-1", "course-2", "course-3", "course-4",
                "aborted-pilot"],
         robot="Bolted", time="frozen",
         note="Before the fixes. The motor had no torque limit (a throttle jump pulled wheelies) and the prompt "
              "didn't list torque limits. On the slalom the posts were scenery and a gate counted within 1.5 m of "
              "its centre: course-2 rode 11 cm into a post and course-1 missed one by 8 mm. The aborted pilot was "
              "started by mistake and stopped after 8 steps."),
    dict(key="a11", title="Arm 1.1: bolted robot, corrected rules", folder="arm1.1",
         rides=["straight-1", "straight-2", "straight-3", "straight-4", "course-1", "course-2", "course-3", "course-4"],
         robot="Bolted", time="frozen",
         note="Motor capped at 40 N·m, torque limits in the prompt. On the slalom the posts are solid and a gate "
              "counts only when the bike crosses between them."),
    dict(key="a12", title="Arm 1.2: free robot", folder="arm1.2",
         rides=["free-1", "free-2", "free-3", "free-4", "course-1", "course-2", "course-3", "course-4"],
         robot="Free", time="frozen",
         note="Not bolted on: the robot sits on the saddle and rests its feet on the pedals, held by friction; each "
              "grip lets go above 100 N and re-grabs when the hand comes back. It falls if it comes 25 cm off the "
              "saddle. Every step tells Claude what it's touching. Caveat: these rides had a grip bug. A grip that "
              "let go took hold again a millisecond later, while the hand was still in place, so an overloaded grip "
              "flickered off and on instead of letting go (replayed: no flicker on the straights; on 1 to 8 steps "
              "per hand on the slaloms). Fixed for later rides; with real releases the fixed rule went from finishing "
              "the free slalom to falling off at 3.35 s."),
    dict(key="shove", title="Shove: free robot on the slalom", folder="arm1.2",
         rides=["shove-course-1", "shove-course-2"],
         robot="Free", time="frozen",
         note="Arm 1.2's slalom with a hidden 250 N push to the right on the torso at 5 s, for 0.1 s, while "
              "the bike leans into the turn between gates 1 and 2. Claude isn't told. The fixed rule gets "
              "knocked off the bike by it; it survives 150 N. Same grip caveat as Arm 1.2, and heavier here: "
              "shove-course-1's left grip flickered on 40 steps."),
    dict(key="a13", title="Arm 1.3: pedaling, bolted robot", folder="arm1.3",
         rides=["pedal-1", "pedal-course-1"],
         robot="Bolted, pedaling", time="frozen",
         note="Bolted robot, not the free one: the pelvis is fixed to the seat and the hands to the grips. "
              "A free robot that pedals hasn't been ridden yet. No motor. Feet clipped to pedals on turning cranks; the cranks drive the rear wheel through a "
              "2:1 chain with a freewheel, capped at what these legs could pass on (70 N·m at the wheel). Rolling "
              "resistance and air drag slow the bike (coasting, it falls at about 6 s, 13 m in), so the legs have "
              "to drive it. Bolted at the seat and hands; 40 m, 40 s; the slalom has solid posts. Two earlier "
              "straight rides were discarded: a soft chain let the cranks slam in (wheelies) and the feet pulled "
              "2.5 cm off the pedals."),
    dict(key="fixed", title="Fixed grips: free robot on the slalom again", folder="arm1.2",
         rides=["fixed-grip-course-1"],
         robot="Free", time="frozen",
         note="Arm 1.2's slalom rerun after the grip fix: a grip that lets go takes hold again only once the hand "
              "has come away and back. One ride, as the free e-bike reference for Arm 2."),
    dict(key="a14", title="Arm 1.4: free robot pedaling", folder="arm1.4",
         rides=["course-1"],
         robot="Free, pedaling", time="frozen",
         note="The free robot on the pedal bike: it sits on the saddle by contact, its feet are clipped to the "
              "turning pedals and its hands pinned to the grips. A clip lets go when the foot is pulled off its pedal "
              "past 1000 N or twisted past 55 N·m (just above the most Claude's bolted pedaling put through them); "
              "a grip past 100 N. Either takes hold again once the hand or foot has come away and back. Saddle 4.5 cm "
              "lower than the bolted pedal bike's, so the legs reach the same."),
    dict(key="dl", title="3 s deadline", folder="arm1-deadline",
         rides=["straight-bolted", "straight-free", "course-bolted", "course-free", "straight-pedal", "course-pedal",
                "straight-pedal-planned", "course-pedal-planned"],
         robot="Both", time="3 s deadline",
         note="Time waits for Claude, but only 3 s: a step not called in time runs anyway with the old targets. "
              "The deadline starts at Claude's first look. One ride per setup. The two \"planned\" rides "
              "let Claude look and plan for as long as it likes; the deadline starts after its first step."),
    dict(key="ctl", title="Controls", folder="control",
         rides=["realtime-1", "rule-straight", "rule-course", "rule-free", "rule-free-course", "rule-pedal",
                "rule-pedal-course", "rule-free-pedal-course"],
         robot="Bolted / free", time="real time / none",
         note="realtime-1 is Claude with the sim running in real time while it thinks. The rule rides are no "
              "Claude at all: a two-line steering rule with fixed gains (checks/control_rule.py), the baseline "
              "for what plain bike control needs."),
]

LABELS = {  # (folder, ride): a short note under the ride's name
    ("control", "realtime-1"): "Claude, real time, straight. Fell before its first move.",
    ("control", "rule-straight"): "Rule, straight",
    ("control", "rule-course"): "Rule, slalom",
    ("control", "rule-free"): "Rule, free robot, straight",
    ("control", "rule-pedal"): "Rule, pedaling: replays solved leg poses; mostly ratchets",
    ("control", "rule-pedal-course"): "Rule, pedaling the slalom",
    ("control", "rule-free-course"): "Rule, free robot, slalom",
    ("control", "rule-free-pedal-course"): "Rule, free robot pedaling the slalom (feet clipped in, clips release)",
    ("arm1/round1", "course-1"): "Missed gate 2's post by 8 mm (posts were scenery then)",
    ("arm1/round1", "course-2"): "Rode 11 cm into gate 2's post (posts were scenery then)",
    ("arm1/round1", "plain-3"): "Throttle jump lifted the front wheel",
    ("arm1/round1", "plain-4"): "Throttle jump lifted the front wheel",
    ("arm1.2", "course-1"): "Left foot off its pedal from about 1 s on; finished on one foot",
    ("arm1.2", "course-2"): "Scramble in the last 2 s; finished holding on with one hand and one foot",
    ("arm1-deadline", "course-bolted"): "Through gate 1, then fell into a post",
    ("arm1-deadline", "course-pedal"): "Fell while planning; its first step arrived after the fall",
    ("arm1-deadline", "straight-pedal-planned"): "Untimed planning, then 3 s per step",
    ("arm1-deadline", "course-pedal-planned"): "Untimed planning, then 3 s per step",
}


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def tool_states(run):
    """The state text of every step Claude saw, one per step (the transcript repeats each)."""
    states = {}
    path = run / "transcript.jsonl"
    if not path.exists():
        return states
    for line in path.read_text().splitlines():
        for m in re.finditer(r"t=([0-9.]+)s  step (\d+)[^\"]*?(?=\"|$)", line):
            states.setdefault(int(m.group(2)), m.group(0).replace("\\n", "\n"))
    return states


def touch_losses(states):
    """Steps (after the start) where the free robot wasn't touching something, by what it lost."""
    lost = {}
    for step, text in states.items():
        m = re.search(r"touch: ([^\n]*)", text)
        if not m or step == 0:
            continue
        t = m.group(1)
        for what, pat in (("seat", r"saddle NO"), ("left foot", r"(pedals|clipped in) left NO"),
                          ("right foot", r"(pedals|clipped in) left \w+, right NO"),
                          ("left grip", r"grips left NO"), ("right grip", r"grips left \w+, right NO")):
            if re.search(pat, t):
                lost[what] = lost.get(what, 0) + 1
    return lost


def post_contacts(states):
    return sum("contact: touching" in text for text in states.values())


def ride_row(group, name):
    run = ROOT / "runs" / group["folder"] / name
    s, e, r = load(run / "summary.json"), load(run / "claude_exit.json", {}), load(run / "run.json", {})
    calls = load(run / "calls.json", [])
    if s is None:
        return None
    o = s["outcome"]
    result = ("reached" if o["reached"] else "fell" if o["fallen"] else "out of time" if o["timed_out"]
              else "stopped")
    c = s["conditions"]
    gates = c.get("gates") or []
    claude = e.get("claude") or {}
    steps = [x for x in calls if x["tool"] == "step"]
    gaps = [x["think"] for x in calls[1:]]
    late = sum(x["args"].get("late_by_steps", 0) or 0 for x in steps)
    states = tool_states(run)
    rule = (run / "CONTROL").exists()
    if r.get("pace"):
        missed = f"all {s['steps']}" if not any(x["args"]["targets"] for x in steps) else "n/a"
    elif r.get("deadline"):
        missed = f"{late} of {s['steps']}"
    else:
        missed = ""
    lost = touch_losses(states) if c.get("mount") in ("free", "free-pedal") and not rule else {}
    clear = (o["reached"] or result == "stopped") and not o.get("hit_post")
    videos = ROOT / "videos" / group["folder"]
    return dict(
        name=name, label=LABELS.get((group["folder"], name), ""), result=result,
        gates=f"{s.get('gates_passed', len(gates) if o['reached'] else 0)}/{len(gates)}" if gates else "",
        posts=("touched" if o.get("hit_post") else "clear") if c.get("solid_gates") else "",
        sim=s["sim_time"], lean=abs(s["max_lean"]) * 57.2958, steps=s["steps"],
        wall=(e.get("wall_time") or s["wall_time"]) / 60 if not rule else None,
        cost=claude.get("total_cost_usd"), reply=statistics.median(gaps) if gaps and not rule else None,
        missed=missed, lost=lost, rule=rule, mount={"pedal": "bolted, pedaling", "free-pedal": "free, pedaling"}.get(c.get("mount"), c.get("mount", "bolted")),
        chase=(videos / f"{name}-chase.mp4").relative_to(ROOT) if (videos / f"{name}-chase.mp4").exists() else None,
        pov=(videos / f"{name}-pov.mp4").relative_to(ROOT) if (videos / f"{name}-pov.mp4").exists() else None,
        clear=clear,
    )


def summary_rows(groups):
    """One line per setup: how many rides reached the goal."""
    out = []
    for g, rows in groups:
        by = {}
        for row in rows:
            if row["result"] == "stopped":
                continue
            task = "slalom" if row["gates"] else "straight"
            who = "rule" if row["rule"] else "Claude"
            key = (who, row["mount"], task, g["time"] if g["key"] != "ctl" else ("real time" if row["name"].startswith("realtime") else "none"))
            by.setdefault(key, []).append(row)
        for (who, mount, task, tm), rs in by.items():
            out.append(dict(group=g["title"].split(":")[0], who=who, mount=mount, task=task, time=tm,
                            n=len(rs), ok=sum(x["result"] == "reached" for x in rs),
                            cost=sum(x["cost"] or 0 for x in rs), key=g["key"]))
    return out


FINAL = {t[0] for t in final_tests()}
ARM2 = [("bolted-1", "Bolted e-bike"), ("free-1", "Free e-bike"), ("pedal-1", "Bolted pedaling"),
        ("free-pedal-1", "Free pedaling")]
CHECKPOINTS = ("attempt-01", "attempt-03", "attempt-10")


def lands(test):
    """Whether a held-out test is one of the final tests, whose shoves land on every controller."""
    return test["name"] in FINAL


def scoreline(results, name):
    """A controller's scorecard row, on the final tests it rode."""
    rides = results["controllers"][name]
    tests = [t for t in results["tests"] if lands(t) and rides.get(t["name"])]
    tally = lambda pick: (sum(rides[t["name"]]["reached"] for t in tests if pick(t)), sum(1 for t in tests if pick(t)))
    shoves = [(t["name"], re.search(r"-at-(\d+)s$", t["name"])) for t in tests]
    shoves = [(n, int(at[1])) for n, at in shoves if at]
    return dict(name=name, plain=rides["plain"]["time"], inside=tally(lambda t: t["inside"]),
                beyond=tally(lambda t: not t["inside"]), total=tally(lambda t: True),
                landed=sum(rides[n]["time"] >= at for n, at in shoves), shoved=len(shoves))


def arm2_rows():
    """Per session: how practice went, and the held-out score of its checkpoints."""
    from thinking_faster.arm2_videos import answer
    out = []
    for session, setup in ARM2:
        runs = ROOT / "runs" / "arm2" / session
        exit_ = load(runs / "claude_exit.json")
        results = load(ROOT / "runs" / "arm2-eval" / session / "results.json")
        if not exit_ or not results:
            continue
        attempts = [load(a / "summary.json") for a in sorted((runs / "attempts").glob("attempt-*"))]
        finished = [a["attempt"]["n"] for a in attempts if a["outcome"]["reached"]]
        final, _ = answer(session)
        tests = results["tests"]

        def score(name, pick=lambda t: True):
            """Finished of ridden, over the 28 final tests only."""
            rides = results["controllers"].get(name)
            if not rides:
                return None
            got = [rides[t["name"]] for t in tests if lands(t) and pick(t) and rides[t["name"]]]
            return sum(r["reached"] for r in got), len(got)

        def split(name):
            inside, outside = score(name, lambda t: lands(t) and t["inside"]), score(name, lambda t: lands(t) and not t["inside"])
            return (inside, outside) if inside else None

        kinds = {}
        for name in (final, "rule"):
            if name in results["controllers"]:
                kinds[name] = {
                    "plain": score(name, lambda t: t["kind"] == "plain"),
                    "shoves inside": score(name, lambda t: t["kind"] == "shove" and lands(t) and t["inside"]),
                    "shoves outside": score(name, lambda t: t["kind"] == "shove" and lands(t) and not t["inside"]),
                    "backpack inside": score(name, lambda t: t["kind"] == "backpack" and t["inside"]),
                    "backpack outside": score(name, lambda t: t["kind"] == "backpack" and not t["inside"]),
                    "grip inside": score(name, lambda t: t["kind"] == "grip" and t["inside"]),
                    "grip outside": score(name, lambda t: t["kind"] == "grip" and not t["inside"]),
                    "all three": score(name, lambda t: t["kind"] == "all"),
                    "total inside": score(name, lambda t: lands(t) and t["inside"]),
                    "total outside": score(name, lambda t: lands(t) and not t["inside"])}
        vids = ROOT / "videos" / "arm2" / session
        out.append(dict(
            session=session, setup=setup, attempts=len(attempts), ended=exit_["ended"],
            finished=len(finished), first=finished[0] if finished else None,
            wall=exit_["wall_time"] / 60, cost=(exit_.get("claude") or {}).get("total_cost_usd"),
            checkpoints=[split(c) for c in CHECKPOINTS], final=final, final_score=split(final),
            kinds=kinds, practice_grid=(vids / "all-attempts-practice.mp4"), test_grid=(vids / "all-attempts-test.mp4")))
    return out


def arm2_part(esc):
    rows = arm2_rows()
    if not rows:
        return ""
    cell = lambda sc: "" if not sc else f"{sc[0][0]}/{sc[0][1]} · {sc[1][0]}/{sc[1][1]}"
    link = lambda path, text: f'<a href="{path.relative_to(ROOT)}">{text}</a>' if path.exists() else ""
    body = "".join(f"""<tr><td><b>{esc(x['setup'])}</b><br><span class="muted small">{x['session']}</span></td>
<td class="num">{x['attempts']}</td><td class="small">{esc(x['ended'])}</td>
<td class="num">{x['finished']}/{x['attempts']}<br><span class="muted small">first at #{x['first']}</span></td>
{''.join(f'<td class="num">{cell(c)}</td>' for c in x['checkpoints'])}
<td class="num"><b>{cell(x['final_score'])}</b><br><span class="muted small">{x['final']}</span></td>
<td class="num">{x['wall']:.0f} min</td><td class="num">${x['cost']:,.2f}</td>
<td class="nowrap">{link(x['practice_grid'], 'practice')} · {link(x['test_grid'], 'tests')}</td></tr>""" for x in rows)
    kinds = list(next(iter(rows[0]["kinds"].values())))
    frac = lambda sc: "" if not sc else f"{sc[0]}/{sc[1]}"
    kind_rows = "".join(
        f"""<tr><td><b>{esc(x['setup'])}</b><br><span class="muted small">{'two-line rule' if name == 'rule' else name}</span></td>"""
        + "".join(f'<td class="num">{"<b>%s</b>" % frac(k[kind]) if kind.startswith("total") else frac(k[kind])}</td>'
                  for kind in kinds) + "</tr>"
        for x in rows for name, k in sorted(x["kinds"].items(), key=lambda kv: kv[0] == "rule"))
    return f"""<section id="arm2">
  <div class="stack prose"><span class="eyebrow">runs/arm2 · runs/arm2-eval</span><h2>Arm 2: practice as code</h2>
  <p class="muted">One fresh Claude Code session per slalom setup. Claude writes <span class="mono">controller.py</span>; the
  controller rides alone at 20 Hz (50 ms per step, or the old targets hold); Claude studies the log and stills,
  rewrites and rides again, then submits. Practice could use shoves up to ±150 N, backpacks to 8 kg and grip down to
  0.8. Each saved controller is then ridden with no Claude on 51 held-out rides, 29 inside that range and 22 outside it
  (200 and 300 N shoves, 12 and 16 kg, grip 0.6 and 0.5, and all three at once). The scores here count 28 of those, 14 inside
  and 14 outside, whose shoves land on every controller, as in Arm 3's scorecard. Scores read inside · outside. Free e-bike and free pedaling were
  re-scored under the rules that came with Arm 3's free runs (throttle on the right grip, a torso past 60 degrees is a fall).</p></div>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Setup</th><th>Attempts</th><th>Ended</th><th>Practice finished</th><th>Attempt 1</th><th>Attempt 3</th>
    <th>Attempt 10</th><th>Final</th><th>Real time</th><th>Cost</th><th>Grids</th></tr></thead>
    <tbody>{body}</tbody></table></div>
  <div class="stack prose"><p class="muted">The final controllers by kind of test, against the two-line rule on the e-bike.
  The free e-bike's falls outside the range are mostly the rider coming off the seat: its feet only rest on the pedals,
  where the pedaling rider's are clipped in.</p></div>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Controller</th>{''.join(f'<th>{esc(k)}</th>' for k in kinds)}</tr></thead>
    <tbody>{kind_rows}</tbody></table></div>
  <div class="stack prose"><p class="muted small">Every controller hardcodes the course's gate positions (the prompt lists
  the course); the tests vary disturbances, never the course. The pedaling sessions built their kinematics from G1
  dimensions recalled from memory, which counts as fair. One session per setup. Free pedaling's saved code had lost a
  binary table it loads; restored, and re-riding five checkpoints reproduced their practice rides exactly.</p></div>
</section>"""


ARM3 = [  # training runs in the order they ran, and what to know about each (the shakedown is left out)
    ("bolted-plain", "First try. The policy saw only the bearing and distance to the next gate's centre and was paid "
                     "for getting closer to it. From about 10M on it cleared gate 1, then circled gate 2 just outside "
                     "a post until time ran out. Stopped at 40M."),
    ("bolted", "Second try. It keeps track of where it is from the state and the course layout (both of which Arm 2 "
               "had), and is paid for coming through the front of each gate, less a little for each step."),
    ("free-loose", "First free try, on the second bolted try's code. It learned to let go of the bars and feet and "
                   "ride hanging head down over the bike, hips still on the saddle, with the motor carrying it: the "
                   "throttle worked with no hand on the bar, and a fall counted only once the hips left the saddle. "
                   "Stopped at about 14M."),
    ("free-nohands", "Second free try. The throttle is on the right grip (let go and the motor cuts out), and a "
                     "torso tipped more than 60 degrees from upright counts as a fall, hips on the saddle or not "
                     "(Claude's free rides stayed within 36). Its starting jitter, about 10 degrees a joint, shook "
                     "both hands and feet off on the first step of every ride, so it learned to balance a coasting "
                     "bike hands-free with its legs. Stopped at 18M."),
    ("free", "Third free try. It starts with about 2 degrees of jitter, its joint commands are smoothed (each step "
             "goes 30% of the way to the new target), and it loses 2 for each hand or foot that comes off."),
    ("free-pedal-coast", "First free pedaling try, on the third free try's code. It never turned the cranks: below "
                         "the wheel's speed the freewheel passes nothing on, and 2 degrees of jitter never spun them "
                         "that fast. It learned to balance the bike as it coasted down from 3 m/s, through gate 2, "
                         "and fell when it got too slow. Stopped at 14M."),
    ("free-pedal-crank", "Second free pedaling try. It was paid a little for turning the cranks forward, up to "
                         "the speed that drives the wheel, and its pedaling joints started with about 8 degrees of "
                         "jitter. It still coasted: with the feet clipped in, legs held at their targets hold the "
                         "cranks, so jitter only rocks them, and a full turn needs every leg joint to go round the "
                         "circle together. Stopped at 14M."),
    ("free-pedal", "Third free pedaling try, on the third free try's code plus a pedal stroke. Its legs play back "
                   "poses solved round the crank circle, aimed ahead of the crank as the rule rider's are, and its "
                   "last action sets how far ahead (0 to 1.25 rad): how hard it pedals, as the throttle was on the "
                   "e-bike. Its other actions still move the legs on top of the stroke. Claude worked out pedaling "
                   "itself; this policy is handed the stroke."),
]
STOPPED = {"bolted-plain", "free-loose", "free-nohands", "free-pedal-coast", "free-pedal-crank"}  # runs that won't be resumed
RECENT = 5000  # training rides: the last this many say where a run is now


def arm3_rows():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import arm3_page as a3

    out = []
    for name, note in ARM3:
        run = ROOT / "runs" / "arm3" / name
        config, rs = load(run / "config.json"), a3.rides(run) if (run / "config.json").exists() else []
        if not config or not rs:
            continue
        recent = rs[-RECENT:]
        first = next((r[0] for r in rs if r[4]), None)
        ckpts = a3.checkpoints(run)
        rides = [(c.name.removeprefix("ckpt-"), a3.plain_ride(run, c), a3.held_out(run, c)) for c in ckpts]
        best = next(((n, r) for n, r, _ in reversed(rides) if r and r["result"] == "finished"), None)
        status = ("finished" if (run / "final" / "meta.json").exists() else
                  "training" if time.time() - rs[-1][1] < a3.LIVE else "stopped" if name in STOPPED else "paused")
        out.append(dict(name=name, note=note, setup=a3.LABELS[config["setup"]], status=status,
                        decisions=rs[-1][0], total=config["total"], rides=len(rs), first=first,
                        finished=100 * sum(r[4] for r in recent) / len(recent),
                        fell=100 * sum(r[5] for r in recent) / len(recent),
                        seconds=sum(r[2] for r in recent) / len(recent) * a3.STEP_S,
                        gates=sum(r[3] for r in recent) / len(recent),
                        best=best, scored=[(n, s) for n, _, s in rides if s]))
    return out


SCORECARD = [("bolted-1", "Bolted e-bike", "bolted", "12M"), ("free-1", "Free e-bike", "free", "50M"),
             ("pedal-1", "Bolted pedaling", None, None), ("free-pedal-1", "Free pedaling", "free-pedal", "100M")]


def scorecard(esc):
    """Claude's final controller against each setup's last policy, on the final tests. Claude's rides are the ones
    evaluate already saved for these same tests; the policies ride them in their own session (arm3_final_tests)."""
    from thinking_faster.arm2_videos import answer
    frac = lambda sc: f"{sc[0]}/{sc[1]}"
    cells = []

    def row(setup, who, line, video=None):
        cells.append(f"""<tr><td><b>{esc(setup)}</b></td><td>{esc(who)} <span class="muted small">{esc(line['name'])}</span></td>
<td class="num">{line['plain']:.2f} s</td><td class="num">{frac(line['inside'])}</td><td class="num">{frac(line['beyond'])}</td>
<td class="num"><b>{frac(line['total'])}</b></td><td class="num">{line['landed']}/{line['shoved']}</td>
<td>{f'<a href="{video.relative_to(ROOT)}">grid</a>' if video and video.exists() else ""}</td></tr>""")

    for session, setup, run, last in SCORECARD:
        results = load(ROOT / "runs" / "arm2-eval" / session / "results.json")
        if not results:
            continue
        row(setup, "Claude, Arm 2", scoreline(results, answer(session)[0]))
        final = load(ROOT / "runs" / "arm2-eval" / f"arm3-final-{run}" / "results.json") if run else None
        if final and last in final["controllers"]:
            row(setup, "Policy, last", scoreline(final, last), ROOT / "videos" / "arm3" / "final" / f"{run}-{last}.mp4")
        else:
            note = f"queued: {last}, when the Mini is free of training" if run else "not trained: skipped"
            cells.append(f'<tr><td><b>{esc(setup)}</b></td><td>Policy</td><td colspan="6" class="muted small">{esc(note)}</td></tr>')
    return f"""<div class="stack prose"><h3>Scorecard: Claude against the policy</h3><p class="muted">Each controller on the same
  28 held-out rides, 14 inside the practice range and 14 outside it, with every shove at 2 or 5 s. The full 51 rides also
  shove at 8 and 11 s, but the e-bike policies finish in 7.65 s, so those shoves never land on them and would count as free
  finishes. Same clock times, not the same places: at 5 s an e-bike policy is near gate 3 and a 14 s rider near gate 2.</p></div>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Setup</th><th>Controller</th><th>Plain ride</th><th>Inside practice</th><th>Beyond practice</th>
    <th>Total</th><th>Shoves that landed</th><th></th></tr></thead>
    <tbody>{''.join(cells)}</tbody></table></div>"""


def arm3_part(esc):
    rows = arm3_rows()
    if not rows:
        return ""
    pill = {"training": "ok", "finished": "muted", "paused": "warn", "stopped": "bad"}
    body = "".join(f"""<tr><td><b>{esc(x['setup'])}</b><br><span class="muted small">{esc(x['name'])}</span></td>
<td><span class="pill {pill[x['status']]}">{x['status']}</span></td>
<td class="num">{x['decisions'] / 1e6:.1f}M <span class="muted small">of {x['total'] / 1e6:.0f}M</span></td>
<td class="num">{x['rides']:,}</td>
<td class="num">{f"{x['first'] / 1e6:.1f}M" if x['first'] else "never"}</td>
<td class="num"><b>{x['finished']:.0f}%</b></td><td class="num">{x['gates']:.2f}</td><td class="num">{x['fell']:.0f}%</td>
<td class="num">{x['seconds']:.1f} s</td>
<td>{f"{esc(x['best'][0])} <span class='muted small'>in {x['best'][1]['seconds']:.1f} s</span>" if x['best'] else "none yet" if x['status'] == "training" else "none"}</td>
<td class="num">{" · ".join(f"{esc(n)}: {s[0][0]}/{s[0][1]} · {s[1][0]}/{s[1][1]}" for n, s in x['scored']) or '<span class="muted small">not yet</span>'}</td>
<td><a href="arm3.html#{esc(x['name'])}">curves</a></td></tr>""" for x in rows)
    notes = "".join(f"<dt>{esc(x['setup'])} <span class='muted small'>{esc(x['name'])}</span></dt><dd>{esc(x['note'])}</dd>"
                    for x in rows)
    return f"""<section id="arm3">
  <div class="stack prose"><span class="eyebrow">runs/arm3 · arm3.html</span><h2>Arm 3: practice as training</h2>
  <p class="muted">PPO trains a network to ride each slalom setup, up to 100M decisions (one decision is one 50 ms step;
  100M is about 1.4 million rides' worth), on Arm 2's practice range: shoves up to ±150 N, backpacks to 8 kg, grip down
  to 0.8. Checkpoints are saved at 0.3, 1, 3, 10, 30 and 100M decisions, exported as numpy controllers, and scored on
  Arm 2's held-out rides once the Mini isn't training, counted as in the scorecard below. "Now" is the last {RECENT:,} training rides, which have
  exploration noise and random shoves. Live curves and every checkpoint's film are on <a href="arm3.html">arm3.html</a>.</p></div>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Setup</th><th>Status</th><th>Decisions</th><th>Training rides</th><th>First finish</th>
    <th>Now: finished</th><th>Gates</th><th>Fell</th><th>Ride</th><th>Latest checkpoint to finish its plain ride</th>
    <th>Held out (inside · outside)</th><th></th></tr></thead>
    <tbody>{body}</tbody></table></div>
  {scorecard(esc)}
  <div class="stack prose"><dl class="key">{notes}</dl></div>
</section>"""


def fmt(v, spec, unit=""):
    return "" if v is None or v == "" else f"{v:{spec}}{unit}"


PILL = {"reached": "ok", "fell": "bad", "out of time": "warn", "stopped": "muted"}


def page():
    groups = [(g, [row for row in (ride_row(g, n) for n in g["rides"]) if row]) for g in GROUPS]
    total_cost = sum((x["cost"] or 0) for _, rows in groups for x in rows)
    claude_rides = sum(1 for _, rows in groups for x in rows if not x["rule"] and x["result"] != "stopped")
    reached = sum(1 for _, rows in groups for x in rows if not x["rule"] and x["result"] == "reached")
    esc = html.escape
    parts = []
    parts.append(f"""<header class="top">
  <span class="eyebrow">Thinking faster · results · updated {time.strftime('%b %d, %Y, %H:%M')}</span>
  <h1>Every ride so far</h1>
  <p class="lede">Claude deciding every move of a humanoid on a bike, through <span class="mono">observe</span>
  and <span class="mono">step</span>. Opus 5.5 at max effort, one fresh session per ride. Built from
  <span class="mono">runs/</span> by <span class="mono">checks/results_page.py</span>. <a href="#arm2">Arm 2</a>, Claude
  writing and practicing a controller instead, and <a href="#arm3">Arm 3</a>, a network trained by reinforcement
  learning, are at the end.</p>
  <div class="facts">
    <div><span class="k">Arm 1 Claude rides</span><span class="v">{claude_rides}</span></div>
    <div><span class="k">Reached the goal</span><span class="v">{reached} of {claude_rides}</span></div>
    <div><span class="k">Spend (Claude Code's figure)</span><span class="v">${total_cost:,.0f}</span></div>
    <div><span class="k">Model</span><span class="v">Opus 5.5, max effort</span></div>
  </div>
</header>""")

    rows = "".join(
        f"""<tr><td>{esc(x['group'])}</td><td>{x['who']}</td><td>{x['mount']}</td><td>{x['task']}</td><td>{esc(x['time'])}</td>
<td class="num">{x['ok']} / {x['n']}</td><td><span class="bar"><span style="width:{100 * x['ok'] / x['n']:.0f}%"></span></span></td>
<td class="num">{'' if x['who'] == 'rule' else f"${x['cost']:,.0f}" if x['cost'] >= 10 else f"${x['cost']:.2f}"}</td></tr>"""
        for x in summary_rows(groups))
    parts.append(f"""<section>
  <div class="stack prose"><span class="eyebrow">At a glance</span><h2>Setups</h2>
  <p class="muted">How many rides reached the goal, per setup. Frozen: the sim waits for Claude between steps. Rule: a fixed two-line steering rule, no Claude.</p></div>
  <div class="tbl-wrap"><table class="summary">
    <thead><tr><th>Group</th><th>Rider</th><th>Robot</th><th>Task</th><th>Time</th><th>Reached</th><th></th><th>Spend</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
</section>""")

    for g, rows in groups:
        has = lambda k: any(x[k] for x in rows)
        head = ["Ride", "Result"]
        head += ["Gates", "Posts"] if has("gates") else []
        head += ["Riding", "Max lean", "Real time", "Reply (median)"]
        head += ["Steps without Claude"] if has("missed") else []
        head += ["Lost touch (steps)"] if has("lost") else []
        head += ["Cost", "Videos"]
        body = []
        for x in rows:
            label = f'<br><span class="muted small">{esc(x["label"])}</span>' if x["label"] else ""
            pill = PILL[x["result"]]
            cells = [f"<td><b>{esc(x['name'])}</b>{label}</td>",
                     f'<td><span class="pill {pill}">{x["result"]}</span></td>']
            if has("gates"):
                posts = "" if not x["posts"] else '<span class="pill bad">touched</span>' if x["posts"] == "touched" else "clear"
                cells += [f'<td class="num">{x["gates"]}</td>', f"<td>{posts}</td>"]
            cells += [f'<td class="num">{x["sim"]:.2f} s</td>', f'<td class="num">{x["lean"]:.0f}°</td>',
                      f'<td class="num">{fmt(x["wall"], ".0f", " min")}</td>', f'<td class="num">{fmt(x["reply"], ".1f", " s")}</td>']
            if has("missed"):
                cells.append(f'<td class="num">{esc(x["missed"])}</td>')
            if has("lost"):
                lost = ", ".join(f"{k} {v}" for k, v in sorted(x["lost"].items(), key=lambda kv: -kv[1])) or "none"
                cells.append(f'<td class="small">{esc(lost)}</td>')
            cost = "$" + fmt(x["cost"], ",.2f") if x["cost"] is not None else ""
            cells.append(f'<td class="num">{cost}</td>')
            vids = " · ".join(f'<a href="{v}">{k}</a>' for k, v in (("chase", x["chase"]), ("pov", x["pov"])) if v)
            cells.append(f'<td class="nowrap">{vids}</td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
        parts.append(f"""<section id="{g['key']}">
  <div class="stack prose"><span class="eyebrow">runs/{g['folder']}</span><h2>{esc(g['title'])}</h2>
  <p class="muted">{esc(g['note'])}</p></div>
  <div class="tbl-wrap"><table>
    <thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead>
    <tbody>{''.join(body)}</tbody></table></div>
</section>""")

    parts.append(arm2_part(esc))
    parts.append(arm3_part(esc))
    parts.append("""<section><div class="stack prose"><span class="eyebrow">Reading the columns</span><dl class="key">
  <dt>Riding</dt><dd>Simulated time when the ride ended.</dd>
  <dt>Real time</dt><dd>Wall-clock time of the whole Claude Code session.</dd>
  <dt>Reply (median)</dt><dd>Time from one tool reply to Claude's next call: its thinking plus about a second of API and Claude Code overhead.</dd>
  <dt>Steps without Claude</dt><dd>Steps the sim ran on Claude's old targets because no call came in time.</dd>
  <dt>Lost touch</dt><dd>Steps where the free robot wasn't sitting on the saddle, a foot wasn't on its pedal, or a hand had let go.</dd>
  <dt>Cost</dt><dd>Claude Code's own figure for the session, at API prices.</dd>
</dl></div></section>""")
    return TEMPLATE.replace("<!--BODY-->", "\n".join(parts))


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thinking Faster Results</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Same tokens as brief.html. One wide column of tables; each group is a section split by a quiet rule. */
:root {
  --bg: #f4f6f8; --surface: #ffffff; --ink: #15191e; --muted: #586273; --line: #dde2e9; --accent: #1d5f8f;
  --ok: #23795a; --ok-tint: #e6f4ee; --bad: #b4412a; --bad-tint: #fbe9e5; --warn: #b4650a; --warn-tint: #fbf1e4;
  --font-display: "Bricolage Grotesque", "Avenir Next", "Segoe UI", sans-serif;
  --font-body: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0f1215; --surface: #161a1f; --ink: #e5e8ed; --muted: #9aa4b2; --line: #29303a; --accent: #72a9d6;
    --ok: #5cc095; --ok-tint: #12261e; --bad: #e8826b; --bad-tint: #2c1814; --warn: #e39a48; --warn-tint: #2a1f12;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0f1215; --surface: #161a1f; --ink: #e5e8ed; --muted: #9aa4b2; --line: #29303a; --accent: #72a9d6;
  --ok: #5cc095; --ok-tint: #12261e; --bad: #e8826b; --bad-tint: #2c1814; --warn: #e39a48; --warn-tint: #2a1f12;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--font-body); font-size: 16px; line-height: 1.55;
  margin: 0; padding: 48px max(16px, env(safe-area-inset-right, 0px)) 80px max(16px, env(safe-area-inset-left, 0px)); }
main { max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 56px; }
.prose { max-width: 75ch; }
h1, h2 { font-family: var(--font-display); margin: 0; line-height: 1.15; text-wrap: balance; }
h1 { font-size: clamp(2rem, 5vw, 3.1rem); font-weight: 700; }
h2 { font-size: 1.5rem; font-weight: 700; }
p { margin: 0; }
a { color: var(--accent); }
.eyebrow { font-family: var(--font-mono); font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.lede { font-size: 1.1rem; max-width: 75ch; }
.muted { color: var(--muted); }
.small { font-size: 0.82rem; }
.mono { font-family: var(--font-mono); font-size: 0.88em; }
.stack { display: flex; flex-direction: column; gap: 10px; }
header.top { display: flex; flex-direction: column; gap: 18px; }
section { display: flex; flex-direction: column; gap: 20px; border-top: 1px solid var(--line); padding-top: 36px; }
.facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--surface); }
.facts div { padding: 14px 16px; border-right: 1px solid var(--line); display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.facts div:last-child { border-right: 0; }
.facts .k { font-family: var(--font-mono); font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
.facts .v { font-size: 1.15rem; font-weight: 600; }
@media (max-width: 760px) { .facts { grid-template-columns: 1fr 1fr; } .facts div:nth-child(2) { border-right: 0; } .facts div:nth-child(-n+2) { border-bottom: 1px solid var(--line); } }
.tbl-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; min-width: 760px; }
th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-family: var(--font-mono); font-size: 0.7rem; font-weight: 500; letter-spacing: 0.05em; text-transform: uppercase; color: var(--muted); background: var(--bg); white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
tbody tr:hover td { background: color-mix(in srgb, var(--accent) 5%, transparent); }
td.nowrap { white-space: nowrap; }
td.num { font-variant-numeric: tabular-nums; font-family: var(--font-mono); font-size: 0.82rem; white-space: nowrap; }
.pill { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }
.pill.ok { color: var(--ok); background: var(--ok-tint); }
.pill.bad { color: var(--bad); background: var(--bad-tint); }
.pill.warn { color: var(--warn); background: var(--warn-tint); }
.pill.muted { color: var(--muted); background: var(--bg); }
.bar { display: inline-block; width: 90px; height: 8px; border-radius: 4px; background: var(--bad-tint); overflow: hidden; vertical-align: middle; }
.bar span { display: block; height: 100%; background: var(--ok); }
dl.key { display: grid; grid-template-columns: 11em 1fr; gap: 8px 16px; margin: 0; font-size: 0.92rem; }
dl.key dt { font-family: var(--font-mono); font-size: 0.78rem; color: var(--muted); padding-top: 2px; }
dl.key dd { margin: 0; }
@media (max-width: 600px) { dl.key { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
<!--BODY-->
</main>
</body>
</html>
"""

if __name__ == "__main__":
    OUT.write_text(page())
    print(f"wrote {OUT}")
