"""What each rider cost: Arm 2 sessions and Arm 3 training runs. Writes site/data/cost.json.

    python3 paper/scripts/export_cost.py

Arm 2 (on the Mini, read over ssh): wall time and practice rides from each session's claude_exit.json,
and token use and Claude Code's cost estimate from the `result` record that ends the session's
transcript.jsonl. That record is the session total. The per-message `usage` fields in the transcript
are snapshots taken when a streamed reply starts, so their output tokens undercount and are not used.
total_cost_usd is Claude Code's estimate at API list prices; the sessions ran on a subscription, so
it is a measure of size, not a bill. Astra's sessions (Codex CLI) report tokens but no dollars, so their
estimate is those tokens at OpenAI's list price (ASTRA below).

Arm 3 (laptop archive of the cloud machine): each run's start and end from runs/arm3-vm-archive/arm3/
queue.log. The machine (GCP n2-standard-64, 64 vCPUs) ran two trainings at once, so each run is charged
the machine's list rate divided by the number of runs live at that moment. Work lost when the login
session was killed on 26 Nov is kept apart.
Not part of the frozen code.
"""

import json
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site/data/cost.json"
RATE = 3.11  # USD per hour, GCP list price for n2-standard-64 on demand
VCPUS = 64
BUDGET = {"bolted": 12, "free": 50, "free-pedal": 100}  # millions of decisions
ASTRA = (8.00, 0.40, 40.00)  # USD per 1M tokens: input, cached input, output. OpenAI list price for gpt-6.2-astra,
# Standard tier, short context, https://developers.openai.com/api/docs/pricing, read 29 Nov 2026


def price_astra(rows):
    for r in rows:
        if r["model"] == "gpt-6.2-astra" and r["cost_usd_estimate"] is None:
            r["cost_usd_estimate"] = (r["input_tokens"] * ASTRA[0] + r["cache_read_tokens"] * ASTRA[1] + r["output_tokens"] * ASTRA[2]) / 1e6
            r["cost_basis"] = "openai-list-price"
        elif r["cost_usd_estimate"] is not None:
            r["cost_basis"] = "claude-code"
    return rows

REMOTE = r'''
import json, glob, os
out = []
for s in sorted(glob.glob("runs/arm2/solid-*")):
    if not os.path.isdir(s):
        continue
    run = json.load(open(s + "/run.json"))
    ex = json.load(open(s + "/claude_exit.json"))
    res = None
    if os.path.exists(s + "/transcript.jsonl"):
        for line in open(s + "/transcript.jsonl"):
            if '"type":"result"' in line.replace(" ", ""):
                d = json.loads(line)
                if d.get("type") == "result":
                    res = d
    src = res if res is not None else (ex.get("claude") or {})
    u = src.get("usage") or {}
    out.append({
        "run": os.path.basename(s), "model": run.get("model"), "effort": run.get("effort"), "setup": run.get("setup"),
        "ended": ex.get("ended"), "practice_rides": ex.get("attempts"), "wall_min": round(ex["wall_time"] / 60, 1),
        "usage_from": "transcript result record" if res is not None else "claude_exit.json",
        # Codex (Astra) counts cached input inside input_tokens and reasoning inside output_tokens; Claude Code does not
        "input_tokens": (u.get("input_tokens", 0) or 0) - (u.get("cached_input_tokens", 0) or 0),
        "cache_write_tokens": u.get("cache_creation_input_tokens", 0) or 0,
        "cache_read_tokens": u.get("cache_read_input_tokens", u.get("cached_input_tokens", 0)) or 0,
        "output_tokens": u.get("output_tokens", 0) or 0,
        "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", u.get("reasoning_output_tokens")),
        "turns": src.get("num_turns"),
        "cost_usd_estimate": src.get("total_cost_usd"),
    })
print(json.dumps(out))
'''


def arm2():
    cmd = ["ssh", "mini", "cd ~/Robotics/experiments/thinking-faster && python3 -"]
    return json.loads(subprocess.run(cmd, input=REMOTE, capture_output=True, text=True, check=True).stdout)


def arm3():
    t = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    spans, live, lost = defaultdict(list), {}, []
    for line in (ROOT / "runs/arm3-vm-archive/arm3/queue.log").read_text().splitlines():
        w = line.split()
        when, verb, name = t(w[0] + " " + w[1]), w[2], (w[3] if len(w) > 3 else "")
        if verb == "start":
            if name in live:
                continue
            if spans[name] and spans[name][-1][2] == "killed":  # restarted from zero: the killed work is lost
                lost.append((name, *spans.pop(name)[0][:2]))
            live[name] = when
        elif verb == "end":
            spans[name].append((live.pop(name), when, "done"))
        elif verb == "resume":  # "resume NAME from latest (session killed DATE TIME)"
            killed = t(line.split("session killed ")[1].rstrip(")"))
            for n in list(live):
                spans[n].append((live.pop(n), killed, "killed"))
            live[name] = when
    allspans = [(n, a, b) for n, v in spans.items() for a, b, _ in v] + [(n + " (lost)", a, b) for n, a, b in lost]
    edges = sorted({x for _, a, b in allspans for x in (a, b)})
    share = defaultdict(float)
    for a, b in zip(edges, edges[1:]):
        on = [n for n, x, y in allspans if x <= a and b <= y]
        for n in on:
            share[n] += (b - a).total_seconds() / 3600 / len(on)
    runs = []
    for n, v in sorted(spans.items()):
        setup = n.removeprefix("solid-").rsplit("-s", 1)[0]
        wall = sum((b - a).total_seconds() for a, b, _ in v) / 3600
        rides = fin = 0  # every training ride, from the run's monitor logs (one per part when resumed)
        for part in sorted((ROOT / "runs/arm3-vm-archive/arm3" / n).glob("part-*.monitor.csv")):
            for line in part.read_text().splitlines()[2:]:
                rides += 1
                fin += line.split(",")[4] == "True"
        runs.append({"run": n, "setup": setup, "decisions_m": BUDGET[setup], "wall_h": round(wall, 4),
                     "training_rides": rides, "training_rides_finished": fin,
                     "machine_h": round(share[n], 4), "vcpu_h": round(share[n] * VCPUS), "cost_usd": round(share[n] * RATE, 2),
                     "resumed": len(v) > 1})
    lost_rows = [{"run": n, "wall_h": round((b - a).total_seconds() / 3600, 2), "machine_h": round(share[n + " (lost)"], 2),
                  "cost_usd": round(share[n + " (lost)"] * RATE, 2)} for n, a, b in lost]
    return {"machine": "GCP n2-standard-64 (64 vCPUs), two trainings at once", "rate_usd_per_h": RATE,
            "first_start": edges[0].isoformat(), "last_end": edges[-1].isoformat(), "runs": runs, "lost": lost_rows}


if __name__ == "__main__":
    OUT.write_text(json.dumps({"as_of": datetime.now().strftime("%d %B %Y"), "arm2": price_astra(arm2()), "arm3": arm3(),
                               "astra_price_usd_per_m": {"input": ASTRA[0], "cached_input": ASTRA[1], "output": ASTRA[2],
                                                         "source": "https://developers.openai.com/api/docs/pricing", "tier": "Standard, short context"}}, indent=1))
    print("wrote", OUT)
