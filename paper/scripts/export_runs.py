"""Every Arm 1 ride and every Arm 2 session, scored and side check, for the page and the paper.

    python3 paper/scripts/export_runs.py      # writes site/data/runs.json

Arm 1: runs/solid-arm1/<ride>/{run.json,summary.json,restart/summary.json}. Rides by Claude ran on the Mini;
GPT 6.2 Astra's ran on the laptop through the Codex CLI and are read from the laptop's runs/solid-arm1.
Cost: Claude Code's estimate at API list prices (total_cost_usd in claude_exit.json) for Claude's rides; the Codex CLI
logs tokens but no dollars, so Astra's are its logged tokens at OpenAI's list price (ASTRA below).
Arm 2: runs/arm2/solid-<setup>-<n|fable|astra>/ on the Mini: run.json, claude_exit.json and each practice
ride's attempts/attempt-NN/summary.json. Test scores are in site/data/scores.json and are not repeated here.
Not part of the frozen code; it only reads run folders.
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site/data/runs.json"

READ = r'''
import json, glob, os, sys, math
ASTRA = (8.00, 0.40, 40.00)  # USD per 1M tokens: input, cached input, output (reasoning is part of output). OpenAI's list
# price for gpt-6.2-astra, Standard tier, short context, https://developers.openai.com/api/docs/pricing, read 29 Nov 2026
def outcome(s):
    o = s.get("outcome", {})
    for k in ("reached", "hit_post", "off_bike", "timed_out", "fallen"):
        if o.get(k):
            return {"reached": "finished", "fallen": "fell"}.get(k, k)
    return "unknown"
def ride(d):
    s = json.load(open(d + "/summary.json"))
    return {"result": outcome(s), "sim_time": round(s.get("sim_time", 0), 2), "gates": s.get("gates_passed"),
            "max_lean_deg": round(math.degrees(s["max_lean"]), 1) if s.get("max_lean") is not None else None,
            "wall_min": round(s["wall_time"] / 60, 1) if s.get("wall_time") is not None else None}
mode = sys.argv[1]
out = []
if mode == "arm1":
    for d in sorted(glob.glob("runs/solid-arm1/*/")):
        d = d.rstrip("/")
        if not os.path.exists(d + "/summary.json") or not os.path.exists(d + "/run.json"):
            continue
        r = json.load(open(d + "/run.json"))
        s = json.load(open(d + "/summary.json"))
        row = {"id": os.path.basename(d), "model": r.get("model"), "effort": r.get("effort"), "fast": r.get("fast"),
               "clock": "realtime" if r.get("realtime") else "deadline" if (r.get("deadline") or 0) > 0 else "frozen",
               "deadline_s": r.get("deadline"), "restart_once": r.get("restart_once"), "announce_shove": r.get("announce_shove"),
               "shove_n": (s.get("conditions", {}).get("shove") or {}).get("force"),
               "shove_at": (s.get("conditions", {}).get("shove") or {}).get("at"), "code": r.get("code"), **ride(d)}
        if os.path.exists(d + "/calls.json"):  # every tool call of the first ride: the model's thinking time before each
            calls = json.load(open(d + "/calls.json"))
            row |= {"calls": len(calls), "steps_called": sum(c["tool"] == "step" for c in calls),
                    "first_call": calls[0]["tool"] if calls else None,
                    "think_before_first_call_s": round(calls[0]["think"], 1) if calls else None}
        if os.path.exists(d + "/restart/summary.json"):
            row["restart"] = ride(d + "/restart")
        if os.path.exists(d + "/claude_exit.json"):  # the whole session's cost; a restart is in the same session
            c = json.load(open(d + "/claude_exit.json")).get("claude") or {}
            u = c.get("usage") or {}
            if c.get("total_cost_usd") is not None:  # Claude Code's estimate at API list prices
                row["cost_usd_estimate"], row["cost_basis"] = round(c["total_cost_usd"], 2), "claude-code"
            elif r.get("model") == "gpt-6.2-astra" and "cached_input_tokens" in u:  # Codex logs tokens only: price them
                cached = u["cached_input_tokens"]
                row["cost_usd_estimate"] = round(((u["input_tokens"] - cached) * ASTRA[0] + cached * ASTRA[1] + u["output_tokens"] * ASTRA[2]) / 1e6, 2)
                row["cost_basis"] = "openai-list-price"
        out.append(row)
else:
    for d in sorted(glob.glob("runs/arm2/solid-*/")):
        d = d.rstrip("/")
        if not os.path.exists(d + "/claude_exit.json"):
            continue
        r = json.load(open(d + "/run.json")); ex = json.load(open(d + "/claude_exit.json"))
        atts = []
        for a in sorted(glob.glob(d + "/attempts/attempt-*/summary.json")):
            x = ride(os.path.dirname(a)); x["n"] = int(a.split("attempt-")[1].split("/")[0]); atts.append(x)
        out.append({"id": os.path.basename(d), "model": r.get("model"), "effort": r.get("effort"), "setup": r.get("setup"),
                    "code": r.get("code"), "ended": ex.get("ended"), "attempts_used": ex.get("attempts"),
                    "attempts_allowed": r.get("attempts"), "wall_min": round(ex["wall_time"] / 60, 1), "practice": atts})
print(json.dumps(out))
'''


def mini(mode):
    cmd = ["ssh", "mini", f"cd ~/Robotics/experiments/thinking-faster && python3 - {mode}"]
    return json.loads(subprocess.run(cmd, input=READ, capture_output=True, text=True, check=True).stdout)


def local(mode):
    r = subprocess.run(["python3", "-", mode], input=READ, capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(r.stdout)


def setup_of(ride_id):
    for s in ("free-pedal", "bolted", "free"):
        if ride_id.startswith(s + "-"):
            return s
    raise ValueError(ride_id)


if __name__ == "__main__":
    a1 = mini("arm1")
    have = {r["id"] for r in a1}
    a1 += [r for r in local("arm1") if "astra" in r["id"] and r["id"] not in have]
    for r in a1:
        r["setup"] = setup_of(r["id"])
        tail = r["id"][len(r["setup"]) + 1:]
        r["scored"] = r["model"] == "claude-opus-5-5" and r["effort"] == "max" and tail.split("-")[0] in ("frozen", "deadline", "realtime") and tail.split("-")[-1].isdigit()
    OUT.write_text(json.dumps({"arm1": a1, "arm2": mini("arm2")}, indent=1))
    print("wrote", OUT, len(a1), "Arm 1 rides")
