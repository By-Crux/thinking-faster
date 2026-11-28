"""Forward and backward crank turns on the plain test ride, for every free pedaling controller.

Run on the Mini from the project folder:  python3 crank_turns.py runs/arm2-eval
Prints JSON: {run: {"fwd": turns, "back": turns, "share": (fwd - back) / (fwd + back), "reached": bool,
"share_all_rides": [lowest, highest] share over all 28 test rides}}. Turns to 4 decimals.
The ladder counts a controller as pedaling if it reaches the finish and share >= 0.5.
Not part of the frozen code; it only reads ride logs.
"""
import glob
import json
import math
import os
import sys

out = {}
for run in sorted(glob.glob(os.path.join(sys.argv[1], "*free-pedal*"))):
    found = glob.glob(os.path.join(run, "*", "plain", "states.jsonl"))  # final/ for policies, submitted/ for sessions
    if len(found) != 1:
        continue
    d = os.path.dirname(found[0])
    prev, f, b = None, 0.0, 0.0
    for line in open(os.path.join(d, "states.jsonl")):
        a = json.loads(line).get("crank_angle")
        if a is None:
            continue
        if prev is not None:
            dlt = (a - prev + math.pi) % (2 * math.pi) - math.pi
            f, b = (f + dlt, b) if dlt > 0 else (f, b - dlt)
        prev = a
    f, b = f / (2 * math.pi), b / (2 * math.pi)
    reached = bool(json.load(open(os.path.join(d, "summary.json"))).get("outcome", {}).get("reached"))
    shares = []
    for st in glob.glob(os.path.join(run, "*", "*", "states.jsonl")):
        p2, f2, b2 = None, 0.0, 0.0
        for line in open(st):
            a2 = json.loads(line).get("crank_angle")
            if a2 is None:
                continue
            if p2 is not None:
                q = (a2 - p2 + math.pi) % (2 * math.pi) - math.pi
                f2, b2 = (f2 + q, b2) if q > 0 else (f2, b2 - q)
            p2 = a2
        if f2 + b2:
            shares.append((f2 - b2) / (f2 + b2))
    out[os.path.basename(run)] = {"fwd": round(f, 4), "back": round(b, 4), "share": round((f - b) / (f + b), 3) if f + b else 0.0, "reached": reached,
                                  "share_all_rides": [round(min(shares), 3), round(max(shares), 3)], "rides": len(shares)}
print(json.dumps(out, indent=1))
