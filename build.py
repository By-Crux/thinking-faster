"""Build the Thinking Faster project pages from the scored data.

    python3 site/build.py

Reads site/data/scores.json (every scored controller's 28 test rides, exported from
runs/arm2-eval/*/results.json) and site/data/record.json (Arm 1 rides, run identities,
training state and everything that is not a per-ride score). Writes site/index.html (page_index.py),
site/videos.html (videos_page.py), site/appendix.html (appendix_page.py), site/data/results.csv and site/data/results.json.
Numbers on the pages come from those files; nothing is typed into the HTML by hand.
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
c_in = {s: total(s, "opus", "in")[0] for s in SETUPS}
c_out = {s: total(s, "opus", "out")[0] for s in SETUPS}
p_in = {s: total(s, "ppo", "in") for s in SETUPS}
p_out = {s: total(s, "ppo", "out") for s in SETUPS}
P = REC["pedal_ladder"]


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
    import appendix_page; (HERE / "appendix.html").write_text(appendix_page.render(globals()))
    downloads()
    print("built", HERE)
