"""Build the paper's figures from site/data/*.json and the site's stills.

    uv run --with matplotlib python paper/scripts/figures.py     (from the project folder)

Writes vector PDFs to paper/figures/. No number is typed by hand: every value comes from
scores.json, record.json and training.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "site/data" if (ROOT / "site/data").is_dir() else ROOT / "data"  # study layout, or the public repo
VID = ROOT / "site/assets/video" if (ROOT / "site").is_dir() else ROOT / "assets/video"
OUT = ROOT / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

SCORES = json.loads((DATA / "scores.json").read_text())
REC = json.loads((DATA / "record.json").read_text())
TRAIN = json.loads((DATA / "training.json").read_text())

CLAUDE, PPO, NOFIN, INK, MUTED, GRID = "#4b3fd6", "#8a8a99", "#e9e9ef", "#2e2e38", "#6b6b78", "#d8d8e0"
SETUPS = ["bolted", "free", "free-pedal"]
SETUP_NAME = {"bolted": "Bolted e-bike", "free": "Free e-bike", "free-pedal": "Free pedaling"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# ---------- data (same rules as site/build.py) ----------

def who(run):
    if run.startswith("arm3-"):
        return "ppo"
    if run.endswith("astra") or run.endswith("fable"):
        return "side"
    return "claude"


ROWS = []
for r in SCORES:
    ROWS.append({**r, "who": who(r["run"]),
                 "in": sum(x["finished"] for x in r["rides"] if x["inside"]),
                 "out": sum(x["finished"] for x in r["rides"] if not x["inside"])})


def rows(setup, w):
    return sorted([r for r in ROWS if r["setup"] == setup and r["who"] == w],
                  key=lambda r: (r["run"].endswith("reference"), r["run"]))


def hinted(r):
    return r["run"].endswith("-reference")


INSIDE = {r["ride"]: r["inside"] for r in SCORES[0]["rides"]}
# scores.json order interleaves inside and beyond rides; the grid groups them (stable sort keeps scores.json order within each group)
RIDE_ORDER = sorted((r["ride"] for r in SCORES[0]["rides"]), key=lambda k: not INSIDE[k])
N_IN = sum(INSIDE[k] for k in RIDE_ORDER)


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


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------- 1. Arm 1 grid ----------

def fig_arm1():
    """Every first-attempt Arm 1 ride: three scored Opus rides per cell, then the side checks (site/data/runs.json)."""
    R = {r["id"]: r for r in json.loads((DATA / "runs.json").read_text())["arm1"]}
    HUE = {"opus": CLAUDE, "opus-low": "#a59ce9", "fable": "#d9822b", "astra": "#2a9d8f"}
    CLK = (("frozen", "Time frozen", [("fable-frozen", "fable"), ("astra-frozen", "astra")]),
           ("deadline", "3 s per step", [("opus-low-deadline", "opus-low"), ("astra-fast-deadline", "astra")]),
           ("realtime", "Real time", []))
    fig, ax = plt.subplots(figsize=(6.5, 2.35))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    cw, dx = 1.75, 0.27
    ax.set_xlim(-1.45, 3 * cw + 0.05)
    ax.set_ylim(3.75, -1.05)
    ax.axis("off")
    for j, st in enumerate(SETUPS):
        x0 = j * cw + 0.12
        ax.text(x0 + 2.5 * dx + 0.06, -0.78, SETUP_NAME[st], ha="center", va="center", fontweight="bold", fontsize=8.5)
        ax.text(x0 + dx, -0.42, "Opus 5.5, scored", ha="center", va="center", fontsize=6.3, color=MUTED)
        ax.text(x0 + 3.5 * dx + 0.12, -0.42, "side checks", ha="center", va="center", fontsize=6.3, color=MUTED)
    for i, (clk, name, sides) in enumerate(CLK):
        ax.text(-1.4, i, name, ha="left", va="center", fontsize=8.5)
        for j, st in enumerate(SETUPS):
            x0 = j * cw + 0.12
            dots = [(R[f"{st}-{clk}-{n}"], "opus") for n in (1, 2, 3)] + [(R[f"{st}-{suf}"], h) for suf, h in sides]
            for k, (r, h) in enumerate(dots):
                x = x0 + k * dx + (0.12 if k >= 3 else 0)
                ok, rs = r["result"] == "finished", r.get("restart")
                ax.plot(x, i, "o", ms=8.5, mfc=HUE[h] if ok else "white", mec=HUE[h], mew=1.1)
                if rs and rs["result"] == "finished":
                    ax.plot(x, i, "o", ms=3.4, mfc=HUE[h], mec=HUE[h])
        if i:
            ax.plot([-1.4, 3 * cw], [i - 0.5] * 2, color=GRID, lw=0.5)
    x = -1.4
    for h, lab in (("opus", "Opus 5.5, scored"), ("opus-low", "Opus 5.5, low effort"), ("fable", "Fable 5.2"), ("astra", "GPT 6.2 Astra")):
        ax.plot(x + 0.06, 2.95, "o", ms=6, mfc=HUE[h], mec=HUE[h])
        ax.text(x + 0.17, 2.95, lab, va="center", fontsize=7, color=INK)
        x += 0.32 + 0.085 * len(lab)
    ax.text(-1.4, 3.45, "Filled: finished.  Ring: did not finish.  Dot inside a ring: finished on its restart.", va="center", fontsize=7, color=MUTED)
    save(fig, "arm1-grid.pdf")


# ---------- 2. Task ----------

GATES = [(10, +2.5), (20, -2.5), (30, +2.5)]  # left = +y
CROPS = {"bolted": (0, 640, 20, 510), "free": (0, 640, 20, 510), "free-pedal": (0, 640, 20, 510)}


def fig_task():
    fig = plt.figure(figsize=(6.5, 3.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.5], left=0.02, right=0.98, top=0.985, bottom=0.04,
                          hspace=0.12, wspace=0.04)
    ax = fig.add_subplot(gs[0, :])
    ax.set_aspect("equal")
    ax.set_xlim(-4.5, 45)
    ax.set_ylim(-4.6, 5.0)
    ax.axis("off")
    ax.text(-4.5, 4.7, "(a)", fontweight="bold", va="center", ha="left", fontsize=9)
    ax.axhline(0, color=GRID, lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax.plot([0, 0], [-1.2, 1.2], color=INK, lw=1.0)
    ax.text(0, -1.8, "Start", ha="center", va="top", fontsize=7.5, color=MUTED)
    for n, (x, c) in enumerate(GATES, 1):
        ax.plot([x, x], [c - 1.5, c + 1.5], color="#4b3fd6", lw=0.6, alpha=0.35, zorder=1)
        ax.plot([x, x], [c - 1.5, c + 1.5], "o", color=INK, ms=4, zorder=3)
        ax.text(x + 0.9, c, f"Gate {n}", ha="left", va="center", fontsize=8)
    ax.plot([40, 40], [-2.5, 2.5], color=INK, lw=2.2, solid_capstyle="butt")
    ax.plot([40, 40], [-2.5, 2.5], color="white", lw=2.2, ls=(0, (1.2, 1.2)))
    ax.text(40, 3.0, "Finish", ha="center", va="center", fontsize=8)
    ax.annotate("", xy=(5.8, 0.0), xytext=(1.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=CLAUDE, lw=1.2, mutation_scale=9))
    ax.text(3.4, 0.55, "travel", ha="center", va="bottom", fontsize=7.5, color=CLAUDE)
    ax.plot([-3.5, 6.5], [-3.9, -3.9], color=INK, lw=1.2)  # 10 m scale bar
    for xx in (-3.5, 6.5):
        ax.plot([xx, xx], [-3.7, -4.1], color=INK, lw=1.0)
    ax.text(1.5, -3.55, "10 m", ha="center", va="bottom", fontsize=7.5)

    for k, (st, tag) in enumerate(zip(SETUPS, "bcd")):
        a = fig.add_subplot(gs[1, k])
        img = mpimg.imread(VID.parent / "img" / f"setup-{st}.png")  # side-on renders, paper/scripts/render_setups.py
        h, w = img.shape[:2]
        y0, x0 = int(0.06 * h), int(0.08 * w)
        a.imshow(img[y0:h, x0:int(0.92 * w)], aspect="equal")
        marks = json.loads((DATA / "setup-marks.json").read_text())[st]  # callouts, from render_setups.py
        sx, sy = w / marks["size"][0], h / marks["size"][1]
        for c in marks["callouts"]:
            ax_, ay_ = c["at"][0] * sx - x0, c["at"][1] * sy - y0
            bx, by = c["box"][0] * sx - x0, c["box"][1] * sy - y0
            right = ax_ < bx
            a.annotate("\n".join(c["lines"]), xy=(ax_, ay_), xytext=(max(bx, 4), by + 30 * sy), fontsize=4.6, color=INK,
                       ha="left", va="center", annotation_clip=False,
                       bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e1defa", lw=0.4, alpha=0.93),
                       arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, linestyle=(0, (2, 2)), shrinkA=0, shrinkB=1.5))
        a.axis("off")
        a.text(0.0, -0.02, f"({tag}) {SETUP_NAME[st]}", transform=a.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold")
    save(fig, "task.pdf")


# ---------- 3. Scores ----------

def fig_scores():
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.80, bottom=0.14, wspace=0.08)
    for ax, st in zip(axes, SETUPS):
        for g, key in enumerate(("in", "out")):
            for side, dx, mk, col in (("fable", -0.06, "^", "#d9822b"), ("astra", 0.06, "s", "#2a9d8f")):  # one session each
                r = next(c for c in SCORES if c["run"] == f"solid-{st}-{side}")
                v = sum(x["finished"] for x in r["rides"] if x["inside"] == (key == "in"))
                ax.plot(g + dx, v, mk, ms=5.2, mfc=col, mec="white", mew=0.5, zorder=3)
            for w, base, col in (("claude", g - 0.27, CLAUDE), ("ppo", g + 0.27, PPO)):
                rs = rows(st, w)
                vals = {}
                for r in rs:
                    vals.setdefault(r[key], []).append(r)
                for v, grp in vals.items():
                    for m, r in enumerate(grp):
                        x = base + (m - (len(grp) - 1) / 2) * 0.12
                        if hinted(r):
                            ax.plot(x, v, "D", ms=5.2, mfc="white", mec=PPO, mew=1.3, zorder=3)
                        else:
                            ax.plot(x, v, "o", ms=5.6, mfc=col, mec="white", mew=0.5, zorder=3)
        ax.set_xlim(-0.65, 1.65)
        ax.set_ylim(-0.6, 14.6)
        ax.set_xticks([0, 1], ["Inside", "Beyond"])
        ax.set_yticks([0, 7, 14])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean(ax)
        ax.tick_params(length=2.5, labelsize=8)
        ax.set_title(SETUP_NAME[st], fontsize=8.5, fontweight="bold", pad=4)
    axes[0].set_ylabel("Test rides finished (of 14)")
    h = [Line2D([], [], marker="o", ls="", ms=5.6, mfc=CLAUDE, mec="white", label="Claude Opus 5.5 (per session)"),
         Line2D([], [], marker="o", ls="", ms=5.6, mfc=PPO, mec="white", label="PPO (per seed)"),
         Line2D([], [], marker="D", ls="", ms=5.2, mfc="white", mec=PPO, mew=1.3, label="PPO seed 1, hinted"),
         Line2D([], [], marker="^", ls="", ms=5.2, mfc="#d9822b", mec="white", label="Fable 5.2 (side check)"),
         Line2D([], [], marker="s", ls="", ms=5.2, mfc="#2a9d8f", mec="white", label="GPT 6.2 Astra (side check)")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.0), handletextpad=0.1, columnspacing=1.0, fontsize=6.8)
    save(fig, "scores.pdf")


# ---------- 4. Ride grid ----------

def controller_labels(setup):
    rs = rows(setup, "claude") + rows(setup, "ppo")
    labs, n = [], {"claude": 0, "ppo": 0}
    for r in rs:
        if hinted(r):
            labs.append("PPO seed 1, hinted")
            continue
        n[r["who"]] += 1
        labs.append(("Claude session " if r["who"] == "claude" else "PPO seed ") + str(n[r["who"]]))
    return rs, labs


def fig_ride_grid():
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.5), gridspec_kw={"hspace": 0.4})
    fig.subplots_adjust(left=0.16, right=0.99, top=0.92, bottom=0.27)
    nc = len(RIDE_ORDER)
    for pi, (ax, st) in enumerate(zip(axes, SETUPS)):
        rs, labs = controller_labels(st)
        for i, r in enumerate(rs):
            res = {x["ride"]: x for x in r["rides"]}
            col = CLAUDE if r["who"] == "claude" else PPO
            for k, ride in enumerate(RIDE_ORDER):
                ok = res[ride]["finished"]
                ax.add_patch(Rectangle((k + 0.06, i + 0.06), 0.88, 0.88, fc=col if ok else NOFIN, ec="none"))
        ax.set_xlim(0, nc)
        ax.set_ylim(len(rs), 0)
        ax.set_yticks([i + 0.5 for i in range(len(rs))], labs)
        ax.axvline(N_IN, color=INK, lw=0.9, ymin=-0.02, ymax=1.02, clip_on=False)
        ax.axhline(3, color=INK, lw=0.4, alpha=0.0)
        ax.tick_params(length=0, labelsize=7.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(SETUP_NAME[st], loc="left", fontsize=8.5, fontweight="bold", pad=3, x=-0.16)
        if pi == 0:
            ax.text(N_IN / 2, -1.55, "Inside the practice range", ha="center", va="center", fontsize=8, color=INK)
            ax.text(N_IN + (nc - N_IN) / 2, -1.55, "Beyond it", ha="center", va="center", fontsize=8, color=INK)
        if pi == 2:
            ax.set_xticks([k + 0.5 for k in range(nc)])
            ax.set_xticklabels([ride_label(r) for r in RIDE_ORDER], rotation=60, ha="right", rotation_mode="anchor", fontsize=6.8)
            ax.xaxis.set_ticks_position("bottom")
            ax.tick_params(axis="x", length=0, pad=2)
        else:
            ax.set_xticks([])
    h = [Rectangle((0, 0), 1, 1, fc=CLAUDE), Rectangle((0, 0), 1, 1, fc=PPO), Rectangle((0, 0), 1, 1, fc=NOFIN)]
    fig.legend(h, ["Finished (Claude)", "Finished (PPO)", "Did not finish"], loc="lower right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 0.0), fontsize=7.5, handlelength=1.2, handleheight=1.0)
    save(fig, "ride-grid.pdf")


# ---------- 5. Training ----------

def fig_training():
    """Code as policy's practice and PPO's training on one log axis of decisions ridden."""
    arm2 = json.loads((DATA / "runs.json").read_text())["arm2"]
    panels = [("bolted", ["solid-bolted-s1", "solid-bolted-s2", "solid-bolted-s3"]),
              ("free", ["solid-free-s1", "solid-free-s2", "solid-free-s3"]),
              ("free-pedal", ["solid-free-pedal-s1", "solid-free-pedal-s2", "solid-free-pedal-s1-reference"])]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.80, bottom=0.25, wspace=0.30)
    cols = ["#3a3a4a", "#8a8a99", "#b6b6c4"]
    for ax, (st, runs) in zip(axes, panels):
        for i, rn in enumerate(runs):
            pts = [(x * 1e6, y) for x, y in TRAIN[rn] if x > 0]
            hint = rn.endswith("reference")
            ax.plot([x for x, _ in pts], [y for _, y in pts], color="#3a3a4a" if hint else cols[i], lw=1.2, ls=(0, (4, 2)) if hint else "-")
        inside = lambda run: sum(x["finished"] for c in SCORES if c["run"] == run for x in c["rides"] if x["inside"])
        for k, rn in enumerate(runs):  # each policy's test score at the end of its budget
            ax.plot(min(TRAIN[rn][-1][0], 100) * 1e6, 100 * inside("arm3-" + rn) / 14, "o", ms=5, mfc=cols[k], mec="white", mew=0.8, zorder=4)
        for sess in sorted((r for r in arm2 if r["setup"] == st), key=lambda r: r["id"]):
            cum = sum(round(a["sim_time"] * 20) for a in sess["practice"])
            col = {"fable": "#d9822b", "astra": "#2a9d8f"}.get(sess["id"].rsplit("-", 1)[1], CLAUDE)
            ax.plot(cum, 100 * inside(sess["id"]) / 14, "o", ms=5, mfc=col, mec="white", mew=0.8, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(1e3, 1.2e8)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_xticks([1e3, 1e5, 1e7], ["1k", "100k", "10M"])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean(ax)
        ax.tick_params(length=2.5)
        ax.set_title(SETUP_NAME[st], fontsize=8.5, fontweight="bold", pad=3)
    h = [Line2D([], [], marker="o", ls="", ms=5, mfc=CLAUDE, mec="white", label="Code as policy: test score"),
         Line2D([], [], marker="o", ls="", ms=5, mfc=cols[1], mec="white", label="PPO: test score"),
         Line2D([], [], color=cols[1], lw=1.2, label="PPO training (last 5,000 rides)"),
         Line2D([], [], color="#3a3a4a", lw=1.2, ls=(0, (4, 2)), label="hinted seed")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.54, 1.0), handlelength=1.8, columnspacing=1.2, fontsize=7)
    axes[0].set_ylabel("Share of rides\nfinished")
    fig.text(0.54, 0.0, "Decisions ridden (log scale)", ha="center", va="bottom", fontsize=8)
    save(fig, "training.pdf")


# ---------- 6. Cranks ----------

def fig_cranks():
    cr = REC["cranks"]["runs"]
    spec = [("Claude session 1", "solid-free-pedal-1", CLAUDE), ("Claude session 2", "solid-free-pedal-2", CLAUDE),
            ("Claude session 3", "solid-free-pedal-3", CLAUDE), ("PPO seed 1", "arm3-solid-free-pedal-s1", PPO),
            ("PPO seed 2", "arm3-solid-free-pedal-s2", PPO), ("PPO seed 1, hinted", "arm3-solid-free-pedal-s1-reference", PPO)]
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    fig.subplots_adjust(left=0.19, right=0.985, top=0.90, bottom=0.17)
    vmax = max(max(cr[r]["fwd"], cr[r]["back"]) for _, r, _ in spec)
    lim = (int(vmax) + 2)
    for i, (lab, run, col) in enumerate(spec):
        f, b = cr[run]["fwd"], cr[run]["back"]
        ax.barh(i, f, height=0.62, color=col)
        ax.barh(i, -b, height=0.62, color=col, alpha=0.5)
        ax.text(f + 0.15, i, f"{f:.1f}", va="center", ha="left", fontsize=7.5)
        ax.text(-b - 0.15, i, f"{b:.1f}", va="center", ha="right", fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(spec)), [s[0] for s in spec])
    ax.set_ylim(len(spec) - 0.4, -0.6)
    ax.set_xlim(-lim, lim)
    ticks = list(range(-(lim // 2) * 2, (lim // 2) * 2 + 1, 2))
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks])
    ax.set_xlabel("Crank turns on the plain ride")
    ax.text(0.5 - 0.01, 1.03, "backward turns", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.text(0.5 + 0.01, 1.03, "forward turns", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    ax.tick_params(length=2.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "cranks.pdf")


# ---------- 7. Free e-bike paths ----------

def fig_paths_free():
    d = json.loads((DATA / "paths-free.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.19)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.axhline(0, color=GRID, lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax.plot([0, 0], [-1.2, 1.2], color=INK, lw=1.0)
    ax.text(0, -1.8, "Start", ha="center", va="top", fontsize=7.5, color=MUTED)
    for g, (lo, hi) in d["gate_posts_y"].items():
        x = 10 * int(g)
        ax.plot([x, x], [lo, hi], color=MUTED, lw=0.6, alpha=0.5, zorder=1)
        ax.plot([x, x], [lo, hi], "o", color=INK, ms=3.5, zorder=3)
        ax.text(x, hi + 0.5 if lo > 0 else lo - 0.5, f"Gate {g}", ha="center", va="bottom" if lo > 0 else "top", fontsize=7.5)
    ax.plot([40, 40], [-2.5, 2.5], color=INK, lw=2.2, solid_capstyle="butt")
    ax.plot([40, 40], [-2.5, 2.5], color="white", lw=2.2, ls=(0, (1.2, 1.2)))
    ax.text(40, 3.0, "Finish", ha="center", va="center", fontsize=7.5)
    ax.plot([-3.5, 6.5], [-7.2, -7.2], color=INK, lw=1.2)
    for xx in (-3.5, 6.5):
        ax.plot([xx, xx], [-7.0, -7.4], color=INK, lw=1.0)
    ax.text(1.5, -6.9, "10 m", ha="center", va="bottom", fontsize=7.5)
    spec = [("solid-free-1", "Claude, session 1", CLAUDE, "-", 1.4, 1.0),
            ("arm3-solid-free-s2", "PPO seed 2", "#3a3a4a", "-", 1.2, 0.9),
            ("arm3-solid-free-s1", "PPO seed 1", "#8a8a99", "-", 0.6, 0.6),
            ("arm3-solid-free-s3", "PPO seed 3", "#b0a090", "-", 0.6, 0.6)]
    spec[3] = ("arm3-solid-free-s3", "PPO seed 3", "#a9a9b8", (0, (3, 1.5)), 0.6, 0.7)
    handles = []
    for run, lab, col, ls, lw, al in spec:
        r = d["runs"][run]
        ax.plot(r["x"], r["y"], color=col, ls=ls, lw=lw, alpha=al, zorder=4)
        e = r["end"]
        kw = dict(color=col, ms=6, zorder=5, ls="")
        if e.get("reached"):
            ax.plot(r["x"][-1], r["y"][-1], "o", mfc=col, mec="white", mew=0.5, **{k: v for k, v in kw.items() if k != "color"}, )
        elif e.get("timed_out"):
            ax.plot(r["x"][-1], r["y"][-1], "o", mfc="white", mec=col, mew=1.2, **{k: v for k, v in kw.items() if k != "color"})
        else:
            ax.plot(r["x"][-1], r["y"][-1], "x", mew=1.5, **kw)
        handles.append(Line2D([], [], color=col, ls=ls, lw=1.3, label=lab))
    handles += [Line2D([], [], marker="o", ls="", mfc="#555", mec="white", ms=5.5, label="reached the finish"),
                Line2D([], [], marker="o", ls="", mfc="white", mec="#555", mew=1.2, ms=5.5, label="timed out"),
                Line2D([], [], marker="x", ls="", color="#555", mew=1.5, ms=5.5, label="fell")]
    ax.set_xlim(-4.5, 45)
    ax.set_ylim(-8.2, 5.6)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=7.5, columnspacing=1.5)
    save(fig, "paths-free.pdf")


# ---------- 8. Scoreboard ----------

def share_colour(t):
    stops = [(0.0, (240, 249, 232)), (0.25, (186, 228, 188)), (0.5, (123, 204, 196)), (0.75, (67, 162, 202)), (1.0, (8, 88, 158))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            f = (t - a) / (b - a)
            return tuple((x + (y - x) * f) / 255 for x, y in zip(ca, cb))
    return tuple(x / 255 for x in stops[-1][1])


def fig_scoreboard():
    """Every rider on every setup: the plain ride (direct control: first attempt or the one restart), and the 28 test
    rides inside and beyond the practice range for code as policy and PPO. Same grid as the project page."""
    R = {r["id"]: r for r in json.loads((DATA / "runs.json").read_text())["arm1"]}
    S = {c["run"]: c for c in SCORES}

    def a1(ids, c):
        if c != "plain":
            return None
        rs = [R[i] for i in ids]
        rst = lambda r: r["result"] != "finished" and (r.get("restart") or {}).get("result") == "finished"
        return sum(r["result"] == "finished" or rst(r) for r in rs), len(rs), any(rst(r) for r in rs)

    def a23(runs, c):
        cs = [S[r] for r in runs]
        if c == "plain":
            return sum(next(x for x in k["rides"] if x["ride"] == "plain")["finished"] for k in cs), len(cs), False
        return sum(x["finished"] for k in cs for x in k["rides"] if x["inside"] == (c == "in")), 14 * len(cs), False
    RW = [("Direct control", "Opus 5.5, time frozen", True, lambda st, c: a1([f"{st}-frozen-{n}" for n in (1, 2, 3)], c)),
          ("", "Opus 5.5, 3 s per step", True, lambda st, c: a1([f"{st}-deadline-{n}" for n in (1, 2, 3)], c)),
          ("", "Opus 5.5, real time", True, lambda st, c: a1([f"{st}-realtime-{n}" for n in (1, 2, 3)], c)),
          ("", "Fable 5.2, time frozen", False, lambda st, c: a1([f"{st}-fable-frozen"], c)),
          ("", "GPT 6.2 Astra, time frozen", False, lambda st, c: a1([f"{st}-astra-frozen"], c)),
          ("Code as policy", "Opus 5.5", True, lambda st, c: a23([f"solid-{st}-{n}" for n in (1, 2, 3)], c)),
          ("", "Fable 5.2", False, lambda st, c: a23([f"solid-{st}-fable"], c)),
          ("", "GPT 6.2 Astra", False, lambda st, c: a23([f"solid-{st}-astra"], c)),
          ("PPO", "three seeds", True, lambda st, c: a23([r["run"] for r in rows(st, "ppo")], c))]
    COLS = [("plain", "Plain"), ("in", "Inside"), ("out", "Beyond")]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    fig.subplots_adjust(left=0.30, right=0.995, top=0.86, bottom=0.12)
    ax.set_xlim(0, 9); ax.set_ylim(len(RW), 0); ax.axis("off")
    for j, st in enumerate(SETUPS):
        ax.text(j * 3 + 1.5, -0.95, SETUP_NAME[st], ha="center", va="center", fontsize=8.2, fontweight="bold")
        for k, (_, cl) in enumerate(COLS):
            ax.text(j * 3 + k + 0.5, -0.38, cl, ha="center", va="center", fontsize=6.8, color=MUTED)
    for i, (grp, lab, scored, fn) in enumerate(RW):
        ax.text(-0.12, i + 0.5, lab + ("" if scored else " (side check)"), ha="right", va="center", fontsize=7,
                color=INK if scored else MUTED, fontweight="bold" if scored else "normal", transform=ax.transData)
        if grp:
            ax.text(-3.55, i + 0.5, grp, ha="left", va="center", fontsize=6.6, color=CLAUDE, transform=ax.transData)
            if i:
                ax.plot([-3.6, 9], [i, i], color=GRID, lw=0.6, clip_on=False)
        for j, st in enumerate(SETUPS):
            for k, (c, _) in enumerate(COLS):
                v = fn(st, c)
                x = j * 3 + k
                if v is None:
                    ax.text(x + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=7, color="#c4c4cf")
                    continue
                got, n, rst = v
                share = got / n
                ax.add_patch(plt.Rectangle((x + 0.05, i + 0.08), 0.9, 0.84, color=share_colour(share), lw=0))
                ax.text(x + 0.5, i + 0.5, f"{got}/{n}" + ("*" if rst else ""), ha="center", va="center", fontsize=6.6,
                        fontweight="bold", color="white" if share > 0.6 else INK)
    fig.text(0.30, 0.04, "Shading: share finished, from 0% (pale) to 100% (deep blue).   * finished on its one restart, after a fall.   "
             "– not ridden.", fontsize=6.4, color=MUTED)
    save(fig, "scoreboard.pdf")


if __name__ == "__main__":
    fig_arm1()
    fig_task()
    fig_scores()
    fig_ride_grid()
    fig_training()
    fig_cranks()
    fig_paths_free()
    fig_scoreboard()
    for p in sorted(OUT.glob("*.pdf")):
        print(p)
