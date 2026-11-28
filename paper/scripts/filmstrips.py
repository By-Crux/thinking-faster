"""Film-strip figures for the paper: frames of the scored ride videos at given ride times, in rows.

    uv run --with matplotlib --with pillow python paper/scripts/filmstrips.py [<folder of unlabelled Fable clips>]

Two strips: the clock (the same model frozen and in real time) and Fable's first ride against its restart.

The videos are the project page's clips (site/assets/video), re-simulated from the ride logs. A clip's time runs
0.5 s ahead of the ride's (checked against the on-screen telemetry), so a frame at ride time t is taken at t + 0.5.
A time past a clip's end shows its last frame, which holds the end of the ride. Writes paper/figures/strip-*.pdf.
Not part of the frozen code.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VID = ROOT / "site/assets/video"
OUT = ROOT / "paper/figures"
LEAD = 0.5
RIDER = (215, 70, 645, 470)   # the rider in the 960x540 chase view: left, top, right, bottom
CRANKS = (640, 33, 958, 58)   # the telemetry line with the crank angle and cadence
INK, MUTED = "#2e2e38", "#6b6b78"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5})


def duration(clip):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def frame(clip, t, tmp):
    at = min(t + LEAD, duration(clip) - 0.06)
    path = Path(tmp) / f"{clip.stem}-{t:.2f}.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{at:.3f}", "-i", str(clip), "-frames:v", "1", str(path)], check=True)
    return Image.open(path).convert("RGB")


def strip(name, rows, times, notes=None, cranks=False, width=6.5):
    """rows: [(label, clip path, end time of the ride or None)]; one column per ride time."""
    n, m = len(times), len(rows)
    tile_h = 0.84 + (0.17 if cranks else 0)
    H = 0.18 + m * (tile_h + 0.2)
    fig, axes = plt.subplots(m, n, figsize=(width, H), squeeze=False)
    fig.subplots_adjust(left=0.13, right=0.995, top=1 - 0.17 / H, bottom=0.01, wspace=0.04, hspace=0.22 / tile_h)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (label, clip, end) in enumerate(rows):
            for j, t in enumerate(times):
                img = frame(clip, t, tmp)
                tile = img.crop(RIDER)
                if cranks:
                    line = img.crop(CRANKS)
                    w = tile.width
                    line = line.resize((w, round(line.height * w / line.width)))
                    both = Image.new("RGB", (w, tile.height + line.height), "white")
                    both.paste(tile, (0, 0)); both.paste(line, (0, tile.height))
                    tile = both
                ax = axes[i][j]
                ax.imshow(tile)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#d6d6de"); sp.set_linewidth(0.5)
                over = end is not None and t > end + 1e-6
                ax.set_title(f"{t:g} s" + (" (ended)" if over else ""), fontsize=6.8, color=MUTED if over else INK, pad=2)
                if notes and (i, j) in notes:
                    ax.text(0.03, 0.04, notes[(i, j)], transform=ax.transAxes, fontsize=5.6, color="white", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.2", fc="#4b3fd6", ec="none", alpha=0.9))
            axes[i][0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.2, labelpad=4)
    fig.savefig(OUT / f"strip-{name}.pdf", dpi=220)
    plt.close(fig)
    print("wrote", OUT / f"strip-{name}.pdf")


def main():
    fable = Path(sys.argv[1]) if len(sys.argv) > 1 else VID  # the page's Fable clips carry burned-in labels
    strip("clock",
          [("Time frozen", VID / "arm1-bolted-frozen-1.mp4", 14.25), ("Real time", VID / "arm1-bolted-realtime-1.mp4", 2.55)],
          [0.5, 1.5, 2.5, 5, 9, 14])
    strip("fable",
          [("First ride", fable / "orig-first.mp4", 9.6), ("Restart", fable / "orig-restart.mp4", 15.55)],
          [2, 4, 6.1, 7.45, 8.35, 9.6],
          notes={(0, 3): "waist starts", (0, 4): "waist jump", (0, 5): "fell", (1, 2): "replay ends"})

if __name__ == "__main__":
    main()
