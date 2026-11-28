"""Upload the clips of the "Every ride" page to the public gallery bucket and flip their flags in data/videos.json.

Only writes under gs://bycrux-gallery-public/research/thinking-faster/videos/ (never overwrites: gsutil cp -n).

    python3 site/upload_videos.py              # clips whose source file is on this laptop
    python3 site/upload_videos.py --mini       # also the Mini's clips (needs `ssh mini`): copies the ones it has,
                                               # films the missing plain test rides there, then uploads
    python3 site/upload_videos.py --dry-run    # say what would be done
    python3 site/build.py                      # afterwards, rebuild videos.html

The Mini side only adds files under videos/test-plain/ in the project (the film tool's output) and reads the rest.
A clip that cannot be fetched or filmed is skipped and listed at the end; rerun later to pick it up.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import videos_page as vp

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MINI_DIR = "~/Robotics/experiments/thinking-faster"
BUCKET = "gs://bycrux-gallery-public/"
CACHE = "public, max-age=86400"


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def poster(video, out):
    r = sh(["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", str(video), "-frames:v", "1",
            "-vf", "scale=640:-2", "-q:v", "4", str(out)])
    if not out.exists() or out.stat().st_size == 0:  # clip shorter than 2 s: first frame
        sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-frames:v", "1", "-vf", "scale=640:-2",
            "-q:v", "4", str(out)])
    return out.exists() and out.stat().st_size > 0


def upload(video, jpg, key):
    dest = BUCKET + vp.PREFIX + key
    for f, d, ct in ((video, dest, "video/mp4"), (jpg, dest[:-4] + ".jpg", "image/jpeg")):
        r = sh(["gsutil", "-h", f"Content-Type:{ct}", "-h", f"Cache-Control:{CACHE}", "cp", "-n", str(f), d])
        if r.returncode:
            print("  upload failed:", r.stderr.strip()[-300:])
            return False
    return True


def mini_fetch(c, work):
    """Copy this clip's chase video from the Mini (filming a missing plain test ride there first)."""
    out = work / Path(c["key"]).name
    src = c["mini"]
    if c["group"] == "test":
        film_dir = f"videos/test-plain/{c['run']}"
        have = sh(["ssh", "mini", f"cd {MINI_DIR} && ls {film_dir}/*chase.mp4"])
        if have.returncode:
            r = sh(["ssh", "mini", f"cd {MINI_DIR} && /opt/homebrew/bin/uv run python -m thinking_faster.video "
                                   f"{src} --out {film_dir}"])
            if r.returncode:
                print("  filming failed:", r.stderr.strip()[-300:])
                return None
            have = sh(["ssh", "mini", f"cd {MINI_DIR} && ls {film_dir}/*chase.mp4"])
            if have.returncode:
                print("  no chase video after filming")
                return None
        src = have.stdout.split()[0]
    r = sh(["scp", "-q", f"mini:{MINI_DIR}/{src}", str(out)])
    if r.returncode:
        print("  not on the Mini:", src)
        return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true", help="also fetch or film the clips that are on the Mini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    clips = vp.clips_with_flags()
    work = Path(tempfile.mkdtemp(prefix="videos-"))
    skipped, done = [], 0
    for c in clips:
        if c["uploaded"]:
            continue
        loc = PROJECT / c["local"] if c.get("local") else None
        if loc and loc.exists():
            video = loc
        elif args.mini:
            print("fetching", c["key"])
            video = None if args.dry_run else mini_fetch(c, work)
            if video is None and not args.dry_run:
                skipped.append(c["key"])
                continue
        else:
            continue
        print("uploading", c["key"], "from", video or "the Mini")
        if args.dry_run:
            continue
        jpg = work / (Path(c["key"]).stem + ".jpg")
        if not poster(video, jpg) or not upload(video, jpg, c["key"]):
            skipped.append(c["key"])
            continue
        c["uploaded"] = True
        done += 1
        vp.write_json(clips)  # flip flags as we go, so an interrupted run keeps what it did
    if not args.dry_run:
        vp.write_json(clips)
    left = [c["key"] for c in clips if not c["uploaded"]]
    print(f"uploaded {done}; {len(left)} clips still to come")
    if skipped:
        print("failed:", *skipped, sep="\n  ")
    sys.exit(1 if skipped else 0)


if __name__ == "__main__":
    main()
