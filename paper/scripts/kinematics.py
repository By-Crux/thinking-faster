"""Which Arm 2 controllers carry the G1's own geometry, for the page, the paper and controllers/README.md.

    python3 paper/scripts/kinematics.py [<Menagerie g1.xml>]

The model was given each joint's range, torque limit and starting target (robot.md) and one state
(state_example.json), but no link lengths, and no session read a model file: the transcripts show every
file each one opened. Some controllers still compute where the robot's hands and feet are from its joint
angles, with the link offsets of the published Unitree G1 model written out from memory.

This checks those numbers against the model the simulator loads (MuJoCo Menagerie's unitree_g1/g1.xml,
default third_party/mujoco_menagerie/unitree_g1/g1.xml). A limb link counts as matched when every nonzero
component of its offset from its parent, ignoring sign (left and right mirror each other), appears as a
number literal in the controller's Python files, to 1e-9. Of the 26 limb links (six per leg, seven per arm),
a controller with none of the G1's geometry matches 0 to 2 by chance (0.038 and the like).

Reads site/controllers/<run>/code/*.py (the code each session submitted, as released), and
site/data/controller-lines.json for which files run during a ride. Writes site/data/kinematics.json and
site/controllers/README.md. Not part of the frozen code; it only reads the controllers.

geometry_from_ride: for each controller that carries the geometry, the first practice ride whose code already
did, read on the Mini from runs/arm2/<run>/attempts/attempt-NN/code/ (ssh; the attempts are not released).
If the Mini cannot be reached, the values already in kinematics.json are kept.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROLLERS = ROOT / "site" / "controllers"
DATA = ROOT / "site" / "data"
SETUPS = (("bolted", "Bolted e-bike"), ("free", "Free e-bike"), ("free-pedal", "Free pedaling"))
MODELS = (("opus", "Claude Opus 5.5"), ("fable", "Claude Fable 5.2"), ("astra", "GPT 6.2 Astra"))
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
USES = 10  # links matched for a controller to count as carrying the G1's geometry; chance gives 0 to 2
NUMBER = re.compile(r"(?<![\w.])\d*\.\d+(?:e-?\d+)?")


def runs():
    for st, _ in SETUPS:
        for k in (1, 2, 3):
            yield f"solid-{st}-{k}", "opus", st
    for m in ("fable", "astra"):
        for st, _ in SETUPS:
            yield f"solid-{st}-{m}", m, st


def offsets(xml):
    return {b.get("name"): [abs(float(x)) for x in b.get("pos", "0 0 0").split()] for b in ET.parse(xml).iter("body")}


FIRST_RIDE = r'''
import glob, json, re
q = Q
NUMBER = re.compile(q["number"])
out = {}
for run in q["runs"]:
    out[run] = None
    for a in sorted(glob.glob(f"runs/arm2/{run}/attempts/attempt-*/")):
        vals = set()
        for f in glob.glob(a + "code/*.py"):
            vals |= {float(x) for x in NUMBER.findall(open(f).read())}
        n = sum(all(any(abs(v - w) <= 1e-9 for w in vals) for v in off if v != 0) for off in q["pos"])
        if n >= q["uses"]:
            out[run] = int(a.rstrip("/").rsplit("-", 1)[1])
            break
print(json.dumps(out))
'''


def first_rides(runs_with, pos, links):
    """First practice ride whose code carried the geometry, per run, from the Mini; None if unreachable."""
    q = json.dumps({"runs": runs_with, "pos": [pos[l] for l in links], "uses": USES, "number": NUMBER.pattern})
    cmd = ["ssh", "mini", "cd ~/Robotics/experiments/thinking-faster && python3 -"]
    try:
        r = subprocess.run(cmd, input=f"Q = {q}\n" + FIRST_RIDE, capture_output=True, text=True, timeout=300, check=True)
        return json.loads(r.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
        return None


def main():
    xml = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1.xml"
    pos = offsets(xml)
    lines = {c["run"]: c for c in json.loads((DATA / "controller-lines.json").read_text())["controllers"]}
    scores = {s["run"]: s for s in json.loads((DATA / "scores.json").read_text())}
    out = []
    for run, model, setup in runs():
        files = sorted((CONTROLLERS / run / "code").glob("*.py"))
        found = {f.name: {float(x) for x in NUMBER.findall(f.read_text())} for f in files}
        allv = set().union(*found.values())

        def matched(link, vals):
            return all(any(abs(v - w) <= 1e-9 for w in vals) for v in pos[link] if v != 0)

        legs = [f"{s}_{j}_link" for s in ("left", "right") for j in LEG]
        arms = [f"{s}_{j}_link" for s in ("left", "right") for j in ARM]
        n_leg = sum(matched(l, allv) for l in legs)
        n_arm = sum(matched(l, allv) for l in arms)
        geo_files = [n for n, v in found.items() if sum(matched(l, v) for l in legs + arms) >= USES]
        runtime = {p["file"]: p["runtime"] for p in lines[run]["python"]}
        rides = scores[run]["rides"]
        out.append({"run": run, "model": model, "setup": setup,
                    "leg_links_matched": n_leg, "arm_links_matched": n_arm, "links": len(legs + arms),
                    "uses_g1_geometry": n_leg + n_arm >= USES,
                    "geometry_files": geo_files,
                    "geometry_at_runtime": any(runtime.get(f) for f in geo_files),
                    "inside": sum(r["finished"] for r in rides if r["inside"]),
                    "beyond": sum(r["finished"] for r in rides if not r["inside"])})
    with_geo = [r["run"] for r in out if r["uses_g1_geometry"]]
    links = [f"{s}_{j}_link" for s in ("left", "right") for j in LEG + ARM]
    fr = first_rides(with_geo, pos, links)
    if fr is None:  # keep what the last run with the Mini recorded
        old = {c["run"]: c.get("geometry_from_ride") for c in json.loads((DATA / "kinematics.json").read_text())["controllers"]}
        fr = {r: old.get(r) for r in with_geo}
        print("Mini not reachable: geometry_from_ride kept from the last run")
    for r in out:
        r["geometry_from_ride"] = fr.get(r["run"]) if r["uses_g1_geometry"] else None
    (DATA / "kinematics.json").write_text(json.dumps(
        {"source": "site/controllers/<run>/code against MuJoCo Menagerie unitree_g1/g1.xml, by paper/scripts/kinematics.py",
         "controllers": out}, indent=1) + "\n")
    readme(out)
    for r in out:
        print(f'{r["run"]:24s} legs {r["leg_links_matched"]:2d}/12 arms {r["arm_links_matched"]:2d}/14 '
              f'{"G1 geometry" if r["uses_g1_geometry"] else "-":12s} {"(runtime)" if r["geometry_at_runtime"] else ""}')


def readme(out):
    name = dict(MODELS)
    setup = dict(SETUPS)
    rows = []
    for r in out:
        if r["uses_g1_geometry"]:
            where = "during the ride" if r["geometry_at_runtime"] else "offline, to build a table"
            geo = f'Yes, {where} (`{"`, `".join(r["geometry_files"])}`)'
        else:
            geo = "No"
        rows.append(f'| [`{r["run"]}`]({r["run"]}/code/) | {name[r["model"]]} | {setup[r["setup"]]} | '
                    f'{r["inside"]} of 14 | {r["beyond"]} of 14 | {geo} |')
    n_opus = sum(r["uses_g1_geometry"] for r in out if r["model"] == "opus")
    n_side = sum(r["uses_g1_geometry"] for r in out if r["model"] != "opus")
    pedal = [r for r in out if r["model"] == "opus" and r["setup"] == "free-pedal"]
    text = f"""# The controllers the models wrote

Every Arm 2 controller, exactly as its session submitted it and as it was scored: Claude Opus 5.5's nine
scored sessions (`solid-<setup>-<k>`) and the six side checks (`-fable`, `-astra`). Each folder is the session's
`submitted/` folder from `arm2-sessions.tar.gz` in the released logs, where the transcripts and practice rides
are; machine paths in it were scrubbed for release, as that archive's README describes.

The harness started each session with three files: a starter `controller.py`, `robot.md` (each joint's range,
torque limit and starting target) and `state_example.json` (the state at the start of a ride). Everything else,
and `controller.py` as submitted, the model wrote. The simulator calls `control(state)` in `controller.py` 20
times a second; the other Python files are its modules or offline tools. `submitted.json` records the practice
rides used and the session's wall time.

| Folder | Model | Setup | Test rides finished, inside the practice range | Beyond it | Carries the G1's link offsets |
|---|---|---|---|---|---|
{chr(10).join(rows)}

## The robot's geometry, from memory

The model was given no link lengths, and no session opened a model file. Still, {n_opus} of Opus's nine
controllers, including all {len(pedal)} on free pedaling, compute where the robot's hands and feet are from its
joint angles, using the link offsets of the published Unitree G1 model written out from memory. Checked against
the model the simulator loads (MuJoCo Menagerie's `unitree_g1/g1.xml`), every leg offset in the pedaling
controllers matches to the digit. So does every arm offset but the shoulder's: one controller puts both
shoulders 1 cm low, and two use the left shoulder's sideways offset for the right, 0.01 mm off.

The pedaling controllers use the geometry for inverse kinematics, solved during the ride or in tables built
before it: the feet follow the crank circle a little ahead of the measured crank angle, and the hands follow
the grips as the bar turns. The other two used it offline, to fit arm angles to each bar angle. None of them
carries the robot's masses or inertias; gains and the bike's response come from practice rides.
{"No side-check controller does this." if n_side == 0 else f"{n_side} side-check controllers do too."}

The prompt forbids simulators, model predictive control and hand-written rollouts of the bike's dynamics, and
says the simulator's model files are not available; it says nothing about the robot's geometry.
`paper/scripts/kinematics.py` regenerates this table and `data/kinematics.json` from these folders.

These controllers are released under the MIT License, as `code/` is.
"""
    (CONTROLLERS / "README.md").write_text(text)


if __name__ == "__main__":
    main()
