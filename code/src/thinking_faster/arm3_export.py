"""Arm 3's checkpoints as controllers: plain numpy, no torch, so they ride evaluate.py's sandbox.

    uv run python -m thinking_faster.arm3_export runs/arm3/bolted     # every ckpt-*/ and final/

Each checkpoint folder gets controller/: controller.py (arm3_controller.py), policy_io.py and
policy.npz. Then it prints the evaluate command that scores them all.
"""

import argparse
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import numpy as np

from thinking_faster.arm2_server import conditions_for
from thinking_faster.arm3 import code_sha, course
from thinking_faster.env import Ride

HERE = Path(__file__).parent


def export(ckpt, setup):
    """Write ckpt/controller/ from ckpt's model.zip and vecnormalize.pkl. Returns the folder."""
    import torch
    from stable_baselines3 import PPO

    ckpt = Path(ckpt)
    trained = json.loads((ckpt.parent / "config.json").read_text())["code_sha"]
    if trained != code_sha():
        raise ValueError(f"{ckpt.parent} trained with code {trained}, and this is {code_sha()}: "
                         "export it with the code it trained with, or its features won't match")
    model = PPO.load(ckpt / "model.zip", device="cpu")
    with open(ckpt / "vecnormalize.pkl", "rb") as f:
        norm = pickle.load(f)
    linears = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    linears.append(model.policy.action_net)
    weights = {}
    for k, layer in enumerate(linears):
        weights[f"w{k}"] = layer.weight.detach().numpy().astype(np.float64)
        weights[f"b{k}"] = layer.bias.detach().numpy().astype(np.float64)
    ride = Ride(conditions_for(setup))
    out = ckpt / "controller"
    out.mkdir(exist_ok=True)
    np.savez(out / "policy.npz", **weights, layers=np.array(len(linears)), obs_mean=norm.obs_rms.mean,
             obs_var=norm.obs_rms.var, eps=np.array(norm.epsilon), clip_obs=np.array(norm.clip_obs),
             joints=np.array(ride.joints), pose=np.array([ride.pose[n] for n in ride.joints]),
             pedaling=np.array(ride.pedaling), course=np.array(course(ride.conditions), dtype=float))
    shutil.copy(HERE / "arm3_controller.py", out / "controller.py")
    shutil.copy(HERE / "policy_io.py", out / "policy_io.py")
    meta = json.loads((ckpt / "meta.json").read_text())
    (out / "source.json").write_text(json.dumps({
        "decisions": meta["decisions"], "rides": meta["rides"],
        "model_sha256": hashlib.sha256((ckpt / "model.zip").read_bytes()).hexdigest(),
        "vecnormalize_sha256": hashlib.sha256((ckpt / "vecnormalize.pkl").read_bytes()).hexdigest()}, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description="Export an Arm 3 run's checkpoints as controllers.")
    ap.add_argument("run", help="runs/arm3/<setup>")
    args = ap.parse_args()
    run = Path(args.run)
    setup = json.loads((run / "config.json").read_text())["setup"]
    folders = sorted(run.glob("ckpt-*"), key=lambda p: float(p.name[5:-1])) + [run / "final"]
    codes = []
    for ckpt in folders:
        if (ckpt / "model.zip").exists():
            codes.append(f"{ckpt.name.removeprefix('ckpt-')}={export(ckpt, setup)}")
            print(f"exported {ckpt}")
    print(f"\nuv run python -m thinking_faster.evaluate arm3-{run.resolve().name} --setup {setup} --code {' '.join(codes)}")


if __name__ == "__main__":
    main()
