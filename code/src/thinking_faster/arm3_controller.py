"""Arm 3's trained policy, as a controller. Exported by thinking_faster.arm3_export: numpy only,
so it rides evaluate.py's sandbox like Arm 2's controllers. policy.npz holds the network's
weights, the observation normalizer it trained with, the joint names, the riding pose and the course;
policy_io.py, next to this file, turns the state into features and the action into a reply."""

import os

import numpy as np

from policy_io import Tracker, command, features

P = dict(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy.npz")))
JOINTS = [str(j) for j in P["joints"]]
POSE, PEDALING = P["pose"], bool(P["pedaling"])
LAYERS = [(P[f"w{k}"], P[f"b{k}"]) for k in range(int(P["layers"]))]
TRACKER = Tracker(P["course"])  # each ride is a fresh process, so it starts at the start


def act(x):
    """The policy's action, deterministic: its mean, clipped to -1..1."""
    x = np.clip((x - P["obs_mean"]) / np.sqrt(P["obs_var"] + P["eps"]), -P["clip_obs"], P["clip_obs"])
    for k, (w, b) in enumerate(LAYERS):
        x = w @ x + b
        if k < len(LAYERS) - 1:
            x = np.tanh(x)
    return np.clip(x, -1.0, 1.0)


def control(state):
    return command(act(features(state, JOINTS, POSE, TRACKER.update(state))), JOINTS, POSE, PEDALING, state)
