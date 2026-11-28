import numpy as np
base = "runs/solid-arm1/free-pedal-fable-frozen/"
for name, f in (("first", "trajectory.npz"), ("restart", "restart/trajectory.npz")):
    z = np.load(base + f, allow_pickle=True)
    J = list(z["joints"]); T = z["targets"]
    for j in ("waist_roll_joint", "waist_pitch_joint", "waist_yaw_joint"):
        k = J.index(j); t = T[:, k]
        seg = t[122:] if name == "restart" else t
        print(f"{name} {j}: range over {'steps 122+' if name == 'restart' else 'ride'} {seg.min():+.3f} .. {seg.max():+.3f}, distinct values {len(np.unique(np.round(seg, 4)))}")
