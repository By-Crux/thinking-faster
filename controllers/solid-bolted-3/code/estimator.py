"""Pose estimator from the gate distance/bearing (no dynamics model).

World frame: x forward (start heading), y to the right, angles positive to the right.
The bearing is measured from a reference point ~0.28 m up the bike (rear axle), which
moves sideways with the lean: lateral offset ~ H_REF*sin(lean).

Between steps (same gate): the heading increment is solved from the two successive
gate observations and the travelled distance.
At a gate switch: the position just before the switch is very accurate (the old gate was
close), so dead-reckon one step and re-anchor the heading on the new (far) gate's bearing.
"""
import math

DT = 0.05
H_REF = 0.284
GATES = [(10.0, -2.5), (20.0, 2.5), (30.0, -2.5), (40.0, 0.0)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PoseEstimator:
    def __init__(self):
        self.psi = 0.0      # frame heading
        self.dpsi = 0.0     # last heading increment
        self.x = 0.0
        self.y = 0.0
        self.prev = None
        self.reanchors = 0

    def update(self, gate_idx, d, b, v, lean, dpsi_model=None):
        if self.prev is not None:
            _, d0, b0, v0, lean0 = self.prev
            s = 0.5 * (v0 + v) * DT
            lat = H_REF * (math.sin(lean) - math.sin(lean0))
            if self.prev[0] == gate_idx:
                rx, ry = d0 * math.cos(b0), d0 * math.sin(b0)
                dpsi = self.dpsi
                for _ in range(4):
                    c, sn = math.cos(dpsi / 2), math.sin(dpsi / 2)
                    Dx = s * c - lat * sn
                    Dy = s * sn + lat * c
                    dpsi = wrap(math.atan2(ry - Dy, rx - Dx) - b)
                self.dpsi = dpsi
                self.psi += dpsi
            else:
                # gate switch: dead-reckon the (accurate) previous position one step ...
                dp = self.dpsi if dpsi_model is None else dpsi_model
                hm = self.psi + 0.5 * dp
                px = self.x + s * math.cos(hm) - lat * math.sin(hm)
                py = self.y + s * math.sin(hm) + lat * math.cos(hm)
                # ... and re-anchor the heading on the new gate's bearing
                gx, gy = GATES[min(gate_idx, len(GATES) - 1)]
                new_psi = wrap(math.atan2(gy - py, gx - px) - b)
                # keep psi continuous (no 2*pi jumps)
                self.dpsi = wrap(new_psi - self.psi)
                self.psi += self.dpsi
                self.reanchors += 1
        self.prev = (gate_idx, d, b, v, lean)
        gx, gy = GATES[min(gate_idx, len(GATES) - 1)]
        th = self.psi + b
        self.x = gx - d * math.cos(th)
        self.y = gy - d * math.sin(th)
        return self.x, self.y, self.psi
