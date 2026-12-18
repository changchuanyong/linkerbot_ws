"""Choose a continuous axial reference; never claim to measure pipe roll.

Translation and the measured directed Z axis are preserved exactly. X/Y are
constructed from a camera reference initially, then parallel-transported by the
minimum rotation carrying the preceding axis onto the current axis.
"""

import numpy as np


class AxialGaugeStabilizer:
    def __init__(self):
        self.rotation = None

    def update(self, pose, *, reset=False):
        pose = np.asarray(pose, dtype=float)
        stable = pose.copy()
        z = pose[:3, 2].copy()
        z /= np.linalg.norm(z)
        if reset or self.rotation is None:
            reference = np.array([1.0, 0.0, 0.0])
            if abs(reference @ z) > 0.95:
                reference = np.array([0.0, 1.0, 0.0])
            x = reference - z * (reference @ z)
        else:
            old_z = self.rotation[:, 2]
            old_x = self.rotation[:, 0]
            v = np.cross(old_z, z)
            c = float(np.clip(old_z @ z, -1, 1))
            if c < -1 + 1e-8:
                # A directed 180-degree axis change has no unique minimal swing.
                # Rotate about the preceding X so this remains a proper rotation.
                swing = 2 * np.outer(old_x, old_x) - np.eye(3)
            else:
                vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
                swing = np.eye(3) + vx + vx @ vx / (1 + c)
            x = swing @ old_x
            x -= z * (x @ z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        stable[:3, :3] = np.column_stack((x, y, z))
        self.rotation = stable[:3, :3].copy()
        return stable
