"""Wuji thumb CMC (J1, J2) by matching the human thumb direction with robot FK.

The geometric ``wuji_direct`` thumb used ``cmc_flex -> J1`` and
``|opposition| -> J2``.  Robot FK of the right Wuji URDF shows that J1 is the
axis that swings the thumb across/into the palm and J2 lifts it forward out of
the palm plane, so that mapping drove the thumb the wrong way (e.g. a fist
gave J1 10 deg / J2 53 deg where the matching pose is about 55 / 20).

This solver expresses the human CMC->tip direction in the palm frame and
searches the robot (J1, J2) grid, with the J3/J4 already chosen by the direct
mapping, for the robot CMC->tip direction that matches best.  A small penalty
on the change from the previous solution keeps the choice continuous.
"""

import xml.etree.ElementTree as ET

import numpy as np

# MANUS right-hand keypoints give cross(lateral, forward) pointing to the back
# of the hand, while the robot URDF palm frame built the same way points to the
# palm side.  Flip the human normal so both use "+ = palm side".
HUMAN_NORMAL_SIGN = -1.0
GRID_J1 = 64
GRID_J2 = 48
CONTINUITY_WEIGHT = 0.02  # cost per (normalized joint range)^2 of change


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_rotations(axis, angles):
    """Batch of rotation matrices about one unit axis, shape (N, 3, 3)."""
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s = np.sin(angles)[:, None, None]
    c = np.cos(angles)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


class WujiThumbDirectionSolver:
    def __init__(self, urdf_path, side="right"):
        root = ET.parse(str(urdf_path)).getroot()
        by_child = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            a = j.find("axis")
            lim = j.find("limit")
            by_child[j.find("child").get("link")] = dict(
                name=j.get("name"),
                parent=j.find("parent").get("link"),
                xyz=np.array([float(v) for v in o.get("xyz").split()]),
                R=_rpy(*[float(v) for v in o.get("rpy").split()]),
                axis=None if a is None else np.array([float(v) for v in a.get("xyz").split()]),
                limit=None if lim is None else (float(lim.get("lower")), float(lim.get("upper"))),
            )
        self._joints = by_child
        p = f"{side}_"
        chain = []
        link = f"{p}finger1_tip_link"
        while link in by_child and by_child[link]["parent"] != f"{p}palm_link":
            chain.append(by_child[link])
            link = by_child[link]["parent"]
        chain.append(by_child[link])
        self._chain = list(reversed(chain))  # joint1, joint2, joint3, joint4, tip_fixed
        self._names = [j["name"] for j in self._chain if j["axis"] is not None]
        if self._names != [f"{p}finger1_joint{i}" for i in (1, 2, 3, 4)]:
            raise RuntimeError(f"Unexpected Wuji thumb chain: {self._names}")
        self.lower = np.array([self._chain[i]["limit"][0] for i in range(4)])
        self.upper = np.array([self._chain[i]["limit"][1] for i in range(4)])

        # Robot palm frame, same construction as _wuji_direct_palm_frame
        # (wrist = palm_link origin, index/middle/pinky MCP = finger*_link1).
        idx = self._link_origin(f"{p}finger2_link1")
        mid = self._link_origin(f"{p}finger3_link1")
        pky = self._link_origin(f"{p}finger5_link1")
        lat = (idx - pky) / np.linalg.norm(idx - pky)
        fwd = mid / np.linalg.norm(mid)
        nrm = np.cross(lat, fwd)
        nrm /= np.linalg.norm(nrm)
        fwd = np.cross(nrm, lat)
        # Make + normal the palm side: index flexion moves the tip toward it.
        flex = self._fixed_tip(f"{p}finger2", 1.0) - self._fixed_tip(f"{p}finger2", 0.0)
        if nrm @ flex < 0:
            nrm = -nrm
        self._palm = np.stack([lat, fwd, nrm])

        self._g1 = np.linspace(self.lower[0], self.upper[0], GRID_J1)
        self._g2 = np.linspace(self.lower[1], self.upper[1], GRID_J2)
        q1, q2 = np.meshgrid(self._g1, self._g2, indexing="ij")
        self._q1 = q1.reshape(-1)
        self._q2 = q2.reshape(-1)
        self._span = np.maximum(self.upper[:2] - self.lower[:2], 1e-6)
        self.prev = None

    def _link_origin(self, link):
        T = np.eye(4)
        chain = []
        while link in self._joints:
            chain.append(self._joints[link])
            link = self._joints[link]["parent"]
        for j in reversed(chain):
            A = np.eye(4)
            A[:3, :3] = j["R"]
            A[:3, 3] = j["xyz"]
            T = T @ A
        return T[:3, 3]

    def _fixed_tip(self, finger, q1):
        """Index fingertip position with only its joint1 set (for palm sign)."""
        link = f"{finger}_tip_link"
        chain = []
        while link in self._joints:
            chain.append(self._joints[link])
            link = self._joints[link]["parent"]
        T = np.eye(4)
        for j in reversed(chain):
            A = np.eye(4)
            A[:3, :3] = j["R"]
            A[:3, 3] = j["xyz"]
            T = T @ A
            if j["axis"] is not None and j["name"].endswith("joint1"):
                Rq = np.eye(4)
                Rq[:3, :3] = _axis_rotations(j["axis"], np.array([q1]))[0]
                T = T @ Rq
        return T[:3, 3]

    def _proximal(self, q1, q2):
        """Frames after joint2 (rotation, position) and the CMC origin for batched q1, q2."""
        n = q1.shape[0]
        Rb = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        pb = np.zeros((n, 3))
        cmc = None
        for j, q in zip(self._chain[:2], (q1, q2)):
            pb = pb + Rb @ j["xyz"]
            Rb = Rb @ j["R"]
            if cmc is None:
                cmc = pb.copy()
            Rb = Rb @ _axis_rotations(j["axis"], q)
        return Rb, pb, cmc

    def _distal(self, q3, q4):
        """Tip position in the joint2 frame for one (q3, q4)."""
        j3, j4, tip = self._chain[2], self._chain[3], self._chain[4]
        w = tip["xyz"]
        w = j4["xyz"] + j4["R"] @ (_axis_rotations(j4["axis"], np.array([q4]))[0] @ w)
        return j3["xyz"] + j3["R"] @ (_axis_rotations(j3["axis"], np.array([q3]))[0] @ w)

    def _grid_directions(self, q3, q4):
        if not hasattr(self, "_grid_frames"):
            self._grid_frames = self._proximal(self._q1, self._q2)
        Rb, pb, cmc = self._grid_frames
        d = (pb - cmc + Rb @ self._distal(q3, q4)) @ self._palm.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def _directions(self, q1, q2, q3, q4):
        """Unit CMC->tip directions in the palm frame for batched q1, q2."""
        n = q1.shape[0]
        qs = [q1, q2, np.full(n, q3), np.full(n, q4)]
        Rb = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        pb = np.zeros((n, 3))
        cmc = None
        qi = 0
        for j in self._chain:
            pb = pb + Rb @ j["xyz"]
            Rb = Rb @ j["R"]
            if j["axis"] is not None:
                if cmc is None:
                    cmc = pb.copy()
                Rb = Rb @ _axis_rotations(j["axis"], qs[qi])
                qi += 1
        d = (pb - cmc) @ self._palm.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def solve(self, human_dir, q3, q4):
        human_dir = np.asarray(human_dir, dtype=np.float64)
        human_dir = human_dir / np.linalg.norm(human_dir)
        cost = 1.0 - self._grid_directions(q3, q4) @ human_dir
        if self.prev is not None:
            dq = (np.stack([self._q1, self._q2], 1) - self.prev) / self._span
            cost = cost + CONTINUITY_WEIGHT * np.sum(dq * dq, axis=1)
        i = int(np.argmin(cost))
        best = np.array([self._q1[i], self._q2[i]])
        # Local refinement on a finer grid around the coarse optimum.
        s1 = self._g1[1] - self._g1[0]
        s2 = self._g2[1] - self._g2[0]
        f1, f2 = np.meshgrid(np.linspace(-s1, s1, 9), np.linspace(-s2, s2, 9), indexing="ij")
        r1 = np.clip(best[0] + f1.reshape(-1), self.lower[0], self.upper[0])
        r2 = np.clip(best[1] + f2.reshape(-1), self.lower[1], self.upper[1])
        cost = 1.0 - self._directions(r1, r2, q3, q4) @ human_dir
        if self.prev is not None:
            dq = (np.stack([r1, r2], 1) - self.prev) / self._span
            cost = cost + CONTINUITY_WEIGHT * np.sum(dq * dq, axis=1)
        k = int(np.argmin(cost))
        self.prev = np.array([r1[k], r2[k]])
        return self.prev.copy()


def human_thumb_direction(keypoints, lateral, forward, normal):
    """Human CMC->tip direction in the palm frame (+normal = palm side)."""
    d = np.asarray(keypoints[4], dtype=np.float64) - np.asarray(keypoints[1], dtype=np.float64)
    v = np.array([d @ lateral, d @ forward, HUMAN_NORMAL_SIGN * (d @ normal)])
    n = np.linalg.norm(v)
    return None if not np.isfinite(n) or n < 1e-9 else v / n
