"""SO-101 forward and inverse kinematics from the URDF, numpy only.

Joint angles are radians in the URDF convention of `so101_new_calib.urdf`, which is LeRobot's
convention too: with `use_degrees=True` a follower reports degrees that are these angles
(LeRobot's own RobotKinematics does `deg2rad` and nothing else). Per-joint `offsets` (radians,
added to commanded angles before FK) come from the robot calibration and absorb assembly and
homing errors.

The tool point (TCP) is `gripper_frame_link` for the stock gripper, or a configured fixed
transform from `gripper_link` (the NormaCore pgripper, see config). Its z axis is the approach
direction (out of the jaws) and its x axis the direction the jaws close along.
"""

from dataclasses import dataclass, field
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import geom

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets" / "so101" / "so101_new_calib.urdf"

# The NormaCore pgripper on an SO-ARM101 (github.com/AtharvaBhorpe/so_arm101_pgripper):
# gripper_link -> pgripper_base_link (mount) -> gripper_frame_link (jaw-tip midpoint).
PGRIPPER_TOOL = geom.make_T(geom.rpy(-math.pi / 2, 0, -math.pi / 2)) @ geom.make_T(geom.rpy(math.pi / 2, 0, -math.pi), [0, 0.104, 0])


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_err: float
    ang_err_deg: float
    reason: str = ""


@dataclass
class Chain:
    names: list
    pre: list  # fixed transform parent link -> joint frame
    axes: list
    lower: np.ndarray
    upper: np.ndarray
    T_last_tool: np.ndarray  # last joint's child link -> TCP
    offsets: np.ndarray = field(default_factory=lambda: np.zeros(5))


def _origin(el) -> np.ndarray:
    if el is None:
        return np.eye(4)
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
    r = [float(v) for v in el.get("rpy", "0 0 0").split()]
    return geom.make_T(geom.rpy(*r), xyz)


def load_chain(urdf: Path = URDF, tool: str | np.ndarray = "stock") -> Chain:
    root = ET.parse(urdf).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    pre, axes, lo, hi = [], [], [], []
    for n in ARM_JOINTS:
        j = joints[n]
        pre.append(_origin(j.find("origin")))
        axes.append(np.array([float(v) for v in j.find("axis").get("xyz").split()]))
        lim = j.find("limit")
        lo.append(float(lim.get("lower")))
        hi.append(float(lim.get("upper")))
    if isinstance(tool, np.ndarray):
        T_tool = tool
    elif tool == "pgripper":
        T_tool = PGRIPPER_TOOL
    else:  # stock: gripper_link -> gripper_frame_link
        T_tool = _origin(joints["gripper_frame_joint"].find("origin"))
    return Chain(ARM_JOINTS, pre, axes, np.array(lo), np.array(hi), T_tool)


class Kinematics:
    def __init__(self, tool: str | np.ndarray = "stock", offsets=None, urdf: Path = URDF):
        self.chain = load_chain(urdf, tool)
        if offsets is not None:
            self.chain.offsets = np.asarray(offsets, dtype=float)
        self.lower, self.upper = self.chain.lower, self.chain.upper

    # ------------------------------------------------------------------ forward

    def frames(self, q) -> list[np.ndarray]:
        """Base-frame pose of each joint's child link (after its rotation), then the TCP."""
        q = np.asarray(q, dtype=float)[:5] + self.chain.offsets
        T = np.eye(4)
        out = []
        for P, a, qi in zip(self.chain.pre, self.chain.axes, q):
            T = T @ P @ geom.make_T(geom.axis_angle(a, qi))
            out.append(T)
        out.append(T @ self.chain.T_last_tool)
        return out

    def fk(self, q) -> np.ndarray:
        """TCP pose (4x4): columns jaw axis, side, approach, position."""
        return self.frames(q)[-1]

    def flange(self, q) -> np.ndarray:
        """Pose of gripper_link: what wrist cameras and gripper markers are fixed to."""
        return self.frames(q)[4]

    def capsules(self, q, gripper_open: float = 1.0) -> list[tuple[np.ndarray, np.ndarray, float, str]]:
        """The arm as capsules (start, end, radius, name) for clearance checks."""
        F = self.frames(q)
        o = [f[:3, 3] for f in F]
        tcp = F[-1]
        base = np.array([0.0, 0.0, 0.0])
        jaw = tcp[:3, 0] * (0.008 + 0.022 * gripper_open)  # half the gap between the fingers
        tip = tcp[:3, 3]
        a = tcp[:3, 2]
        return [
            (base, o[0] + [0, 0, 0.02], 0.045, "base"),
            (o[1], o[2], 0.028, "upper arm"),
            (o[2], o[3], 0.026, "forearm"),
            (o[3], o[4], 0.026, "wrist"),
            (o[4], tip - a * 0.065, 0.024, "gripper body"),
            (tip - a * 0.045 + jaw, tip - a * 0.007 + jaw, 0.007, "jaw"),  # ends one radius short: the capsule's round end is the fingertip
            (tip - a * 0.045 - jaw, tip - a * 0.007 - jaw, 0.007, "fixed jaw"),
        ]

    def jacobian(self, q, eps: float = 1e-6) -> np.ndarray:
        """6x5: d(position, rotation vector) / dq, numerically."""
        T0 = self.fk(q)
        J = np.zeros((6, 5))
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = eps
            T1 = self.fk(np.asarray(q, float) + dq)
            J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
            dR = T1[:3, :3] @ T0[:3, :3].T
            J[3:, i] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * eps)
        return J

    def manipulability(self, q) -> float:
        J = self.jacobian(q)[:3]
        return float(math.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    # ------------------------------------------------------------------ inverse

    def ik(self, pos, approach=None, jaw=None, q_seed=None, *, approach_weight: float = 0.15, jaw_weight: float = 0.05,
           tol_pos: float = 0.002, tol_ang_deg: float = 4.0, margin: float = 0.02, iters: int = 200) -> IKResult:  # fmt: skip
        """Joint angles putting the TCP at `pos`; optionally pointing along `approach` (unit vector,
        the TCP z axis) with the jaws closing along `jaw` (TCP x axis). Five joints cannot meet all
        six constraints at any pose, so orientation is weighted and its residual reported.
        Tries the seed, then a few spread starting poses, and keeps the best."""
        pos = np.asarray(pos, dtype=float)
        a = None if approach is None else geom.unit(approach)
        j = None if jaw is None else geom.unit(jaw)
        lo, hi = self.lower + margin, self.upper - margin
        seeds = [] if q_seed is None else [np.clip(np.asarray(q_seed, float)[:5], lo, hi)]
        pan = math.atan2(-pos[1], pos[0]) if np.linalg.norm(pos[:2]) > 1e-6 else 0.0  # +pan turns the arm towards -y
        for lift, elbow, flex in ((0.0, 0.0, 0.8), (-0.6, 0.9, 0.9), (0.4, -0.4, 1.2), (-1.0, 1.3, 0.3)):
            for p in (pan, -pan):
                seeds.append(np.clip(np.array([p, lift, elbow, flex, 0.0]), lo, hi))

        def residual(q, w=1.0):
            T = self.fk(q)
            r = [T[:3, 3] - pos]
            if a is not None:
                r.append(w * approach_weight * (T[:3, 2] - a))
            if j is not None:
                # the jaws close along a line: +j and -j are the same grasp
                s = 1.0 if T[:3, 0] @ j >= 0 else -1.0
                r.append(w * jaw_weight * (s * T[:3, 0] - j))
            return np.concatenate(r)

        def solve(q, w, n):
            lam = 1e-3
            for _ in range(n):
                r = residual(q, w)
                J = np.column_stack([(residual(q + d, w) - r) / 1e-6 for d in np.eye(5) * 1e-6])
                step = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r)
                q_new = np.clip(q + step, lo, hi)
                if np.linalg.norm(residual(q_new, w)) < np.linalg.norm(r):
                    q, lam = q_new, max(lam / 3, 1e-6)
                else:
                    lam *= 4
                if np.linalg.norm(step) < 1e-7 or np.linalg.norm(r) < 1e-5:
                    break
            return q

        best = None
        for i, q in enumerate(seeds):
            if best is not None and i > 0 and best[2] <= tol_pos and best[3] <= tol_ang_deg:
                break  # the seed (or an earlier start) already reached it
            q = solve(q.copy(), 1.0, iters)
            if (a is not None or j is not None) and np.linalg.norm(self.fk(q)[:3, 3] - pos) > tol_pos / 4:
                q = solve(q, 0.05, 40)  # position first: give up a little orientation to get there
            T = self.fk(q)
            pe = float(np.linalg.norm(T[:3, 3] - pos))
            ae = 0.0 if a is None else math.degrees(math.acos(np.clip(T[:3, 2] @ a, -1, 1)))
            score = pe + 0.0005 * ae
            if best is None or score < best[0]:
                best = (score, q, pe, ae)
        _, q, pe, ae = best
        ok = pe <= tol_pos and ae <= tol_ang_deg
        reason = "" if ok else (f"closest reach is {pe * 1000:.0f} mm off" if pe > tol_pos else f"cannot point that way: {ae:.0f} deg off")
        return IKResult(q, ok, pe, ae, reason)


def approach_from_pitch(target_xy, pitch_deg: float) -> np.ndarray:
    """Approach for a table target: 90 = straight down, lower values lean out away from the base."""
    p = math.radians(pitch_deg)
    xy = np.asarray(target_xy, dtype=float)[:2]
    n = np.linalg.norm(xy)
    radial = xy / n if n > 1e-6 else np.array([0.0, -1.0])
    return np.array([radial[0] * math.cos(p), radial[1] * math.cos(p), -math.sin(p)])


def jaw_from_yaw(approach, yaw_deg: float) -> np.ndarray:
    """Jaw closing axis: horizontal and across the approach, turned `yaw_deg` about it.
    For a straight-down approach, yaw 0 closes along the base x axis."""
    a = geom.unit(approach)
    ref = np.cross([0.0, 0.0, 1.0], a)
    ref = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(ref) < 1e-6 else geom.unit(ref)
    return geom.axis_angle(a, math.radians(yaw_deg)) @ ref
