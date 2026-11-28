"""Timed TCP waypoints -> checked joint trajectories, as AMP1 does it: min-jerk (quintic) timing
between waypoints, position and orientation interpolated separately (orientation by slerp),
damped least-squares IK at every control step seeded from the step before, then validation.

The SO-101 has five joints, so not every TCP orientation exists: the approach direction and the
jaw direction cannot both be chosen freely away from straight down. The IK keeps the position
exact and reports how far the orientation is off; a preview flags it as `orientation` (warning
from 6 deg, error from 20 deg).

Issues have AMP1's kinds: unreachable, velocity, joint_limit, singular, orientation, collision,
table. Each carries `step` (the first control step it happens at) and a message saying what to
change. Errors refuse execution; warnings do not.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import geom
from .kinematics import Kinematics

VMAX = np.radians([120, 120, 120, 150, 180])  # rad/s per joint: well under the STS3215's no-load speed
ORIENT_WARN, ORIENT_ERR = 6.0, 20.0


def pose7_to_T(p) -> np.ndarray:
    p = np.asarray(p, float)
    if p.shape == (4, 4):
        return p
    qw, qx, qy, qz = p[3:7]
    return geom.make_T(Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), p[:3])


def T_to_pose7(T) -> list:
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [float(v) for v in (*T[:3, 3], w, x, y, z)]


def top_down(pos, yaw_deg: float = 0.0) -> list:
    """Pose7 pointing straight down, jaws closing along yaw (0 = base x, 90 = base y)."""
    a = np.array([0.0, 0.0, -1.0])
    j = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
    side = np.cross(a, j)
    return T_to_pose7(geom.make_T(np.column_stack([j, side, a]), pos))


def pose_from_axes(pos, approach, closing=None) -> list:
    a = geom.unit(approach)
    if closing is None:
        closing = np.cross([0, 0, 1.0], a)
        if np.linalg.norm(closing) < 1e-6:
            closing = [1.0, 0, 0]
    j = geom.unit(np.asarray(closing, float) - (np.asarray(closing, float) @ a) * a)
    return T_to_pose7(geom.make_T(np.column_stack([j, np.cross(a, j), a]), pos))


def _tcp_targets(T0: np.ndarray, waypoints: list, dt: float) -> tuple[np.ndarray, list, list]:
    """Dense (times, TCP poses, gripper commands) from the current pose through the waypoints."""
    times, poses, grips = [0.0], [T0], [None]
    t_prev, T_prev = 0.0, T0
    for wp in waypoints:
        T1 = pose7_to_T(list(wp["pos"]) + list(wp["quat"])) if "quat" in wp else pose7_to_T(wp["pose"])
        t1 = float(wp["t"])
        if t1 <= t_prev:
            raise ValueError(f"waypoint times must increase: {t1} after {t_prev}")
        n = max(1, int(round((t1 - t_prev) / dt)))
        slerp = Slerp([0, 1], Rotation.from_matrix([T_prev[:3, :3], T1[:3, :3]]))
        for k in range(1, n + 1):
            s = float(geom.quintic(np.array(k / n)))
            T = geom.make_T(slerp(s).as_matrix(), T_prev[:3, 3] + (T1[:3, 3] - T_prev[:3, 3]) * s)
            times.append(t_prev + (t1 - t_prev) * k / n)
            poses.append(T)
            grips.append(wp.get("gripper"))
        t_prev, T_prev = t1, T1
    return np.array(times), poses, grips


def plan_waypoints(kin: Kinematics, q0, waypoints: list, dt: float, *, correction=None) -> dict:
    """AMP1's preview: ok, issues, duration, min_duration, q (per step), tcp_fk (per step), n_steps."""
    T0 = kin.fk(q0)
    if waypoints and float(waypoints[-1].get("t", 0)) > 60:
        return {"ok": False, "issues": [{"kind": "bad_waypoints", "severity": "error", "step": 0, "message": "a trajectory may last at most 60 s: split it"}]}
    try:
        times, poses, grips = _tcp_targets(T0, waypoints, dt)
    except (KeyError, ValueError) as e:
        return {"ok": False, "issues": [{"kind": "bad_waypoints", "severity": "error", "message": str(e), "step": 0}]}
    qs = [np.asarray(q0, float)]
    issues = []
    worst_orient = (0.0, 0)
    restarts = 0
    for k, T in enumerate(poses[1:], start=1):
        target = T[:3, 3] - (correction(T[:3, 3]) if correction else 0.0)
        r = kin.ik(target, T[:3, 2], T[:3, 0], q_seed=qs[-1], iters=60, tol_ang_deg=ORIENT_ERR)
        if r.pos_err > 0.003 and restarts < 2:  # a fresh start from spread seeds: costly, so rarely
            restarts += 1
            r2 = kin.ik(target, T[:3, 2], T[:3, 0], q_seed=None, tol_ang_deg=ORIENT_ERR, iters=80)
            if r2.pos_err < r.pos_err:
                r = r2
        if r.pos_err > 0.003 and not any(i["kind"] == "unreachable" for i in issues):
            issues.append({"kind": "unreachable", "severity": "error", "step": k,
                           "message": f"step {k} (t={times[k]:.2f}s): TCP target {np.round(T[:3, 3], 3).tolist()} is out of reach "
                                      f"({r.pos_err * 1000:.0f} mm short); the SO-101 reaches about 0.38 m from its base, and less pointing straight down"})  # fmt: skip
        if r.ang_err_deg > worst_orient[0]:
            worst_orient = (r.ang_err_deg, k)
        qs.append(r.q)
    qs = np.array(qs)
    if worst_orient[0] > ORIENT_WARN:
        sev = "error" if worst_orient[0] > ORIENT_ERR else "warning"
        issues.append({"kind": "orientation", "severity": sev, "step": worst_orient[1],
                       "message": f"the 5-joint arm can only get within {worst_orient[0]:.0f} deg of the asked orientation (step {worst_orient[1]}); "
                                  "point straight down (top_down) or let the approach lean towards the base"})  # fmt: skip
    dq = np.diff(qs, axis=0) / dt
    ratio = np.max(np.abs(dq) / VMAX, axis=1) if len(dq) else np.array([0.0])
    min_dur = float(times[-1] * max(1.0, ratio.max())) if len(ratio) else float(times[-1])
    if len(ratio) and ratio.max() > 1.0:
        k = int(np.argmax(ratio > 1.0)) + 1
        issues.append({"kind": "velocity", "severity": "error", "step": k,
                       "message": f"too fast at step {k}: make the last waypoint's t at least {min_dur:.2f} s"})  # fmt: skip
    lo, hi = kin.lower + 0.01, kin.upper - 0.01
    bad = np.where((qs[1:] < lo) | (qs[1:] > hi))  # step 0 is where the arm is now
    if len(bad[0]):
        k, j = int(bad[0][0]) + 1, int(bad[1][0])
        issues.append({"kind": "joint_limit", "severity": "error", "step": k, "message": f"{kin.chain.names[j]} at its limit at step {k}"})
    man = [kin.manipulability(q) for q in qs[:: max(1, len(qs) // 20)]]
    if min(man) < 2e-4:
        issues.append({"kind": "singular", "severity": "warning", "step": 0, "message": "passes close to a singular pose (arm stretched out or folded): expect slow, jerky motion"})
    grip_cmds = []
    last = None
    for g in grips:
        last = g if g is not None else last
        grip_cmds.append(last)
    return {"ok": not any(i["severity"] == "error" for i in issues), "issues": issues, "duration": float(times[-1]), "min_duration": min_dur,
            "q": qs.tolist(), "t": times.tolist(), "tcp_fk": [T_to_pose7(kin.fk(q)) for q in qs], "gripper": grip_cmds, "n_steps": len(qs) - 1}  # fmt: skip


def joint_path(q0, q1, duration: float, dt: float) -> np.ndarray:
    """Joint-space min-jerk path, including both ends."""
    n = max(2, int(round(duration / dt)) + 1)
    s = geom.quintic(np.linspace(0, 1, n))[:, None]
    return np.asarray(q0, float) + (np.asarray(q1, float) - np.asarray(q0, float)) * s


def safe_duration(q0, q1, scale: float = 0.5) -> float:
    """A duration that keeps every joint well under its speed limit (min-jerk peaks at 1.875x mean)."""
    return max(0.6, float(np.max(np.abs(np.asarray(q1) - np.asarray(q0)) * 1.875 / (VMAX * scale))))
