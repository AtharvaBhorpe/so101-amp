"""Calibration procedures: move the arm, take pictures, solve, save. Each works on the real arm and
on the simulator alike, and each can be run by the agent itself (`ep.calibrate_*`), the way AMP1's
agent calibrated its own cameras.

Order on a new setup (README "Calibration day"):
  0. motors         lerobot-calibrate (LeRobot's own, once per arm)
  1. intrinsics     each camera, with the ChArUco board (once per camera and resolution)
  2. scene          the tripod camera and the robot together: a marker on the gripper at ~30
                    arm poses -> camera pose in the base frame, joint offsets; and the table board
  3. wrist          the wrist camera's mount: the board seen from ~20 poses
  4. table_map      where the gripper really goes near the table, measured by the wrist camera
  relocalize        after the tripod moved: one picture of the board, no arm motion
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from .. import geom
from ..kinematics import approach_from_pitch, jaw_from_yaw
from . import solve
from .markers import Board, TagField, detect


def _save(path: Path, data: dict) -> str:
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        raise TypeError(type(v))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**data, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1, default=conv))
    return str(path)


def _safe_q(S, q, clearance: float = 0.03) -> bool:
    """Clear of the table by `clearance` and of itself."""
    from ..checks import SELF_MARGIN, SELF_PAIRS

    caps = S.kin.capsules(q)
    if not all(min(p0[2], p1[2]) - r > S.table_z + clearance for p0, p1, r, _ in caps[1:]):
        return False
    return all(geom.seg_dist(caps[i][0], caps[i][1], caps[j][0], caps[j][1]) - caps[i][2] - caps[j][2] > SELF_MARGIN for i, j in SELF_PAIRS)


def _path_safe(S, q0, q1, n: int = 12) -> bool:
    return all(_safe_q(S, q0 + (np.asarray(q1) - q0) * s, 0.01) for s in np.linspace(0, 1, n)[1:])


def random_poses(S, n: int, rng, kind: str = "scene") -> list[np.ndarray]:
    """Joint poses spread over the workspace, all clear of the table, for calibration views."""
    out = []
    tries = 0
    seed_q = None
    if kind != "scene":
        c0 = S.board_centre_base()
        a0 = np.array([0.0, 0.0, -1.0])
        seed_q = S.kin.ik(c0 + [0, 0, 0.18], a0, jaw_from_yaw(a0, 0)).q
    limit = n * 200 if kind == "scene" else n * 6
    while len(out) < n and tries < limit:
        tries += 1
        if kind == "scene":
            q = np.array([rng.uniform(-0.9, 0.9), rng.uniform(-1.3, 0.2), rng.uniform(-0.3, 1.4), rng.uniform(-1.3, 1.3), rng.uniform(-1.6, 1.6)])
            T = S.kin.fk(q)
            if not (0.08 < T[2, 3] < 0.32 and 0.10 < np.hypot(*T[:2, 3]) < 0.36 and T[0, 3] > 0.05):
                continue
            up = S.cfg["calibration"]["gripper_marker"].get("normal_tcp")  # a camera looking straight down sees the marker only when it faces up
            if up is not None and (T[:3, :3] @ up)[2] < 0.8:
                continue
        else:  # looking down at the board from 12-25 cm, tilted up to ~20 deg, turned any way
            c = S.board_centre_base() + np.r_[rng.uniform(-0.06, 0.06, 2), 0]
            h = rng.uniform(0.12, 0.25)
            tilt = math.radians(rng.uniform(0, 20))
            az = rng.uniform(0, 2 * math.pi)
            a = geom.unit([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)])
            pos = c - a * h / math.cos(tilt)
            r = S.kin.ik(pos, a, jaw_from_yaw(a, rng.uniform(-60, 60)), q_seed=seed_q, iters=80, tol_ang_deg=8)
            if r.pos_err > 0.004:
                continue
            q = r.q
        if _safe_q(S, q):
            out.append(q)
    return out


def _visit(S, q, duration=None):
    """Joint-space move to q (slow, checked against the table and the arm itself; through home
    when the straight joint move would not be clear), then let it settle."""
    q0 = S.robot.read()["q"]
    if not _path_safe(S, q0, q):
        if not (_path_safe(S, q0, S.q_home) and _path_safe(S, S.q_home, q)):
            return False
        if not S.move_joints(S.q_home).ok:
            return False
    res = S.move_joints(q, duration=duration)
    if not res.ok:
        return False
    time.sleep(0.4 if S.real else 0.0)
    return True


def calibrate_scene(S, n_poses: int = 30, seed: int = 0, solve_offsets: bool = True) -> dict:
    """The scene camera, the robot's joint offsets and the table board, from the gripper marker."""
    cam = S.cfg["calibration"]["scene_camera"]
    gm = S.cfg["calibration"]["gripper_marker"]
    board = S.board
    model = S.models[cam]
    rng = np.random.default_rng(seed)
    samples, boards = [], []
    S.home()  # the rest pose lies too low for the path checks to start from
    for q in random_poses(S, n_poses, rng, "scene"):
        if not _visit(S, q):
            continue
        img = S.frame(cam)
        dets = detect(img)
        qr = S.robot.read()["q"]
        if gm["id"] in dets:
            samples.append({"q": qr, "corners": dets[gm["id"]]})
        T, rms, nm = solve.board_pose(model, board, dets, min_markers=3)
        if T is not None and rms < 2.5:
            boards.append(T)
    kin = S.kin
    kin.chain.offsets = np.zeros(5)
    if 6 <= len(samples) < 20:
        # a second pass aimed at the camera: now that its rough place is known, choose poses that
        # turn the gripper marker towards it
        first = solve.eye_to_hand(model, kin, samples, gm["size"], solve_offsets=False)
        T_bc = first["T_base_cam"]
        for q in random_poses(S, 6 * (20 - len(samples)) + 20, rng, "scene"):
            if len(samples) >= 24:
                break
            T_m = kin.flange(q) @ first["T_flange_marker"]
            to_cam = geom.unit(T_bc[:3, 3] - T_m[:3, 3])
            uv, z = model.project(geom.inv(T_bc), T_m[:3, 3][None])
            if T_m[:3, 2] @ to_cam < 0.45 or z[0] <= 0 or not (40 < uv[0, 0] < model.size[0] - 40 and 40 < uv[0, 1] < model.size[1] - 40):
                continue
            if not _visit(S, q):
                continue
            dets = detect(S.frame(cam))
            if gm["id"] in dets:
                samples.append({"q": S.robot.read()["q"], "corners": dets[gm["id"]]})
    S.home()
    out = solve.eye_to_hand(model, kin, samples, gm["size"], solve_offsets=solve_offsets)
    if not boards:
        raise ValueError("the scene camera never saw the table board: is it in view, and are its sizes right in config?")
    T_base_board = solve._average_T([out["T_base_cam"] @ T for T in boards])
    table = solve.table_from_board(T_base_board, S.board.thickness)
    S.set_calibration(T_base_cam=out["T_base_cam"], joint_offsets=out["joint_offsets"], T_base_board=T_base_board, table=table)
    report = {"rms_px": out["rms_px"], "views_used": out["views_used"], "views_given": out["views_given"],
              "joint_offsets_deg": np.degrees(out["joint_offsets"]).round(2).tolist(), "table": table, "board_views": len(boards)}  # fmt: skip
    _save(S.calib_dir / "scene_camera.json", {"camera": cam, "T_base_cam": out["T_base_cam"], "rms_px": out["rms_px"], "views": out["views_used"]})
    _save(S.calib_dir / "robot.json", {"joint_offsets_rad": out["joint_offsets"], "T_flange_marker": out["T_flange_marker"]})
    _save(S.calib_dir / "table.json", {"T_base_board": T_base_board, **table, "board": S.cfg["calibration"]["board"]})
    report["advice"] = _advice_scene(report)
    return report


def _advice_scene(r: dict) -> str:
    if r["views_used"] < 12:
        return "few usable views: move the tripod so it sees the gripper marker from the front, and run again"
    if r["rms_px"] > 2.5:
        return ("reprojection is poor: check the marker size in config, that the marker is flat and stuck firmly, the camera's intrinsics, "
                "and that the joint directions match (amp calibrate check-joints)")  # fmt: skip
    if abs(r["table"]["tilt_deg"]) > 3:
        return "the board looks tilted against the arm's base: is the board flat, and the arm screwed down level?"
    return "good"


def relocalize(S) -> dict:
    """The tripod moved: find the scene camera again from the board alone."""
    cam = S.cfg["calibration"]["scene_camera"]
    if S.T_base_board is None:
        raise ValueError("the board's place on the table is not known yet: run the scene calibration once")
    Ts = []
    for _ in range(3):
        T, rms, n = solve.relocalize(S.models[cam], S.board, detect(S.frame(cam)), S.T_base_board)
        if T is not None and rms < 2.5:
            Ts.append(T)
    if not Ts:
        raise ValueError("the scene camera cannot see enough of the board (3+ markers): clear the view and try again")
    T = solve._average_T(Ts)
    moved = float(np.linalg.norm(T[:3, 3] - S.T_base_cam[:3, 3])) if S.T_base_cam is not None else None
    S.set_calibration(T_base_cam=T)
    _save(S.calib_dir / "scene_camera.json", {"camera": cam, "T_base_cam": T, "relocalized": True})
    check = check_scene(S)
    return {"moved_mm": None if moved is None else round(moved * 1000, 1), "check": check}


def check_scene(S) -> dict:
    """Where the model says the gripper marker is, against where the camera sees it, right now."""
    cam = S.cfg["calibration"]["scene_camera"]
    gm = S.cfg["calibration"]["gripper_marker"]
    rob = S.calib_dir / "robot.json"
    if not rob.exists():
        return {"ok": None, "why": "no robot calibration yet"}
    T_fm = np.array(json.loads(rob.read_text())["T_flange_marker"])
    dets = detect(S.frame(cam))
    if gm["id"] not in dets:
        return {"ok": None, "why": "the gripper marker is not in view; move the arm so it faces the camera"}
    from .markers import square_corners

    pts = geom.apply(S.kin.flange(S.robot.read()["q"]) @ T_fm, square_corners(gm["size"]))
    uv, _ = S.models[cam].project(geom.inv(S.T_base_cam), pts)
    err = float(np.sqrt(np.mean(np.sum((uv - dets[gm["id"]]) ** 2, axis=1))))
    return {"ok": err < 4.0, "error_px": round(err, 2)}


def survey_tags(S, size: float, frames: int = 20) -> dict:
    """Where the loose AprilTags on the table lie, from the calibrated scene camera: {id: (4, 3) base-frame
    corners}. Kept: tags that measure `size` on the table plane (one on an object or on the gripper does not)."""
    cam = S.cfg["calibration"]["scene_camera"]
    seen = {}
    for _ in range(frames):
        for k, c in detect(S.frame(cam), chess=False).items():
            seen.setdefault(k, []).append(c)
    tags = {}
    for k, cs in seen.items():
        if len(cs) < frames // 3 or np.asarray(cs[0]).shape != (4, 2):
            continue
        p = S.models[cam].to_plane(S.T_base_cam, np.mean(cs, axis=0), S.table_z)
        if np.all(np.abs(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) - size) < 0.0015):
            tags[k] = p
    return tags


def _poses_seeing(S, tags: dict, n: int, rng, want: int = 2) -> list[np.ndarray]:
    """Arm poses from which the wrist camera, as mounted by the last (or nominal) calibration, has `want` tags in view."""
    m = next(S.models[k] for k, r in S.roles.items() if r == "wrist")
    centres = np.array([np.mean(c, axis=0) for c in tags.values()])
    out = []
    for _ in range(n * 4000):
        if len(out) >= n:
            break
        q = rng.uniform(np.maximum(S.kin.lower, [-1.1, -1.4, -1.2, -0.2, -1.2]), np.minimum(S.kin.upper, [1.1, 0.6, 1.5, 1.6, 0.9]))
        T = S.kin.flange(q) @ S.T_flange_wrist
        pc = geom.apply(geom.inv(T), centres)
        near = (pc[:, 2] > 0.08) & (pc[:, 2] < 0.30)
        if near.sum() < want or S.kin.fk(q)[2, 3] < S.table_z + 0.05:
            continue
        uv, _ = m.project(geom.inv(T), centres[near])
        if np.sum(np.all((uv > 100) & (uv < np.array(m.size) - 100), axis=1)) >= want and _safe_q(S, q):
            out.append(q)
    return out


def calibrate_wrist(S, n_poses: int = 20, seed: int = 1) -> dict:
    cam = S.cfg["calibration"]["wrist_camera"]
    rng = np.random.default_rng(seed)
    samples = []
    tt = S.cfg["calibration"].get("table_tags")  # loose AprilTags instead of the board (a plain checkerboard must be seen whole)
    if tt:
        if S.T_flange_wrist is None:
            raise ValueError("table tags need a first guess of the wrist camera's mount (config/calib/wrist_camera.json)")
        S.home()
        tags = survey_tags(S, float(tt["size"]))
        if len(tags) < 4:
            raise ValueError(f"only {len(tags)} tags of {tt['size'] * 1000:.1f} mm found flat on the table; need 4+")
        board, T_bb, poses = TagField(tags), np.eye(4), _poses_seeing(S, tags, n_poses, rng)
        _save(S.calib_dir / "table_tags.json", {"tags": {str(k): v for k, v in tags.items()}})
    else:
        board, T_bb, poses = S.board, S.T_base_board, random_poses(S, n_poses, rng, "wrist")
    for q in poses:
        if not _visit(S, q):
            continue
        samples.append({"q": S.robot.read()["q"], "dets": detect(S.frame(cam), chess=not tt)})
    S.home()
    out = solve.eye_in_hand(S.models[cam], S.kin, board, samples, T_base_board=T_bb)
    S.set_calibration(T_flange_wrist=out["T_flange_cam"])
    _save(S.calib_dir / "wrist_camera.json", {"camera": cam, "T_flange_cam": out["T_flange_cam"], "rms_px": out["rms_px"], "views": out["views_used"]})
    return {"rms_px": out["rms_px"], "views_used": out["views_used"], "views_given": len(samples),
            "advice": "good" if out["rms_px"] < 2.5 * max(1.0, S.models[cam].size[0] / 640) and out["views_used"] >= 10 else "few or poor views: check the board is in view and flat"}  # fmt: skip


def calibrate_table_map(S, height: float = 0.10, grid: int = 5) -> dict:
    """Hover over a grid of points on the board, gripper pointing down, and measure with the wrist
    camera where the flange really is. The difference to the model, fitted smoothly over x, y, is
    applied to every later table-level target."""
    cam = S.cfg["calibration"]["wrist_camera"]
    if S.T_flange_wrist is None or S.T_base_board is None:
        raise ValueError("calibrate the scene and the wrist camera first")
    w, h = S.board.extent
    pts, errs = [], []
    for fx in np.linspace(0.15, 0.85, grid):
        for fy in np.linspace(0.2, 0.8, max(2, grid - 1)):
            p_board = np.array([fx * w, fy * h, 0.0])
            target = geom.apply(S.T_base_board, p_board[None])[0] + [0, 0, height]
            r = None
            for pitch in (90, 75, 60, 45, 30):  # straight down only works close in; further out the gripper leans
                a = approach_from_pitch(target[:2], pitch)
                r = S.kin.ik(target, a, None, q_seed=S.robot.read()["q"], tol_ang_deg=6)
                if r.ok:
                    break
            if r is None or not r.ok or not _safe_q(S, r.q) or not _visit(S, r.q):
                continue
            q = S.robot.read()["q"]
            meas = solve.wrist_flange_pose(S.models[cam], S.board, detect(S.frame(cam)), S.T_base_board, S.T_flange_wrist)
            if meas is None:
                continue
            model_flange = S.kin.flange(q)
            # the TCP error: the flange error carried to the tool point
            tcp_model = S.kin.fk(q)[:3, 3]
            tcp_meas = (meas @ geom.inv(model_flange) @ S.kin.fk(q))[:3, 3]
            pts.append(target[:2])
            errs.append(tcp_meas - tcp_model)
    S.home()
    if len(pts) < 6:
        raise ValueError(f"only {len(pts)} hover points were measured; need 6+")
    fit = solve.fit_correction(np.array(pts), np.array(errs))
    S.set_calibration(table_map=fit)
    _save(S.calib_dir / "table_map.json", {**fit, "height": height, "points": np.array(pts), "errors": np.array(errs)})
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in fit.items() if k != "coef"}


def calibrate_intrinsics(S, cam: str, n_views: int = 25, interval_s: float = 1.0, timeout_s: float = 180, log=print) -> dict:
    """Lens calibration: hold the ChArUco board in front of the camera and move it slowly (tilt
    it, bring it near and far, cover the corners of the image). A view is kept when the board is
    seen well and differs from the views kept so far."""
    from .markers import charuco_board

    cc = S.cfg["calibration"]["charuco"]
    board = charuco_board(tuple(cc["squares"]), cc["square"], cc["marker"])
    views, centres = [], []
    t0 = time.time()
    size = None
    while len(views) < n_views and time.time() - t0 < timeout_s:
        img = S.frame(cam)
        size = (img.shape[1], img.shape[0])
        v = solve.charuco_view(board, img)
        if v is not None and len(v[1]) >= 12:
            c = v[1].mean(axis=0)
            spread = v[1].std(axis=0).mean()
            if all(np.linalg.norm(c - c0) > 40 or abs(spread - s0) > 15 for c0, s0 in centres):
                views.append(v)
                centres.append((c, spread))
                log(f"view {len(views)}/{n_views}")
        time.sleep(interval_s if S.real else 0)
    if len(views) < 8:
        raise ValueError(f"only {len(views)} good views of the ChArUco board; need 8+ (25 is better)")
    model = solve.intrinsics(views, size)
    path = S.calib_dir / f"{cam}_intrinsics.json"
    model.save(path)
    S.models[cam] = model
    return {"rms_px": round(model.rms_px, 3), "views": len(views), "K": model.K.round(1).tolist(), "saved": str(path),
            "advice": "good" if model.rms_px < 0.8 else "high error: keep the board flat and still, light it evenly, and try again"}  # fmt: skip


def calibrate_depth(S) -> dict:
    """Stereo depth against the calibrated table: with the table bare (flat paper is fine), fit what
    depth reads too far, as a smooth function of the pixel, and store it for Session.depth to remove."""
    from ..perception import arm_mask
    from ..session import _quad

    cam = S.cfg["calibration"]["scene_camera"]
    S.depth_bias = None
    d = S.depth(cam, n=12)
    if d is None or S.T_base_cam is None:
        raise ValueError("needs a depth camera and the scene calibration")
    m, T = S.models[cam], S.T_base_cam
    h, w = d.shape
    uv = np.column_stack([c.ravel() for c in np.meshgrid(np.arange(w), np.arange(h))]).astype(float)
    table = (geom.apply(geom.inv(T), m.to_plane(T, uv, S.table_z))[:, 2]).reshape(h, w)  # depth the bare table should read
    err = d - table
    ok = np.isfinite(err) & (np.abs(err - np.nanmedian(err)) < 0.015) & ~arm_mask(m, geom.inv(T), S.kin.capsules(S.robot.read()["q"]), d.shape, 40)
    if ok.mean() < 0.2:
        raise ValueError("too little bare table in the depth image")
    A = _quad(h, w)
    coef = np.linalg.lstsq(A[ok.ravel()], err[ok], rcond=None)[0]
    left = err[ok] - A[ok.ravel()] @ coef
    S.depth_bias = coef.tolist()
    _save(S.calib_dir / "depth_bias.json", {"coef": coef})
    return {"bias_mm_before": round(float(np.median(err[ok])) * 1000, 1), "spread_mm_before": round(float(err[ok].std()) * 1000, 1),
            "spread_mm_after": round(float(left.std()) * 1000, 1), "worst_mm_after": round(float(np.percentile(np.abs(left), 99)) * 1000, 1),
            "table_pixels_used": round(float(ok.mean()), 2)}  # fmt: skip


JOINT_DIRECTIONS = [  # what +15 deg from home does, from the URDF (base frame: +x forward, +y robot's left)
    ("shoulder_pan", "the arm turns to the robot's right (towards -y)"),
    ("shoulder_lift", "the arm leans forward and down"),
    ("elbow_flex", "the forearm folds down (gripper drops about 5 cm)"),
    ("wrist_flex", "the gripper tips down"),
    ("wrist_roll", "the gripper turns: its lower jaw edge swings to the robot's right"),
]


def check_joints(S, seconds: float = 40.0, log=print) -> dict:
    """Torque off; move each joint by hand and watch its angle: it must rise when the joint moves
    the way JOINT_DIRECTIONS says. A joint that falls has the wrong sign (joint_sign in config)."""
    log("Positive direction of each joint (from the home pose):")
    for n, d in JOINT_DIRECTIONS:
        log(f"  {n:13s} + : {d}")
    if not S.real:
        return {"note": "simulator: nothing to check"}
    input("Hold the arm: torque goes OFF when you press Enter (it will drop).")
    S.robot.torque(False)
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            q = np.degrees(S.robot.read()["q"])
            log("  ".join(f"{n[:8]} {v:7.1f}" for n, v in zip(S.kin.chain.names, q)), end="\r") if log is print else log(q)
            time.sleep(0.1)
    finally:
        input("\nHold the arm: torque goes back ON when you press Enter.")
        S.robot.torque(True)
    return {"done": True}
