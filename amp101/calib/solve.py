"""The calibration maths, separate from collecting the data (procedures.py), so it can be tested
on synthetic data and re-run on saved captures.

1. intrinsics: ChArUco views -> K, distortion.
2. scene camera to robot (eye-to-hand) and joint offsets: a marker on the gripper seen at many
   arm poses. Unknowns: where the camera is in the base frame, where the marker sits on the
   gripper, and the homing offsets of shoulder_lift, elbow_flex and wrist_flex (shoulder_pan's
   offset only turns the whole base frame, and wrist_roll's only turns the marker, so neither can
   be seen from outside: they are held at 0 and the base frame is defined by the arm).
   Initialised by a closed-form AX = XB solve (Park & Martin), refined by bundle adjustment of marker corners.
3. table: the printed board's pose in the base frame, from the same images.
4. wrist camera (eye-in-hand): the board seen by the wrist camera at many poses.
5. table correction map: where the wrist camera says the gripper is, over a grid of hover points,
   against where the model says it is; a smooth fit of the difference.
"""

import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from .. import geom
from ..cameras import CameraModel
from ..kinematics import Kinematics
from .markers import Board, board_points, square_corners

FREE_OFFSETS = [1, 2, 3]  # shoulder_lift, elbow_flex, wrist_flex


def pnp(model: CameraModel, obj: np.ndarray, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    """T_cam_obj from matched points, and its reprojection RMS in pixels."""
    if len(obj) < 4:
        return None, math.inf
    flag = cv2.SOLVEPNP_IPPE if len(obj) == 4 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), model.K, model.dist, flags=flag)
    if not ok:
        return None, math.inf
    if len(obj) > 4:
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, model.K, model.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, model.K, model.dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return geom.T_from_cv(rvec, tvec), rms


def solve_ax_xb(As: list[np.ndarray], Bs: list[np.ndarray]) -> np.ndarray:
    """X with A X = X B for motion pairs (Park & Martin). OpenCV 5 dropped calibrateHandEye, and
    this is short enough to own."""
    from scipy.spatial.transform import Rotation

    M = np.zeros((3, 3))
    for A, B in zip(As, Bs):
        a = Rotation.from_matrix(A[:3, :3]).as_rotvec()
        b = Rotation.from_matrix(B[:3, :3]).as_rotvec()
        M += np.outer(b, a)
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-12))) @ V.T @ M.T
    U, _, Vt = np.linalg.svd(R)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    C = np.vstack([A[:3, :3] - np.eye(3) for A in As])
    d = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    t = np.linalg.lstsq(C, d, rcond=None)[0]
    return geom.make_T(R, t)


def _pairs(n: int) -> list[tuple[int, int]]:
    """Every pair of views: wide motions make the rotation well conditioned."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


# --------------------------------------------------------------------------- 1. intrinsics


def intrinsics(views: list[tuple[np.ndarray, np.ndarray]], size: tuple) -> CameraModel:
    """views: (object points (N,3), image points (N,2)) per image, e.g. from ChArUco."""
    obj = [o.astype(np.float32) for o, _ in views]
    img = [i.astype(np.float32) for _, i in views]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None, flags=cv2.CALIB_FIX_K3)
    return CameraModel(K, dist.ravel(), tuple(size), float(rms))


def charuco_view(board, img) -> tuple[np.ndarray, np.ndarray] | None:
    det = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = det.detectBoard(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < 8:
        return None
    obj, pts = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3), pts.reshape(-1, 2)


# --------------------------------------------------------------------------- 2. scene camera <-> robot


def eye_to_hand(model: CameraModel, kin: Kinematics, samples: list[dict], marker_size: float, solve_offsets: bool = True) -> dict:
    """samples: [{"q": (5,) encoder angles, "corners": (4, 2) pixels of the gripper marker}].
    Returns T_base_cam, T_flange_marker, joint offsets, and per-sample residuals."""
    sq = square_corners(marker_size)
    Ts_flange, Ts_cam_marker, keep = [], [], []
    base_offsets = kin.chain.offsets.copy()
    for i, s in enumerate(samples):
        T, rms = pnp(model, sq, s["corners"])
        if T is not None and rms < 3.0:
            Ts_cam_marker.append(T)
            Ts_flange.append(kin.flange(s["q"]))
            keep.append(i)
    if len(keep) < 6:
        raise ValueError(f"only {len(keep)} usable views of the gripper marker; need at least 6 (aim for 20+)")
    # G_i Z = Y C_i (G flange pose, Z marker on flange, Y camera in base, C marker in camera):
    # G_j^-1 G_i Z = Z C_j^-1 C_i, an AX = XB in Z
    G, C = Ts_flange, Ts_cam_marker
    prs = _pairs(len(G))
    T_flange_marker = solve_ax_xb([geom.inv(G[j]) @ G[i] for i, j in prs], [geom.inv(C[j]) @ C[i] for i, j in prs])
    T_base_cam = _average_T([g @ T_flange_marker @ geom.inv(c) for g, c in zip(G, C)])

    used = [samples[i] for i in keep]
    uv = np.vstack([s["corners"] for s in used])
    n_off = len(FREE_OFFSETS) if solve_offsets else 0

    def unpack(x):
        off = base_offsets.copy()
        if n_off:
            off[FREE_OFFSETS] += x[12:]
        return geom.T_from_vec(x[:6]), geom.T_from_vec(x[6:12]), off

    def residual(x):
        T_bc, T_fm, off = unpack(x)
        kin.chain.offsets = off
        T_cb = geom.inv(T_bc)
        pts = np.vstack([geom.apply(T_cb @ kin.flange(s["q"]) @ T_fm, sq) for s in used])
        proj, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), model.K, model.dist)
        r = (proj.reshape(-1, 2) - uv).ravel()
        if n_off:
            r = np.concatenate([r, (x[12:] / math.radians(5)) * 0.5])  # a weak pull towards the nominal zero
        return r

    x0 = np.concatenate([geom.vec_from_T(T_base_cam), geom.vec_from_T(T_flange_marker), np.zeros(n_off)])
    res = least_squares(residual, x0, loss="soft_l1", f_scale=2.0)
    T_bc, T_fm, off = unpack(res.x)
    kin.chain.offsets = off
    r = residual(res.x)[: len(uv) * 2].reshape(-1, 2)
    per = np.sqrt(np.mean(np.sum(r.reshape(len(used), 4, 2) ** 2, axis=2), axis=1))
    return {"T_base_cam": T_bc, "T_flange_marker": T_fm, "joint_offsets": off, "rms_px": float(np.sqrt(np.mean(np.sum(r**2, axis=1)))),
            "per_view_rms_px": per.tolist(), "views_used": len(used), "views_given": len(samples)}  # fmt: skip


def _average_T(Ts: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    R = Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
    return geom.make_T(R, np.median([T[:3, 3] for T in Ts], axis=0))


# --------------------------------------------------------------------------- 3. the table


def board_pose(model: CameraModel, board: Board, dets: dict, min_markers: int = 2) -> tuple[np.ndarray | None, float, int]:
    """T_cam_board from one image's detections; (None, inf, n) when too few markers are seen."""
    obj, img = board_points(board, dets)
    n = len(obj) // 4
    if n < min_markers:
        return None, math.inf, n
    T, rms = pnp(model, obj, img)
    return T, rms, n


def table_from_board(T_base_board: np.ndarray, thickness: float = 0.0) -> dict:
    """The table plane in the base frame: height under the base and its tilt."""
    n = T_base_board[:3, 2]
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    return {"table_z": float(T_base_board[2, 3]) - thickness, "tilt_deg": tilt, "normal": n.tolist()}


def relocalize(model: CameraModel, board: Board, dets: dict, T_base_board: np.ndarray) -> tuple[np.ndarray | None, float, int]:
    """The scene camera's pose from the table board alone (the tripod moved; the robot and board did not)."""
    T_cam_board, rms, n = board_pose(model, board, dets, min_markers=3)
    if T_cam_board is None:
        return None, rms, n
    return T_base_board @ geom.inv(T_cam_board), rms, n


# --------------------------------------------------------------------------- 4. wrist camera


def eye_in_hand(model: CameraModel, kin: Kinematics, board: Board, samples: list[dict], T_base_board: np.ndarray | None = None) -> dict:
    """samples: [{"q": (5,), "dets": {id: corners}}] from the wrist camera.
    Returns T_flange_cam (and the board pose it implies), refined by reprojection."""
    Tf, Tcb, used = [], [], []
    for s in samples:
        T, rms, n = board_pose(model, board, s["dets"], min_markers=2)
        if T is not None and rms < 3:
            Tf.append(kin.flange(s["q"]))
            Tcb.append(T)
            used.append(s)
    if len(used) < 6:
        raise ValueError(f"the wrist camera saw the board well in only {len(used)} poses; need 6+ (aim for 15+)")
    # G_i X C_i = B (board fixed): G_j^-1 G_i X = X C_j C_i^-1
    prs = _pairs(len(Tf))
    X = solve_ax_xb([geom.inv(Tf[j]) @ Tf[i] for i, j in prs], [Tcb[j] @ geom.inv(Tcb[i]) for i, j in prs])
    B = T_base_board if T_base_board is not None else _average_T([F @ X @ C for F, C in zip(Tf, Tcb)])
    obs = [board_points(board, s["dets"]) for s in used]
    fix_board = T_base_board is not None

    def residual(x):
        X_ = geom.T_from_vec(x[:6])
        B_ = B if fix_board else geom.T_from_vec(x[6:12])
        r = []
        for F, (obj, img) in zip(Tf, obs):
            T_cam_board = geom.inv(F @ X_) @ B_
            proj, _ = cv2.projectPoints(geom.apply(T_cam_board, obj).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), model.K, model.dist)
            r.append((proj.reshape(-1, 2) - img).ravel())
        return np.concatenate(r)

    x0 = geom.vec_from_T(X) if fix_board else np.concatenate([geom.vec_from_T(X), geom.vec_from_T(B)])
    res = least_squares(residual, x0, loss="soft_l1", f_scale=2.0)
    X = geom.T_from_vec(res.x[:6])
    if not fix_board:
        B = geom.T_from_vec(res.x[6:12])
    r = residual(res.x).reshape(-1, 2)
    return {"T_flange_cam": X, "T_base_board": B, "rms_px": float(np.sqrt(np.mean(np.sum(r**2, axis=1)))), "views_used": len(used)}


def wrist_flange_pose(model: CameraModel, board: Board, dets: dict, T_base_board: np.ndarray, T_flange_cam: np.ndarray) -> np.ndarray | None:
    """Where the flange really is, measured by the wrist camera looking at the board."""
    T_cam_board, rms, n = board_pose(model, board, dets, min_markers=2)
    if T_cam_board is None or rms > 3:
        return None
    return T_base_board @ geom.inv(T_cam_board) @ geom.inv(T_flange_cam)


# --------------------------------------------------------------------------- 5. table correction map


def _features(xy: np.ndarray, order: int = 2) -> np.ndarray:
    x, y = xy[:, 0], xy[:, 1]
    f = [np.ones_like(x), x, y]
    if order >= 2:
        f += [x * x, x * y, y * y]
    return np.column_stack(f)


def fit_correction(points: np.ndarray, errors: np.ndarray, ridge: float = 1e-4) -> dict:
    """points (N, 2) commanded table x, y; errors (N, 3) measured minus commanded TCP position.
    A quadratic in x, y per axis: smooth, cannot chase noise with 9+ points."""
    order = 2 if len(points) >= 12 else 1  # a plane until there are twice as many points as a quadratic's terms
    A = _features(points, order)
    coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ errors)
    resid = errors - A @ coef
    return {"coef": coef.tolist(), "order": order, "rms_before_mm": float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))) * 1000,
            "rms_after_mm": float(np.sqrt(np.mean(np.sum(resid**2, axis=1)))) * 1000, "n": int(len(points))}  # fmt: skip


def predict_correction(model: dict | None, xy) -> np.ndarray:
    """Expected error (3,) at a table point: command target - error to land on target."""
    if not model:
        return np.zeros(3)
    return (_features(np.atleast_2d(np.asarray(xy, float)[:2]), model.get("order", 2)) @ np.array(model["coef"]))[0]
