"""A simulated SO-101 on a table, with a webcam on a tripod and a wrist camera, for testing the
whole harness (calibration included) without hardware.

It is deliberately imperfect in the ways the real arm is:

* the encoders read the motor, not the link: each joint has a hidden homing offset (a few
  degrees) that only robot calibration finds;
* soft servos sag under gravity: the reported position lags the goal by a load-dependent amount
  (observable, so read-after-move correction fixes it);
* backlash: a small random error that nothing observes;
* the tripod camera stands wherever the episode put it, and the wrist camera sits on the gripper
  slightly off its nominal mount.

Physics is minimal on purpose: boxes stand on the table or on each other; closing the jaws
around one holds it; a jaw or the gripper pressing into a box or the table stalls the arm
(`blocked`), the way an overloaded servo does; releasing drops the box straight down.
"""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import geom
from ..kinematics import Kinematics
from .base import MoveResult, Robot

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_RAY_CACHE: dict = {}


@dataclass
class Box:
    id: str
    color: tuple  # BGR
    size: tuple  # (along x, along y, height) metres, before yaw
    xy: tuple
    yaw: float = 0.0
    z: float = 0.0  # underside height above the table
    kind: str = "cube"  # cube | plate (flat target)
    held: bool = False


@dataclass
class MarkerPlate:
    """A printed ArUco marker: square of side `size` with its centre and orientation given by T (z = normal)."""

    id: int
    size: float
    T: np.ndarray
    mount: str = "table"  # table | flange


@dataclass
class SimCamera:
    name: str
    K: np.ndarray
    dist: np.ndarray
    size: tuple  # (w, h)
    T_world_cam: np.ndarray | None = None  # fixed cameras
    T_flange_cam: np.ndarray | None = None  # wrist cameras


def default_markers(T_base_board: np.ndarray, rows: int = 3, cols: int = 4, size: float = 0.05, sep: float = 0.02, first_id: int = 0) -> list:
    """The printed marker grid lying on the table (see scripts/print_markers.py). Board frame:
    origin at the first marker's outer corner, x along columns, y along rows, z up."""
    out = []
    for r in range(rows):
        for c in range(cols):
            centre = [c * (size + sep) + size / 2, r * (size + sep) + size / 2, 0.0005]
            out.append(MarkerPlate(first_id + r * cols + c, size, T_base_board @ geom.make_T(None, centre)))
    return out


class SimWorld:
    def __init__(self, seed: int = 0, errors: bool = True, tool: str = "stock"):
        self.rng = np.random.default_rng(seed)
        self.tool = tool
        self.kin_true = Kinematics(tool)
        self.kin_nominal = Kinematics(tool)
        self.errors = errors
        r = self.rng
        self.offsets = np.radians(r.uniform(-3, 3, 5)) if errors else np.zeros(5)
        self.kin_true.chain.offsets = self.offsets
        self.sag_gain = np.array([0.0, 0.045, 0.035, 0.02, 0.0]) if errors else np.zeros(5)
        self.backlash = np.radians(0.3) if errors else 0.0
        self.q_goal = np.array([0.0, -1.70, 0.35, 1.45, 0.0])
        self.q_enc = self.q_goal.copy()
        self.backlash_now = np.zeros(5)
        self.grip_open = 1.0
        self.jaw_max = 0.055  # metres between the jaws, fully open
        self.t = 0.0
        self.boxes: list[Box] = []
        self.held: Box | None = None
        self.held_T: np.ndarray | None = None
        # where the printed board lies relative to the robot (unknown to the harness)
        yaw = math.radians(r.uniform(-4, 4))
        self.T_base_board = geom.make_T(geom.rpy(0, 0, yaw), [0.10 + r.uniform(-0.01, 0.01), -0.10 + r.uniform(-0.01, 0.01), 0.0])
        self.markers = default_markers(self.T_base_board)
        # a marker taped on the gripper for camera-to-robot calibration
        self.T_flange_gmarker = geom.make_T(geom.rpy(math.pi / 2, 0, math.pi / 2), [0.0, -0.02, -0.035])
        self.T_flange_gmarker = self.T_flange_gmarker @ geom.make_T(geom.rpy(*np.radians(r.uniform(-4, 4, 3))), r.uniform(-0.004, 0.004, 3))
        self.markers.append(MarkerPlate(40, 0.03, self.T_flange_gmarker, mount="flange"))
        self.cameras = {"scene": self._tripod_camera(), "wrist": self._wrist_camera()}

    # ------------------------------------------------------------------ setup

    def _tripod_camera(self, jitter: float = 1.0) -> SimCamera:
        r = self.rng
        eye = np.array([0.62, -0.38, 0.55]) + r.uniform(-0.06, 0.06, 3) * jitter
        target = np.array([0.24, 0.02, 0.0]) + r.uniform(-0.03, 0.03, 3) * jitter
        K = np.array([[910.0, 0, 640], [0, 910, 360], [0, 0, 1]])
        return SimCamera("scene", K, np.array([0.03, -0.05, 0, 0, 0]), (1280, 720), T_world_cam=geom.look_at(eye, target))

    def move_tripod(self) -> None:
        """Someone bumped the tripod."""
        self.cameras["scene"] = self._tripod_camera(jitter=1.0)

    def set_board(self, board) -> None:
        """Lay out the printed board from the config (rows, cols, marker size, gap)."""
        self.markers = default_markers(self.T_base_board, board.rows, board.cols, board.size, board.sep, board.first_id) + [m for m in self.markers if m.mount == "flange"]

    def _wrist_camera(self) -> SimCamera:
        r = self.rng
        if self.tool == "pgripper":
            # the NormaCore pgripper's camera as its URDF has it (pgripper_macro.xacro: mount -> camera_mount -> camera ->
            # optical frame, tilted 25 deg), with the lens measured on the real one (gripper_camera_calibration.yaml)
            T = (geom.make_T(geom.rpy(-math.pi / 2, 0, -math.pi / 2)) @ geom.make_T(geom.rpy(0.01753082, 0.00902913, 1.55365078), [0.00054014, 0.01591577, 0.01510416])
                 @ geom.make_T(geom.rpy(0, 0.436332313, 0), [-0.00484538, 0, 0.05103205]) @ geom.make_T(geom.rpy(-math.pi / 2, 0, -math.pi / 2), [0.025, 0, 0]))  # fmt: skip
            T = T @ geom.make_T(geom.rpy(*np.radians(r.uniform(-3, 3, 3))), r.uniform(-0.003, 0.003, 3))
            K = np.array([[1062.96, 0, 586.96], [0, 1061.08, 418.96], [0, 0, 1]])
            return SimCamera("wrist", K, np.array([-0.4873, 0.2233, -0.0092, 0.00087, 0]), (1280, 720), T_flange_cam=T)
        # behind and above the jaws, looking along the approach, tilted slightly back at the jaw tips
        T = geom.make_T(None, [0.0, -0.045, -0.06]) @ geom.make_T(geom.rpy(math.radians(-14), 0, 0))
        T = self.kin_true.chain.T_last_tool @ T
        T = T @ geom.make_T(geom.rpy(*np.radians(r.uniform(-3, 3, 3))), r.uniform(-0.003, 0.003, 3))
        K = np.array([[520.0, 0, 320], [0, 520, 240], [0, 0, 1]])
        return SimCamera("wrist", K, np.array([-0.08, 0.02, 0, 0, 0]), (640, 480), T_flange_cam=T)

    def add_box(self, b: Box) -> Box:
        self.boxes.append(b)
        return b

    # ------------------------------------------------------------------ the arm

    def _sag(self, q) -> np.ndarray:
        # gravity torque ~ how far the arm sticks out: shoulder and elbow lag most when stretched
        F = self.kin_nominal.frames(q)
        reach = np.hypot(F[-1][0, 3], F[-1][1, 3])
        load = 1.0 if self.held is None else 1.4
        return self.sag_gain * (reach / 0.3) * load * np.array([0, 1, -1, -1, 0])

    def q_link(self) -> np.ndarray:
        """The true link angles (what FK with the true offsets uses)."""
        return self.q_enc + self.backlash_now

    def tcp_true(self) -> np.ndarray:
        return self.kin_true.fk(self.q_link())

    def flange_true(self) -> np.ndarray:
        return self.kin_true.flange(self.q_link())

    def _collides(self, q, grip: float) -> str | None:
        caps = self.kin_true.capsules(q, grip)
        for p0, p1, rad, name in caps[1:]:
            for pt in (p0, p1, (p0 + p1) / 2):
                if pt[2] - rad < -0.002:
                    return f"{name} pressed into the table"
        for b in self.boxes:
            if b is self.held:
                continue
            centre = np.array([*b.xy, b.z + b.size[2] / 2])
            half = np.array(b.size) / 2
            for p0, p1, rad, name in caps[4:]:
                if geom.seg_box_dist(p0, p1, centre, half, b.yaw, 6) < rad - 0.004:
                    return f"{name} pressed into {b.id}"
        return None

    def step_to(self, q_goal, grip: float, dt: float) -> str | None:
        """Advance one control step towards a goal. Returns a stall reason, or None."""
        q_goal = np.asarray(q_goal, float)
        q_next = q_goal - self._sag(q_goal)
        why = self._collides(q_next + self.backlash_now, min(grip, self.grip_open))
        self.t += dt
        if why:
            return why
        self.q_goal, self.q_enc = q_goal.copy(), q_next
        self._move_jaws(grip)
        if self.held is not None:
            self._carry()
        return None

    def settle(self) -> None:
        if self.errors:
            self.backlash_now = self.rng.uniform(-1, 1, 5) * self.backlash

    def _carry(self):
        T = self.tcp_true() @ self.held_T
        b = self.held
        b.xy = (float(T[0, 3]), float(T[1, 3]))
        b.z = float(T[2, 3] - b.size[2] / 2)
        b.yaw = math.atan2(T[1, 0], T[0, 0])

    # ------------------------------------------------------------------ the jaws

    def _between_jaws(self) -> Box | None:
        T = self.tcp_true()
        tip, jaw, app = T[:3, 3], T[:3, 0], T[:3, 2]
        for b in self.boxes:
            if b.kind != "cube" or b is self.held:
                continue
            c = np.array([*b.xy, b.z + b.size[2] / 2])
            d = c - tip
            if abs(d @ app) > b.size[2] / 2 + 0.01 or abs(d @ np.cross(app, jaw)) > max(b.size[:2]) / 2:
                continue
            width = self._width_along(b, jaw)
            if abs(d @ jaw) + width / 2 <= self.jaw_max * self.grip_open / 2 + 0.004:
                return b
        return None

    @staticmethod
    def _width_along(b: Box, axis) -> float:
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        ex, ey = np.array([c, s, 0]) * b.size[0], np.array([-s, c, 0]) * b.size[1]
        return abs(ex @ axis) + abs(ey @ axis) + abs(axis[2]) * b.size[2]

    def _move_jaws(self, target: float):
        if self.held is not None:
            if target > self.grip_open + 0.02:
                self._release()
                self.grip_open = target
            return  # closing harder on what it holds changes nothing
        if target >= self.grip_open:
            self.grip_open = target
            return
        b = self._between_jaws()
        if b is None:
            self.grip_open = target
            return
        stop = min(1.0, self._width_along(b, self.tcp_true()[:3, 0]) / self.jaw_max)
        if target < stop:
            self.grip_open = stop
            self.held = b
            b.held = True
            self.held_T = geom.inv(self.tcp_true()) @ geom.make_T(geom.rpy(0, 0, b.yaw), [*b.xy, b.z + b.size[2] / 2])
        else:
            self.grip_open = target

    def _release(self):
        b = self.held
        self.held, b.held = None, False
        support = 0.0
        for o in self.boxes:
            if o is b:
                continue
            if math.hypot(o.xy[0] - b.xy[0], o.xy[1] - b.xy[1]) < max(o.size[:2]) / 2 and o.z + o.size[2] <= b.z + 0.02:
                support = max(support, o.z + o.size[2])
        b.z = support

    # ------------------------------------------------------------------ cameras

    def T_world_cam(self, name: str) -> np.ndarray:
        cam = self.cameras[name]
        return cam.T_world_cam if cam.T_world_cam is not None else self.flange_true() @ cam.T_flange_cam

    def render(self, name: str) -> np.ndarray:
        return Renderer(self, self.cameras[name], self.T_world_cam(name)).draw()


class Renderer:
    """Flat-shaded rendering with the painter's algorithm: table, printed markers, boxes, arm."""

    TABLE = (176, 196, 214)
    ARM = (40, 40, 44)

    def __init__(self, world: SimWorld, cam: SimCamera, T_world_cam: np.ndarray):
        self.w, self.cam, self.T_cw = world, cam, geom.inv(T_world_cam)
        self.size = cam.size

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        pc = geom.apply(self.T_cw, np.atleast_2d(pts))
        z = pc[:, 2]
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.cam.K, self.cam.dist)
        return uv.reshape(-1, 2), z

    def _table_mask(self, extent=((-0.3, 0.9), (-0.7, 0.7))) -> np.ndarray:
        """Pixels whose ray meets the table top within its extent (per pixel, so lens distortion
        and points behind the camera need no special care)."""
        w, h = self.size
        key = (id(self.cam), w, h)
        rays = _RAY_CACHE.get(key)
        if rays is None:
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            pts = cv2.undistortPoints(np.stack([uu, vv], -1).reshape(-1, 1, 2), self.cam.K, self.cam.dist).reshape(h, w, 2)
            rays = np.dstack([pts, np.ones((h, w))])
            _RAY_CACHE[key] = rays
        T = geom.inv(self.T_cw)
        d = rays @ T[:3, :3].T
        o = T[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -o[2] / d[..., 2]
        x, y = o[0] + s * d[..., 0], o[1] + s * d[..., 1]
        return (s > 0) & (x > extent[0][0]) & (x < extent[0][1]) & (y > extent[1][0]) & (y < extent[1][1])

    def _poly(self, img, pts3, color):
        uv, z = self.project(pts3)
        if np.any(z < 0.02):
            return
        cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), color, cv2.LINE_AA, shift=4)

    def _marker(self, img, m: MarkerPlate, T_plate):
        s = m.size / 2
        corners = geom.apply(T_plate, [[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])  # top-left first, as ArUco
        uv, z = self.project(corners)
        normal = T_plate[:3, 2]
        to_cam = geom.inv(self.T_cw)[:3, 3] - T_plate[:3, 3]
        if np.any(z < 0.02) or normal @ to_cam <= 0:
            return
        n = 200
        tex = cv2.cvtColor(cv2.aruco.generateImageMarker(ARUCO, m.id, n), cv2.COLOR_GRAY2BGR)
        tex = cv2.copyMakeBorder(tex, n // 6, n // 6, n // 6, n // 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        k = n // 6
        src = np.float32([[k, k], [k + n, k], [k + n, k + n], [k, k + n]])
        H = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
        warped = cv2.warpPerspective(tex, H, self.size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), H, self.size)
        img[mask > 128] = warped[mask > 128]

    def _box_faces(self, b: Box):
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        hx, hy, h = b.size[0] / 2, b.size[1] / 2, b.size[2]
        local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        ring = [np.array([b.xy[0] + c * x - s * y, b.xy[1] + s * x + c * y]) for x, y in local]
        bot = [np.array([*p, b.z]) for p in ring]
        top = [np.array([*p, b.z + h]) for p in ring]
        faces = [(top, np.array([0, 0, 1.0]))]
        for i in range(4):
            j = (i + 1) % 4
            n = np.cross(top[j] - top[i], bot[i] - top[i])
            faces.append(([top[i], top[j], bot[j], bot[i]], geom.unit(-n)))
        return faces

    def draw(self) -> np.ndarray:
        w, h = self.size
        img = np.full((h, w, 3), (60, 62, 66), np.uint8)
        img[self._table_mask()] = self.TABLE
        T_rob = self.w.flange_true()
        for m in self.w.markers:
            if m.mount == "table":
                self._marker(img, m, m.T)
        eye = geom.inv(self.T_cw)[:3, 3]
        light = geom.unit([0.3, -0.4, 1.0])
        items = []  # (depth, kind, payload)
        for b in self.w.boxes:
            for pts, n in self._box_faces(b):
                ctr = np.mean(pts, axis=0)
                if n @ (eye - ctr) <= 0:
                    continue
                shade = 0.55 + 0.45 * max(0.0, n @ light)
                col = tuple(int(min(255, v * shade)) for v in b.color)
                items.append((np.linalg.norm(eye - ctr), "poly", (pts, col)))
        caps = self.w.kin_true.capsules(self.w.q_link(), self.w.grip_open)
        for p0, p1, r, name in caps:
            mid = (p0 + p1) / 2
            items.append((np.linalg.norm(eye - mid), "capsule", (p0, p1, r)))
        if self.cam.T_flange_cam is None:  # the gripper marker, seen from outside
            gm = next(m for m in self.w.markers if m.mount == "flange")
            items.append((np.linalg.norm(eye - (T_rob @ gm.T)[:3, 3]) - 0.02, "marker", (gm, T_rob @ gm.T)))
        for _, kind, p in sorted(items, key=lambda it: -it[0]):
            if kind == "poly":
                self._poly(img, *p)
            elif kind == "marker":
                self._marker(img, *p)
            else:
                p0, p1, r = p
                if self.cam.T_flange_cam is not None and r > 0.02 and np.linalg.norm(p0 - eye) < 0.12:
                    continue  # the wrist camera does not see the gripper body it sits on
                uv, z = self.project([p0, p1])
                if np.any(z < 0.03):
                    continue
                th = max(2, int(self.cam.K[0, 0] * r * 2 / max(z.mean(), 0.05)))
                cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), self.ARM, th, cv2.LINE_AA)
        noise = self.w.rng.normal(0, 3, img.shape)
        return np.clip(cv2.GaussianBlur(img, (3, 3), 0) + noise, 0, 255).astype(np.uint8)


class SimRobot(Robot):
    """The Robot interface over a SimWorld. Runs as fast as it can; `t` is simulated time."""

    name = "sim"

    def __init__(self, world: SimWorld):
        self.world = world

    def read(self) -> dict:
        w = self.world
        return {"q": w.q_enc.copy(), "gripper": float(w.grip_open), "t": w.t, "holding_hint": None}

    def execute(self, path, gripper, dt, stall_check=True) -> MoveResult:
        w = self.world
        t0 = w.t
        path = np.atleast_2d(path)
        for i, (q, g) in enumerate(zip(path, gripper)):
            why = w.step_to(q, float(g), dt)
            if why:
                w.settle()
                return MoveResult(False, i - 1, f"blocked: {why}", w.q_enc.copy(), w.grip_open, w.t - t0)
        w.settle()
        return MoveResult(True, len(path) - 1, "", w.q_enc.copy(), w.grip_open, w.t - t0)

    def grip(self, target: float, timeout: float = 1.5) -> dict:
        w = self.world
        closing = target < w.grip_open - 0.02
        w._move_jaws(float(target))
        w.t += 0.6
        return {"gripper": float(w.grip_open), "stalled": bool(closing and w.held is not None)}

    def stop(self) -> None:
        pass

    def torque(self, on: bool) -> None:
        pass
