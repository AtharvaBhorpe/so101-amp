"""One live setup: the robot backend, the cameras, their calibration and the kinematic model.
The episode API (episode.py) and the calibration procedures both work through this."""

import json
import time
from pathlib import Path

import numpy as np
import yaml

from . import geom
from .calib import solve
from .calib import markers
from .calib.markers import Board
from .cameras import CameraModel, OakCamera, SimCameraSource, USBCamera, default_model
from .kinematics import Kinematics
from .motion import joint_path, safe_duration

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    local = path.with_name(path.stem + ".local" + path.suffix)
    return yaml.safe_load((local if local.exists() else path).read_text())


def _quad(h: int, w: int) -> np.ndarray:
    """Quadratic terms of every pixel (u, v scaled to -1..1), one row per pixel."""
    u, v = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    u, v = u.ravel(), v.ravel()
    return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])


class Session:
    def __init__(self, cfg: dict, world=None, calibration: str = "files"):
        """calibration: "files" (load config/calib), "truth" (sim only: the simulator's true
        values, for ablations), or "none"."""
        self.cfg = cfg
        rc = cfg["robot"]
        self.real = rc["kind"] != "sim"
        self.calib_dir = Path(cfg["calibration"]["dir"])
        if not self.calib_dir.is_absolute():
            self.calib_dir = ROOT / self.calib_dir
        self.board = Board(**cfg["calibration"]["board"])
        markers.CHESS = self.board.chess
        self.q_home = np.array(rc.get("q_home", [0.0, -1.70, 0.35, 1.45, 0.0]), float)
        self.jaw_max = float(rc.get("jaw_max_m", 0.055))
        self.table_clearance = float(rc.get("table_clearance_m", 0.008))
        self.dt = float(cfg["workspace"].get("control_dt", 0.05))
        self.kin = Kinematics(rc.get("tool", "stock"))
        if rc.get("joint_limits_rad"):  # the real motors' calibrated ranges, where they are tighter than the URDF's
            lim = np.array(rc["joint_limits_rad"], float)
            self.kin.lower, self.kin.upper = np.maximum(self.kin.lower, lim[:, 0]), np.minimum(self.kin.upper, lim[:, 1])
            self.kin.chain.lower, self.kin.chain.upper = self.kin.lower, self.kin.upper
        self.cams, self.models, self.roles = {}, {}, {}
        if self.real:
            from .robot.lerobot_so101 import LeRobotSO101

            self.robot = LeRobotSO101(rc)
            self.q_park = self.robot.read()["q"]  # where it rested when we connected: torque goes off on close, so go back there first
            for name, c in cfg["cameras"].items():
                oak = c.get("driver") == "oak"
                self.cams[name] = OakCamera(c["width"], c["height"], c.get("fps", 10), c.get("device")) if oak else USBCamera(c["device"], c["width"], c["height"])
                p = Path(c.get("intrinsics") or "")
                p = p if p.is_absolute() else ROOT / p
                if oak:  # undistorted on the device: the factory pinhole model is the one to use
                    self.models[name] = self.cams[name].model
                else:
                    self.models[name] = CameraModel.load(p).scaled(c["width"], c["height"]) if p.is_file() else default_model(c["width"], c["height"])
                self.roles[name] = c.get("role", "scene")
            self.world = None
        else:
            from .robot.sim import SimRobot, SimWorld

            self.world = world or SimWorld(seed=int(rc.get("seed", 0)), errors=bool(rc.get("errors", True)), tool=rc.get("tool", "stock"))
            self.world.jaw_max = self.jaw_max
            self.world.set_board(self.board)
            self.robot = SimRobot(self.world)
            for name, c in cfg["cameras"].items():
                sc = self.world.cameras[name]
                self.cams[name] = SimCameraSource(self.world, name)
                self.models[name] = CameraModel(sc.K.copy(), sc.dist.copy(), sc.size)
                self.roles[name] = c.get("role", "scene")
        self.T_base_cam = None  # scene camera pose in the base frame
        self.T_flange_wrist = None
        self.T_base_board = None
        self.table_z = 0.0
        self.table_map = None
        self.segmenter = (cfg.get("perception") or {}).get("segmenter")  # "sam3": masks from SAM3 on the GPU instead of colour flood-fill
        self.depth_bias = None  # quadratic in the pixel: what stereo depth reads too far on the bare table
        self.calibration_mode = calibration
        if calibration == "files":
            self.load_calibration()
        elif calibration == "truth":
            self.calibration_from_truth()

    # ------------------------------------------------------------------ calibration state

    def load_calibration(self) -> dict:
        d = self.calib_dir
        found = {}
        if (d / "robot.json").exists():
            self.kin.chain.offsets = np.array(json.loads((d / "robot.json").read_text())["joint_offsets_rad"])
            found["robot"] = True
        if (d / "scene_camera.json").exists():
            self.T_base_cam = np.array(json.loads((d / "scene_camera.json").read_text())["T_base_cam"])
            found["scene_camera"] = True
        if (d / "table.json").exists():
            t = json.loads((d / "table.json").read_text())
            self.T_base_board, self.table_z = np.array(t["T_base_board"]), float(t["table_z"])
            found["table"] = True
        if (d / "wrist_camera.json").exists():
            self.T_flange_wrist = np.array(json.loads((d / "wrist_camera.json").read_text())["T_flange_cam"])
            found["wrist_camera"] = True
        if (d / "depth_bias.json").exists():
            self.depth_bias = json.loads((d / "depth_bias.json").read_text())["coef"]
            found["depth_bias"] = True
        if (d / "table_map.json").exists():
            self.table_map = json.loads((d / "table_map.json").read_text())
            found["table_map"] = True
        return found

    def calibration_from_truth(self) -> None:
        w = self.world
        self.kin.chain.offsets = w.offsets.copy()
        self.T_base_cam = w.cameras["scene"].T_world_cam.copy()
        self.T_flange_wrist = w.cameras["wrist"].T_flange_cam.copy()
        self.T_base_board = w.T_base_board.copy()
        self.table_z = 0.0

    def set_calibration(self, T_base_cam=None, joint_offsets=None, T_base_board=None, table=None, T_flange_wrist=None, table_map=None):
        if T_base_cam is not None:
            self.T_base_cam = np.asarray(T_base_cam)
        if joint_offsets is not None:
            self.kin.chain.offsets = np.asarray(joint_offsets)
        if T_base_board is not None:
            self.T_base_board = np.asarray(T_base_board)
        if table is not None:
            self.table_z = float(table["table_z"])
        if T_flange_wrist is not None:
            self.T_flange_wrist = np.asarray(T_flange_wrist)
        if table_map is not None:
            self.table_map = table_map

    def board_centre_base(self) -> np.ndarray:
        if self.T_base_board is None:
            return np.array([0.22, 0.0, self.table_z])
        w, h = self.board.extent
        return geom.apply(self.T_base_board, [[w / 2, h / 2, 0]])[0]

    def correction(self, p) -> np.ndarray:
        """Expected landing error at a target (from the table map), applied near the table only."""
        if not self.table_map:
            return np.zeros(3)
        e = solve.predict_correction(self.table_map, p[:2])
        fade = float(np.clip(1.0 - (p[2] - self.table_z - 0.10) / 0.10, 0.0, 1.0))  # full within 10 cm of the table, none above 20 cm
        return e * fade

    def T_world_cam(self, name: str):
        """Camera pose in the base frame, or None if unknown."""
        if self.roles.get(name) == "wrist":
            if self.T_flange_wrist is None:
                return None
            return self.kin.flange(self.robot.read()["q"]) @ self.T_flange_wrist
        if name == self.cfg["calibration"]["scene_camera"]:
            return self.T_base_cam
        return None

    # ------------------------------------------------------------------ basics

    def frame(self, name: str):
        """A picture taken now (on the real cameras: after this call, not one queued during the last motion)."""
        return self.cams[name].read(fresh_after=time.time() if self.real else None)

    def has_depth(self, name: str) -> bool:
        return bool(getattr(self.cams.get(name), "has_depth", False))

    def depth(self, name: str, n: int = 4, fresh: bool = True):
        """Depth in metres per pixel of camera `name` (NaN where unknown), or None without a depth camera."""
        if not self.has_depth(name):
            return None
        d = self.cams[name].read_depth(fresh_after=time.time() if fresh else None, n=n)  # not fresh: the newest frame at once (the viewer)
        if self.depth_bias is not None and name == self.cfg["calibration"]["scene_camera"]:
            d = d - (_quad(*d.shape) @ np.array(self.depth_bias)).reshape(d.shape).astype(np.float32)
        return d

    def height_map(self, name: str, n: int = 4, fresh: bool = True):
        """Height above the table (metres) per pixel, from depth and the camera's pose. Absolute values are
        good to about a centimetre (stereo on a plain table); differences between neighbours are better."""
        d, T = self.depth(name, n, fresh), self.T_world_cam(name)
        if d is None or T is None:
            return None
        K = self.models[name].K
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x, y = (u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d
        return T[2, 0] * x + T[2, 1] * y + T[2, 2] * d + T[2, 3] - self.table_z

    def move_joints(self, q, duration=None):
        q0 = self.robot.read()["q"]
        dur = duration or safe_duration(q0, q, 0.4)
        path = joint_path(q0, q, dur, self.dt)
        g = np.full(len(path), self.robot.read()["gripper"])
        return self.robot.execute(path, g, self.dt)

    def home(self, duration=None):
        q0 = self.robot.read()["q"]
        # lift first when low, so the way home does not drag across the table
        T = self.kin.fk(q0)
        if T[2, 3] < self.table_z + 0.08:
            r = self.kin.ik(T[:3, 3] + [0, 0, 0.08], T[:3, 2], T[:3, 0], q_seed=q0)
            if r.ok:
                self.move_joints(r.q, 1.0)
        return self.move_joints(self.q_home, duration)

    def close(self):
        if self.real and np.max(np.abs(self.robot.read()["q"] - self.q_park)) > 0.05:
            try:  # park: closing switches torque off, and the arm would fall from wherever it is
                self.home()
                self.move_joints(self.q_park)
            except Exception as e:
                print(f"could not park the arm before torque off: {e}")
        for c in self.cams.values():
            c.close()
        self.robot.close()
