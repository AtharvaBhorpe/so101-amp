"""Cameras: a pinhole model with distortion, live USB capture, and the simulated cameras.

Calibration files live in config/calib/: `<name>_intrinsics.json` (written by
`amp calibrate intrinsics`, or imported from a ROS camera_info YAML such as the ones in
so_arm101_pgripper/src/so_arm101_pgripper_cameras/config) and the extrinsics written by the
other calibration steps.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geom


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    size: tuple  # (w, h)
    rms_px: float | None = None

    def scaled(self, w: int, h: int) -> "CameraModel":
        if (w, h) == tuple(self.size):
            return self
        sx, sy = w / self.size[0], h / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return CameraModel(K, self.dist.copy(), (w, h), self.rms_px)

    def project(self, T_cam_world: np.ndarray, pts) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of world points, and their depth in front of the camera."""
        pc = geom.apply(T_cam_world, np.atleast_2d(np.asarray(pts, float)))
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return uv.reshape(-1, 2), pc[:, 2]

    def rays(self, uv) -> np.ndarray:
        """Unit rays (camera frame) through pixels, distortion removed."""
        p = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        r = np.column_stack([p, np.ones(len(p))])
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def to_plane(self, T_world_cam: np.ndarray, uv, z: float = 0.0) -> np.ndarray:
        """Where rays through pixels meet the horizontal plane at height z (world frame). NaN if never."""
        d = self.rays(uv) @ T_world_cam[:3, :3].T
        o = T_world_cam[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - o[2]) / d[:, 2]
        out = o + s[:, None] * d
        out[(s <= 0) | ~np.isfinite(s)] = np.nan
        return out

    # ---------------------------------------------------------------- files

    def to_json(self) -> dict:
        return {"K": self.K.tolist(), "dist": self.dist.ravel().tolist(), "size": list(self.size), "rms_px": self.rms_px}

    @classmethod
    def from_json(cls, d: dict) -> "CameraModel":
        return cls(np.array(d["K"], float), np.array(d["dist"], float), tuple(d["size"]), d.get("rms_px"))

    @classmethod
    def load(cls, path: Path) -> "CameraModel":
        path = Path(path)
        if path.suffix in (".yaml", ".yml"):
            import yaml

            d = yaml.safe_load(path.read_text())
            return cls(np.array(d["camera_matrix"]["data"], float).reshape(3, 3), np.array(d["distortion_coefficients"]["data"], float),
                       (int(d["image_width"]), int(d["image_height"])))  # fmt: skip
        return cls.from_json(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=1))


def default_model(w: int, h: int, hfov_deg: float = 65.0) -> CameraModel:
    """A guess for an uncalibrated camera; good enough to start, not to measure with."""
    f = w / 2 / np.tan(np.radians(hfov_deg) / 2)
    return CameraModel(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5), (w, h))


class USBCamera:
    """A V4L2/USB camera read on its own thread, so `read()` returns the newest frame at once."""

    def __init__(self, device, width: int = 1280, height: int = 720, fps: int = 30, fourcc: str = "MJPG"):
        import sys

        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}: check `v4l2-ctl --list-devices` and config/robot.yaml")
        self.frame, self.t = None, 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 5:
            time.sleep(0.05)
        if self.frame is None:
            raise RuntimeError(f"camera {device} opened but sends no frames")

    def _loop(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self.frame, self.t = f, time.time()

    def read(self, fresh_after: float | None = None) -> np.ndarray:
        """Newest frame; with `fresh_after`, waits for one captured after that time (after a motion)."""
        t0 = time.time()
        while fresh_after is not None and self.t <= fresh_after + 0.05 and time.time() - t0 < 1.0:
            time.sleep(0.01)
        with self._lock:
            return self.frame.copy()

    def close(self):
        self._stop = True
        self._th.join(timeout=1.0)  # releasing while the thread is inside read() can crash
        self.cap.release()


class OakCamera:
    """A Luxonis OAK-D (Lite): the colour camera, undistorted on the device, and stereo depth aligned
    to it, so one pinhole model (factory K, no distortion) serves both. Focus is locked at the
    lens position of the factory calibration: autofocus would change K. `read_depth()` gives metres
    along the optical axis per colour pixel, NaN where stereo found nothing (plain, textureless
    surfaces, the left edge, things nearer than about 20 cm)."""

    has_depth = True

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 10, device: str | None = None):
        import depthai as dai

        self.dai = dai
        S = dai.CameraBoardSocket
        self.dev = dai.Device(dai.DeviceInfo(device)) if device else dai.Device()
        cal = self.dev.readCalibration()
        K = np.array(cal.getCameraIntrinsics(S.CAM_A, width, height), float)
        self.model = CameraModel(K, np.zeros(5), (width, height))
        self.usb = str(self.dev.getUsbSpeed()).split(".")[-1]
        self.pipe = dai.Pipeline(self.dev)
        cam = self.pipe.create(dai.node.Camera).build(S.CAM_A)
        try:
            cam.initialControl.setManualFocus(int(cal.getLensPosition(S.CAM_A)))
        except Exception:
            pass
        left = self.pipe.create(dai.node.Camera).build(S.CAM_B)
        right = self.pipe.create(dai.node.Camera).build(S.CAM_C)
        st = self.pipe.create(dai.node.StereoDepth)
        left.requestOutput((640, 400), fps=fps).link(st.left)
        right.requestOutput((640, 400), fps=fps).link(st.right)
        st.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
        st.setLeftRightCheck(True)
        st.setSubpixel(True)
        st.setDepthAlign(S.CAM_A)
        self.dsize = (width // 2, height // 2)  # stereo is 640x400: half size loses nothing and fits USB 2
        st.setOutputSize(*self.dsize)
        self.q_rgb = cam.requestOutput((width, height), fps=fps, enableUndistortion=True).createOutputQueue(maxSize=2, blocking=False)
        self.q_depth = st.depth.createOutputQueue(maxSize=2, blocking=False)
        self.pipe.start()
        self.frame, self.t, self._depth, self.t_depth = None, 0.0, None, 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        t0 = time.time()
        while (self.frame is None or self._depth is None) and time.time() - t0 < 15:
            time.sleep(0.05)
        if self.frame is None or self._depth is None:
            self.close()
            raise RuntimeError("the OAK camera opened but sends no frames (try a USB 3 port and cable)")

    def _loop(self):
        while not self._stop:
            try:
                f, d = self.q_rgb.tryGet(), self.q_depth.tryGet()
            except Exception:  # the USB link dropped: depthai reconnects by itself, so keep asking
                time.sleep(0.3)
                continue
            if f is not None:
                img = f.getCvFrame()
                with self._lock:
                    self.frame, self.t = img, time.time()
            if d is not None:
                dep = d.getFrame()
                with self._lock:
                    self._depth, self.t_depth = dep, time.time()
            if f is None and d is None:
                time.sleep(0.005)

    def read(self, fresh_after: float | None = None) -> np.ndarray:
        t0 = time.time()
        while fresh_after is not None and self.t <= fresh_after + 0.15 and time.time() - t0 < 1.5:
            time.sleep(0.01)
        if time.time() - self.t > 5.0:  # never plan on a frozen picture
            raise RuntimeError("the OAK camera has sent no picture for 5 s: check its USB cable (a USB 3 port, no hub)")
        with self._lock:
            return self.frame.copy()

    def read_depth(self, fresh_after: float | None = None, n: int = 1) -> np.ndarray:
        """Depth in metres at the colour image's size. `n` > 1: the per-pixel median of n frames."""
        t0 = time.time()
        while fresh_after is not None and self.t_depth <= fresh_after + 0.15 and time.time() - t0 < 1.5:
            time.sleep(0.01)
        frames, last = [], 0.0
        t0 = time.time()
        while len(frames) < n and time.time() - t0 < 1.0 + 0.5 * n:
            with self._lock:
                if self.t_depth > last and time.time() - self.t_depth < 5.0:  # not a frame from before a dropout
                    frames.append(self._depth.astype(np.float32))
                    last = self.t_depth
            if len(frames) < n:
                time.sleep(0.02)
        if not frames:  # the link dropped: no depth this time (callers fall back to colour)
            return np.full(self.model.size[::-1], np.nan, np.float32)
        st = np.stack(frames)
        st[st <= 0] = np.nan
        import warnings

        with warnings.catch_warnings():  # a pixel with no depth in any frame is NaN, and numpy warns about it
            warnings.simplefilter("ignore")
            d = np.nanmedian(st, axis=0) / 1000.0
        return cv2.resize(d, self.model.size, interpolation=cv2.INTER_NEAREST)

    def close(self):
        self._stop = True
        if getattr(self, "_th", None) is not None:
            self._th.join(timeout=1.0)
        for x in (self.pipe.stop, self.dev.close):
            try:
                x()
            except Exception:
                pass


class SimCameraSource:
    def __init__(self, world, name: str):
        self.world, self.name = world, name

    def read(self, fresh_after: float | None = None) -> np.ndarray:
        return self.world.render(self.name)

    def close(self):
        pass
