"""`rh`, the robot SDK as the agent's kernel sees it, and `ep`, its episode. Calls go to the episode
server (server.py) holding the robot, the cameras and the scene, so state survives between cells
and between processes. Names and conventions follow AMP1's SDK (see agent/reference_basic.md and
agent/reference_assistive.md)."""

import math
import os
from multiprocessing.connection import Client

import numpy as np

from . import motion

def _authkey() -> bytes:
    """The key both ends of the local sockets use: AMP_AUTHKEY, else a random one kept in
    ~/.config/so101-amp/authkey (readable by you only). The sockets carry pickles, and the kernel
    runs code: with a key everyone knows, any program on the machine could drive the arm."""
    if os.environ.get("AMP_AUTHKEY"):
        return os.environ["AMP_AUTHKEY"].encode()
    import secrets
    from pathlib import Path

    f = Path.home() / ".config" / "so101-amp" / "authkey"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(16))
        except FileExistsError:  # another process made it just now
            import time

            time.sleep(0.2)
    return f.read_text().strip().encode()


ADDRESS = ("127.0.0.1", int(os.environ.get("AMP_PORT", "6011")))
AUTHKEY = _authkey()


class HarnessError(Exception):
    def __init__(self, message, reply=None):
        super().__init__(message)
        self.message, self.reply, self.status = message, reply, 409


class EpisodeOver(HarnessError):
    pass


# --------------------------------------------------------------------------- objects


class OBB:
    def __init__(self, center, size, yaw_deg=0.0):
        self.center, self.size, self.yaw_deg = np.asarray(center, float), np.asarray(size, float), float(yaw_deg)

    @property
    def R(self):
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    @property
    def long_axis(self):
        return self.R[:, 0] if self.size[0] >= self.size[1] else self.R[:, 1]

    @property
    def short_axis(self):
        return self.R[:, 1] if self.size[0] >= self.size[1] else self.R[:, 0]

    @property
    def long_yaw_deg(self):
        a = self.long_axis
        return math.degrees(math.atan2(a[1], a[0]))

    @property
    def top_z(self):
        return float(self.center[2] + self.size[2] / 2)

    @property
    def bottom_z(self):
        return float(self.center[2] - self.size[2] / 2)

    def corners(self):
        h = self.size / 2
        loc = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        return loc @ self.R.T + self.center

    def footprint(self):
        return self.corners()[:4, :2]

    def contains(self, pts, margin=0.0):
        loc = (np.atleast_2d(pts) - self.center) @ self.R
        return np.all(np.abs(loc) <= self.size / 2 + margin, axis=1)

    def to_json(self):
        return {"center": self.center.tolist(), "size": self.size.tolist(), "yaw_deg": self.yaw_deg}

    def __repr__(self):
        return f"OBB(center={np.round(self.center, 3).tolist()}, size={np.round(self.size, 3).tolist()}, yaw_deg={self.yaw_deg:.1f})"


class Obj:
    def __init__(self, d: dict):
        self._d = d
        self.id, self.label, self.color, self.kind, self.source = d["id"], d["label"], tuple(d["color"]), d["kind"], d["source"]
        self.centroid, self.aabb, self.size = np.array(d["centroid"]), [np.array(d["aabb"][0]), np.array(d["aabb"][1])], np.array(d["size"])
        self.top = np.array(d["top"])
        self.obb = OBB(**d["obb"])
        self.state, self.note, self.n_points = d.get("state"), d.get("note", ""), d.get("n_points", 0)

    @property
    def top_z(self):
        return float(self.aabb[1][2])

    @property
    def bottom_z(self):
        return float(self.aabb[0][2])

    def to_json(self):
        return dict(self._d)

    def __repr__(self):
        return f"Obj({self.id}, {self.label!r}, centroid={np.round(self.centroid, 3).tolist()}, {self.state})"


class Objects(list):
    def __init__(self, items, notes=()):
        super().__init__(Obj(d) if isinstance(d, dict) else d for d in items)
        self.notes = list(notes)

    def __getitem__(self, k):
        if isinstance(k, str):
            for o in self:
                if o.id == k:
                    return o
            raise KeyError(k)
        return super().__getitem__(k)

    def get(self, k):
        try:
            return self[k]
        except KeyError:
            return None

    def ids(self):
        return [o.id for o in self]

    def find(self, label=None, color=None, kind=None, near=None, min_size=None, max_size=None):
        out = [o for o in self if (label is None or label.lower() in o.label.lower()) and (color is None or o.label.lower().startswith(color.lower()))
               and (kind is None or o.kind == kind) and (min_size is None or np.all(o.size >= min_size)) and (max_size is None or np.all(o.size <= max_size))]  # fmt: skip
        if near is not None:
            out.sort(key=lambda o: np.linalg.norm(o.centroid - np.asarray(near, float)))
        return Objects(out)

    def nearest(self, point, kind=None, max_dist=None):
        c = [o for o in self if kind is None or o.kind == kind]
        if not c:
            return None
        o = min(c, key=lambda o: np.linalg.norm(o.centroid - np.asarray(point, float)))
        return None if max_dist is not None and np.linalg.norm(o.centroid - np.asarray(point, float)) > max_dist else o


class Camera:
    def __init__(self, d):
        from .cameras import CameraModel

        self.name, self.K, self.T_world_cam = d["name"], np.array(d["K"]), np.array(d["T_world_cam"])
        self._m = CameraModel(self.K, np.array(d["dist"]), tuple(d["size"]))

    def project(self, xyz):
        uv, z = self._m.project(np.linalg.inv(self.T_world_cam), np.atleast_2d(xyz))
        return uv, z

    def ray(self, u, v):
        return self.T_world_cam[:3, :3] @ self._m.rays([[u, v]])[0], self.T_world_cam[:3, 3]

    def unproject(self, u, v, z):
        """The point at camera depth z (metres along the optical axis) under pixel (u, v)."""
        r = self._m.rays([[u, v]])[0]
        return self.T_world_cam[:3, :3] @ (r / r[2] * z) + self.T_world_cam[:3, 3]

    def to_plane(self, u, v, z_world):
        return self._m.to_plane(self.T_world_cam, [[u, v]], z_world)[0]


class Candidates(list):
    def __init__(self, d):
        super().__init__(d["candidates"])
        self.feasible, self.best, self.message = d["feasible"], d["best"], d["message"]

    def table(self, n=8):
        return "\n".join(f"{i}: ok={c['ok']} score={c['score']} {c.get('notes', '')}" for i, c in enumerate(self[:n]))


class Verified:
    def __init__(self, d):
        self._d = d
        self.ok, self.object, self.chosen, self.message = d.get("ok"), d.get("object"), d.get("chosen"), d.get("message")
        self.attempts, self.steps_left = d.get("attempts", []), d.get("steps_left")

    def __bool__(self):
        return self.ok is True

    def __repr__(self):
        return f"Verified(ok={self.ok}, object={self.object}, {self.message!r}, attempts={[(a.get('stage'), a.get('ok'), a.get('why')) for a in self.attempts]})"


# --------------------------------------------------------------------------- the episode


class Episode:
    def __init__(self, address=ADDRESS, authkey=AUTHKEY):
        self._conn = Client(address, authkey=authkey)
        self._pending = False
        self.resolved = []

    def _call(self, name, *args, **kwargs):
        if self._pending:  # a call interrupted earlier (cell timeout): its reply comes first; wait for it and drop it
            self._conn.recv()
            self._pending = False
        self._conn.send((name, args, kwargs))
        try:
            ok, val = self._conn.recv()
        except KeyboardInterrupt:
            # the robot finishes the motion it was given; the next call waits for it, so replies never get out of step
            self._pending = True
            raise
        if not ok:
            kind, msg = val
            raise (EpisodeOver if kind == "EpisodeOver" else HarnessError)(msg)
        return val

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self._call(name, *a, **k)

    # wrapped replies
    def objects(self):
        obs = self._call("observe")
        return Objects(self._call("objects"), obs.get("perception_notes", ()))

    def reperceive(self):
        return Objects(self._call("reperceive"))

    def segment(self, *a, **k):
        return Obj(self._call("segment", *a, **k))

    def define_object(self, *a, **k):
        if isinstance(k.get("obb"), OBB):
            k["obb"] = k["obb"].to_json()
        return Obj(self._call("define_object", *a, **k))

    def camera(self, cam, depth=False):
        return Camera(self._call("camera", cam))

    def grasps(self, obj, **k):
        return Candidates(self._call("grasps", _id(obj), **k))

    def places(self, obj=None, **k):
        return Candidates(self._call("places", _id(obj) if obj is not None else None, **k))

    def pick_verified(self, obj, **k):
        return Verified(self._call("pick_verified", _id(obj), **k))

    def place_verified(self, obj=None, **k):
        if "target" in k:
            k["target"] = _id(k["target"])
        return Verified(self._call("place_verified", _id(obj) if obj is not None else None, **k))

    def close(self):
        self._conn.close()


def _id(o):
    return o.id if isinstance(o, Obj) else o


def connect(address=ADDRESS, authkey=AUTHKEY) -> Episode:
    return Episode(address, authkey)


# --------------------------------------------------------------------------- pose helpers (pure)

top_down = motion.top_down
pose_from_axes = motion.pose_from_axes
pose_to_T = motion.pose7_to_T
T_to_pose = motion.T_to_pose7


def waypoint(t, pose7, gripper=None):
    w = {"t": float(t), "pos": [float(v) for v in pose7[:3]], "quat": [float(v) for v in pose7[3:7]]}
    if gripper is not None:
        w["gripper"] = float(gripper)
    return w


def waypoint_top_down(t, pos, yaw_deg=0.0, gripper=None):
    return waypoint(t, top_down(pos, yaw_deg), gripper)


def offset_pose(pose7, dx=0.0, dy=0.0, dz=0.0, frame="world"):
    T = pose_to_T(pose7)
    d = np.array([dx, dy, dz])
    T[:3, 3] += d if frame == "world" else T[:3, :3] @ d
    return T_to_pose(T)


def approach_axis(pose7):
    return pose_to_T(pose7)[:3, 2]


def finger_yaw(pose7):
    j = pose_to_T(pose7)[:3, 0]
    return math.degrees(math.atan2(j[1], j[0]))


def explain(reply):
    errs = [i["message"] for i in reply.get("issues", []) if i.get("severity") == "error"]
    return "; ".join(errs) if errs else "ok"


def issues(reply, severity="error"):
    return [i["message"] for i in reply.get("issues", []) if severity is None or i.get("severity") == severity]


def relation(a, b, min_overlap=0.8, tol=0.015):
    from .assist import relation as rel

    return rel(a.to_json() if isinstance(a, Obj) else a, b.to_json() if isinstance(b, Obj) else b, min_overlap, tol)


def color_name(rgb):
    from .perception import colour_name

    return colour_name(np.asarray(rgb)[::-1])


def crop(img, center_uv, size=(320, 180)):
    u, v = int(center_uv[0]), int(center_uv[1])
    w, h = size
    return np.asarray(img)[max(0, v - h // 2) : v + h // 2, max(0, u - w // 2) : u + w // 2]


def grid(images, cols=2, titles=None):
    import cv2

    from .render import grid as g

    return g([cv2.cvtColor(np.asarray(i), cv2.COLOR_RGB2BGR) for i in images], cols, titles)[..., ::-1]
