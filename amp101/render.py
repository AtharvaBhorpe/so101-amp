"""What the agent looks at besides raw images: annotated camera images (3D things drawn on the
real picture), renders of the scene model from virtual viewpoints (AMP1's render/views/closeup),
and plans drawn as a TCP path with ghost arms."""

import math

import cv2
import numpy as np

from . import geom
from .cameras import CameraModel

GREEN, RED, BLUE, CYAN, ORANGE, WHITE, YELLOW = (60, 220, 60), (60, 60, 230), (230, 140, 40), (230, 200, 0), (40, 140, 255), (255, 255, 255), (0, 220, 255)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _text(img, s, org, color=WHITE, scale=0.45):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class Drawer:
    """Draws base-frame geometry onto an image seen by a camera at T_base_cam."""

    def __init__(self, img, model: CameraModel, T_base_cam):
        self.img = img.copy()
        self.model, self.T_cb = model, geom.inv(T_base_cam)

    def px(self, pts):
        uv, z = self.model.project(self.T_cb, pts)
        return uv, z

    def box(self, corners8, color, label=None):
        uv, z = self.px(corners8)
        if np.any(z < 0.02):
            return
        p = [tuple(np.round(u).astype(int)) for u in uv]
        for a, b in EDGES:
            cv2.line(self.img, p[a], p[b], color, 1, cv2.LINE_AA)
        if label:
            top = uv[4:]
            _text(self.img, label, (top[:, 0].max() + 4, top[:, 1].min() + 8), color)

    def point(self, xyz, color=CYAN, label=None, r=4):
        uv, z = self.px([xyz])
        if z[0] < 0.02:
            return
        c = tuple(np.round(uv[0]).astype(int))
        cv2.circle(self.img, c, r + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(self.img, c, r, color, -1, cv2.LINE_AA)
        if label:
            _text(self.img, label, (c[0] + 7, c[1] - 7), color)

    def path(self, pts, color=CYAN, thickness=2):
        uv, z = self.px(pts)
        ok = z > 0.02
        for i in range(len(uv) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(self.img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), color, thickness, cv2.LINE_AA)

    def arm(self, capsules, color=(70, 70, 70), alpha=0.55):
        layer = self.img.copy()
        for p0, p1, r, _ in capsules:
            uv, z = self.px([p0, p1])
            if np.any(z < 0.03):
                continue
            th = max(2, int(self.model.K[0, 0] * r * 2 / max(z.mean(), 0.05)))
            cv2.line(layer, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), color, th, cv2.LINE_AA)
        self.img = cv2.addWeighted(layer, alpha, self.img, 1 - alpha, 0)

    def gripper(self, T_tcp, opening_m: float, color=ORANGE, label=None):
        """The two finger pads at a TCP pose, opened `opening_m` apart."""
        j, a = T_tcp[:3, 0], T_tcp[:3, 2]
        side = np.cross(a, j)
        tip = T_tcp[:3, 3]
        for s in (1, -1):
            c = tip + s * j * (opening_m / 2 + 0.005)
            quad = [c + dj * j * 0.005 + ds * side * 0.011 + da * a * 0.0 for dj, ds, da in ((1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0))]
            back = [p - a * 0.035 for p in quad]
            self.box(np.array(quad + back), color)
        self.path([tip - a * 0.05, tip], color, 1)
        if label:
            self.point(tip, color, label, 3)


def annotate(img, model: CameraModel, T_base_cam, objects=(), points=(), boxes=(), plan=None, poses=(), grippers=(), capsules=None, held=None):
    """AMP1's annotate(): the real camera image with 3D items drawn on it."""
    d = Drawer(img, model, T_base_cam)
    if capsules is not None:
        d.arm(capsules)
    for o in objects:
        col = YELLOW if o.source == "agent" else (ORANGE if o.id == held else GREEN)
        d.box(o.corners(), col, f"{o.id} {o.label.split(' ·')[0]}")
    for b in boxes:
        d.box(np.asarray(b["corners"]), tuple(b.get("color", BLUE)), b.get("label"))
    for p in points:
        if isinstance(p, dict):
            d.point(p["xyz"], tuple(p.get("color", CYAN)), p.get("label"))
        else:
            d.point(p)
    if plan is not None and plan.get("tcp_fk"):
        pts = np.array([q[:3] for q in plan["tcp_fk"]])
        d.path(pts, BLUE if plan.get("ok") else RED, 2)
        d.point(pts[0], BLUE, "start")
        d.point(pts[-1], RED, "end")
    for pose in poses:
        T = pose if np.asarray(pose).shape == (4, 4) else _T(pose)
        d.gripper(T, 0.04)
    for g in grippers:
        d.gripper(g["T"], g.get("opening", 0.04), tuple(g.get("color", ORANGE)), g.get("label"))
    return d.img


def _T(pose7):
    from .motion import pose7_to_T

    return pose7_to_T(pose7)


# --------------------------------------------------------------------------- virtual views


VIEWS = {  # (azimuth from +x, elevation) around the workspace centre
    "iso": (215, 40), "top": (180, 89), "front": (0, 15), "side": (90, 15), "back": (180, 20),
}


def virtual_camera(view, target=(0.22, 0.0, 0.03), distance=0.75, size=(960, 540), fov_deg=50):
    if isinstance(view, dict):  # {"target", "azimuth_deg", "elevation_deg", "distance", "fov_deg"}
        target = view.get("target", target)
        az, el = view.get("azimuth_deg", 215), view.get("elevation_deg", 40)
        distance, fov_deg = view.get("distance", distance), view.get("fov_deg", fov_deg)
    else:
        az, el = VIEWS[view]
    az, el = math.radians(az), math.radians(el)
    t = np.asarray(target, float)
    eye = t + distance * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    up = (0, 0, 1) if el < math.radians(85) else (-1, 0, 0)
    T = geom.look_at(eye, t, up)
    f = size[0] / 2 / math.tan(math.radians(fov_deg) / 2)
    return CameraModel(np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]]), np.zeros(5), size), T


def render_model(objects, capsules, view="iso", size=(960, 540), table_z=0.0, plan=None, ghosts=(), highlight=(), extra=None, title=None):
    """The scene model (boxes, the arm as capsules, the table grid) from a virtual viewpoint."""
    model, T = virtual_camera(view, size=size)
    img = np.full((size[1], size[0], 3), 245, np.uint8)
    d = Drawer(img, model, T)
    for x in np.arange(-0.1, 0.51, 0.05):  # a 5 cm grid on the table, base at the origin
        d.path(np.array([[x, -0.3, table_z], [x, 0.3, table_z]]), (215, 215, 215), 1)
    for y in np.arange(-0.3, 0.31, 0.05):
        d.path(np.array([[-0.1, y, table_z], [0.5, y, table_z]]), (215, 215, 215), 1)
    d.path(np.array([[0, 0, table_z], [0.1, 0, table_z]]), (40, 40, 220), 2)
    d.path(np.array([[0, 0, table_z], [0, 0.1, table_z]]), (40, 180, 40), 2)
    for q_caps in ghosts:
        d.arm(q_caps, (180, 160, 140), 0.35)
    d.arm(capsules, (60, 60, 60), 0.7)
    for o in objects:
        col = ORANGE if o.id in highlight else ((40, 160, 220) if o.source == "agent" else (60, 150, 60))
        d.box(o.corners(), col, o.id)
    if plan is not None and plan.get("tcp_fk"):
        pts = np.array([q[:3] for q in plan["tcp_fk"]])
        d.path(pts, (220, 120, 40) if plan.get("ok") else (40, 40, 220), 2)
    if extra:
        extra(d)
    if title:
        _text(d.img, title, (8, 20), (30, 30, 30), 0.55)
    return d.img


def grid(images, cols=2, titles=None, cell=(640, 360)):
    tiles = []
    for i, im in enumerate(images):
        t = cv2.resize(im, cell)
        if titles and i < len(titles) and titles[i]:
            _text(t, titles[i], (8, 20))
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)
