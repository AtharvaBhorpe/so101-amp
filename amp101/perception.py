"""Objects from one calibrated RGB camera and the table plane (no depth: AMP1's `rgb_only` setting).

Coloured things stand out from the table, the white-and-black marker board and the dark arm by
their chroma. Each blob is lifted to the table with the camera's pose: a box of height h standing
on the table and seen from an oblique camera covers the blob best for one h. For each candidate
h, the blob outline is cast onto the plane z = h (that spreads the outline towards the camera) and
onto z = 0 (away from it): the object's footprint lies inside both, so their intersection is the
footprint estimate, and the box over it is projected back and compared with the blob. The h with
the best overlap wins. Good to about a centimetre in place and 5 mm in height for boxes;
unreliable for thin, grey, black or white things: the agent fixes those with segment() and
define_object(), as AMP1's prompt tells it to.

Ids persist across looks: a new detection takes the id of the nearest known object of the same
colour (Hungarian matching on distance plus colour difference); an object out of sight keeps its
id for `KEEP_S` seconds.
"""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import geom
from .cameras import CameraModel

MIN_CHROMA = 38.0  # Lab chroma above which a pixel is "coloured"
MIN_AREA_PX = 120
HEIGHTS = np.arange(0.004, 0.121, 0.002)
KEEP_S = 10.0  # how long something out of sight stays in the model (a hand that left, a phantom)
DEPTH_MIN_H = 0.015  # stereo depth on a plain table is wrong by up to ~12 mm: only taller things count
DEPTH_MIN_AREA_PX = 600

COLOURS = [("red", 0), ("orange", 30), ("yellow", 60), ("green", 120), ("cyan", 180), ("blue", 225), ("purple", 275), ("pink", 330)]


def colour_name(bgr) -> str:
    b, g, r = [float(v) for v in bgr]
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = hsv[0] * 2.0, hsv[1] / 255, hsv[2] / 255
    if v < 0.22:
        return "black"
    if s < 0.18:
        return "white" if v > 0.75 else "grey"
    return min(COLOURS, key=lambda c: min(abs(h - c[1]), 360 - abs(h - c[1])))[0]


@dataclass
class Obj:
    id: str
    label: str
    color: tuple  # RGB 0..255
    center: np.ndarray  # footprint centre on the table (x, y) + mid height z
    size: np.ndarray  # (length along yaw, width, height)
    yaw_deg: float
    bottom_z: float
    source: str = "perception"  # perception | agent
    kind: str = "object"
    seen_t: float = field(default_factory=time.time)
    state: str = "visible"  # visible | hidden | held
    n_px: int = 0
    note: str = ""
    occluded: bool = False
    on: str | None = None  # the object it stands on, when the harness put it there (None: the table)
    keep_pose: bool = False  # a detection whose top is hidden by what stands on it: keep the pose measured before

    @property
    def top_z(self):
        return self.bottom_z + self.size[2]

    def corners(self) -> np.ndarray:
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        hx, hy = self.size[0] / 2, self.size[1] / 2
        ring = [self.center[:2] + [c * x - s * y, s * x + c * y] for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        return np.array([[*p, self.bottom_z] for p in ring] + [[*p, self.top_z] for p in ring])

    def to_json(self) -> dict:
        lo, hi = self.corners().min(axis=0), self.corners().max(axis=0)
        return {"id": self.id, "label": self.label, "color": list(self.color), "kind": self.kind, "source": self.source,
                "centroid": [float(self.center[0]), float(self.center[1]), float(self.bottom_z + self.size[2] / 2)],
                "aabb": [lo.round(4).tolist(), hi.round(4).tolist()], "size": [float(v) for v in (hi - lo)],
                "obb": {"center": [float(self.center[0]), float(self.center[1]), float(self.bottom_z + self.size[2] / 2)],
                        "size": [float(v) for v in self.size], "yaw_deg": float(self.yaw_deg)},
                "top": [float(self.center[0]), float(self.center[1]), float(self.top_z)], "state": self.state,
                "n_points": int(self.n_px), "note": self.note}  # fmt: skip


def chroma_mask(img: np.ndarray, min_chroma: float = MIN_CHROMA) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    table = np.median(lab.reshape(-1, 3), axis=0)  # the dominant colour: the table
    d = np.hypot(lab[..., 1] - table[1], lab[..., 2] - table[2])
    m = (d > min_chroma).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def arm_mask(model: CameraModel, T_cam_base: np.ndarray, capsules, shape, grow_px: int = 6) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    for p0, p1, r, _ in capsules:
        uv, z = model.project(T_cam_base, [p0, p1])
        if np.any(z < 0.03):
            continue
        th = int(model.K[0, 0] * r * 2 / max(z.mean(), 0.05)) + grow_px
        cv2.line(m, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), 255, max(th, 2))
    return m > 0


def _poly_area(p):
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def _top_face(img, blob_roi, roi):
    """The lit top face inside a blob: its brighter part, when the blob splits clearly into a bright
    and a darker part (light from above). None when it does not: then the outline alone decides."""
    if img is None:
        return None
    L = cv2.cvtColor(img[roi], cv2.COLOR_BGR2LAB)[..., 0]
    vals = L[blob_roi > 0]
    if len(vals) < 60:
        return None
    thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi, lo = vals[vals > thr], vals[vals <= thr]
    if len(hi) < 0.15 * len(vals) or len(hi) > 0.85 * len(vals) or hi.mean() - lo.mean() < 18:
        return None
    top = ((L > thr) & (blob_roi > 0)).astype(np.uint8)
    top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(top)
    if n < 2:
        return None
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def lift_blob(model: CameraModel, T_base_cam: np.ndarray, contour: np.ndarray, table_z: float, mask_shape, img=None, height: float | None = None) -> dict | None:
    """Fit a z-up box standing on the table to a blob outline. Returns centre, size, yaw, height, score.
    With the image, the lit top face is matched too: the outline alone cannot tell a cube from a
    wider, flatter box seen at a slant."""
    T_cam_base = geom.inv(T_base_cam)
    hull = cv2.convexHull(contour.reshape(-1, 1, 2)).reshape(-1, 2).astype(np.float64)
    blob = np.zeros(mask_shape[:2], np.uint8)
    cv2.fillPoly(blob, [contour.reshape(-1, 2).astype(np.int32)], 1)
    area = blob.sum()
    x0, y0, w, h = cv2.boundingRect(contour.reshape(-1, 1, 2).astype(np.int32))
    pad = 20
    roi = (slice(max(0, y0 - pad), y0 + h + pad), slice(max(0, x0 - pad), x0 + w + pad))
    blob_roi = blob[roi]
    bottom = model.to_plane(T_base_cam, hull, table_z)[:, :2]
    if np.isnan(bottom).any():
        return None
    best = None
    for hgt in HEIGHTS if height is None else [height]:  # `height`: measured (depth), not searched
        top = model.to_plane(T_base_cam, hull, table_z + hgt)[:, :2]
        if np.isnan(top).any():
            continue
        a = cv2.convexHull(top.astype(np.float32))
        b = cv2.convexHull(bottom.astype(np.float32))
        inter_area, inter = cv2.intersectConvexConvex(a, b)
        if inter is None or inter_area <= 1e-7:
            inter = a  # under a camera looking straight down the two outlines nearly coincide, and OpenCV's intersection then fails
        (cx, cy), (l, wd), ang = cv2.minAreaRect(inter.reshape(-1, 2).astype(np.float32))
        o = Obj("", "", (0, 0, 0), np.array([cx, cy, 0]), np.array([l, wd, hgt]), ang, table_z)
        uv, z = model.project(T_cam_base, o.corners())
        if np.any(z < 0.02):
            continue
        sil = np.zeros(mask_shape[:2], np.uint8)
        cv2.fillConvexPoly(sil, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        s_roi = sil[roi]
        iou = (s_roi & blob_roi).sum() / max(1, (s_roi | blob_roi).sum())
        if best is None or iou > best["iou"]:
            best = {"center": np.array([cx, cy]), "size": (l, wd), "yaw": ang, "height": hgt, "iou": float(iou)}
    if best is None:
        return None
    best = _refine(model, T_cam_base, best, table_z, blob_roi, roi, mask_shape, _top_face(img, blob_roi, roi), height)
    l, wd = best["size"]
    yaw = best["yaw"]
    if l < wd:  # long side first
        l, wd, yaw = wd, l, yaw + 90
    yaw = (yaw + 90) % 180 - 90
    best.update(size=(l, wd), yaw=yaw, area_px=int(area))
    return best


def _refine(model, T_cam_base, best, table_z, blob_roi, roi, shape, top_roi=None, height=None) -> dict:
    """Polish the box (centre, sides, turn, height) to the blob's silhouette: the intersection
    footprint above is a slight underestimate, which the height search then over-compensates."""
    from scipy.optimize import minimize

    oy, ox = roi[0].start, roi[1].start
    hh, ww = blob_roi.shape

    def iou(x):
        cx, cy, l, wd, yaw, h = x
        if l < 0.004 or wd < 0.004 or h < 0.002:
            return 1.0
        if height is not None:
            h = height
        o = Obj("", "", (0, 0, 0), np.array([cx, cy, 0]), np.array([l, wd, h]), yaw, table_z)
        uv, z = model.project(T_cam_base, o.corners())
        if np.any(z < 0.02):
            return 1.0
        sil = np.zeros((hh, ww), np.uint8)
        px = np.round(uv - [ox, oy]).astype(np.int32)
        cv2.fillConvexPoly(sil, cv2.convexHull(px), 1)
        score = (sil & blob_roi).sum() / max(1, (sil | blob_roi).sum())
        if top_roi is None:
            return -score
        tf = np.zeros((hh, ww), np.uint8)
        cv2.fillConvexPoly(tf, cv2.convexHull(px[4:]), 1)
        return -(0.6 * score + 0.4 * (tf & top_roi).sum() / max(1, (tf | top_roi).sum()))

    x0 = [*best["center"], *best["size"], best["yaw"], best["height"]]
    best = {**best, "iou": -iou(x0)}  # on the same scale as what is minimised
    res = minimize(iou, x0, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 1e-4, "maxiter": 400,
                   "initial_simplex": np.array(x0) + np.vstack([np.zeros(6), np.diag([0.004, 0.004, 0.006, 0.006, 8, 0.006])])})  # fmt: skip
    if -res.fun >= best["iou"]:
        cx, cy, l, wd, yaw, h = res.x
        best = {**best, "center": np.array([cx, cy]), "size": (abs(l), abs(wd)), "yaw": yaw, "height": max(h, 0.002) if height is None else height, "iou": float(-res.fun)}
    if top_roi is not None:  # report the outline's own overlap, as without the top face
        best["iou"] = -_refine_sil_only(model, T_cam_base, best, table_z, blob_roi, roi)
    return best


def _refine_sil_only(model, T_cam_base, best, table_z, blob_roi, roi) -> float:
    o = Obj("", "", (0, 0, 0), np.array([*best["center"], 0]), np.array([*best["size"], best["height"]]), best["yaw"], table_z)
    uv, z = model.project(T_cam_base, o.corners())
    if np.any(z < 0.02):
        return 0.0
    sil = np.zeros(blob_roi.shape, np.uint8)
    cv2.fillConvexPoly(sil, cv2.convexHull(np.round(uv - [roi[1].start, roi[0].start]).astype(np.int32)), 1)
    return -((sil & blob_roi).sum() / max(1, (sil | blob_roi).sum()))


class Tracker:
    def __init__(self):
        self.objects: dict[str, Obj] = {}
        self.agent: dict[str, Obj] = {}  # agent-defined objects: never replaced by perception
        self.forgotten: list[tuple[np.ndarray, float]] = []  # (xy, radius) places perception must not re-add
        self.n = 0
        self.notes: list[str] = []

    def new_id(self) -> str:
        self.n += 1
        return f"obj{self.n}"

    def all(self) -> list[Obj]:
        return list(self.objects.values()) + list(self.agent.values())

    def get(self, oid: str) -> Obj | None:
        return self.objects.get(oid) or self.agent.get(oid)

    def update(self, dets: list[Obj], held_id: str | None, tcp_xy=None, now: float | None = None) -> None:
        now = time.time() if now is None else now  # the robot's clock: simulated time in the simulator
        dets = [d for d in dets if not any(np.hypot(*(d.center[:2] - xy)) < r for xy, r in self.forgotten)]
        # an agent object suppresses a perceived one that is the same thing (same place, about as tall and as long),
        # not something standing on it: a cube put on a flat mat the agent defined must still be seen
        dets = [d for d in dets if not any(np.hypot(*(d.center[:2] - a.center[:2])) < max(a.size[:2]) * 0.6 and abs(d.top_z - a.top_z) < 0.01
                                           and abs(max(d.size[:2]) - max(a.size[:2])) < 0.025 for a in self.agent.values())]  # fmt: skip
        known = [o for o in self.objects.values() if o.id != held_id]
        if known and dets:
            cost = np.array([[np.hypot(*(o.center[:2] - d.center[:2])) + (0.0 if colour_name(o.color[::-1]) == colour_name(d.color[::-1]) else 0.08)
                              for d in dets] for o in known])  # fmt: skip
            rows, cols = linear_sum_assignment(cost)
            pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 0.12]
        else:
            pairs = []
        matched_d = set()
        for r, c in pairs:
            o, d = known[r], dets[c]
            matched_d.add(c)
            if d.occluded:  # the arm hides part of it: keep what was measured whole
                o.state, o.seen_t = "hidden", now
                continue
            if d.keep_pose and np.hypot(*(o.center[:2] - d.center[:2])) < 0.04:  # something stands on it: its own top is hidden
                o.state, o.seen_t = "visible", now
                continue
            d.id, d.seen_t, d.on = o.id, now, (o.on if np.hypot(*(o.center[:2] - d.center[:2])) < 0.03 else None)
            self.objects[o.id] = d
        for c, d in enumerate(dets):
            if c not in matched_d and not d.occluded:
                d.id, d.seen_t = self.new_id(), now
                self.objects[d.id] = d
        seen = {d.id for d in dets if d.id and not d.occluded} | {known[r].id for r, c in pairs}
        for oid in list(self.objects):
            o = self.objects[oid]
            if oid in seen or oid == held_id:
                continue
            if now - o.seen_t > KEEP_S:
                del self.objects[oid]
            else:
                o.state = "hidden"


def perceive(img: np.ndarray, model: CameraModel, T_base_cam: np.ndarray, table_z: float, capsules, workspace_xy, min_area: int = MIN_AREA_PX,
             stacked=(), occluders=(), height_map=None) -> tuple[list[Obj], list[str]]:  # fmt: skip
    """Coloured objects in one scene-camera image, as boxes standing on the table, or, for the
    objects the harness stacked (`stacked`: dicts with xy, colour, z = the top they stand on, r),
    on that top: from one camera, a box on a box reads as one tall box on the table otherwise."""
    T_cam_base = geom.inv(T_base_cam)
    m = chroma_mask(img)
    arm = arm_mask(model, T_cam_base, capsules, img.shape)
    for corners in occluders:  # the held object: whatever it covers is only partly seen
        uv, z = model.project(T_cam_base, corners)
        if np.all(z > 0.03):
            om = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(om, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
            arm |= cv2.dilate(om, np.ones((7, 7), np.uint8)) > 0
    arm_near = cv2.dilate(arm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m[arm] = 0
    # split by hue, so a red cube standing on a green plate is two things, not one
    hue = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)[..., 0].astype(np.float32) * 2.0
    centres = np.array([c for _, c in COLOURS], np.float32)
    d = np.abs(hue[..., None] - centres)
    cls = np.argmin(np.minimum(d, 360 - d), axis=-1)
    comps = []
    for k in np.unique(cls[m > 0]):
        mk = ((m > 0) & (cls == k)).astype(np.uint8) * 255
        mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mk)
        comps += [((lab == i).astype(np.uint8), int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    n_colour = len(comps)
    if height_map is not None:  # whatever stands up from the table, whatever its colour (pale, grey, white, black things)
        taken = cv2.dilate((m > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        arm_wide = cv2.dilate(arm.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0  # the gripper and its camera are wider than the arm model
        tall = (np.nan_to_num(height_map, nan=0.0) > DEPTH_MIN_H) & ~arm_wide & ~taken
        tall = cv2.morphologyEx(tall.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(tall)
        comps += [((lab == i).astype(np.uint8), int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= DEPTH_MIN_AREA_PX]
    out, notes = [], []
    (xmin, xmax), (ymin, ymax) = workspace_xy
    for k_comp, (comp, area) in enumerate(comps):
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        col_bgr = np.median(img[comp > 0], axis=0)
        name = colour_name(col_bgr)
        h_depth = blob_height(height_map, comp, m, arm) if height_map is not None else None
        fit = lift_blob(model, T_base_cam, cnt.reshape(-1, 2), table_z, img.shape, img, height=h_depth)
        bottom = table_z
        for st in stacked:
            if st["colour"] != name:
                continue
            f2 = lift_blob(model, T_base_cam, cnt.reshape(-1, 2), st["z"], img.shape, img)
            if f2 is not None and np.hypot(*(f2["center"] - np.asarray(st["xy"]))) < st["r"] and f2["iou"] >= 0.45:
                fit, bottom = f2, st["z"]
                break
        if fit is None or fit["iou"] < 0.45:
            continue
        cx, cy = fit["center"]
        if not (xmin <= cx <= xmax and ymin <= cy <= ymax):
            continue
        l, wd = fit["size"]
        hgt = fit["height"]
        flat = hgt < 0.012
        o = Obj("", f"{name} · {l * 100:.0f}x{wd * 100:.0f}x{hgt * 100:.0f} cm" + (" (flat)" if flat else ""), tuple(int(v) for v in col_bgr[::-1]),
                np.array([cx, cy, bottom + hgt / 2]), np.array([l, wd, hgt]), fit["yaw"], bottom, n_px=area)  # fmt: skip
        if k_comp >= n_colour:
            o.note = "found by depth, not colour: outline is rough (depth smooths edges)"
        elif h_depth is not None:
            o.note = "height from depth"
        if fit["iou"] < 0.65:
            o.note = f"rough fit ({fit['iou']:.2f}): may be two things touching, or not a box"
        if min(l, wd) < (0.015 if k_comp >= n_colour else 0.008):  # depth streaks on a plain table are long and thin
            continue  # a sliver: the visible edge of something mostly hidden
        if (arm_near & (comp > 0)).sum() > 0.05 * area:
            o.occluded = True
            o.note = "partly hidden by the arm"
        out.append(o)
    return out, notes


def blob_height(height_map: np.ndarray, comp: np.ndarray, coloured: np.ndarray, arm: np.ndarray) -> float | None:
    """How far a blob's top stands above the table right next to it, from the depth height map.
    Stereo depth on a plain table is off by up to a centimetre over long distances and smooths
    edges, so: the blob's upper heights (80th percentile of its inside) minus the median of a ring
    of bare table around it. None when depth is missing there: the outline then decides."""
    inside = cv2.erode(comp, np.ones((5, 5), np.uint8)) > 0
    if inside.sum() < 40:
        inside = comp > 0
    near = cv2.dilate(comp, np.ones((25, 25), np.uint8)) > 0
    ring = cv2.dilate(comp, np.ones((61, 61), np.uint8)) > 0
    ring &= ~near & ~(coloured > 0) & ~arm
    hi, ht = height_map[inside], height_map[ring]
    hi, ht = hi[np.isfinite(hi)], ht[np.isfinite(ht)]
    if len(hi) < 0.5 * inside.sum() or len(ht) < 200:
        return None
    h = float(np.percentile(hi, 80) - np.median(ht))
    return float(np.clip(h, 0.003, HEIGHTS[-1]))


def object_mask(img: np.ndarray, u: float, v: float, segmenter: str | None = None, color_tol: float | None = None) -> np.ndarray:
    """The mask of the object under a pixel: SAM3 when the setup has it (`perception.segmenter: sam3`), else colour."""
    if segmenter == "sam3":
        from . import sam

        r = sam.segment_point(img, u, v)
        if r is not None:
            return r[0]
    return grow_region(img, int(u), int(v), color_tol)


def grow_region(img: np.ndarray, u: int, v: int, color_tol: float | None = None, radius_px: int = 6) -> np.ndarray:
    """AMP1's segment() without depth: flood-fill from a pixel by colour. Returns a mask."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    h, w = img.shape[:2]
    u, v = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
    tol = int(255 * (color_tol if color_tol else 0.10))
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(lab.copy(), mask, (u, v), 0, (tol // 2, tol, tol), (tol // 2, tol, tol), cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8) | 8)
    m = mask[1:-1, 1:-1] > 0
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
