"""AMP1's assistive harness for the SO-101: grasp and place proposals, planned picks, places and
moves, and verified pick and place with retries. Same names and replies as AMP1's
(_sdk_amp1_assistive), scaled to a small 5-joint arm with a 5.5 cm gripper:

* grasps are top-down where the arm can point straight down, leaning towards the base further
  out (90, 75, 60, 45 deg), closing across a side the jaws can span;
* transit lifts to a safe height over everything in the way, moves across, and comes down
  (a "lift-over" path: the arm is too small for anything cleverer to pay off);
* every planned segment is checked: reach, speed, joint limits, and the arm's capsules against
  the table and the scene's boxes (the object being picked is allowed between the jaws).
"""

import math
import time
import uuid

import cv2
import numpy as np

from . import geom, motion
from .episode import Episode, HarnessError
from .kinematics import approach_from_pitch as _afp

APPROACH = 0.06  # pregrasp back-off along the approach, m
OPEN_SPARE = 0.016  # the jaws open this much wider than the side they close across (not all the way: neighbours)
LIFT = 0.08
SAFE_ABOVE = 0.05  # transit clears the tallest thing on the way by this
SPEED = 0.15  # m/s for transits at speed_scale 1
SLOW = 0.04  # m/s near contact
PITCHES = (90, 75, -75, 60, -60, 45)  # negative: leaning back towards the base (helps close to it)
_max = max  # grasps()/places() take a `max` argument, as AMP1's do


def approach_from_pitch(xy, pitch):
    """90 = straight down; positive leans out away from the base, negative leans back towards it."""
    a = _afp(xy, abs(pitch))
    if pitch < 0:
        a[:2] = -a[:2]
    return a


def _jaw_for(approach, want) -> np.ndarray:
    a = geom.unit(approach)
    j = np.asarray(want, float) - (np.asarray(want, float) @ a) * a
    if np.linalg.norm(j) < 1e-6:
        j = np.cross([0, 0, 1.0], a)
    return geom.unit(j)


def _T(pos, approach, jaw) -> np.ndarray:
    a = geom.unit(approach)
    j = _jaw_for(a, jaw)
    return geom.make_T(np.column_stack([j, np.cross(a, j), a]), pos)


def _ik(ep: Episode, T, seed=None):
    return ep.S.kin.ik(T[:3, 3] - ep.S.correction(T[:3, 3]), T[:3, 2], T[:3, 0], q_seed=seed, tol_ang_deg=6)


def _open_for(ep, width) -> float:
    """Jaw opening (0 closed .. 1 open) for a side `width` wide, with OPEN_SPARE to spare."""
    return float(np.clip((width + OPEN_SPARE) / ep.S.jaw_max, 0.3, 1.0))


def _pre_ik(ep, T, q_seed):
    """The approach start: APPROACH back along the approach, shorter where that is out of reach
    (pointing down high up close to the base, say). Returns (T_pre, ik result, back-off)."""
    rp = None
    for back in (APPROACH, 0.04, 0.025):
        pre = T.copy()
        pre[:3, 3] -= T[:3, 2] * back
        rp = _ik(ep, pre, q_seed)
        if rp.ok:
            return pre, rp, back
    return pre, rp, back


def _min_clearance(ep, q, ignore, gripper_open=None) -> float:
    c = ep.check(q=q, held=False, ignore=ignore, gripper_open=gripper_open)
    others = [x["clearance_m"] for x in c["contacts"]]
    return min(others) if others else 0.05


# --------------------------------------------------------------------------- proposals


def grasps(self: Episode, obj, max: int = 8, target=None, point=None, near=None) -> dict:
    o = self._obj(obj)
    S = self.S
    jaw_max = S.jaw_max - 0.005
    l, w, h = [float(v) for v in o.size]
    yaw = math.radians(o.yaw_deg)
    long_dir = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    short_dir = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    spans = [(w, short_dir, "across the short side"), (l, long_dir, "across the long side")]
    centre = np.array([o.center[0], o.center[1], o.bottom_z])
    if near is not None:
        centre[:2] = np.asarray(near, float)[:2]
    z_grip = o.bottom_z + float(np.clip(h * 0.5, 0.012, h - 0.008 if h > 0.025 else h * 0.6))
    z_grip = _max(z_grip, S.table_z + 0.014)
    seed = S.robot.read()["q"]
    cands = []
    for width, jaw, how in spans:
        for pitch in PITCHES:
            a = approach_from_pitch(centre[:2], pitch)
            # parallel jaws: the jaw direction and its opposite are the same grasp, but not the same wrist turn,
            # and the wrist only turns one way far (the real joint's range): take the one the arm reaches more exactly
            T, r = min(((Tc, _ik(self, Tc, seed)) for Tc in (_T([centre[0], centre[1], z_grip], a, sgn * jaw) for sgn in (1, -1))),
                       key=lambda c: (not c[1].ok, c[1].ang_err_deg))  # fmt: skip
            notes = [how, f"pitch {pitch}"] + ([f"jaws {r.ang_err_deg:.0f} deg off the asked turn"] if r.ok and r.ang_err_deg > 3 else [])
            fits = width <= jaw_max
            if not fits:
                notes.append(f"{width * 1000:.0f} mm is wider than the jaws open ({jaw_max * 1000:.0f} mm)")
            pre, rp, back = _pre_ik(self, T, r.q) if r.ok else (T, None, APPROACH)
            reach = bool(r.ok and rp is not None and rp.ok)
            free = False
            clear = 0.0
            opening = _open_for(self, width)
            if reach:
                c1 = self.check(q=r.q, held=False, ignore=[o.id], gripper_open=opening)
                c2 = self.check(q=rp.q, held=False, ignore=[o.id], gripper_open=opening)
                free = c1["collision_free"] and c2["collision_free"]
                if not free:
                    notes.append("hits " + ", ".join(sorted({f"{c['link']}->{c['obstacle']}" for c in c1["contacts"] + c2["contacts"]})))
                clear = _min_clearance(self, r.q, [o.id], opening)
            else:
                notes.append("out of reach" if not r.ok else "pregrasp out of reach")
            ok = fits and reach and free
            score = (pitch / 90.0) * 1.0 + min(0.02, jaw_max - width) * 20 + min(0.03, clear) * 10 - (r.ang_err_deg * 0.05 if r.ok else 0)
            cands.append({"tcp": motion.T_to_pose7(T), "pregrasp": motion.T_to_pose7(pre), "approach_m": back, "width": round(width, 4), "score": round(score, 3), "ok": ok,
                          "reachable": reach, "collision_free": free, "closure": round(1.0 - width / S.jaw_max, 3), "pitch": pitch,
                          "yaw_deg": round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 1), "notes": "; ".join(notes), "object": o.id, "open": round(opening, 3),
                          "q": r.q.tolist() if reach else None})  # fmt: skip
            if ok:
                break  # the most upright reachable pitch for this side is enough
    cands.sort(key=lambda c: (not c["ok"], -c["score"]))
    feasible = [c for c in cands if c["ok"]]
    msg = "" if feasible else ("no feasible grasp: " + " | ".join(c["notes"] for c in cands[:4]))
    return {"candidates": cands[:max], "feasible": feasible[:max], "best": feasible[0] if feasible else None, "message": msg}


def _support_top(self, xy, ignore=()) -> float:
    top = self.S.table_z
    for o in self.tracker.all():
        if o.id in ignore or o.state == "held":
            continue
        c, s = math.cos(math.radians(-o.yaw_deg)), math.sin(math.radians(-o.yaw_deg))
        d = np.asarray(xy[:2]) - o.center[:2]
        loc = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        if abs(loc[0]) <= o.size[0] / 2 and abs(loc[1]) <= o.size[1] / 2:
            top = max(top, o.top_z)
    return top


def places(self: Episode, obj=None, target=None, point=None, max: int = 8) -> dict:
    hid = self.held if obj is None else self._obj(obj).id
    if hid is None:
        raise HarnessError("nothing is held: places() is for the held object")
    h = self.tracker.get(hid)
    q = self.S.robot.read()["q"]
    Tn = self.S.kin.fk(q)
    grip_dz = float(Tn[2, 3] - h.bottom_z)  # tool point above the held object's underside
    yaw_opts = [(0.0, False), (90.0, False)]
    if target is not None:
        t = self._obj(target)
        target = t.id
        if self.held_yaw_rel is not None and h.kind != "plate":
            # turn the jaws so the held object's sides line up with the target's (square things: every 90 deg)
            square = lambda o: abs(float(o.size[0]) - float(o.size[1])) < 0.006  # noqa: E731
            period = 90.0 if square(h) or square(t) else 180.0
            cur = math.degrees(math.atan2(Tn[1, 0], Tn[0, 0]))
            d = (t.yaw_deg - self.held_yaw_rel - cur + period / 2) % period - period / 2
            yaw_opts = [(round(d, 1), True)] + [(x, False) for x in (0.0, 90.0) if abs(((x - d) + 90) % 180 - 90) > 4]
        # spots on the target's top: the middle first, then towards its corners, as far as the held object still fits
        free = np.maximum(0.0, (np.asarray(t.size[:2]) - _max(h.size[:2])) / 2 - 0.004)
        c, s_ = math.cos(math.radians(t.yaw_deg)), math.sin(math.radians(t.yaw_deg))
        spots = [t.center[:2] + np.array([c * dx - s_ * dy, s_ * dx + c * dy]) for dx, dy in
                 [(0, 0)] + [(sx * free[0], sy * free[1]) for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))]]  # fmt: skip
        top_of = lambda xy: t.top_z  # noqa: E731
        others = [o for o in self.tracker.all() if o.id not in (hid, t.id) and o.state != "held"]
        spots = [p for p in spots if not any(np.linalg.norm(o.center[:2] - p) < (_max(o.size[:2]) + _max(h.size[:2])) / 2 + 0.006 for o in others)] or spots[:1]
    elif point is not None:
        spots = [np.asarray(point, float)[:2]]
        top_of = lambda xy: _support_top(self, xy, ignore=[hid])  # noqa: E731
    else:
        raise HarnessError("say where: target=<object id> or point=[x, y]")
    cands = []
    cur_jaw = Tn[:3, 0]
    for si, xy in enumerate(spots[:5]):
        top = top_of(xy)
        for yaw_off, aligned in yaw_opts:
            jaw = geom.axis_angle([0, 0, 1], math.radians(yaw_off)) @ cur_jaw
            for pitch in PITCHES:
                a = approach_from_pitch(xy, pitch)
                T = _T([xy[0], xy[1], top + grip_dz + 0.008], a, jaw)
                r = _ik(self, T, q)
                if not r.ok:  # from the lifted pose the seed can be far: try fresh
                    r = _ik(self, T, None)
                pre, rp, back = _pre_ik(self, T, r.q) if r.ok else (T, None, APPROACH)
                ok = bool(r.ok and rp is not None and rp.ok)
                notes = [f"pitch {pitch}", f"jaws turned {yaw_off:g} deg" + (" (sides lined up with the target)" if aligned else "")]
                if ok:
                    c = self.check(q=r.q, held=hid, ignore=[target] if target is not None else [])
                    if not c["collision_free"]:
                        ok = False
                        notes.append("hits " + ", ".join(sorted({f"{x['link']}->{x['obstacle']}" for x in c["contacts"]})))
                    else:  # letting go opens the jaws to full width: they must not swing into a neighbour
                        c = self.check(q=r.q, held=False, ignore=[hid] + ([target] if target is not None else []), gripper_open=1.0)
                        if not c["collision_free"]:
                            ok = False
                            notes.append("the jaws would open into " + ", ".join(sorted({x["obstacle"] for x in c["contacts"]})) + " on release")
                else:
                    notes.append("out of reach" if not r.ok else "the approach from above is out of reach")
                cands.append({"tcp": motion.T_to_pose7(T), "pre": motion.T_to_pose7(pre), "approach_m": back, "object_center": [float(xy[0]), float(xy[1]), float(top + h.size[2] / 2)],
                              "release_height": round(float(top + 0.008), 4), "ok": ok, "score": round(pitch / 90 + 0.3 * aligned - abs(yaw_off) / 900 - 0.05 * si, 3),
                              "notes": "; ".join(notes), "pitch": pitch, "yaw_aligned": aligned,
                              "held_yaw_deg": None if self.held_yaw_rel is None else round(float(((math.degrees(math.atan2(T[1, 0], T[0, 0])) + self.held_yaw_rel) + 90) % 180 - 90), 1),
                              "q": r.q.tolist() if ok else None})  # fmt: skip
                if ok:
                    break
    cands.sort(key=lambda c: (not c["ok"], -c["score"]))
    feasible = [c for c in cands if c["ok"]]
    return {"candidates": cands[:max], "feasible": feasible, "best": feasible[0] if feasible else None,
            "message": "" if feasible else "no feasible place: " + " | ".join(c["notes"] for c in cands[:4])}  # fmt: skip


def check_grasp(self: Episode, obj, tcp) -> dict:
    o = self._obj(obj)
    T = motion.pose7_to_T(tcp)
    r = _ik(self, T, self.S.robot.read()["q"])
    width = abs(np.array([math.cos(math.radians(o.yaw_deg)), math.sin(math.radians(o.yaw_deg)), 0]) @ T[:3, 0]) * o.size[0] + abs(
        np.array([-math.sin(math.radians(o.yaw_deg)), math.cos(math.radians(o.yaw_deg)), 0]) @ T[:3, 0]) * o.size[1]  # fmt: skip
    c = self.check(q=r.q, held=False, ignore=[o.id]) if r.ok else {"collision_free": False, "contacts": []}
    return {"ok": bool(r.ok and c["collision_free"] and width <= self.S.jaw_max - 0.005), "reachable": r.ok, "collision_free": c["collision_free"],
            "width": round(float(width), 4), "closure": round(1 - float(width) / self.S.jaw_max, 3), "contacts": c["contacts"], "ik": r.reason}  # fmt: skip


def check_place(self: Episode, obj, tcp, target=None, point=None) -> dict:
    target = None if target is None else self._obj(target).id
    T = motion.pose7_to_T(tcp)
    r = _ik(self, T, self.S.robot.read()["q"])
    c = self.check(q=r.q, held=self.held, ignore=[target] if target else []) if r.ok else {"collision_free": False, "contacts": []}
    return {"ok": bool(r.ok and c["collision_free"]), "reachable": r.ok, "collision_free": c["collision_free"], "contacts": c["contacts"]}


# --------------------------------------------------------------------------- planned motions


def _same_line_jaw(T_ref, waypoints) -> list:
    """The jaws close along a line, so a jaw axis and its opposite grip alike: turn each waypoint
    by 180 deg about its approach when that keeps the jaw axis nearer the one before. Otherwise the
    IK, free to pick either, can leave the wrist to spin half a turn on the way down."""
    out, prev = [], T_ref[:3, 0]
    for w in waypoints:
        T = motion.pose7_to_T(list(w["pos"]) + list(w["quat"]))
        if T[:3, 0] @ prev < 0:
            T = T @ geom.make_T(geom.rpy(0, 0, math.pi), [0, 0, 0])
            w = {**w, "quat": motion.T_to_pose7(T)[3:]}
        out.append(w)
        prev = T[:3, 0]
    return out


def _seg(ep, kind, q0, waypoints, ignore=(), held=None, gripper_open=None):
    waypoints = _same_line_jaw(ep.S.kin.fk(q0), waypoints)
    pv = motion.plan_waypoints(ep.S.kin, q0, waypoints, ep.S.dt, correction=ep.S.correction)
    for _ in range(3):  # planned motions retime themselves until every joint is within its speed limit
        if not any(i["kind"] == "velocity" for i in pv.get("issues", [])):
            break
        k = 1.15 * pv["min_duration"] / pv["duration"]
        if k > 3:  # not too fast but discontinuous (a wrist flip): slowing down would not help
            break
        waypoints = [{**w, "t": w["t"] * k} for w in waypoints]
        pv = motion.plan_waypoints(ep.S.kin, q0, waypoints, ep.S.dt, correction=ep.S.correction)
    pv["kind"] = kind
    if pv.get("q"):
        for k, q in list(enumerate(pv["q"]))[1 :: max(1, len(pv["q"]) // 12)] + [(len(pv["q"]) - 1, pv["q"][-1])]:
            c = ep.check(q=q, held=held if held is not None else False, ignore=ignore, gripper_open=gripper_open)
            if not c["collision_free"]:
                what = f"{c['contacts'][0]['link']} would hit {c['contacts'][0]['obstacle']}" if c["contacts"] else "a joint would pass its limit"
                pv["issues"].append({"kind": "collision" if c["contacts"] else "joint_limit", "severity": "error", "step": k, "message": f"{kind}: {what} (step {k})"})
                pv["ok"] = False
                break
    return pv


def _transit_waypoints(ep, T_from, T_to, carrying=None, speed_scale=0.5):
    """Up to a safe height, across, down to T_to: the lift-over path."""
    ignore_ids = {carrying} if carrying else set()
    tallest = ep.S.table_z
    a, b = T_from[:3, 3], T_to[:3, 3]
    for s in np.linspace(0, 1, 15):
        p = a + (b - a) * s
        for o in ep.tracker.all():
            if o.id in ignore_ids or o.state == "held":
                continue
            if np.linalg.norm(o.center[:2] - p[:2]) < max(o.size[:2]) / 2 + 0.05:
                tallest = max(tallest, o.top_z)
    extra = 0.0
    if carrying:
        h = ep.tracker.get(carrying)
        extra = float(T_from[2, 3] - h.bottom_z) if h else 0.04
    safe = max(tallest + SAFE_ABOVE + extra, a[2], b[2], ep.S.table_z + 0.10)
    v = SPEED * speed_scale * 2
    wps, t = [], 0.0
    up = T_from.copy()
    up[2, 3] = safe
    over = T_to.copy()
    over[2, 3] = safe
    for T in (up, over, T_to):
        d = np.linalg.norm(T[:3, 3] - (wps[-1]["_p"] if wps else a))
        if d < 0.003 and wps:
            continue
        t += max(0.6, d / v)
        wps.append({"t": round(t, 3), "pos": T[:3, 3].tolist(), "quat": motion.T_to_pose7(T)[3:], "_p": T[:3, 3]})
    for w in wps:
        w.pop("_p")
    return wps


def _joint_seg(ep, kind, q_from, q_to, speed_scale, ignore, held) -> dict:
    S = ep.S
    path = motion.joint_path(q_from, q_to, motion.safe_duration(q_from, q_to, speed_scale), S.dt)
    seg = {"kind": kind, "q": path.tolist(), "ok": True, "issues": [], "duration": (len(path) - 1) * S.dt, "n_steps": len(path) - 1}
    for k, qq in list(enumerate(path))[1 :: max(1, len(path) // 16)] + [(len(path) - 1, path[-1])]:
        c = ep.check(q=qq, held=held if held is not None else False, ignore=ignore)
        if not c["collision_free"]:
            seg["ok"] = False
            what = f"{c['contacts'][0]['link']} would hit {c['contacts'][0]['obstacle']}" if c["contacts"] else "a joint would pass its limit"
            seg["issues"].append({"kind": "collision" if c["contacts"] else "joint_limit", "severity": "error", "step": k, "message": f"{kind}: {what}"})
            break
    return seg


def _ik_pose(ep, T, seed, tol):
    S = ep.S
    tgt = T[:3, 3] - S.correction(T[:3, 3])
    if tol >= 45:  # in the air on the way: any orientation will do, so ask for position only
        r = S.kin.ik(tgt, None, None, q_seed=seed)
        if r.pos_err > 0.003:
            r = S.kin.ik(tgt, None, None, q_seed=None)
        return r
    r = S.kin.ik(tgt, T[:3, 2], T[:3, 0], q_seed=seed, tol_ang_deg=tol)
    if r.pos_err > 0.003 or r.ang_err_deg > tol:
        r2 = S.kin.ik(tgt, T[:3, 2], T[:3, 0], q_seed=None, tol_ang_deg=tol)
        r = r2 if (r2.pos_err, r2.ang_err_deg) < (r.pos_err, r.ang_err_deg) else r
    return r


def _transit(ep, kind, q0, T_to, carrying=None, speed_scale=0.5, ignore=(), held=None) -> list[dict]:
    """Up (straight, keeping the orientation) when low; then a joint-space move to the goal if
    that is clear of everything; otherwise through a point above the goal at a safe height
    (orientation free up there: the 5-joint arm cannot point straight down high up)."""
    S = ep.S
    T0 = S.kin.fk(q0)
    safe = _transit_waypoints(ep, T0, T_to, carrying, speed_scale)[0]["pos"][2]
    segs, q = [], np.asarray(q0, float)
    if T0[2, 3] < min(safe, T_to[2, 3] + 0.03) - 0.01:
        up = T0.copy()
        up[2, 3] = min(safe, max(T_to[2, 3] + 0.03, T0[2, 3] + 0.04))
        s_up = _seg(ep, kind + " up", q, _line(T0, up, SPEED * speed_scale), ignore, held)
        if not s_up.get("q") or not s_up["ok"]:
            # straight up keeping the orientation is not always possible near the base: let the wrist turn on the way
            r_up = _ik_pose(ep, up, q, 45.0)
            if r_up.pos_err < 0.004:
                s_up = _joint_seg(ep, kind + " up", q, r_up.q, speed_scale, ignore, held)
        segs.append(s_up)
        if not s_up.get("q") or not s_up["ok"]:
            return segs
        q = np.asarray(s_up["q"][-1])
    goal = _ik_pose(ep, T_to, q, 6.0)
    if goal.pos_err > 0.003 or goal.ang_err_deg > 6.0:
        segs.append({"kind": kind, "ok": False, "issues": [{"kind": "unreachable", "severity": "error", "step": 0,
                                                             "message": f"{kind}: the goal {np.round(T_to[:3, 3], 3).tolist()} is out of reach ({goal.reason})"}]})  # fmt: skip
        return segs
    direct = _joint_seg(ep, kind, q, goal.q, speed_scale, ignore, held)
    if direct["ok"]:
        return segs + [direct]
    over = T_to.copy()
    over[2, 3] = max(safe, T_to[2, 3])
    mid = _ik_pose(ep, over, q, 45.0)
    if mid.pos_err > 0.004:
        return segs + [direct]
    s1 = _joint_seg(ep, kind + " over", q, mid.q, speed_scale, ignore, held)
    s2 = _joint_seg(ep, kind + " down", mid.q, goal.q, speed_scale, ignore, held)
    return segs + [s1, s2]


def _straight_or_joint(ep, kind, q0, T_from, T_to, speed, ignore=(), held=None) -> dict:
    """A straight line when the arm can hold its orientation along it; otherwise a short joint-space
    move to the end point (lifts and retreats need not be straight, and the 5-joint wrist often
    cannot keep pointing down while rising)."""
    s = _seg(ep, kind, q0, _line(T_from, T_to, speed), ignore, held)
    if s.get("ok"):
        return s
    r = _ik_pose(ep, T_to, np.asarray(q0, float), 20.0)
    if r.pos_err > 0.004:
        r = _ik_pose(ep, T_to, np.asarray(q0, float), 90.0)
    if r.pos_err > 0.004:
        return s
    return _joint_seg(ep, kind, q0, r.q, 0.5, ignore, held)


def _line(T_from, T_to, speed, gripper=None):
    d = np.linalg.norm(T_to[:3, 3] - T_from[:3, 3])
    wp = {"t": max(0.5, d / speed), "pos": T_to[:3, 3].tolist(), "quat": motion.T_to_pose7(T_to)[3:]}
    if gripper is not None:
        wp["gripper"] = gripper
    return [wp]


def _pack(ep, kind, segments, extra=None) -> dict:
    issues = [i for s in segments if isinstance(s, dict) and "issues" in s for i in s["issues"]]
    ok = all(s.get("ok", True) for s in segments)
    qs = [q for s in segments if s.get("q") for q in s["q"]]
    pv = {"ok": ok, "kind": kind, "issues": issues, "segments": segments, "duration": round(sum(s.get("duration", 0.6) for s in segments), 2),
          "n_steps": sum(s.get("n_steps", 12) for s in segments), "q": qs, "tcp_fk": [motion.T_to_pose7(ep.S.kin.fk(q)) for q in qs[::3]],
          "plan_id": uuid.uuid4().hex[:8], "q_start": ep.S.robot.read()["q"].tolist(), **(extra or {})}  # fmt: skip
    ep.plans[pv["plan_id"]] = pv
    return pv


def plan_pick(self: Episode, obj, grasp, options=None, stop_after=None, lift_test_m=None) -> dict:
    o = self._obj(obj)
    g = grasp if isinstance(grasp, dict) else {"tcp": grasp}
    opt = {"approach": g.get("approach_m", APPROACH), "lift": LIFT, "speed_scale": 0.5, **(options or {})}
    Tg = motion.pose7_to_T(g["tcp"])
    pre = Tg.copy()
    pre[:3, 3] -= Tg[:3, 2] * opt["approach"]
    q0 = self.S.robot.read()["q"]
    segs = _transit(self, "transit", q0, pre, self.held, opt["speed_scale"], ignore=[o.id])
    s1 = segs[-1]
    if all(s.get("ok") for s in segs) and s1.get("q"):
        opening = float(g.get("open") or opt.get("open") or 1.0)  # as wide as the grasp needs, not wider
        segs.append({"kind": "open", "grip": 0.0 if opening >= 0.999 else round(1.0 - opening, 3), "ok": True, "duration": 0.6, "n_steps": 12})
        if stop_after == "hover":  # above the object, jaws open: where the wrist camera looks before the approach
            return _pack(self, "pick", segs, {"object": o.id, "grasp": g, "stop_after": stop_after})
        s2 = _seg(self, "approach", s1["q"][-1], _line(pre, Tg, SLOW), ignore=[o.id], gripper_open=opening)
        segs.append(s2)
        if stop_after != "approach" and s2.get("q"):
            segs.append({"kind": "close", "grip": 1.0, "ok": True, "duration": 1.0, "n_steps": 20})
            if stop_after != "close":
                lift = lift_test_m if stop_after == "lift_test" else opt["lift"]
                lift = 0.015 if stop_after == "lift_test" and lift is None else lift
                up = Tg.copy()
                up[2, 3] += lift
                segs.append(_straight_or_joint(self, "lift", s2["q"][-1], Tg, up, SLOW * 1.5, ignore=[o.id]))
    return _pack(self, "pick", segs, {"object": o.id, "grasp": g, "stop_after": stop_after})


def plan_place(self: Episode, obj, place, target=None, point=None, options=None, force=False) -> dict:
    hid = self.held if obj is None else self._obj(obj).id
    if self.held is None and not force:
        raise HarnessError("nothing is held: pick first (or force=True)")
    target = None if target is None else self._obj(target).id
    p = place if isinstance(place, dict) else {"tcp": place}
    opt = {"approach": p.get("approach_m", APPROACH), "retreat": 0.06, "speed_scale": 0.5, **(options or {})}
    Tp = motion.pose7_to_T(p["tcp"])
    pre = Tp.copy()
    pre[:3, 3] -= Tp[:3, 2] * opt["approach"]
    q0 = self.S.robot.read()["q"]
    ign = [target] if target else []
    segs = _transit(self, "transit", q0, pre, hid, opt["speed_scale"], ignore=ign, held=hid)
    if all(s.get("ok") for s in segs) and segs[-1].get("q"):
        s2 = _seg(self, "descend", segs[-1]["q"][-1], _line(pre, Tp, SLOW), ignore=ign, held=hid)
        segs.append(s2)
        rel = {"kind": "release", "grip": 0.0, "ok": True, "duration": 0.8, "n_steps": 16}
        if s2.get("q"):  # the jaws open to full width here: check that width, not the one they hold the object at
            c = self.check(q=s2["q"][-1], held=False, ignore=ign + [hid], gripper_open=1.0)
            if not c["collision_free"]:
                rel.update(ok=False, issues=[{"kind": "collision", "severity": "error", "step": 0, "message": "the jaws would open into "
                                              + ", ".join(sorted({x["obstacle"] for x in c["contacts"]})) + " on release: turn the jaws or leave more room"}])  # fmt: skip
        segs.append(rel)
        if s2.get("q"):
            back = Tp.copy()
            back[:3, 3] -= Tp[:3, 2] * opt["retreat"]
            segs.append(_straight_or_joint(self, "retreat", s2["q"][-1], Tp, back, SLOW * 2, ignore=ign + [hid]))
    return _pack(self, "place", segs, {"object": hid, "place": p, "target": target, "point": point})


def plan_lift(self: Episode, obj=None, height_m=None, options=None) -> dict:
    q0 = self.S.robot.read()["q"]
    T0 = self.S.kin.fk(q0)
    up = T0.copy()
    up[2, 3] += height_m or 0.10
    return _pack(self, "lift", [_straight_or_joint(self, "lift", q0, T0, up, SLOW * 2, ignore=[self.held] if self.held else [], held=self.held)])


def plan_release(self: Episode, retreat_m=None, options=None) -> dict:
    q0 = self.S.robot.read()["q"]
    T0 = self.S.kin.fk(q0)
    back = T0.copy()
    back[:3, 3] -= T0[:3, 2] * (retreat_m or 0.06)
    ign = [o.id for o in self.tracker.all() if np.linalg.norm(o.center[:2] - T0[:2, 3]) < 0.06]
    return _pack(self, "release", [{"kind": "release", "grip": 0.0, "ok": True, "duration": 0.8, "n_steps": 16},
                                   _straight_or_joint(self, "retreat", q0, T0, back, SLOW * 2, ignore=ign)])  # fmt: skip


def plan_move(self: Episode, tcp, options=None) -> dict:
    q0 = self.S.robot.read()["q"]
    sp = (options or {}).get("speed_scale", 0.5)
    return _pack(self, "move", _transit(self, "transit", q0, motion.pose7_to_T(tcp), self.held, sp, held=self.held))


def run_plan(self: Episode, plan) -> dict:
    if isinstance(plan, str):
        plan = self.plans.get(plan, {})
    if not plan.get("ok"):
        raise HarnessError("refused: " + "; ".join(i["message"] for i in plan.get("issues", []) if i.get("severity") == "error"))
    if np.max(np.abs(np.asarray(plan["q_start"]) - self.S.robot.read()["q"])) > 0.05:
        raise HarnessError("the robot moved since this plan: plan again")
    reply = None
    for s in plan["segments"]:
        if "grip" in s:
            reply = self.gripper(float(s["grip"]) >= 0.5 if s["grip"] in (0.0, 1.0) else s["grip"], s.get("duration", 0.8))
        else:
            q_now = self.S.robot.read()["q"]
            qs = [q_now.tolist()] + s["q"][1:]
            reply = self._run_path(s["kind"], qs, [None] * len(qs))
        if self.last_chunk["status"] == "stopped" or self.over:
            break
    plan["ran"] = True  # the viewer stops drawing it
    return {**(reply or {}), "plan": {"kind": plan["kind"], "plan_id": plan["plan_id"]}, "held": self.held}


def run(self: Episode, preview) -> dict:
    return run_plan(self, preview)


def lift(self, obj=None, height_m=None, options=None):
    return run_plan(self, plan_lift(self, obj, height_m))


def release(self, retreat_m=None, options=None):
    return run_plan(self, plan_release(self, retreat_m))


def move(self, tcp, options=None):
    return run_plan(self, plan_move(self, tcp, options))


# --------------------------------------------------------------------------- verification


def _wrist_points(self) -> int | None:
    """Coloured pixels between the jaws in the wrist view (AMP1 counts wrist-depth points)."""
    cams = [n for n, r in self.S.roles.items() if r == "wrist"]
    if not cams:
        return None
    from .perception import chroma_mask

    img = self.S.frame(cams[0])
    h, w = img.shape[:2]
    m = chroma_mask(img)[int(h * 0.45) :, int(w * 0.25) : int(w * 0.75)]
    return int(m.sum() // 255)


def verify_grasp(self: Episode, expected_closure=None, min_wrist_points: int = 150) -> dict:
    r = self.S.robot.read()
    meas = 1.0 - r["gripper"]
    if self.gripper_cmd < 0.5:  # never told to close (a motion stopped before the jaws closed): nothing is held
        state = "open"
    else:
        state = "empty" if meas >= 0.97 else ("jammed" if meas < 0.05 else "closed")
    wp = _wrist_points(self)
    ok = state == "closed"
    why = {"open": "the jaws are not closed (the motion stopped before closing)", "empty": "the jaws closed on nothing",
           "jammed": "the jaws did not close (blocked)", "closed": "held"}[state]  # fmt: skip
    if ok and expected_closure is not None and meas > expected_closure + 0.25:
        ok, why = False, f"closed much further ({meas:.2f}) than expected ({expected_closure:.2f}): a corner or an edge, or nothing"
    if ok and wp is not None and wp < min_wrist_points:
        ok, why = False, f"the wrist camera sees nothing between the jaws ({wp} px)"
    return {"ok": ok, "why": why, "held": self.held, "gripper_measured": round(float(meas), 3), "gripper": state, "wrist_points": wp}


def relation(a: dict, b: dict, min_overlap: float = 0.8, tol: float = 0.015) -> dict:
    """a on top of / inside b, from their boxes (dicts from objects())."""
    la, ha = np.array(a["aabb"][0]), np.array(a["aabb"][1])
    lb, hb = np.array(b["aabb"][0]), np.array(b["aabb"][1])
    ix = max(0.0, min(ha[0], hb[0]) - max(la[0], lb[0])) * max(0.0, min(ha[1], hb[1]) - max(la[1], lb[1]))
    area = max(1e-9, (ha[0] - la[0]) * (ha[1] - la[1]))
    overlap = ix / area
    on_top = overlap >= min_overlap and abs(la[2] - hb[2]) <= tol + 0.01
    inside = overlap >= min_overlap and la[2] >= lb[2] - tol and ha[2] <= hb[2] + tol
    return {"inside": bool(inside), "on_top": bool(on_top), "overlap": round(float(overlap), 3), "a_bottom": float(la[2]), "b_top": float(hb[2]), "ok": bool(inside or on_top)}


def _same_grasp(a, b) -> bool:
    """Same place and the jaws closing along the same line (a grasp turned 90 deg is another grasp)."""
    Ta, Tb = motion.pose7_to_T(a), motion.pose7_to_T(b)
    return bool(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) < 0.012 and abs(Ta[:3, 0] @ Tb[:3, 0]) > math.cos(math.radians(15)))


def wrist_check(self: Episode, obj, max_shift_m: float = 0.03) -> dict:
    """Look before you close: from the hover pose, find the object in the wrist camera's picture, fit
    its box there at the height the model has for it, and move the model's box onto it. The wrist
    camera rides on the gripper, so what it measures is where the object is relative to the jaws:
    errors of the arm and of the top camera's calibration drop out. Height and size stay as they
    are (one close view from above cannot measure them). Nothing is applied when the picture
    disagrees with the model by more than `max_shift_m` or shows only part of the object."""
    from . import perception

    o, S = self._obj(obj), self.S
    cam = next((n for n, r in S.roles.items() if r == "wrist"), None)
    T = S.T_world_cam(cam) if cam else None
    if T is None:
        return {"ok": None, "applied": False, "why": "no calibrated wrist camera"}
    time.sleep(0.3 if S.real else 0.0)
    img, m = S.frame(cam), S.models[cam]
    u, v = m.project(geom.inv(T), [[o.center[0], o.center[1], o.top_z]])[0][0]
    hh, ww = img.shape[:2]
    if not (5 < u < ww - 5 and 5 < v < hh - 5):
        return {"ok": None, "applied": False, "why": "the object's top is outside the wrist picture"}
    mask = perception.object_mask(img, u, v, S.segmenter).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea) if cnts else None
    if cnt is None or cv2.contourArea(cnt) < 400:
        return {"ok": None, "applied": False, "why": "could not pick the object out in the wrist picture"}
    x0, y0, bw, bh = cv2.boundingRect(cnt)
    if x0 <= 1 or y0 <= 1 or x0 + bw >= ww - 1 or y0 + bh >= hh - 1:
        return {"ok": None, "applied": False, "why": "the object runs out of the wrist picture"}
    fit = perception.lift_blob(m, T, cnt.reshape(-1, 2), o.bottom_z, img.shape, img, height=float(o.size[2]))
    if fit is None or fit["iou"] < (0.85 if S.segmenter else 0.9):  # in the simulator a looser fit of a colour mask moved the box the wrong way
        return {"ok": None, "applied": False, "why": "no clean box in the wrist picture", "fit": None if fit is None else round(float(fit["iou"]), 2)}
    d = np.asarray(fit["center"]) - o.center[:2]
    per = 90.0 if abs(o.size[0] - o.size[1]) < 0.006 else 180.0  # a square looks the same every quarter turn
    dyaw = float((fit["yaw"] - o.yaw_deg + per / 2) % per - per / 2)
    out = {"ok": True, "dx_mm": round(float(d[0]) * 1000, 1), "dy_mm": round(float(d[1]) * 1000, 1), "shift_mm": round(float(np.hypot(*d)) * 1000, 1),
           "dyaw_deg": round(dyaw, 1), "size_seen_mm": [round(float(s) * 1000) for s in fit["size"]], "fit": round(fit["iou"], 2)}  # fmt: skip
    if np.hypot(*d) > max_shift_m or abs(max(fit["size"]) - max(o.size[:2])) > 0.02:
        return {**out, "ok": False, "applied": False, "why": "the wrist picture disagrees with the model by too much: look again"}
    o.center[:2] = fit["center"]
    o.yaw_deg = float(o.yaw_deg + dyaw)
    return {**out, "applied": True}


def pick_verified(self: Episode, obj, candidates=None, max_tries: int = 3, target=None, point=None, near=None, lift=True, height_m=None,
                  lift_test_m=None, options=None, require_wrist=False, wrist_check=False) -> dict:  # fmt: skip
    wrist_log = []
    oid = self._obj(obj).id
    if self.held == oid:
        return {"ok": True, "object": oid, "message": "already held", "attempts": [], "steps_left": self.max_steps - self.step}
    tried, attempts = [], []
    for _ in range(max_tries * 3):
        if len([a for a in attempts if a["stage"] not in ("plan", "wrist_check")]) >= max_tries or self.over:
            break
        o = self.tracker.get(oid)
        if o is None:
            return {"ok": False, "object": oid, "message": f"{oid} is gone from the scene: look again", "attempts": attempts}
        cands = candidates if candidates is not None else grasps(self, oid)["feasible"]
        cands = [c for c in cands if not any(_same_grasp(c["tcp"], t) for t in tried)]
        if not cands:
            break
        g = cands[0]
        tried.append(g["tcp"])
        if wrist_check:  # hover, look with the wrist camera, move the box onto what it sees, and grasp that
            hov = plan_pick(self, oid, {**g, "approach_m": 0.09}, options, stop_after="hover")  # high enough to see the whole object
            if not hov["ok"]:
                hov = plan_pick(self, oid, g, options, stop_after="hover")
            if hov["ok"]:
                run_plan(self, hov)
                wc = self.wrist_check(oid)  # the method: the argument of the same name is only the switch
                wrist_log.append(wc)
                attempts.append({"stage": "wrist_check", **wc})
                if wc.get("applied"):
                    side = g["notes"].split(";")[0]
                    again = [c for c in grasps(self, oid)["feasible"] if c["notes"].split(";")[0] == side]
                    if again:
                        g = again[0]
                        tried.append(g["tcp"])
        pv = plan_pick(self, oid, g, options, stop_after="lift_test", lift_test_m=lift_test_m)
        if not pv["ok"]:
            attempts.append({"stage": "plan", "ok": False, "why": "; ".join(i["message"] for i in pv["issues"] if i["severity"] == "error")})
            continue
        run_plan(self, pv)
        v = verify_grasp(self, g.get("closure"))
        attempts.append({"stage": "lift_test", "ok": v["ok"], "why": v["why"], "gripper_measured": v["gripper_measured"], "gripper": v["gripper"],
                         "wrist_points": v["wrist_points"], "stopped": self.last_chunk["message"] or None})  # fmt: skip
        if v["ok"]:
            if self.held is None and self.tracker.get(oid) is not None:
                # the jaws hold something, but the box on record was not under them (it moved while the arm hid
                # it): it is the object this pick went for, now in the jaws
                self._set_held(self.tracker.get(oid), self.S.kin.fk(self.S.robot.read()["q"]))
            if lift:
                for hgt in (height_m or 0.08, 0.05, 0.03):  # close to the base a high lift may be out of reach
                    pl = plan_lift(self, oid, hgt)
                    if pl["ok"]:
                        run_plan(self, pl)
                        break
                v2 = verify_grasp(self, g.get("closure"))
                attempts.append({"stage": "lift", "ok": v2["ok"], "why": v2["why"], "gripper_measured": v2["gripper_measured"]})
                if not v2["ok"]:
                    self.reperceive()
                    continue
            return {"ok": True, "object": self.held or oid, "chosen": g, "message": "picked and lifted" if lift else "picked", "attempts": attempts,
                    "wrist_check": wrist_log or None, "steps_left": self.max_steps - self.step}  # fmt: skip
        pr = plan_release(self)
        if pr["ok"]:
            run_plan(self, pr)
        else:
            self.gripper(False)
        self.reperceive()
        o = self.tracker.get(oid)
        if (o is None or o.state != "visible") and not self.over:  # the arm hides it: step back and look again
            self.home(2.0)
            self.reperceive()
    return {"ok": False, "object": oid, "message": f"no grasp held after {len(attempts)} attempts", "attempts": attempts, "steps_left": self.max_steps - self.step}


def place_verified(self: Episode, obj=None, target=None, point=None, candidates=None, max_tries: int = 2, options=None, tol_m: float = 0.04) -> dict:
    hid = self.held if obj is None else self._obj(obj).id
    if self.held is None:
        return {"ok": False, "message": "nothing is held", "attempts": []}
    target = None if target is None else self._obj(target).id
    attempts = []
    for _ in range(max_tries):
        cands = candidates if candidates is not None else places(self, hid, target, point)["feasible"]
        if not cands:
            attempts.append({"stage": "plan", "ok": False, "why": "no feasible place"})
            break
        c = cands[0]
        h = self.tracker.get(hid)
        if h is None:
            return {"ok": False, "object": hid, "message": f"{hid} is no longer tracked: look again", "attempts": attempts}
        size = np.array(h.size)
        pv = plan_place(self, hid, c, target, point, options)
        if not pv["ok"]:
            attempts.append({"stage": "plan", "ok": False, "why": "; ".join(i["message"] for i in pv["issues"] if i["severity"] == "error")})
            candidates = [x for x in cands[1:]]
            continue
        run_plan(self, pv)
        if self.held is not None:
            attempts.append({"stage": "place", "ok": False, "why": "still holding after the release"})
            continue
        want = np.array(c["object_center"])

        def found():
            self.reperceive()
            near = [o for o in self.tracker.objects.values() if o.state == "visible" and o.id != target and np.linalg.norm(o.center[:2] - want[:2]) < tol_m
                    and np.allclose(np.sort(o.size[:2]), np.sort(size[:2]), atol=0.015)]  # fmt: skip
            return [o for o in near if o.id == hid] or near  # the same id first: the tracker followed it

        seen = found()
        if not seen and not self.over:  # one scene camera: the arm often hides what it just put down
            self.home(2.0)
            seen = found()
        if not seen:
            attempts.append({"stage": "place", "ok": None, "why": "released, but perception does not find it at the predicted place: look at the images"})
            return {"ok": None, "object": hid, "message": "could not confirm", "attempts": attempts, "steps_left": self.max_steps - self.step}
        o = min(seen, key=lambda o: np.linalg.norm(o.center[:2] - want[:2]))
        rel = relation(o.to_json(), self._obj(target).to_json()) if target is not None else None
        if rel is not None:  # how well the sides line up (as seen; boxes repeat every 90 or 180 deg)
            t = self._obj(target)
            per = 90.0 if min(abs(o.size[0] - o.size[1]), abs(t.size[0] - t.size[1])) < 0.006 else 180.0
            rel["yaw_error_deg"] = round(float(abs((o.yaw_deg - t.yaw_deg + per / 2) % per - per / 2)), 1)
        ok = rel["ok"] if rel else True
        attempts.append({"stage": "place", "ok": ok, "dist_m": round(float(np.linalg.norm(o.center[:2] - want[:2])), 4), "relation": rel})
        return {"ok": ok, "object": o.id, "chosen": c, "message": "placed" if ok else "placed, but not on/in the target by the boxes", "attempts": attempts,
                "steps_left": self.max_steps - self.step}  # fmt: skip
    return {"ok": False, "object": hid, "message": "place failed", "attempts": attempts, "steps_left": self.max_steps - self.step}


for _fn in (wrist_check, grasps, places, check_grasp, check_place, plan_pick, plan_place, plan_lift, plan_release, plan_move, run, lift, release, move,
            verify_grasp, pick_verified, place_verified):  # fmt: skip
    setattr(Episode, _fn.__name__, _fn)
Episode.relation = staticmethod(relation)
