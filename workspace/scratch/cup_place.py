"""Black round cup: measure, pick by the rim wall, place on a target, verify. (See notes.md.)

Two calls do the whole task:

  ../.venv/bin/amp py 'exec(open("scratch/cup_place.py").read()); print(cup_survey(target_uv=(653,167)))'
      Measures the cup in the scene image (no perception object exists for it), registers it,
      moves to a hover over it and saves ONE wrist image with candidate grasp angles drawn on the
      rim. Look at it and choose an angle whose contact point is clear of the screw bosses (the
      small holes on the rim) and of the two side tabs. `recommended` is a guess, not a check.

  ../.venv/bin/amp py 'exec(open("scratch/cup_place.py").read()); print(cup_place(162, target_uv=(653,167)))'
      Grasps the wall at that angle, checks the hold, carries the cup to the target pixel (scene
      camera, table plane), releases, goes home, re-measures and reports the landing error, and
      saves the final scene and wrist images.

Every motion is previewed and collision-checked first; any refusal or failed check stops the run
and says why (the arm stays where it is). Angles are degrees in the base frame, measured at the
cup centre: 180 is the wall facing the robot.
"""
import numpy as np

CUP = dict(rim_h=0.045,      # rim plane above the table (fits a 6.45 cm rim in the scene image)
           rim_r=0.032,      # rim radius
           base_r=0.030,     # radius of the footprint
           wall_off=0.031,   # cup centre -> TCP when gripping the wall
           tcp_below_rim=0.015,
           hover_z=0.075,    # highest top-down hover that is reachable near x = 0.2
           place_off=0.026,  # TCP = target - place_off along the radial direction
           release_z=0.039,
           dark=60)          # max(R,G,B) below this is "black"
PLACE_BIAS = np.array([0.0, -0.012])  # landings came out 12-13 mm to +y in 3 runs; aim this much the other way
HOLD_DIFF_MAX = 15.0         # wrist-image change between two lifted heights; held ~5, not held ~30


def _table_z():
    return ep.observe()["embodiment"]["workspace"]["table_z"]


def _ang(a):
    return (a + 180.0) % 360.0 - 180.0


def _dark_mask(im):
    return (im.max(axis=2) < CUP["dark"]).astype(np.uint8)


def _disc_px(cam, c, z, r, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t), np.full(n, z)], 1)
    return np.array([np.ravel(cam.project(p)[0])[:2] for p in pts])


def cup_measure(hint_uv=None, show_fit=False):
    """Fit the cup (rim disc + footprint disc, projected) to the dark blob in the scene image.
    Returns {"center": [x, y], "iou", "tab_deg": [...], "blob_uv"}."""
    import cv2
    cam = ep.camera("scene"); tz = _table_z()
    im = ep.rgb("scene"); m = _dark_mask(im)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 3000 or area > 30000:
            continue
        circ = area / (np.pi * (max(w, h) / 2) ** 2)          # ~0.8+ for the round cup
        u, v = cents[i]
        if hint_uv is not None:
            score = -np.hypot(u - hint_uv[0], v - hint_uv[1])
        else:
            score = circ if 0.6 < circ and 0.75 < w / h < 1.35 else -1
        if best is None or score > best[0]:
            best = (score, i)
    if best is None or (hint_uv is None and best[0] < 0):
        raise RuntimeError("no round dark blob found; pass hint_uv=(u, v) on the cup")
    i = best[1]; x, y, w, h, _ = stats[i]
    pad = 25; x0, y0 = max(x - pad, 0), max(y - pad, 0)
    win = (lab[y0:y + h + pad, x0:x + w + pad] == i).astype(np.uint8)
    off = np.array([x0, y0])

    c0 = np.array(ep.pick("scene", *cents[i], height_m=CUP["rim_h"] / 2)["point"][:2])
    # Project each disc once at c0; a small shift of the centre moves it by a fixed Jacobian.
    discs = []
    for z, rad in ((tz + CUP["rim_h"], CUP["rim_r"]), (tz, CUP["base_r"])):
        p0 = _disc_px(cam, c0, z, rad, 48)
        uv0 = np.ravel(cam.project([*c0, z])[0])[:2]
        J = np.stack([np.ravel(cam.project([c0[0] + 0.01, c0[1], z])[0])[:2] - uv0,
                      np.ravel(cam.project([c0[0], c0[1] + 0.01, z])[0])[:2] - uv0], 1) / 0.01
        discs.append((p0, J))

    def iou(c):
        r = np.zeros_like(win); dc = np.asarray(c) - c0
        for p0, J in discs:
            cv2.fillPoly(r, [np.round(p0 + J @ dc - off).astype(np.int32)], 1)
        inter = np.logical_and(r, win).sum(); uni = np.logical_or(r, win).sum()
        return inter / max(uni, 1), r

    best_c, best_s = c0, -1
    for step, span in ((0.002, 0.016), (0.0005, 0.003)):
        base = best_c.copy()
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                s, _ = iou(base + [dx, dy])
                if s > best_s:
                    best_s, best_c = s, base + [dx, dy]
    s, model = iou(best_c)
    # Tabs: blob pixels well outside the fitted discs.
    resid = np.logical_and(win, cv2.dilate(model, np.ones((7, 7), np.uint8)) == 0)
    tabs = []
    if resid.sum() > 30:
        cu = np.ravel(cam.project([*best_c, tz + CUP["rim_h"]])[0])[:2]
        vs, us = np.nonzero(resid)
        pts = np.stack([us + x0, vs + y0], 1)
        # pixel offsets -> world offsets with the inverse rim-plane Jacobian
        Jinv = np.linalg.inv(discs[0][1])
        world = (Jinv @ (pts - cu).T).T
        angs = np.degrees(np.arctan2(world[:, 1], world[:, 0]))
        # two opposite tabs: fold to [0, 180) and take the circular mean of doubled angles
        a2 = np.radians(angs * 2)
        t = np.degrees(np.arctan2(np.sin(a2).mean(), np.cos(a2).mean())) / 2
        tabs = [round(_ang(t), 1), round(_ang(t + 180), 1)]
    out = {"center": [round(float(v), 4) for v in best_c], "iou": round(float(s), 3), "tab_deg": tabs}
    if show_fit:
        pts = [{"xyz": [*best_c, tz + CUP["rim_h"]], "label": "cup"}]
        out["image"] = show(ep.annotate("scene", points=pts, zoom=[*best_c, tz + 0.02]), "cup fit")
    return out


def _grasp_poses(c, angle):
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    g = np.asarray(c) + CUP["wall_off"] * d
    yaw = _ang(angle - 180)
    tz = _table_z()
    gz = tz + CUP["rim_h"] - CUP["tcp_below_rim"]
    return g, yaw, rh.top_down([*g, CUP["hover_z"]], yaw), rh.top_down([*g, gz], yaw)


def _register(c):
    old = [o.id for o in ep.objects() if o.source == "agent" and "black cup" in (o.label or "")]
    tz = _table_z()
    return ep.define_object(obb={"center": [c[0], c[1], tz + CUP["rim_h"] / 2],
                                 "size": [0.066, 0.066, CUP["rim_h"]], "yaw_deg": 0},
                            label="black cup", replace=old).id


def _safe_execute(wps, what, ignore=()):
    pv = ep.preview(wps)
    if not pv["ok"]:
        raise RuntimeError(f"{what}: preview refused: {rh.explain(pv)}")
    bad = [k for k, x in enumerate(ep.check_batch(pv["q"][::4], ignore=list(ignore))) if not x["collision_free"]]
    if bad:
        raise RuntimeError(f"{what}: collision at sample {bad[0]}")
    ep.execute(pv)
    lc = ep.observe()["last_chunk"]
    if lc["status"] != "done":
        raise RuntimeError(f"{what}: motion {lc['status']}: {lc.get('message')}")


def _go_hover(hover, ignore=()):
    """Joint-space move to a top-down hover (a Cartesian path from home is often unreachable)."""
    tcp = np.array(ep.observe()["robot"]["tcp_pose"][:3])
    if np.linalg.norm(tcp - hover[:3]) < 0.01:
        return
    r = ep.ik(hover); sols = [s for s in r["solutions"] if s["ok"]]
    if not sols:
        raise RuntimeError(f"hover {np.round(hover[:3], 3)} unreachable")
    q1 = np.array(sols[0]["q"]); q0 = np.array(ep.observe()["robot"]["q"])
    qs = [q0 + (q1 - q0) * a for a in np.linspace(0, 1, 15)]
    if any(not x["collision_free"] for x in ep.check_batch(qs, ignore=list(ignore))):
        raise RuntimeError("joint path to hover collides")
    ep.move_joints(list(q1), duration=3.5)


def cup_survey(target_uv=None, hint_uv=None, angles=None):
    """Measure, register, hover, and save one wrist image with candidate angles. Moves the arm."""
    meas = cup_measure(hint_uv)
    c = np.array(meas["center"]); cid = _register(c)
    base_dir = np.degrees(np.arctan2(-c[1], -c[0]))           # wall facing the robot
    if angles is None:
        angles = [round(_ang(base_dir + k)) for k in range(-75, 76, 15)]
    # Recommendation: assume bosses sit at the tab angles + k*90 and stay 45 deg from them.
    rec = None
    if meas["tab_deg"]:
        t = meas["tab_deg"][0]
        cands = [_ang(t + 45 + 90 * k) for k in range(4)]
        rec = round(min(cands, key=lambda a: abs(_ang(a - base_dir))))
    # Hover over the base-facing wall, open, look down.
    _, _, hover, _ = _grasp_poses(c, rec if rec is not None else base_dir)
    ep.gripper(False, duration=0.8)
    _go_hover(hover, ignore=[cid])
    tz = _table_z()
    pts = [{"xyz": [c[0] + CUP["rim_r"] * np.cos(np.radians(a)), c[1] + CUP["rim_r"] * np.sin(np.radians(a)),
                    tz + CUP["rim_h"]], "label": str(a)} for a in angles]
    img = show(ep.annotate("wrist", points=pts, objects=False), "survey: candidate grasp angles")
    out = {"cup": meas, "cup_id": cid, "base_facing_deg": round(base_dir), "candidates": angles,
           "recommended": rec, "wrist_image": img}
    if target_uv is not None:
        out["target"] = [round(float(v), 4) for v in ep.pick("scene", *target_uv, height_m=0)["point"][:2]]
    return out


def _wrist_gray():
    return np.asarray(Image.fromarray(ep.rgb("wrist")).convert("L")).astype(float)


def cup_place(angle_deg, target_uv=None, target_xy=None, cup_xy=None, hint_uv=None):
    """Pick the cup by the wall at angle_deg and place it centred on the target. Moves the arm."""
    log = []
    tz = _table_z()
    c = np.array(cup_xy) if cup_xy is not None else np.array(cup_measure(hint_uv)["center"])
    cid = _register(c)
    if target_xy is None:
        if target_uv is None:
            raise ValueError("give target_uv (scene pixel) or target_xy (base frame)")
        target_xy = ep.pick("scene", *target_uv, height_m=0)["point"][:2]
    t = np.array(target_xy, float)
    g, yaw, hover, grasp = _grasp_poses(c, angle_deg)
    log.append(f"cup {c.round(4).tolist()} grasp {g.round(4).tolist()} yaw {yaw:.1f}; target {t.round(4).tolist()}")

    # Pick.
    ep.gripper(False, duration=0.8)
    _go_hover(hover, ignore=[cid])
    _safe_execute([rh.waypoint(2.0, hover, gripper=0), rh.waypoint(5.0, grasp, gripper=0)], "descend", [cid])
    ep.gripper(True, duration=1.5)
    log.append(f"closed: {ep.observe()['robot']['gripper_measured']:.2f} (0.28 = not seated yet, normal)")
    _safe_execute([rh.waypoint(1.5, rh.top_down([*g, CUP['hover_z'] - 0.02], yaw), gripper=1)], "lift 1", [cid])
    a = _wrist_gray()
    _safe_execute([rh.waypoint(1.5, rh.top_down([*g, CUP['hover_z']], yaw), gripper=1)], "lift 2", [cid])
    b = _wrist_gray()
    diff = float(np.abs(a[380:720, 80:620] - b[380:720, 80:620]).mean())
    gm = ep.observe()["robot"]["gripper_measured"]
    log.append(f"hold check: wrist change {diff:.1f} (held < {HOLD_DIFF_MAX}), gripper {gm:.2f}")
    if diff > HOLD_DIFF_MAX:
        img = show(ep.rgb("wrist"), "hold check failed")
        return {"ok": False, "stage": "hold", "log": log, "wrist_image": img}

    # Place: hang the cup radially outward, so the TCP stays closer to the base.
    u = t / np.linalg.norm(t); psi = float(np.degrees(np.arctan2(u[1], u[0])))
    tcp = t + PLACE_BIAS - CUP["place_off"] * u
    above = rh.top_down([*tcp, CUP["hover_z"]], psi); rel = rh.top_down([*tcp, CUP["release_z"]], psi)
    _safe_execute([rh.waypoint(3.5, above, gripper=1), rh.waypoint(5.5, rel, gripper=1)], "carry", [cid])
    ep.gripper(False, duration=1.0)
    _safe_execute([rh.waypoint(3.5, above, gripper=0)], "retreat", [cid])
    wrist = show(ep.rgb("wrist"), "after release")
    ep.home(duration=3.5)

    # Verify from the scene camera.
    try:
        m = cup_measure(hint_uv=tuple(np.ravel(ep.camera("scene").project([*t, tz + 0.02])[0])[:2]))
        err = np.array(m["center"]) - t
        _register(np.array(m["center"]))
        log.append(f"landed at {m['center']}, off target by {np.round(err * 1000).astype(int).tolist()} mm (fit IoU {m['iou']})")
        ok = bool(np.linalg.norm(err) < 0.015)
    except Exception as e:
        log.append(f"could not re-measure: {e}"); ok = None
    scene = show(ep.annotate("scene", points=[{"xyz": [*t, tz], "label": "target"}]), "final scene")
    return {"ok": ok, "log": log, "wrist_image": wrist, "scene_image": scene}
