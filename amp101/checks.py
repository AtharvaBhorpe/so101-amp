"""Collision checks: the arm's capsules against the table and the scene's object boxes."""

import math

import numpy as np

from . import geom

SELF_PAIRS = [(4, 0), (5, 0), (6, 0), (4, 1), (5, 1), (6, 1), (3, 0), (2, 0)]  # capsule indices (kinematics.capsules)
SELF_MARGIN = 0.005


def check(kin, q, objects, table_z: float, *, held=None, ignore=(), gripper_open: float = 1.0, margin: float = 0.004,
          table_clearance: float = 0.008, shift=None) -> dict:  # fmt: skip
    """AMP1's check(): reachable/in_limits/collision_free and contacts [{link, obstacle, clearance_m}].
    The jaws' capsules are allowed near the object being picked only when it is in `ignore`."""
    q = np.asarray(q, float)
    in_limits = bool(np.all(q >= kin.lower - 0.03) and np.all(q <= kin.upper + 0.03))  # encoders read past a limit under load
    caps = kin.capsules(q, gripper_open)
    if shift is not None:  # where the table map says the gripper really ends up
        caps = [(p0 + shift, p1 + shift, r, n) if i >= 4 else (p0, p1, r, n) for i, (p0, p1, r, n) in enumerate(caps)]
    contacts = []
    for p0, p1, r, name in caps[1:]:
        finger = name in ("jaw", "fixed jaw")
        low = min(p0[2], p1[2]) - r
        clear = low - table_z - (table_clearance if finger else 0.004)
        if clear < 0:
            contacts.append({"link": name, "obstacle": "table", "clearance_m": round(float(low - table_z), 4)})
    # the gripper and the wrist against the arm's own base and upper arm (the joints next to each other are left out)
    for i, j in SELF_PAIRS:
        (a0, a1, ra, na), (b0, b1, rb, nb) = caps[i], caps[j]
        d = geom.seg_dist(a0, a1, b0, b1) - ra - rb
        if d < SELF_MARGIN:
            contacts.append({"link": na, "obstacle": f"self: {nb}", "clearance_m": round(float(d), 4)})
    for o in objects:
        if o.id in ignore or (held is not None and o.id == held) or o.state == "held":
            continue
        centre = np.array([o.center[0], o.center[1], o.bottom_z + o.size[2] / 2])
        half = np.array(o.size) / 2
        for p0, p1, r, name in caps[1:]:
            d = geom.seg_box_dist(p0, p1, centre, half, math.radians(o.yaw_deg), 8) - r
            if d < margin:
                contacts.append({"link": name, "obstacle": o.id, "clearance_m": round(float(d), 4)})
    return {"reachable": True, "in_limits": in_limits, "collision_free": not contacts and in_limits, "contacts": contacts}
