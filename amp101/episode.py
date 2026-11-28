"""The episode API: AMP1's SDK surface for an SO-101, served to the agent's kernel (server.py) and
called through `ep` (rh.py). Names, arguments and conventions follow AMP1's reference
(github.com/apple-aiml-research/ml-amp, harnesses/_sdk_amp1_basic/reference.md) wherever the
hardware allows, so its prompt and its lessons carry over. Differences, all said in this
harness's references (agent/reference_basic.md, agent/reference_assistive.md):

* no depth camera: perception is RGB plus the calibrated table plane (AMP1's `rgb_only`), and
  pick(cam, u, v) returns the point on a horizontal plane at a height you give;
* five joints: orientations are reachable only within limits, and previews say how far off;
* the gripper is the SO-101's (stock or pgripper), read through LeRobot.

Gripper conventions are AMP1's: command 0 = open, 1 = closed; `gripper_measured` 0 = open ..
1 = closed; closed on nothing reads near `closed_empty`; below `held_below` something is held.
"""

import math
import time
import uuid

import cv2
import numpy as np

from . import checks, geom, motion, perception, render
from .calib import procedures as calib_proc
from .perception import Obj, Tracker

BASIC_ONLY = {"grasps", "places", "check_grasp", "check_place", "plan_pick", "plan_place", "plan_lift", "plan_release", "plan_move",
              "run", "lift", "release", "move", "verify_grasp", "pick_verified", "place_verified"}  # fmt: skip


class HarnessError(Exception):
    pass


class EpisodeOver(HarnessError):
    pass


class Episode:
    def __init__(self, session, instruction: str = "", max_steps: int = 4000, harness: str = "basic", overlays=(), wall_limit_s: float = 3600):
        self.S = session
        self.instruction = instruction
        self.max_steps = int(max_steps)
        self.harness = harness
        self.overlays = set(overlays)
        self.step = 0
        self.t0 = time.time()
        self.wall_limit_s = wall_limit_s
        self.over = False
        self.end_reason = None
        self.last_chunk = {"kind": None, "status": "done", "n_steps": 0, "message": ""}
        self.gripper_cmd = 0.0 if self.S.robot.read()["gripper"] > 0.5 else 1.0
        self.held: str | None = None
        self.held_yaw_rel = None  # the held object's yaw minus the jaw's, deg, from the moment it was gripped
        self.tracker = Tracker()
        self.plans: dict[str, dict] = {}
        self.log: list[dict] = []
        self.hooks: list = []  # called after every motion (the benchmark's disturbances)
        self._perceive()

    # ------------------------------------------------------------------ dispatch

    def call(self, name: str, *args, **kwargs):
        if name == "view":  # the viewer's poll: not an agent call, so not logged, and it works after the episode ends
            return self.view(*args, **kwargs)
        if name.startswith("_"):  # private, and _truth (the simulator's ground truth) is for scoring only
            raise HarnessError(f"no call {name}")
        if self.harness == "basic" and name in BASIC_ONLY:
            raise HarnessError(f"{name}() is part of the assistive harness; this episode runs the basic one (timed TCP waypoints and the gripper)")
        if name in ("objects", "reperceive", "segment", "define_object", "forget_object", "object_at", "object_at_pixel") and "no_perception" in self.overlays:
            raise HarnessError(f"{name}() is not available: this episode has no perception (no_perception overlay)")
        if name in ("camera", "annotate", "pick", "object_at_pixel") and "no_calibration" in self.overlays:
            raise HarnessError(f"{name}() is not available: this episode has no camera calibration (no_calibration overlay)")
        if self.over and name not in ("observe", "status", "budget"):
            raise EpisodeOver(f"the episode is over ({self.end_reason})")
        if self._wall_left() <= 0:
            self._end("wall-clock limit")
            raise EpisodeOver("the episode is over (wall-clock limit)")
        fn = getattr(self, name, None)
        if fn is None or not callable(fn):
            raise HarnessError(f"no call {name}")
        self.log.append({"t": round(time.time() - self.t0, 2), "call": name, "step": self.step})
        return fn(*args, **kwargs)

    def _wall_left(self):
        return self.wall_limit_s - (time.time() - self.t0)

    def _end(self, why):
        self.over, self.end_reason = True, why

    # ------------------------------------------------------------------ the robot's description

    def embodiment(self) -> dict:
        S = self.S
        cams = []
        for name, role in S.roles.items():
            if "wrist_only" in self.overlays and role != "wrist" or "scene_only" in self.overlays and role == "wrist":
                continue
            m = S.models[name]
            cams.append({"name": name, "width": m.size[0], "height": m.size[1], "depth": S.has_depth(name), "role": role})
        return {
            "name": "SO-101 (LeRobot)" + (" — simulated" if not S.real else ""),
            "cameras": cams,
            "arms": [{"name": "arm", "joints": list(S.kin.chain.names), "q_min": S.kin.lower.tolist(), "q_max": S.kin.upper.tolist(), "q_home": S.q_home.tolist()}],
            "end_effectors": [{"name": "gripper", "arm": "arm", "closing_axis": "x", "approach_axis": "z",
                               "gripper": {"kind": "parallel" if S.cfg["robot"].get("tool") == "pgripper" else "rotating jaw", "model": S.cfg["robot"].get("tool", "stock"),
                                           "stroke_m": S.jaw_max + 0.01, "max_width_m": S.jaw_max - 0.005, "closed_empty": 0.97, "held_below": 0.92,
                                           "tip_reach_m": {"open": 0.0, "closing": 0.005}}}],  # fmt: skip
            "workspace": {"support": "table", "box": S.cfg["workspace"]["box"], "table_z": S.table_z},
            "joint_count": 5,
            "notes": "5 joints: position is exact, orientation only partly free (preview reports the error). " + ("Depth: see depth(cam) for which cameras; good to about 1 cm." if any(c["depth"] for c in cams) else "No depth cameras."),
        }

    def _robot_state(self) -> dict:
        r = self.S.robot.read()
        q = r["q"]
        T = self.S.kin.fk(q)
        meas = 1.0 - r["gripper"]
        return {"q": q.tolist(), "gripper_cmd": self.gripper_cmd, "gripper_measured": round(float(meas), 3), "gripper_gap_m": round(float(r["gripper"] * self.S.jaw_max), 4),
                "tcp_pose": motion.T_to_pose7(T), "ee_pose": motion.T_to_pose7(self.S.kin.flange(q)), "q_min": self.S.kin.lower.tolist(),
                "q_max": self.S.kin.upper.tolist(), "q_home": self.S.q_home.tolist()}  # fmt: skip

    def observe(self) -> dict:
        cams = {}
        for c in self.embodiment()["cameras"]:
            m = self.S.models[c["name"]]
            T = None if "no_calibration" in self.overlays else self.S.T_world_cam(c["name"])
            cams[c["name"]] = {"K": None if "no_calibration" in self.overlays else m.K.tolist(), "dist": m.dist.tolist(), "width": m.size[0], "height": m.size[1],
                               "T_world_cam": None if T is None else np.asarray(T).tolist()}  # fmt: skip
        return {"instruction": self.instruction, "mode": "episode_over" if self.over else "awaiting_plan", "step": self.step, "max_steps": self.max_steps,
                "steps_left": max(0, self.max_steps - self.step), "control_dt": self.S.dt, "embodiment": self.embodiment(), "robot": self._robot_state(),
                "cameras": cams, "held": None if self.held is None else {"object": self.held, "reason": "the gripper closed on it and reads partly closed"},
                "last_chunk": self.last_chunk, "objects": [] if "no_perception" in self.overlays else [o.to_json() for o in self.tracker.all()],
                "perception_notes": self.tracker.notes, "calibration": self.calibration()}  # fmt: skip

    def view(self, perceive: bool = False, busy: bool = False) -> dict:
        """Everything `amp view` draws, in one reply: joints, objects, the newest plan, tags, camera pictures
        (JPEG) and half-size depth. `perceive`: look again first, as reperceive() does (the arm is idle
        whenever this runs: calls are served one at a time)."""
        from .calib.markers import detect

        S = self.S
        if perceive and not self.over and not busy:
            self._perceive(fast=True)
        r = S.robot.peek() if busy else S.robot.read()  # busy: a motion owns the motor bus, so no reads of our own
        cams, tags = {}, {}
        for name in S.cams:
            m = S.models[name]
            T = (None if S.T_flange_wrist is None else S.kin.flange(r["q"]) @ S.T_flange_wrist) if S.roles.get(name) == "wrist" else S.T_world_cam(name)
            d = S.depth(name, n=1, fresh=False)
            img = S.cams[name].read()
            if name == S.cfg["calibration"]["scene_camera"]:
                tags = {k: c.tolist() for k, c in detect(img, chess=False).items()}
            if np.any(m.dist):  # the viewer draws through a plain pinhole: give it the picture with the lens distortion taken out
                img = cv2.undistort(img, m.K, m.dist)
            cams[name] = {"jpeg": cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "K": m.K.tolist(), "size": list(m.size),
                          "T_world_cam": None if T is None else np.asarray(T).tolist(), "depth": None if d is None else d[::2, ::2].astype(np.float16)}  # fmt: skip
        plan = None
        if self.plans and not list(self.plans.values())[-1].get("ran"):  # a plan is drawn until it has been run
            p = list(self.plans.values())[-1]
            qs = p.get("q") or []
            idx = np.unique(np.linspace(0, len(qs) - 1, min(40, len(qs))).astype(int)) if qs else []
            plan = {"id": p.get("plan_id"), "ok": bool(p.get("ok")), "kind": p.get("kind", "waypoints"), "steps": [int(i) for i in idx], "n": len(qs),
                    "tcp": [S.kin.fk(np.asarray(qs[i])).tolist() for i in idx], "issues": [i.get("message", "") for i in p.get("issues", [])]}  # fmt: skip
            if p.get("grasp"):
                Tg = motion.pose7_to_T(p["grasp"]["tcp"])
                pre = Tg.copy()
                pre[:3, 3] -= Tg[:3, 2] * float(p["grasp"].get("approach_m", assist.APPROACH))
                plan.update(hover=pre.tolist(), grasp=Tg.tolist(), width=float(p["grasp"].get("width", 0.04)) + 0.01)
        return {"q": (r["q"] + S.kin.chain.offsets).tolist(), "gripper": float(r["gripper"]), "objects": [o.to_json() for o in self.tracker.all()],
                "cams": cams, "box": S.cfg["workspace"]["box"], "table_z": S.table_z, "instruction": self.instruction, "held": self.held,
                "tcp": S.kin.fk(r["q"]).tolist(), "jaw_max": S.jaw_max, "plan": plan, "tags": tags, "gripper_tag": S.cfg["calibration"]["gripper_marker"]["id"],
                "board": None if S.T_base_board is None else S.T_base_board.tolist(), "notes": self.tracker.notes, "last_chunk": self.last_chunk}  # fmt: skip

    def calibration(self) -> dict:
        S = self.S
        return {"scene_camera": S.T_base_cam is not None, "wrist_camera": S.T_flange_wrist is not None, "table": S.T_base_board is not None,
                "joint_offsets_deg": np.degrees(S.kin.chain.offsets).round(2).tolist(), "table_map": bool(S.table_map), "table_z": S.table_z}  # fmt: skip

    # ------------------------------------------------------------------ seeing

    def _cam_ok(self, cam):
        names = [c["name"] for c in self.embodiment()["cameras"]]
        if cam not in names:
            raise HarnessError(f"no camera {cam!r}; this robot has {names}")

    def rgb(self, cam: str) -> np.ndarray:
        self._cam_ok(cam)
        return cv2.cvtColor(self.S.frame(cam), cv2.COLOR_BGR2RGB)

    def depth(self, cam: str):
        """Metres along the optical axis per pixel, NaN where stereo found nothing."""
        self._cam_ok(cam)
        d = self.S.depth(cam)
        if d is None:
            raise HarnessError(f"camera {cam!r} has no depth: use the table plane (pick(cam, u, v, height_m=...)) and several views")
        return d

    def height_map(self, cam: str):
        """Height above the table per pixel (metres, NaN where unknown), from depth and the camera's calibration."""
        self._cam_ok(cam)
        h = self.S.height_map(cam)
        if h is None:
            raise HarnessError(f"camera {cam!r} has no depth or is not calibrated")
        return h

    def camera(self, cam: str) -> dict:
        self._cam_ok(cam)
        T = self.S.T_world_cam(cam)
        if T is None:
            raise HarnessError(f"camera {cam!r} is not calibrated yet: run the calibration (README) or ep.relocalize_camera()")
        m = self.S.models[cam]
        return {"name": cam, "K": m.K.tolist(), "dist": m.dist.tolist(), "size": list(m.size), "T_world_cam": np.asarray(T).tolist()}

    def pick(self, cam: str, u: float, v: float, height_m: float = 0.0) -> dict:
        """The 3D point under a pixel, on the horizontal plane `height_m` above the table (no depth here)."""
        c = self.camera(cam)
        p = self.S.models[cam].to_plane(np.array(c["T_world_cam"]), [[u, v]], self.S.table_z + height_m)[0]
        if np.isnan(p).any():
            raise HarnessError("that pixel's ray never meets the plane (above the horizon)")
        out = {"point": p.round(4).tolist(), "plane_z": self.S.table_z + height_m, "note": "no depth: this is where the ray meets that plane"}
        d = self.S.depth(cam)
        if d is not None:
            ui, vi = int(np.clip(round(u), 3, d.shape[1] - 4)), int(np.clip(round(v), 3, d.shape[0] - 4))
            patch = d[vi - 3 : vi + 4, ui - 3 : ui + 4]
            if np.isfinite(patch).mean() > 0.5:
                T = np.array(c["T_world_cam"])
                r = self.S.models[cam].rays([[u, v]])[0]
                pd = T[:3, :3] @ (r / r[2] * float(np.nanmedian(patch))) + T[:3, 3]
                out.update(depth_point=pd.round(4).tolist(), height_above_table_m=round(float(pd[2] - self.S.table_z), 4),
                           note="`point` is where the ray meets the plane; `depth_point` is what stereo depth measured there (about +-1 cm)")  # fmt: skip
        return out

    def object_at(self, point, max_dist: float = 0.03) -> dict:
        p = np.asarray(point, float)
        best, bd = None, 1e9
        for o in self.tracker.all():
            d = float(np.linalg.norm(o.center[:2] - p[:2])) + max(0.0, abs(p[2] - (o.bottom_z + o.size[2] / 2)) - o.size[2] / 2)
            if d < bd:
                best, bd = o, d
        return {"id": best.id if best is not None and bd <= max_dist + (max(best.size[:2]) / 2 if best else 0) else None, "distance_m": round(bd, 4)}

    def object_at_pixel(self, cam: str, u: float, v: float) -> dict:
        """The object whose box the pixel's ray passes through first (closest to the camera)."""
        c = self.camera(cam)
        T = np.array(c["T_world_cam"])
        ray = T[:3, :3] @ self.S.models[cam].rays([[u, v]])[0]
        o0 = T[:3, 3]
        best = None
        for o in self.tracker.all():
            for s in np.linspace(0.05, 1.5, 300):
                p = o0 + ray * s
                if p[2] < self.S.table_z - 0.002:
                    break
                c_, sn = math.cos(math.radians(-o.yaw_deg)), math.sin(math.radians(-o.yaw_deg))
                d = p[:2] - o.center[:2]
                loc = np.array([c_ * d[0] - sn * d[1], sn * d[0] + c_ * d[1]])
                if abs(loc[0]) <= o.size[0] / 2 and abs(loc[1]) <= o.size[1] / 2 and o.bottom_z <= p[2] <= o.top_z:
                    if best is None or s < best[0]:
                        best = (s, o, p)
                    break
        if best is None:
            return {"id": None, "distance_m": None, "point": None}
        return {"id": best[1].id, "distance_m": 0.0, "point": best[2].round(4).tolist()}

    # ------------------------------------------------------------------ objects

    def _perceive(self, fast: bool = False) -> None:
        """`fast` (the viewer's refresh): the newest frames at once instead of waiting for ones taken after this call."""
        S = self.S
        cam = S.cfg["calibration"]["scene_camera"]
        if "no_perception" in self.overlays or "wrist_only" in self.overlays or S.T_base_cam is None:
            self.tracker.notes = (["no objects: the scene camera is not calibrated"] if S.T_base_cam is None else
                                  ["no automatic objects without the scene camera: segment() and define_object() on wrist images"]
                                  if "wrist_only" in self.overlays and "no_perception" not in self.overlays else [])  # fmt: skip
            return
        q = S.robot.read()["q"]
        box = S.cfg["workspace"]["box"]
        objs = {o.id: o for o in self.tracker.all()}
        stacked = [{"xy": o.center[:2].copy(), "colour": perception.colour_name(np.array(o.color[::-1])), "z": objs[o.on].top_z, "r": 0.03}
                   for o in objs.values() if o.on in objs and o.state != "held"]  # fmt: skip
        held_o = objs.get(self.held) if self.held else None
        if held_o is not None:  # where it is now: in the jaws
            T = S.kin.fk(q)
            held_o.center, held_o.bottom_z = np.array([T[0, 3], T[1, 3], T[2, 3]]), T[2, 3] - held_o.size[2] / 2
        caps = S.kin.capsules(q)
        if S.cfg["robot"].get("tool") == "pgripper":  # wider than the stock gripper the capsules describe, and bright orange: keep it out of the objects
            caps.append((S.kin.flange(q)[:3, 3], S.kin.fk(q)[:3, 3], 0.05, "pgripper outline"))
        dets, notes = perception.perceive(S.cams[cam].read() if fast else S.frame(cam), S.models[cam], S.T_base_cam, S.table_z, caps, ((box[0], box[1] + 0.05), (box[2] - 0.05, box[3] + 0.05)),
                                          stacked=stacked, occluders=[held_o.corners()] if held_o is not None else [], height_map=S.height_map(cam, 1, False) if fast else S.height_map(cam))  # fmt: skip
        if S.cfg["robot"].get("tool") == "pgripper":  # a blob right at the gripper is the gripper or half hidden by it: never a new object
            for d in dets:
                if geom.seg_dist_xy(d.center[:2], S.kin.flange(q)[:2, 3], S.kin.fk(q)[:2, 3]) < 0.06:
                    d.occluded = True
        under = [objs[o.on] for o in objs.values() if o.on in objs and o.state != "held"]
        for d in dets:  # what something stands on shows only its sides: keep the box measured when it stood free
            dn = perception.colour_name(np.array(d.color[::-1]))
            if any(dn == perception.colour_name(np.array(u.color[::-1])) and np.hypot(*(d.center[:2] - u.center[:2])) < 0.04 for u in under):
                d.keep_pose = True
        if self.held:
            h = self.tracker.get(self.held)
            T = S.kin.fk(q)
            if h is not None:
                # the held object seen in the jaws reads, lifted to the table, as a box further along the camera's ray through it:
                # drop detections of its colour on the stretch of table from under the jaws to where that ray meets the table
                same = perception.colour_name(np.array(h.color[::-1]))
                cam_p = S.T_base_cam[:3, 3]
                ray = T[:3, 3] - cam_p
                far = T[:3, 3] + ray * (max(0.0, T[2, 3] - S.table_z) / max(1e-6, -ray[2])) if ray[2] < -1e-6 else T[:3, 3]
                reach = max(h.size[:2]) / 2 + 0.03
                dets = [d for d in dets if not (perception.colour_name(np.array(d.color[::-1])) == same
                                                and geom.seg_dist_xy(d.center[:2], T[:2, 3], far[:2]) < reach)]  # fmt: skip
                h.center = np.array([T[0, 3], T[1, 3], T[2, 3]])
                h.bottom_z = T[2, 3] - h.size[2] / 2
                if self.held_yaw_rel is not None:
                    h.yaw_deg = _wrap90(_jaw_yaw(T) + self.held_yaw_rel)
                h.state = "held"
        if not fast and S.segmenter == "sam3":
            self._follow_agent_objects(cam, caps)
        now = float(S.robot.read()["t"])
        for o in self.tracker.objects.values():  # right under the gripper it cannot be seen: that is no reason to forget it
            if geom.seg_dist_xy(o.center[:2], S.kin.flange(q)[:2, 3], S.kin.fk(q)[:2, 3]) < 0.06:
                o.seen_t = now
        self.tracker.update(dets, self.held, now=now)
        self.tracker.notes = notes + [f"{o.id}: {o.note}" for o in self.tracker.all() if o.note]

    def _follow_agent_objects(self, cam: str, caps) -> None:
        """Objects the agent added are never replaced by perception, so nothing noticed when one was
        pushed. Check each against the picture with SAM3: a mask from a point inside its box must
        cover the box. If it does not, look around for a mask of the same size and colour and move
        the box there; if none is found, say so in the object's note."""
        from . import sam

        S = self.S
        img, m, T = S.cams[cam].read(), S.models[cam], S.T_base_cam
        Tcb = geom.inv(T)
        arm = perception.arm_mask(m, Tcb, caps, img.shape, 20)

        def box_mask(o):
            uv, z = m.project(Tcb, o.corners())
            out = np.zeros(img.shape[:2], np.uint8)
            if np.all(z > 0.03):
                cv2.fillConvexPoly(out, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
            return out

        for o in list(self.tracker.agent.values()):
            if o.id == self.held:
                continue
            full = box_mask(o)
            seen = full.copy()
            for other in self.tracker.all():  # what stands on it hides part of it
                if other.id != o.id and other.top_z > o.top_z + 0.005:
                    seen[box_mask(other) > 0] = 0
            if seen.sum() < 150 or (arm & (seen > 0)).sum() > 0.2 * seen.sum():
                continue  # hidden by the arm or by what is on it: nothing to check now
            d = cv2.distanceTransform(seen, cv2.DIST_L2, 3)
            v, u = np.unravel_index(int(np.argmax(d)), d.shape)
            r = sam.segment_point(img, u, v)
            if r is None:
                return  # no SAM3: leave the agent's objects alone
            if (r[0] & (seen > 0)).sum() / max(1, (r[0] | (seen > 0)).sum()) >= 0.5:
                o.state, o.note = "visible", ""
                continue
            want = cv2.cvtColor(np.uint8([[o.color[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            found = None
            for rad in (0.6, 1.2):
                for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    p = [o.center[0] + rad * max(o.size[:2]) * math.cos(ang), o.center[1] + rad * max(o.size[:2]) * math.sin(ang), o.top_z]
                    pu, pv = m.project(Tcb, [p])[0][0]
                    if not (0 <= pu < img.shape[1] and 0 <= pv < img.shape[0]) or arm[int(pv), int(pu)]:
                        continue
                    r = sam.segment_point(img, pu, pv)
                    if r is None or not 0.5 < r[0].sum() / max(1, full.sum()) < 1.4:
                        continue
                    if np.linalg.norm(np.median(lab[r[0]], axis=0) - want) < 35:
                        found = r[0]
                        break
                if found is not None:
                    break
            cnts = cv2.findContours(found.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if found is not None else []
            fit = perception.lift_blob(m, T, max(cnts, key=cv2.contourArea).reshape(-1, 2), o.bottom_z, img.shape, img, height=float(o.size[2])) if len(cnts) else None
            if fit is None:
                o.state, o.note = "hidden", "not where the model has it any more: look at the picture and segment it again"
                continue
            moved = float(np.hypot(*(np.asarray(fit["center"]) - o.center[:2])))
            o.center[:2], o.yaw_deg, o.state = fit["center"], float(fit["yaw"]), "visible"
            o.note = f"it had moved {moved * 1000:.0f} mm: followed it (outline from SAM3)"

    def objects(self) -> list[dict]:
        return [o.to_json() for o in self.tracker.all()]

    def reperceive(self) -> list[dict]:
        self._perceive()
        return self.objects()

    def _obj(self, ref) -> Obj:
        oid = ref["id"] if isinstance(ref, dict) else str(ref)
        o = self.tracker.get(oid)
        if o is None:
            raise HarnessError(f"unknown object {oid!r}: call objects() and find it again by position, size or colour ({[x.id for x in self.tracker.all()]})")
        return o

    def segment(self, cam: str, u: int, v: int, color_tol: float | None = None, label: str | None = None) -> dict:
        """One object from a pixel (SAM3 mask, or colour flood-fill), as a box on the table; its height from depth where there is depth."""
        c = self.camera(cam)
        img = self.S.frame(cam)
        mask = perception.object_mask(img, u, v, self.S.segmenter, color_tol)
        if mask.sum() < 30:
            raise HarnessError("the region from that pixel is too small: click inside the object, or give color_tol (0.08..0.2)")
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        hm = self.S.height_map(cam)  # with depth, the height is measured (a view from above cannot tell it from the outline)
        m8 = mask.astype(np.uint8)
        h = None if hm is None else perception.blob_height(hm, m8, m8 * 255, np.zeros(mask.shape, bool))
        fit = perception.lift_blob(self.S.models[cam], np.array(c["T_world_cam"]), cnt.reshape(-1, 2), self.S.table_z, img.shape, img, height=h)
        if fit is None:
            raise HarnessError("could not fit a box standing on the table to that region")
        col = np.median(img[mask], axis=0)
        l, w = fit["size"]
        o = Obj(self.tracker.new_id(), label or f"{perception.colour_name(col)} · {l * 100:.0f}x{w * 100:.0f}x{fit['height'] * 100:.0f} cm (segmented)",
                tuple(int(x) for x in col[::-1]), np.array([*fit["center"], self.S.table_z + fit["height"] / 2]), np.array([l, w, fit["height"]]),
                fit["yaw"], self.S.table_z, source="agent", n_px=int(mask.sum()))  # fmt: skip
        self.tracker.agent[o.id] = o
        return o.to_json()

    def define_object(self, aabb=None, obb=None, label: str | None = None, kind: str | None = None, replace=(), color=None) -> dict:
        """An agent object from a box: obb {"center", "size", "yaw_deg"} or aabb [[lo], [hi]]."""
        if obb is not None:
            c, s, yaw = np.asarray(obb["center"], float), np.asarray(obb["size"], float), float(obb.get("yaw_deg", 0.0))
        elif aabb is not None:
            lo, hi = np.asarray(aabb[0], float), np.asarray(aabb[1], float)
            c, s, yaw = (lo + hi) / 2, hi - lo, 0.0
        else:
            raise HarnessError("give obb={'center','size','yaw_deg'} or aabb=[[lo],[hi]] (no points here: there is no depth)")
        for r in replace:
            self.forget_object(r)
        o = Obj(self.tracker.new_id(), label or f"defined · {s[0] * 100:.0f}x{s[1] * 100:.0f}x{s[2] * 100:.0f} cm", tuple(color or (200, 200, 200)),
                c.copy(), s, yaw, float(c[2] - s[2] / 2), source="agent", kind=kind or "object")  # fmt: skip
        self.tracker.agent[o.id] = o
        return o.to_json()

    def forget_object(self, ref) -> dict:
        o = self._obj(ref)
        self.tracker.objects.pop(o.id, None)
        self.tracker.agent.pop(o.id, None)
        if o.source == "perception":
            self.tracker.forgotten.append((o.center[:2].copy(), max(0.015, max(o.size[:2]) * 0.6)))
        return {"ok": True}

    # ------------------------------------------------------------------ rendering

    def annotate(self, cam: str, points=(), boxes=(), plan=None, poses=(), objects=True, grasps=(), places=(), zoom=None) -> np.ndarray:
        """Look before you move: a fresh picture with the model drawn on it. Always: where the model
        thinks the jaws are now ("now": if they are not on the real jaws, the calibration is off by
        that much). With a pick plan: the jaws at "hover" and at "grasp". `zoom`: an object, an xyz
        point or True (the plan's grasp): return a 3x close-up around it instead of the whole picture."""
        c = self.camera(cam)
        objs = self.tracker.all() if objects is True else ([self._obj(o) for o in objects] if objects else [])
        bx = [{"corners": self._obj(b).corners(), "label": b if isinstance(b, str) else None} if isinstance(b, (str, dict)) and not (isinstance(b, dict) and "corners" in b) else b for b in boxes]
        gr = [{"T": motion.pose7_to_T(g["tcp"]), "opening": g.get("width", 0.04) + 0.01, "label": f"g{i}", "color": (60, 220, 60) if g.get("ok") else (60, 60, 230)} for i, g in enumerate(grasps)]
        gr += [{"T": motion.pose7_to_T(p["tcp"]), "opening": 0.05, "label": f"p{i}", "color": (230, 140, 40)} for i, p in enumerate(places)]
        r = self.S.robot.read()
        gr.append({"T": self.S.kin.fk(r["q"]), "opening": r["gripper"] * self.S.jaw_max, "label": "now", "color": (200, 200, 200)})
        g = (plan or {}).get("grasp")
        if g:
            Tg = motion.pose7_to_T(g["tcp"])
            pre = Tg.copy()
            pre[:3, 3] -= Tg[:3, 2] * float(g.get("approach_m", assist.APPROACH))
            opening = float(g.get("width", 0.04)) + 0.01
            gr += [{"T": pre, "opening": opening, "label": "hover", "color": (255, 200, 0)}, {"T": Tg, "opening": opening, "label": "grasp", "color": (0, 140, 255)}]
        img = render.annotate(self.S.frame(cam), self.S.models[cam], np.array(c["T_world_cam"]), objs, points, bx, plan, poses, gr, held=self.held)
        if zoom is not None and zoom is not False:
            p = motion.pose7_to_T(g["tcp"])[:3, 3] if zoom is True and g else (self._obj(zoom).center if isinstance(zoom, (str, dict)) else np.asarray(zoom, float))
            u, v = self.S.models[cam].project(geom.inv(np.array(c["T_world_cam"])), [p])[0][0]
            h, w = img.shape[:2]
            u0, v0 = int(np.clip(u - 130, 0, w - 260)), int(np.clip(v - 130, 0, h - 260))
            img = cv2.resize(img[v0 : v0 + 260, u0 : u0 + 260], (780, 780), interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def render(self, view="iso", size=(960, 540), plan=None, ghost_q=(), highlight=(), points=(), title=None) -> np.ndarray:
        q = self.S.robot.read()["q"]

        def extra(d):
            for p in points:
                d.point(p["xyz"] if isinstance(p, dict) else p, (230, 140, 40), p.get("label") if isinstance(p, dict) else None)

        img = render.render_model(self.tracker.all(), self.S.kin.capsules(q), view, tuple(size), self.S.table_z, plan,
                                  [self.S.kin.capsules(g) for g in ghost_q], set(highlight), extra, title)  # fmt: skip
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def views(self, names=("iso", "top", "front", "side")) -> np.ndarray:
        return render.grid([self.render(n, title=n) for n in names], cols=2)

    def closeup(self, obj, n_views: int = 4, size=(480, 360)) -> np.ndarray:
        o = self._obj(obj)
        imgs, titles = [], []
        for i in range(n_views):
            v = {"target": o.center.tolist(), "azimuth_deg": 200 + 90 * i, "elevation_deg": 35, "distance": 0.30}
            imgs.append(self.render(v, size, highlight=[o.id]))
            titles.append(f"{o.id} az {200 + 90 * i}")
        for cam in [c["name"] for c in self.embodiment()["cameras"]]:
            T = self.S.T_world_cam(cam)
            if T is None:
                continue
            uv, z = self.S.models[cam].project(geom.inv(T), o.corners())
            if np.any(z < 0.02):
                continue
            img = self.annotate(cam, objects=[o.id])
            u0, v0 = uv.min(axis=0) - 60
            u1, v1 = uv.max(axis=0) + 60
            h, w = img.shape[:2]
            crop = img[int(max(0, v0)) : int(min(h, v1)), int(max(0, u0)) : int(min(w, u1))]
            if crop.size:
                imgs.append(crop)
                titles.append(cam)
        return render.grid(imgs, cols=3, titles=titles, cell=size)

    def render_plan(self, preview, view=None) -> np.ndarray:
        qs = preview.get("q") or []
        ghosts = [qs[i] for i in np.linspace(0, len(qs) - 1, min(4, len(qs))).astype(int)] if qs else []
        views = [view] if view else ["iso", "top"]
        return render.grid([self.render(v, plan=preview, ghost_q=ghosts, title=f"plan ({'ok' if preview.get('ok') else 'refused'}) {v}") for v in views], cols=len(views))

    # ------------------------------------------------------------------ kinematics and checks

    def fk(self, q=None) -> dict:
        q = self.S.robot.read()["q"] if q is None else np.asarray(q, float)
        F = self.S.kin.frames(q)
        return {"tcp_pose": motion.T_to_pose7(F[-1]), "ee_pose": motion.T_to_pose7(F[4]), "links": {n: motion.T_to_pose7(T) for n, T in zip(self.S.kin.chain.names, F[:-1])}}

    def ik(self, tcp, seed=None, max: int = 4) -> dict:
        T = motion.pose7_to_T(tcp)
        seed = self.S.robot.read()["q"] if seed is None else np.asarray(seed, float)
        sols = []
        r = self.S.kin.ik(T[:3, 3], T[:3, 2], T[:3, 0], q_seed=seed, tol_ang_deg=motion.ORIENT_ERR)
        for cand in [r] + ([self.S.kin.ik(T[:3, 3], T[:3, 2], T[:3, 0], q_seed=None, tol_ang_deg=motion.ORIENT_ERR)] if max > 1 else []):
            if any(np.allclose(cand.q, s["q"], atol=0.05) for s in sols):
                continue
            margin = float(np.min(np.minimum(cand.q - self.S.kin.lower, self.S.kin.upper - cand.q)))
            sols.append({"q": cand.q.tolist(), "pos_err_mm": round(cand.pos_err * 1000, 2), "rot_err_deg": round(cand.ang_err_deg, 2),
                         "limit_margin_rad": round(margin, 3), "singular": self.S.kin.manipulability(cand.q) < 2e-4, "ok": cand.ok})  # fmt: skip
        sols.sort(key=lambda s: (not s["ok"], s["pos_err_mm"] + s["rot_err_deg"]))
        return {"reachable": any(s["ok"] for s in sols), "solutions": sols[:max]}

    def ik_batch(self, tcps, seed=None) -> list[dict]:
        return [self.ik(t, seed, 1) for t in tcps]

    def check(self, q=None, tcp=None, held=None, ignore=(), gripper_open=None) -> dict:
        if q is None and tcp is not None:
            r = self.ik(tcp, max=1)
            if not r["reachable"]:
                return {"reachable": False, "collision_free": False, "in_limits": False, "contacts": []}
            q = r["solutions"][0]["q"]
        q = self.S.robot.read()["q"] if q is None else np.asarray(q, float)
        h = self.held if held is None else (None if held is False else str(held))
        tcp = self.S.kin.fk(q)[:3, 3]
        return checks.check(self.S.kin, q, self.tracker.all(), self.S.table_z, held=h, ignore=set(ignore) | ({h} if h else set()),
                            gripper_open=1.0 - self.gripper_cmd if gripper_open is None else float(gripper_open), table_clearance=self.S.table_clearance, shift=self.S.correction(tcp))  # fmt: skip

    def check_batch(self, qs, held=None, ignore=()) -> list[dict]:
        return [self.check(q=q, held=held, ignore=ignore) for q in qs]

    def robot(self, q=None) -> list[dict]:
        q = self.S.robot.read()["q"] if q is None else np.asarray(q, float)
        return [{"start": p0.tolist(), "end": p1.tolist(), "radius": r, "link": n} for p0, p1, r, n in self.S.kin.capsules(q)]

    # ------------------------------------------------------------------ motion

    def preview(self, waypoints, interp: str = "minjerk", speed_scale=None) -> dict:
        if isinstance(waypoints, dict):
            waypoints = waypoints.get("waypoints", [])
        if not waypoints or len(waypoints) > 60:
            raise HarnessError("give 1..60 waypoints {t, pos, quat, gripper}")
        q0 = self.S.robot.read()["q"]
        pv = motion.plan_waypoints(self.S.kin, q0, list(waypoints), self.S.dt, correction=self.S.correction)
        if self.held and pv.get("q"):
            # AMP1: previews check the held object against the scene (not the arm)
            h = self.tracker.get(self.held)
            for k, q in (list(enumerate(pv["q"]))[:: max(1, len(pv["q"]) // 25)] if h is not None else []):
                T = self.S.kin.fk(q)
                bottom = T[2, 3] - h.size[2] / 2
                for o in self.tracker.all():
                    if o.id == self.held:
                        continue
                    if np.linalg.norm(o.center[:2] - T[:2, 3]) < (max(o.size[:2]) + max(h.size[:2])) / 2 - 0.005 and bottom < o.top_z - 0.003 and T[2, 3] > o.bottom_z:
                        pv["issues"].append({"kind": "collision", "severity": "error", "step": k, "message": f"the held {self.held} would hit {o.id} at step {k}"})
                        pv["ok"] = False
                        break
                else:
                    continue
                break
        pv["waypoints"] = list(waypoints)
        pv["plan_id"] = uuid.uuid4().hex[:8]
        self.plans[pv["plan_id"]] = pv
        return pv

    def _run_path(self, kind: str, qs, grips, dt=None) -> dict:
        """Execute a joint path; count steps; refresh perception; record last_chunk."""
        qs = np.asarray(qs, float)
        g_open = np.array([1.0 - (self.gripper_cmd if g is None else float(g)) for g in grips])
        steps_left = self.max_steps - self.step
        if len(qs) - 1 > steps_left:
            qs, g_open = qs[: steps_left + 1], g_open[: steps_left + 1]
        res = self.S.robot.execute(qs, g_open, dt or self.S.dt)
        n = max(1, res.reached)
        self.step += n
        if grips and grips[-1] is not None:
            self.gripper_cmd = float(grips[-1])
        self._after_gripper_change()
        self.last_chunk = {"kind": kind, "status": "done" if res.ok else "stopped", "n_steps": n, "message": res.reason,
                           "dropped": self._dropped if getattr(self, "_dropped", None) else None}  # fmt: skip
        self._dropped = None
        for h in self.hooks:
            h(self)
        self._perceive()
        if self.step >= self.max_steps:
            self._end("step budget used up")
        return {"ok": res.ok, "last_chunk": self.last_chunk, "observation": self._robot_state()}

    def execute(self, plan) -> dict:
        if isinstance(plan, str):
            plan = self.plans.get(plan) or {}
        if isinstance(plan, (list, tuple)):
            plan = self.preview(list(plan))
        elif "waypoints" in plan and "q" not in plan:
            plan = self.preview(plan["waypoints"])
        elif plan.get("plan_id") in self.plans:
            plan = self.plans[plan["plan_id"]]
        if plan.get("segments"):
            from .assist import run_plan

            return run_plan(self, plan)
        if not plan.get("ok"):
            raise HarnessError("refused: " + explain(plan))
        q_now = self.S.robot.read()["q"]
        if np.max(np.abs(np.asarray(plan["q"][0]) - q_now)) > 0.05:
            raise HarnessError("the robot moved since this preview: preview again")
        return self._run_path("waypoints", plan["q"], plan["gripper"])

    def move_to(self, pose7, duration: float = 3.0, gripper=None) -> dict:
        wp = {"t": float(duration), "pos": list(pose7[:3]), "quat": list(pose7[3:7])}
        if gripper is not None:
            wp["gripper"] = float(gripper)
        pv = self.preview([wp])
        if not pv["ok"]:
            md = pv.get("min_duration")
            raise HarnessError("refused: " + explain(pv) + (f" (min_duration {md:.2f} s)" if md and md > duration else ""))
        return self.execute(pv)

    def gripper(self, closed, duration: float = 1.0) -> dict:
        target = 1.0 if (closed is True or (not isinstance(closed, bool) and float(closed) >= 0.5)) else 0.0
        if not isinstance(closed, bool):
            target = float(closed)
        g = self.S.robot.grip(1.0 - target)
        n = max(1, int(round(duration / self.S.dt)))
        self.step += n
        self.gripper_cmd = target
        self._after_gripper_change()
        self.last_chunk = {"kind": "gripper", "status": "done", "n_steps": n, "message": "stalled on something" if g["stalled"] else "",
                           "dropped": self._dropped if getattr(self, "_dropped", None) else None}  # fmt: skip
        self._dropped = None
        self._perceive()
        if self.step >= self.max_steps:
            self._end("step budget used up")
        return {"ok": True, "last_chunk": self.last_chunk, "observation": self._robot_state(), "held": self.held}

    def _after_gripper_change(self):
        """AMP1's held logic: closed partly on a perceived object at the TCP -> it is held."""
        r = self.S.robot.read()
        meas = 1.0 - r["gripper"]
        T = self.S.kin.fk(r["q"])
        if self.held and (self.gripper_cmd < 0.5 or meas > 0.97):
            self._dropped = self.held
            h = self.tracker.get(self.held)
            if h is not None:
                h.state = "hidden"
                # what it was let go over: the highest object under the jaws whose top is below it (else the table)
                sup = [o for o in self.tracker.all() if o.id != h.id and o.state != "held" and o.top_z <= h.bottom_z + 0.02
                       and abs(o.center[0] - T[0, 3]) < max(o.size[:2]) / 2 + 0.005 and abs(o.center[1] - T[1, 3]) < max(o.size[:2]) / 2 + 0.005]  # fmt: skip
                top = max(sup, key=lambda o: o.top_z) if sup else None
                h.on = top.id if top is not None and top.top_z > self.S.table_z + 0.003 else None
                h.bottom_z = top.top_z if h.on else self.S.table_z
                h.center = np.array([T[0, 3], T[1, 3], h.bottom_z + h.size[2] / 2])
            self.held = None
            self.held_yaw_rel = None
        elif self.held is None and self.gripper_cmd >= 0.5 and 0.05 < meas < 0.92:
            near = [o for o in self.tracker.all() if np.linalg.norm(o.center[:2] - T[:2, 3]) < max(0.025, max(o.size[:2]) / 2 + 0.01)
                    and o.bottom_z - 0.02 < T[2, 3] < o.top_z + 0.02]  # fmt: skip
            if near:
                self._set_held(min(near, key=lambda o: np.linalg.norm(o.center[:2] - T[:2, 3])), T)

    def _set_held(self, o, T) -> None:
        self.held, o.state, o.on = o.id, "held", None
        rel = _wrap90(o.yaw_deg - _jaw_yaw(T))  # the object turns with the jaws from now on
        snap = round(rel / 90.0) * 90.0  # jaws closing across a face square the object up to them
        self.held_yaw_rel = snap if abs(rel - snap) < 20 else rel
        o.center = np.array([T[0, 3], T[1, 3], T[2, 3]])
        o.bottom_z = T[2, 3] - o.size[2] / 2

    def hold(self, seconds: float = 1.0) -> dict:
        q = self.S.robot.read()["q"]
        n = max(1, int(round(seconds / self.S.dt)))
        return self._run_path("hold", [q] * (n + 1), [None] * (n + 1))

    def home(self, duration: float = 3.0) -> dict:
        q0 = self.S.robot.read()["q"]
        T = self.S.kin.fk(q0)
        path = []
        if T[2, 3] < self.S.table_z + 0.08:
            r = self.S.kin.ik(T[:3, 3] + [0, 0, 0.07], T[:3, 2], T[:3, 0], q_seed=q0)
            if r.ok:
                path += motion.joint_path(q0, r.q, 1.0, self.S.dt).tolist()
                q0 = r.q
        path += motion.joint_path(q0, self.S.q_home, max(duration, motion.safe_duration(q0, self.S.q_home, 0.6)), self.S.dt).tolist()
        return self._run_path("home", path, [None] * len(path))

    def move_joints(self, q, duration: float = 2.0) -> dict:
        q0 = self.S.robot.read()["q"]
        path = motion.joint_path(q0, np.asarray(q, float), max(duration, motion.safe_duration(q0, q, 1.0)), self.S.dt)
        bad = [c for c in self.check_batch(path[:: max(1, len(path) // 15)]) if not c["collision_free"]]
        if bad:
            raise HarnessError(f"refused: the joint move would hit {bad[0]['contacts'][:2]}")
        return self._run_path("joints", path, [None] * len(path))

    def stop(self) -> dict:
        self.S.robot.stop()
        return {"ok": True}

    # ------------------------------------------------------------------ calibration, for the agent

    def check_calibration(self) -> dict:
        """Where the model puts the gripper marker against where the scene camera sees it now."""
        return calib_proc.check_scene(self.S)

    def relocalize_camera(self) -> dict:
        """The tripod moved: find the scene camera from the table board (no motion, no steps)."""
        r = calib_proc.relocalize(self.S)
        self._perceive()
        return r

    # ------------------------------------------------------------------ flow

    def budget(self) -> dict:
        return {"step": self.step, "steps_left": max(0, self.max_steps - self.step), "max_steps": self.max_steps,
                "motion_s_left": round(max(0, self.max_steps - self.step) * self.S.dt, 1), "wall_left_min": round(self._wall_left() / 60, 1)}  # fmt: skip

    def status(self) -> dict:
        return {"state": "over" if self.over else "ready", "end": self.end_reason, "wall_s": round(time.time() - self.t0, 1), "episode_timeout_s": self.wall_limit_s}

    def wait(self, until="idle", timeout_s=120) -> dict:
        return self.observe()

    def finish(self, reason: str = "finished by the agent") -> dict:
        self._end(reason)
        return {"ok": True, "step": self.step}

    def _truth(self) -> dict:
        """Simulator ground truth for scoring. Never offered to the agent (rh does not expose it)."""
        w = self.S.world
        if w is None:
            return {}
        return {"boxes": [{"id": b.id, "xy": list(b.xy), "z": b.z, "size": list(b.size), "yaw": b.yaw, "kind": b.kind, "held": b.held} for b in w.boxes], "t": w.t}

    # assistive calls are attached from assist.py


def _jaw_yaw(T) -> float:
    """The jaw closing axis's direction on the table, deg."""
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def _wrap90(a: float) -> float:
    return (a + 90.0) % 180.0 - 90.0


def explain(reply: dict) -> str:
    errs = [i["message"] for i in reply.get("issues", []) if i.get("severity") == "error"]
    return "; ".join(errs) if errs else "ok"


from . import assist  # noqa: E402  (attaches the assistive calls)
