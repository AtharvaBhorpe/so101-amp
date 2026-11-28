"""`amp view`: a Rerun window on a served episode, laid out like the scene-model explainer:
the top camera with the model drawn on it, the scene model in 3D (the arm's twin with meshes from
so_arm101_pgripper, object boxes, the newest plan with the jaws along it, the path the tool
point really took, the tags), the live depth points, the wrist camera and the object table.
It polls the episode server (`amp serve`), so it never touches the arm or the cameras itself."""

import math
import time
from collections import deque
from pathlib import Path

import numpy as np

URDF = Path(__file__).resolve().parents[1] / "assets" / "twin" / "so_arm101_pgripper.urdf"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GREEN, YELLOW, ORANGE, BLUE, RED, CYAN = (60, 200, 90), (240, 200, 40), (255, 140, 0), (70, 130, 255), (235, 60, 60), (0, 220, 220)


def jaws(T, opening: float) -> list:
    """Two finger lines at a tool pose: at the tips, `opening` apart along the closing axis, 35 mm long."""
    T = np.asarray(T)
    j, a, tip = T[:3, 0], T[:3, 2], T[:3, 3]
    return [[tip + s * j * opening / 2 - a * 0.035, tip + s * j * opening / 2] for s in (1, -1)] + [[tip - j * opening / 2, tip + j * opening / 2]]


def to_map(xy) -> np.ndarray:
    """Base-frame metres to the obstacle map: millimetres, robot's forward up, its left on the left."""
    xy = np.atleast_2d(np.asarray(xy, float))
    return np.column_stack([-xy[:, 1], -xy[:, 0]]) * 1000


def footprint(o: dict) -> np.ndarray:
    c, (l, w, _), a = o["obb"]["center"], o["obb"]["size"], math.radians(o["obb"]["yaw_deg"])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.array(c[:2]) + np.array([[-l, -w], [l, -w], [l, w], [-l, w], [-l, -w]]) / 2 @ R.T


def blueprint(rrb, robot: str):
    hide = [f"- /{robot}/collision_geometries/**"]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="/scene/rgb", name="camera, with the model drawn on it",
                                  contents=["+ $origin/**", "+ /objects/**", "+ /plan/**", "+ /trail/**", "+ /workspace/**"]),
                rrb.Horizontal(rrb.Spatial2DView(origin="/wrist/rgb", name="wrist camera, with the model drawn on it",
                                                 contents=["+ $origin/**", "+ /objects/**", "+ /plan/**", "+ /jaws_now/**"]), rrb.TextDocumentView(origin="/model", name="objects in the model")),
            ),
            rrb.Vertical(
                rrb.Spatial3DView(origin="/", name="the scene model", contents=["+ /**", "- /scene/depth/**", "- /scene/rgb/**", "- /map/**"] + hide),
                rrb.Horizontal(rrb.Spatial2DView(origin="/map", name="obstacle map (from above, mm; robot at the bottom, facing up)"),
                               rrb.Spatial3DView(origin="/", name="live depth points", contents=["+ /**", "- /scene/rgb/**", "- /plan/**", "- /map/**"] + hide)),
            ),
        ),
        collapse_panels=True,
    )


def run(hz: float = 8.0, perceive: bool = True):
    import rerun as rr
    import rerun.blueprint as rrb

    from . import rh

    for _ in range(60):  # started together with `amp serve`, which takes about 15 s to open the arm and the cameras
        try:
            ep = rh.connect()
            break
        except ConnectionRefusedError:
            time.sleep(1)
    else:
        raise SystemExit("no episode server on port 6011: start `amp serve` first")
    rr.init("so101-amp", spawn=True)
    rr.log_file_from_path(str(URDF), static=True)
    tree = rr.urdf.UrdfTree.from_file_path(str(URDF))
    rr.send_blueprint(blueprint(rrb, tree.name))
    # everything else is logged by entity path: tie the paths' root frame to the robot's base
    rr.log("base", rr.Transform3D(parent_frame="tf#/", child_frame=tree.root_link().name), static=True)
    grip = tree.get_joint_by_name("gripper")
    trail, last_look = deque(maxlen=150), 0.0  # the last stretch of the tool point's path, not the whole session
    while True:
        t0 = time.time()
        look = perceive and t0 - last_look > 0.5
        try:
            v = ep._call("view", perceive=look)
        except (EOFError, ConnectionError, OSError):
            print("the episode server has gone")
            return
        last_look = t0 if look else last_look
        rr.set_time("time", timestamp=time.time())
        angles = dict(zip(ARM, v["q"]))
        angles["gripper"] = (1.0 - v["gripper"]) * grip.limit_upper  # the URDF's 0 is open
        for j in tree.joints():
            a = angles.get(j.name, angles["gripper"] * j.mimic.multiplier if j.mimic else None)
            if a is not None:
                rr.log("joints", j.compute_transform(a, clamp=True))
        b, z = v["box"], v["table_z"]
        rr.log("workspace", rr.Boxes3D(centers=[[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, z + 0.001]], half_sizes=[[(b[1] - b[0]) / 2, (b[3] - b[2]) / 2, 0.001]],
                                       colors=[(120, 120, 120)], fill_mode="majorwireframe", radii=0.0006))  # fmt: skip

        # the scene model: green = from the camera, yellow = added by the agent, orange = in the jaws
        objs = v["objects"]
        col = [ORANGE if o["id"] == v["held"] else YELLOW if o["source"] == "agent" else GREEN for o in objs]
        rr.log("objects", rr.Boxes3D(centers=[o["obb"]["center"] for o in objs], half_sizes=[np.array(o["obb"]["size"]) / 2 for o in objs],
                                     rotation_axis_angles=[rr.RotationAxisAngle([0, 0, 1], radians=math.radians(o["obb"]["yaw_deg"])) for o in objs],
                                     colors=col, labels=[f"{o['id']} {o['obb']['size'][2] * 1000:.0f}mm" for o in objs], fill_mode="majorwireframe", radii=0.0012))  # fmt: skip
        grid = [to_map([[x, b[2]], [x, b[3]]]) for x in np.arange(0, b[1] + 1e-6, 0.1)] + [to_map([[0, y], [b[1], y]]) for y in np.arange(-0.2, 0.21, 0.1)]
        rr.log("map/grid", rr.LineStrips2D(grid, colors=[(70, 70, 70)], radii=0.6))
        rr.log("map/workspace", rr.LineStrips2D([to_map([[b[0], b[2]], [b[1], b[2]], [b[1], b[3]], [b[0], b[3]], [b[0], b[2]]])], colors=[(150, 150, 150)], radii=1.0))
        rr.log("map/objects", rr.LineStrips2D([to_map(footprint(o)) for o in objs], colors=col, radii=2.0,
                                              labels=[f"{o['id']} {o['label'].split(' ·')[0]} {o['obb']['size'][2] * 1000:.0f}mm" for o in objs]))  # fmt: skip
        rr.log("map/robot", rr.Points2D(to_map([[0, 0], v["tcp"][0][3:4] + v["tcp"][1][3:4]]), colors=[(200, 200, 200), ORANGE], radii=[12, 6], labels=["base", "tool"]))
        rows = "\n".join(f"| {o['id']} | {o['label']} | {'held' if o['id'] == v['held'] else o['state']} | {'added by the agent' if o['source'] == 'agent' else 'camera'} | "
                         f"{o['obb']['center'][0]:.3f}, {o['obb']['center'][1]:.3f} | {o['note']} |" for o in objs)  # fmt: skip
        p = v["plan"]
        text = (f"**task:** {v['instruction'] or '-'}\n\n| id | what | state | from | x, y (m) | note |\n|---|---|---|---|---|---|\n{rows}\n\n"
                + (f"**plan {p['id']}** ({p['kind']}): {'ok' if p['ok'] else 'REFUSED'}, {p['n']} steps" + "".join(f"\n- {m}" for m in p["issues"]) if p else "no plan yet")
                + f"\n\n**last motion:** {v['last_chunk'].get('kind')} {v['last_chunk'].get('status')} {v['last_chunk'].get('message', '')}"
                + "".join(f"\n- {n}" for n in v["notes"]))  # fmt: skip
        rr.log("model", rr.TextDocument(text, media_type="text/markdown"))

        # the newest plan: its path, and the jaws at every step drawn (hover one for its step, height and jaw turn)
        if p and p["tcp"]:
            Ts = np.array(p["tcp"])
            c = BLUE if p["ok"] else RED
            rr.log("plan/path", rr.LineStrips3D([Ts[:, :3, 3]], colors=[c], radii=0.0015))
            strips = [s for T in Ts for s in jaws(T, v["jaw_max"])]
            lab = [f"step {k}/{p['n']} z {T[2, 3] * 1000:.0f} mm, jaws turned {math.degrees(math.atan2(T[1, 0], T[0, 0])):.0f} deg" for k, T in zip(p["steps"], Ts) for _ in range(3)]
            rr.log("plan/jaws", rr.LineStrips3D(strips, colors=[c], radii=0.0008, labels=lab, show_labels=False))
            rr.log("map/plan", rr.LineStrips2D([to_map(Ts[:, :2, 3])], colors=[c], radii=1.5))
            if p.get("grasp"):  # look before you move: the jaws at hover and at the grasp, as ep.annotate draws them
                rr.log("plan/hover", rr.LineStrips3D(jaws(p["hover"], p["width"]), colors=[YELLOW], radii=0.002, labels=["hover", "", ""]))
                rr.log("plan/grasp", rr.LineStrips3D(jaws(p["grasp"], p["width"]), colors=[ORANGE], radii=0.002, labels=["grasp", "", ""]))
            rr.log("plan/end", rr.Points3D([Ts[0, :3, 3], Ts[-1, :3, 3]], colors=[c, RED], radii=0.004, labels=["start", "end"]))
        else:
            rr.log("plan", rr.Clear(recursive=True))
            rr.log("map/plan", rr.Clear(recursive=True))
        if not (p and p.get("grasp")):
            rr.log("plan/hover", rr.Clear(recursive=True))
            rr.log("plan/grasp", rr.Clear(recursive=True))
        # where the tool point really went, and the jaws now
        tcp = np.array(v["tcp"])
        if not trail or np.linalg.norm(trail[-1] - tcp[:3, 3]) > 0.002:
            trail.append(tcp[:3, 3])
        if len(trail) > 1:
            rr.log("trail", rr.LineStrips3D([np.array(trail)], colors=[CYAN], radii=0.001))
        rr.log("jaws_now", rr.LineStrips3D(jaws(tcp, v["gripper"] * v["jaw_max"]), colors=[ORANGE], radii=0.0015))
        if v["board"]:
            Tb = np.array(v["board"])
            rr.log("board", rr.Transform3D(translation=Tb[:3, 3], mat3x3=Tb[:3, :3]), rr.TransformAxes3D(0.05))

        for name, c in v["cams"].items():
            K, (w, h) = np.array(c["K"]), c["size"]
            if c["T_world_cam"] is None:  # not calibrated: the picture only
                rr.log(f"{name}/rgb", rr.EncodedImage(contents=c["jpeg"], media_type="image/jpeg"))
                continue
            T = np.array(c["T_world_cam"])
            rr.log(name, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
            rr.log(f"{name}/rgb", rr.Pinhole(image_from_camera=K, resolution=[w, h], image_plane_distance=0.05 if name == "scene" else 0.02), rr.EncodedImage(contents=c["jpeg"], media_type="image/jpeg"))
            if c["depth"] is not None:
                K2 = K.copy()
                K2[:2] /= 2
                rr.log(f"{name}/depth", rr.Pinhole(image_from_camera=K2, resolution=[w // 2, h // 2]), rr.DepthImage(c["depth"].astype(np.float32), meter=1.0))
            if name == "scene":  # the tags were found in the scene camera's picture
                ids = sorted(v["tags"])
                loops = [np.array(v["tags"][i] + v["tags"][i][:1]) for i in ids]
                tcol = [ORANGE if i == v["gripper_tag"] else CYAN for i in ids]
                lab = [("gripper tag " if i == v["gripper_tag"] else "tag ") + str(i - 100 if i >= 100 else i) for i in ids]
                rr.log(f"{name}/rgb/tags", rr.LineStrips2D(loops, colors=tcol, labels=lab, show_labels=False, radii=3.0))
                # in 3D: where each tag's outline meets the table (a tag on the gripper or on an object is higher than drawn)
                flat = []
                for lp in loops:
                    d = (np.column_stack([(lp[:, 0] - K[0, 2]) / K[0, 0], (lp[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(lp))])) @ T[:3, :3].T
                    flat.append(T[:3, 3] + d * ((z - T[2, 3]) / d[:, 2])[:, None])
                rr.log("tags", rr.LineStrips3D(flat, colors=tcol, labels=lab, show_labels=False, radii=0.0008))
        time.sleep(max(0.0, 1.0 / hz - (time.time() - t0)))
