"""Two explainer videos from the simulator:

  python scripts/make_explainers.py calibration   # the calibration protocol, step by step (pgripper, dense A4 board)
  python scripts/make_explainers.py scene_model   # the scene model during a rollout, and how the agent corrects it
  add --stills to write a few frames only (layout check)
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_videos as mv  # noqa: E402
from make_videos import FPS, H, W, Recorder, Writer, text_img  # noqa: E402

from amp101 import geom, render  # noqa: E402

BG = (34, 30, 28)


def card(tag, title, rows, image=None, foot=None):
    """rows: (label, text) pairs; text may hold line breaks. image: BGR, shown on the right."""
    img = np.full((H, W, 3), BG, np.uint8)
    items = [(70, 60, tag, 20, (120, 200, 255), "b"), (70, 92, title, 40, (255, 255, 255), "b")]
    y = 180
    text_w = 60 if image is None else 46
    for label, text in rows:
        if label:
            items.append((72, y, label, 19, (255, 210, 120), "b"))
            y += 30
        for line in text.split("\n"):
            assert len(line) <= text_w + 26, line
            items.append((72, y, line, 23, (220, 224, 228), ""))
            y += 33
        y += 14
    if foot:
        items.append((72, H - 52, foot, 18, (150, 160, 170), ""))
    if image is not None:
        ih, iw = image.shape[:2]
        k = min(400 / iw, 440 / ih)
        im = cv2.resize(image, (int(iw * k), int(ih * k)), interpolation=cv2.INTER_AREA)
        y0, x0 = 190, W - 60 - im.shape[1]
        img[y0 : y0 + im.shape[0], x0 : x0 + im.shape[1]] = im
    return text_img(img, items)


def hold(w, img, seconds):
    w.write(img, int(seconds * FPS))


# --------------------------------------------------------------------------- calibration


def targets_image(board):
    sys.argv = ["x"]
    import print_markers as pm

    b = cv2.cvtColor(pm.board_png(board), cv2.COLOR_GRAY2BGR)
    return b


def calibration(out: Path, stills: bool):
    from amp101.calib import procedures as P
    from amp101.calib.markers import DICT, charuco_board
    from amp101.session import Session, load_config

    cfg = load_config("config/sim_pgripper.yaml")
    cfg["calibration"]["dir"] = str(out / "calib_explainer")
    cfg["calibration"]["board"] = dict(rows=5, cols=7, size=0.027, sep=0.010, first_id=0)
    S = Session(cfg, calibration="none")
    board_img = targets_image(S.board)
    gm = cv2.copyMakeBorder(cv2.cvtColor(cv2.aruco.generateImageMarker(DICT, 40, 240), cv2.COLOR_GRAY2BGR), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ch = cv2.cvtColor(charuco_board().generateImage((700, 500), marginSize=20), cv2.COLOR_GRAY2BGR)

    cards = {
        "overview": card("SO-101 CALIBRATION", "What gets calibrated, and in what order", [
            ("0  Motors", "each joint's zero and direction (LeRobot)"),
            ("1  Lenses", "each camera's focal length and distortion"),
            ("2  Scene", "where the tripod camera is, the joints' leftover\nzero errors, where the table is"),
            ("3  Wrist", "how the wrist camera sits on the gripper"),
            ("4  Table map", "where the gripper really lands near the table"),
        ], foot="Each step uses the ones before it. About 30 minutes the first time."),
        "targets": card("BEFORE YOU START", "Three printed targets, each fits on A4", [
            ("Table board", "5 x 7 markers of 27 mm: tape it flat in front\nof the arm, any orientation. It must not move."),
            ("Gripper marker", "id 40, 30 mm: on the gripper body after\njoint 5, flat. Not on a moving jaw."),
            ("ChArUco board", "for the lenses: glue it on something stiff."),
            ("", "Print at 100 %, measure a marker with a ruler,\nput the real size in config/robot.yaml."),
        ], image=board_img, foot="amp markers --config config/robot.yaml"),
        "s0": card("STEP 0 OF 4", "Motors", [
            ("You do", "lerobot-calibrate, then amp calibrate check-joints"),
            ("Important", "move every joint to BOTH of its stops:\neach joint's zero is the middle of the range it saw"),
            ("Check", "torque off, move each joint by hand:\nits angle must rise in the direction printed"),
            ("Redo when", "a servo is replaced or re-mounted"),
        ], image=gm, foot="lerobot-calibrate --robot.type=so101_follower --robot.port=... --robot.id=follower"),
        "s1": card("STEP 1 OF 4", "Lenses", [
            ("You do", "hold the ChArUco board in front of each camera,\ntilt it, near and far, into every image corner"),
            ("It solves", "focal length and distortion, per camera"),
            ("Good when", "error under 0.8 px from about 25 views"),
            ("Redo when", "the resolution or the focus changes"),
        ], image=ch, foot="amp calibrate intrinsics --camera scene      amp calibrate intrinsics --camera wrist"),
        "s2": card("STEP 2 OF 4", "Scene camera + robot", [
            ("The arm does", "visits about 30 poses on its own;\nthe tripod camera photographs each one"),
            ("It solves", "the camera's pose in the robot's frame,\nzero errors of shoulder lift, elbow, wrist flex,\nand where the table board lies"),
            ("Good when", "error under 2.5 px from 12 or more views"),
        ], foot="amp calibrate scene      The tripod must see the gripper marker and the board."),
        "s3": card("STEP 3 OF 4", "Wrist camera mount", [
            ("The arm does", "looks down at the board from about 20 poses"),
            ("It solves", "the wrist camera's pose on the gripper"),
            ("Why", "the wrist camera becomes a measuring tool:\nfrom the board it can tell where the gripper is"),
        ], foot="amp calibrate wrist"),
        "s4": card("STEP 4 OF 4", "Table map", [
            ("The arm does", "hovers 10 cm over a grid of points on the board"),
            ("It measures", "the gap between where the model says\nthe gripper is and where the wrist camera sees it"),
            ("It solves", "a smooth correction over the table, applied to\nevery target within 10 cm of the table"),
            ("Why", "soft servos sag under load: millimetres in the air\nbecome centimetres at the table"),
        ], foot="amp calibrate table-map"),
        "moves": card("DURING THE DAY", "When something moves", [
            ("Tripod bumped", "amp calibrate relocalize   (one picture, no motion)"),
            ("Board moved", "amp calibrate scene, then table-map"),
            ("Wrist camera knocked", "amp calibrate wrist, then table-map"),
            ("Not sure", "amp calibrate check   (under 4 px is fine)"),
        ], foot="The agent can do the first and the last itself: ep.relocalize_camera(), ep.check_calibration()"),
    }
    if stills:
        for k, c in cards.items():
            cv2.imwrite(str(out / f"still_cal_{k}.jpg"), c)
        w = Writer(out / "_s.mp4")
        rec = Recorder(S, w, "Step 2: scene camera + robot", every=8, mode="markers")
        rec.note = "note line"
        S.move_joints(P.random_poses(S, 1, np.random.default_rng(0), "wrist")[0])
        cv2.imwrite(str(out / "still_cal_footage.jpg"), rec.compose())
        w.close()
        return
    w = Writer(out / "calibration_protocol.mp4")
    hold(w, mv.title_card("Calibrating the SO-101", ["Motors, lenses, tripod camera, wrist camera, table map:", "what each step does, what you do, and when to redo it."],
                          "Simulated SO-101 with the pgripper and its wrist camera; hidden joint offsets, servo sag and backlash."), 3)  # fmt: skip
    for k, s in (("overview", 9), ("targets", 10), ("s0", 9), ("s1", 8), ("s2", 9)):
        hold(w, cards[k], s)
    rec = Recorder(S, w, "Step 2: scene camera + robot (marker id 40 on the gripper)", every=8, mode="markers")
    rec.note = "each picture: where the gripper marker is, and where the table board is"
    r1 = P.calibrate_scene(S, n_poses=30)
    truth = np.degrees(S.world.offsets[1:4])
    rec.note = (f"done: {r1['views_used']} views, {r1['rms_px']:.2f} px; joint zero errors found {np.round(r1['joint_offsets_deg'][1:4], 1).tolist()} deg "
                f"(true {np.round(truth, 1).tolist()})")  # fmt: skip
    rec.mode = "board"

    def board_extra(dr, col=(60, 220, 60)):
        for mid in S.board.ids:
            c = geom.apply(S.T_base_board, S.board.corners(mid))
            dr.path(np.vstack([c, c[:1]]), col, 2)

    rec.extra = board_extra
    rec.label = "green: the board drawn where the calibration puts it"
    rec.frame(4 * FPS)
    hold(w, cards["s3"], 8)
    rec.title, rec.mode, rec.extra, rec.label = "Step 3: wrist camera mount (the board seen from about 20 poses)", "markers", None, ""
    rec.note = "the wrist camera (top right) reads the board from different heights and angles"
    r2 = P.calibrate_wrist(S, n_poses=20)
    rec.note = f"done: {r2['views_used']} of {r2['views_given']} views used"
    rec.frame(2 * FPS)
    hold(w, cards["s4"], 10)
    rec.title = "Step 4: table map (where the gripper really lands)"
    rec.note = "hover over the board; the wrist camera measures the real position; fit a smooth correction"
    r3 = P.calibrate_table_map(S)
    rec.note = f"done: landing error {r3['rms_before_mm']:.1f} mm before, {r3['rms_after_mm']:.1f} mm after, over {r3['n']} points"
    S.home()
    rec.frame(4 * FPS)
    hold(w, cards["moves"], 9)
    rec.title, rec.mode = "Tripod bumped: find the camera again from the board", "board"
    S.world.move_tripod()
    rec.extra = lambda dr: board_extra(dr, (60, 60, 230))
    rec.label = "red: the old calibration draws the board in the wrong place"
    rec.note = "everything the camera reports would be off by this much"
    rec.frame(4 * FPS)
    r4 = P.relocalize(S)
    rec.extra = board_extra
    rec.label = "amp calibrate relocalize   /   ep.relocalize_camera()"
    e = r4["check"].get("error_px")
    rec.note = f"camera found {r4['moved_mm']:.0f} mm from where it was; " + (f"check against the gripper marker: {e} px" if e is not None else "the green outline sits on the board again")
    rec.frame(4 * FPS)
    hold(w, card("SUMMARY", "The whole protocol", [
        ("Once per arm", "lerobot-calibrate      amp calibrate check-joints"),
        ("Once per camera", "amp calibrate intrinsics --camera scene | wrist"),
        ("Once per setup", "amp calibrate all      (scene, wrist, table-map)"),
        ("Whenever the tripod moves", "amp calibrate relocalize"),
    ], foot="Results are written to config/calib/ and loaded at every start."), 8)
    w.close()
    print("calibration", r1, r2, r3, r4)


# --------------------------------------------------------------------------- scene model


class ModelRecorder(Recorder):
    """Camera with the model drawn on it | the model itself | from above | the object list."""

    def compose(self):
        S, ep = self.S, self.ep
        scene, _, _ = self.panels()
        q = S.robot.read()["q"]
        objs = ep.tracker.all()
        hl = [ep.held] if ep.held else []
        caps = S.kin.capsules(q)
        iso = render.render_model(objs, caps, {"target": [0.22, 0.0, 0.03], "azimuth_deg": 35, "elevation_deg": 34, "distance": 0.80, "fov_deg": 42}, (640, 360), S.table_z,
                                  self.plan, highlight=hl)  # fmt: skip
        top = render.render_model(objs, caps, {"target": [0.22, 0.0, 0.0], "azimuth_deg": 180, "elevation_deg": 89, "distance": 0.62, "fov_deg": 50}, (352, 264), S.table_z, highlight=hl)
        img = np.full((H, W, 3), (26, 26, 28), np.uint8)
        img[48:408, 0:640] = cv2.resize(self.crop(scene), (640, 360), interpolation=cv2.INTER_AREA)
        img[48:408, 640:1280] = iso
        img[416:680, 8:360] = top
        items = [(16, 10, self.title, 24, (255, 255, 255), "b"),
                 (8, 52, "camera, with the model drawn on it", 14, (255, 255, 255), "b"), (648, 52, "the scene model", 14, (60, 60, 60), "b"),
                 (16, 420, "from above", 13, (60, 60, 60), "b"),
                 (380, 420, "OBJECTS IN THE MODEL", 15, (150, 160, 170), "b")]  # fmt: skip
        y = 446
        for o in objs:
            col = (255, 170, 80) if o.id == ep.held else ((90, 220, 255) if o.source == "agent" else ((150, 150, 150) if o.state == "hidden" else (215, 215, 215)))
            where = "in the gripper" if o.id == ep.held else (f"on {o.on}" if o.on else "on the table")
            src = "added by the agent" if o.source == "agent" else "camera"
            items.append((380, y, f"{o.id:5s} {o.label.split(' (')[0][:22]:22s} {o.state:8s} {where:15s} {src}", 16, col, "m"))
            y += 24
        items += [(380, 600, self.label or " ", 19, (120, 200, 255), "m"), (380, 634, self.note, 19, (255, 210, 120), ""), (380, 664, getattr(self, "note2", ""), 19, (255, 210, 120), "")]
        img[48:72, 0:300] = (img[48:72, 0:300] * 0.35).astype(np.uint8)
        return text_img(img, items)


def scene_model(out: Path, stills: bool):
    from amp101 import assist
    from amp101.episode import Episode
    from amp101.robot.sim import Box, SimWorld
    from amp101.session import Session, load_config
    from amp101.tasks import COLORS

    cfg = load_config("config/sim.yaml")
    world = SimWorld(seed=3, errors=True)
    world.boxes.clear()
    world.add_box(Box("plate", COLORS["green"], (0.09, 0.09, 0.005), (0.25, -0.12), 0.0, kind="plate"))
    world.add_box(Box("red", COLORS["red"], (0.028, 0.028, 0.028), (0.19, 0.11), 0.3))
    world.add_box(Box("blue", COLORS["blue"], (0.028, 0.028, 0.028), (0.30, 0.09), -0.2))
    world.add_box(Box("grey", (128, 128, 128), (0.035, 0.035, 0.075), (0.225, 0.0), 0.1, kind="block"))
    S = Session(cfg, world=world, calibration="truth")
    ep = Episode(S, "Put the red cube and the blue cube on the green plate.", harness="assistive")
    w = Writer(out / ("_s.mp4" if stills else "scene_model.mp4"))
    if not stills:
        hold(w, mv.title_card("One scene model the agent can correct", ["The harness keeps one list of objects: boxes with an id, a size, a place and a state.",
                                                                        "Grasp proposals, collision checks, paths and verification all read it.",
                                                                        "The agent sees it drawn on the images, and fixes it when it is wrong."],
                              "Simulated SO-101, RGB only (no depth camera)."), 7)  # fmt: skip
    rec = ModelRecorder(S, w, "The scene model during a rollout", every=2)
    rec.attach(ep)
    orig_run = assist.run_plan

    def run_plan(self, plan):
        rec.plan = plan if isinstance(plan, dict) else None
        try:
            return orig_run(self, plan)
        finally:
            rec.plan = None

    assist.run_plan = run_plan
    ids = lambda c: [o.id for o in ep.tracker.all() if o.label.startswith(c)]  # noqa: E731

    def say(a, b="", seconds=0.0, label=None):
        rec.note, rec.note2 = a, b
        if label is not None:
            rec.label = label
        if seconds:
            rec.frame(int(seconds * FPS))

    say("1  Perception builds the model: one box per coloured object.", "Each gets an id that it keeps while it is tracked.", 5, "ep.objects()")
    say("But the grey block is not in the model: colour-based perception misses it.", "A path planned now would go straight through it.", 5, "")
    if stills:
        cv2.imwrite(str(out / "still_model_1.jpg"), rec.compose())
    uv, _ = S.models["scene"].project(geom.inv(S.T_base_cam), [[0.225, 0.0, 0.05]])
    u, v = [int(x) for x in uv[0]]
    try:
        o = ep.call("segment", "scene", u, v, label="grey block")
        ok = abs(o["obb"]["center"][0] - 0.225) < 0.02 and abs(o["obb"]["center"][1]) < 0.02 and 0.05 < o["obb"]["size"][2] < 0.10 and min(o["obb"]["size"][:2]) > 0.02
        if not ok:
            ep.call("forget_object", o["id"])
            raise ValueError(o["obb"])
        lab = f'ep.segment("scene", {u}, {v})'
    except Exception as e:
        print("segment not used:", e)
        ep.call("define_object", obb={"center": [0.225, 0.0, 0.0375], "size": [0.035, 0.035, 0.075], "yaw_deg": 6}, label="grey block", color=(128, 128, 128))
        lab = "ep.define_object(obb={center, size, yaw_deg})"
    say("2  The agent looks at the image, sees the gap, and adds the block.", "Also: define_object(box) for a box it measured, forget_object(id) for a wrong one.", 6, lab)
    if stills:
        cv2.imwrite(str(out / "still_model_2.jpg"), rec.compose())
        ep.pick_verified(ids("red")[0])
        say("3  Everything plans against the model.", "second line")
        cv2.imwrite(str(out / "still_model_3.jpg"), rec.compose())
        w.close()
        return
    plate = [o.id for o in ep.tracker.all() if max(o.size[:2]) > 0.06][0]
    say("3  Everything plans against the model: grasps, collision checks, the path.", "Orange: the planned path.")
    r = ep.call("pick_verified", ids("red")[0])
    say("Held: the box now travels with the gripper in the model.", "The path to the plate is planned around the block the agent added.", 2)
    p = ep.call("place_verified", r["object"], target=plate)
    say("Placed, then checked: the camera finds the cube where the model expects it.", f"The model records what it stands on: {'ok' if p['ok'] else p['message']}.", 4)
    b = next(x for x in world.boxes if x.id == "blue")
    b.xy = (b.xy[0] - 0.05, b.xy[1] + 0.035)
    b.yaw += 0.5
    say("4  A person moves the blue cube. The model is now out of date:", "its box is still drawn at the old place.", 4, "(someone pushes the blue cube)")
    ep.call("reperceive")
    say("One look later the model has followed it: same id, new place.", "The harness looks again after every motion.", 4, "ep.reperceive()")
    r = ep.call("pick_verified", ids("blue")[0])
    say("Held.", "A free spot on the plate is chosen from the model: the red cube is already there.", 2)
    p2 = ep.call("place_verified", r["object"], target=plate)
    ep.call("home")
    done = all(abs(x.xy[0] - 0.25) < 0.05 and abs(x.xy[1] + 0.12) < 0.05 and not x.held for x in world.boxes if x.id in ("red", "blue"))
    say("Done: both cubes on the plate." if done else "Finished.", "The model at the end is what the agent verifies against fresh images.", 5, "episode over")
    hold(w, card("FOR YOUR HARNESS", "What to take over", [
        ("One store", "one list of objects that every tool reads and\nwrites, instead of each tool looking for itself"),
        ("States", "visible, hidden, held, and what stands on what"),
        ("Shown to the agent", "drawn on the camera images and as a 3D view,\nso a wrong box is seen before the arm moves"),
        ("Correctable", "segment, define_object, forget_object:\nthe agent fixes the model, then plans as usual"),
    ], foot="so101-amp: amp101/perception.py (Tracker), amp101/episode.py, amp101/render.py"), 10)
    w.close()
    assist.run_plan = orig_run
    print("scene model:", r["ok"], p["ok"], p2["ok"], "done", done)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["calibration", "scene_model"])
    ap.add_argument("--out", default="videos")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    {"calibration": calibration, "scene_model": scene_model}[a.which](out, a.stills)
