"""Record the simulator running the harness: calibration, tripod relocalisation, and scripted
episodes through the full stack (kernel -> episode server -> SDK -> simulated arm).

  python scripts/make_videos.py --out videos              # every scene, then videos/so101_amp_demo.mp4
  python scripts/make_videos.py --out videos --only pick_place,recover
  python scripts/make_videos.py --stills                  # a few frames to check the layout

Each scene is one MP4 (1280x720, 30 fps, H.264); the demo joins them with the concat demuxer.
Layout: scene camera with what the harness believes drawn on it (left), wrist camera (top right),
the scene model from above (right), and a status bar (bottom).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amp101 import geom, render  # noqa: E402
from amp101.calib.markers import detect  # noqa: E402

W, H, FPS = 1280, 720, 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size, kind=""):
    path = {"b": FONT_B, "m": FONT_M}.get(kind, FONT)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


class Writer:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + ".part.mp4")
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), str(self.tmp)],
                                  stdin=subprocess.PIPE)  # fmt: skip
        self.n = 0

    def write(self, img, repeat=1):
        b = np.ascontiguousarray(img[:H, :W]).tobytes()
        for _ in range(repeat):
            self.p.stdin.write(b)
            self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait() == 0:
            self.tmp.rename(self.path)
        return self.path


def text_img(img, items):
    """items: (x, y, text, size, colour RGB, kind)"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, s, size, col, kind in items:
        d.text((x, y), s, font=font(size, kind), fill=col)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def title_card(title, lines, sub=None):
    img = np.full((H, W, 3), (34, 30, 28), np.uint8)
    items = [(80, 200, title, 54, (255, 255, 255), "b")]
    y = 300
    for l in lines:
        items.append((84, y, l, 26, (205, 210, 215), ""))
        y += 42
    if sub:
        items.append((84, H - 80, sub, 20, (150, 160, 170), ""))
    return text_img(img, items)


class Recorder:
    """Writes a frame every `every` control steps while the simulated arm moves."""

    def __init__(self, S, writer: Writer, scene_title: str, every: int = 3, mode: str = "objects"):
        self.S, self.w, self.title, self.every, self.mode = S, writer, scene_title, every, mode
        self.ep = None
        self.label, self.note = "", ""
        self.trail = []
        self.plan = None
        self.flash = None  # (text, frames left)
        self.extra = None  # callable(drawer) for the scene panel
        rob = S.robot
        orig_exec, orig_grip = rob.execute, rob.grip

        def execute(path, gripper, dt, stall_check=True):
            path, gripper = np.atleast_2d(path), np.asarray(gripper)
            reached, t0, last = 0, None, None
            for i in range(0, len(path), self.every):
                j = min(len(path), i + self.every + 1)
                r = orig_exec(path[i:j], gripper[i:j], dt, stall_check)
                last = r
                reached = i + r.reached
                self.frame()
                if not r.ok:
                    break
            if last is not None:
                last.reached = reached
            return last

        def grip(target, timeout=1.5):
            r = orig_grip(target, timeout)
            for _ in range(4):
                self.frame()
            return r

        rob.execute, rob.grip = execute, grip

    def attach(self, ep):
        self.ep = ep
        orig_call, orig_preview = ep.call, ep.preview

        def call(name, *a, **k):
            if name not in ("observe", "budget", "status", "objects", "rgb", "camera", "_truth"):
                args = ", ".join([repr(x)[:24] for x in a] + [f"{kk}={repr(v)[:18]}" for kk, v in k.items()])
                self.label = f"ep.{name}({args[:60]})"
            return orig_call(name, *a, **k)

        def preview(*a, **k):
            pv = orig_preview(*a, **k)
            self.plan = pv
            return pv

        ep.call, ep.preview = call, preview

    # ------------------------------------------------------------------ one frame

    def panels(self):
        S = self.S
        scene = S.frame("scene")
        wrist = S.frame("wrist")
        q = S.robot.read()["q"]
        Tt = S.world.tcp_true()
        self.trail.append(Tt[:3, 3].copy())
        self.trail = self.trail[-60:]
        if self.mode == "markers":
            for img in (scene, wrist):
                d = detect(img)
                if d:
                    cv2.aruco.drawDetectedMarkers(img, [c.reshape(1, 4, 2).astype(np.float32) for c in d.values()], np.array(list(d.keys())).reshape(-1, 1) if len(d) <= 13 else None)
        if self.mode in ("objects", "board") and S.T_base_cam is not None:
            dr = render.Drawer(scene, S.models["scene"], S.T_base_cam)
            if self.ep is not None and self.mode == "objects":
                for o in self.ep.tracker.all():
                    col = (40, 140, 255) if o.id == self.ep.held else ((0, 220, 255) if o.source == "agent" else (60, 220, 60))
                    if o.state == "hidden":
                        col = (150, 150, 150)
                    dr.box(o.corners(), col, f"{o.id}")
            if len(self.trail) > 1:
                dr.path(np.array(self.trail), (230, 200, 0), 2)
            if self.plan is not None and self.plan.get("tcp_fk"):
                dr.path(np.array([p[:3] for p in self.plan["tcp_fk"]]), (230, 140, 40) if self.plan.get("ok") else (60, 60, 230), 1)
            if self.extra:
                self.extra(dr)
            scene = dr.img
        objs = self.ep.tracker.all() if self.ep is not None else []
        top = render.render_model(objs, S.kin.capsules(q), {"target": [0.22, 0.0, 0.0], "azimuth_deg": 180, "elevation_deg": 89, "distance": 0.62, "fov_deg": 50},
                                  (320, 288), S.table_z, highlight=[self.ep.held] if self.ep is not None and self.ep.held else [])  # fmt: skip
        return scene, wrist, top

    def crop(self, scene):
        """Frame the workspace: the projected workspace box (from the camera's true pose, for framing
        only), widened to 16:9."""
        cam = self.S.world.cameras["scene"]
        box = np.array([[x, y, z] for x in (0.08, 0.36) for y in (-0.18, 0.18) for z in (0.0, 0.10)])
        uv, z = render.Drawer(scene, self.S.models["scene"], cam.T_world_cam).px(box)
        h, w = scene.shape[:2]
        u0, v0 = np.clip(uv.min(axis=0) - 20, 0, None)
        u1, v1 = uv.max(axis=0) + 20
        cw, ch = u1 - u0, v1 - v0
        if cw / ch > 16 / 9:
            ch = cw * 9 / 16
        else:
            cw = ch * 16 / 9
        cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
        cw, ch = min(cw, w), min(ch, h)
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        return scene[y0 : y0 + int(ch), x0 : x0 + int(cw)]

    def compose(self):
        S = self.S
        scene, wrist, top = self.panels()
        img = np.full((H, W, 3), (26, 26, 28), np.uint8)
        img[48 : 48 + 540, 0:960] = cv2.resize(self.crop(scene), (960, 540), interpolation=cv2.INTER_AREA)
        wh = min(240, int(round(320 * wrist.shape[0] / wrist.shape[1])))  # keep the wrist camera's shape (4:3 or 16:9)
        img[48 + (240 - wh) // 2 : 48 + (240 - wh) // 2 + wh, 960:1280] = cv2.resize(wrist, (320, wh), interpolation=cv2.INTER_AREA)
        img[300 : 300 + 288, 960:1280] = top
        r = S.robot.read()
        t = S.world.t
        held = self.ep.held if self.ep is not None else None
        step = self.ep.step if self.ep is not None else int(round(t / S.dt))
        lc = (self.ep.last_chunk.get("message") or "") if self.ep is not None else ""
        items = [(16, 10, self.title, 24, (255, 255, 255), "b"),
                 (968, 52, "wrist camera", 14, (255, 255, 255), "b"), (968, 304, "scene model, from above", 14, (60, 60, 60), "b"),
                 (8, 52, "scene camera (tripod)", 14, (255, 255, 255), "b"),
                 (16, 598, self.label or " ", 20, (120, 200, 255), "m"),
                 (16, 630, f"sim time {t:5.1f} s   step {step:5d}   gripper {'open' if r['gripper'] > 0.5 else 'closed'} ({r['gripper']:.2f})"
                           f"   held: {held or '-'}", 18, (215, 215, 215), "m"),  # fmt: skip
                 (16, 664, self.note, 19, (255, 210, 120), "")]
        if lc:
            items.append((16, 692, f"last motion: {lc[:110]}", 16, (255, 140, 120), "m"))
        if self.flash and self.flash[1] > 0:
            items.append((440, 12, self.flash[0], 22, (255, 200, 80), "b"))
            self.flash = (self.flash[0], self.flash[1] - 1)
        for x0, y0, x1 in ((0, 48, 200), (960, 48, 1100)):  # dark strips behind the panel labels
            img[y0 : y0 + 24, x0:x1] = (img[y0 : y0 + 24, x0:x1] * 0.35).astype(np.uint8)
        return text_img(img, items)

    def frame(self, repeat=1):
        self.w.write(self.compose(), repeat)


# --------------------------------------------------------------------------- scenes


def scene_calibration(out: Path):
    from amp101.calib import procedures as P
    from amp101.session import Session, load_config

    cfg = load_config("config/sim.yaml")
    cfg["calibration"]["dir"] = str(out / "calib")
    S = Session(cfg, calibration="none")
    w = Writer(out / "01_calibration.mp4")
    w.write(title_card("1  Calibration", ["Tripod camera + robot solved together from a marker on the gripper",
                                           "(camera pose, joint homing offsets, where the board lies),",
                                           "then the wrist camera's mount, then a table correction map."],
                       "Simulated SO-101 with hidden joint offsets, servo sag and backlash."), 75)  # fmt: skip
    rec = Recorder(S, w, "Calibration 1/3: scene camera + robot (marker id 40 on the gripper)", every=8, mode="markers")
    rec.note = "~30 arm poses; each picture: where the gripper marker and the table board are"
    t0 = time.time()
    r1 = P.calibrate_scene(S, n_poses=30)
    truth = np.degrees(S.world.offsets[1:4])
    rec.note = (f"done: {r1['views_used']} views, {r1['rms_px']:.2f} px; joint offsets found "
                f"{np.round(r1['joint_offsets_deg'][1:4], 1).tolist()} deg (true {np.round(truth, 1).tolist()})")  # fmt: skip
    rec.mode = "board"

    def board_extra(dr):
        b = S.board
        for mid in b.ids:
            c = geom.apply(S.T_base_board, b.corners(mid))
            dr.path(np.vstack([c, c[:1]]), (60, 220, 60), 2)

    rec.extra = board_extra
    rec.label = "board drawn where the calibration puts it"
    rec.frame(60)
    rec.title, rec.mode, rec.extra = "Calibration 2/3: wrist camera mount (board seen from ~20 poses)", "markers", None
    rec.note = "the wrist camera reads the board while the arm looks down at it from different angles"
    r2 = P.calibrate_wrist(S, n_poses=20)
    rec.note = f"done: {r2['views_used']} views, {r2['rms_px']:.2f} px"
    rec.frame(45)
    rec.title = "Calibration 3/3: table map (where the gripper really lands, read by the wrist camera)"
    rec.note = "hover over a grid on the board; the wrist camera measures the real position; fit a smooth correction"
    r3 = P.calibrate_table_map(S)
    rec.note = f"done: landing error {r3['rms_before_mm']:.1f} mm -> {r3['rms_after_mm']:.1f} mm over {r3['n']} points"
    S.home()
    rec.frame(60)
    # the tripod gets bumped
    rec.title, rec.mode = "Tripod bumped: find the camera again from the board (no arm motion)", "board"
    rec.extra = board_extra
    S.world.move_tripod()
    rec.label = "the tripod moved ~10 cm: the old calibration draws the board in the wrong place"
    rec.note = "red mismatch = what the harness would get wrong if nothing noticed"

    def wrong_extra(dr):
        b = S.board
        for mid in b.ids:
            c = geom.apply(S.T_base_board, b.corners(mid))
            dr.path(np.vstack([c, c[:1]]), (60, 60, 230), 2)

    rec.extra = wrong_extra
    rec.frame(75)
    r4 = P.relocalize(S)
    rec.extra = board_extra
    rec.label = "ep.relocalize_camera()"
    rec.note = f"moved {r4['moved_mm']:.0f} mm; after relocalising, the gripper-marker check is {r4['check'].get('error_px', '?')} px"
    rec.frame(75)
    w.close()
    print("calibration scene", round(time.time() - t0), "s", r1, r2, r3, r4)


def scene_task(out: Path, idx: int, task: str, seed: int, harness: str, title: str, lines: list[str], every: int = 1):
    from amp101 import runner

    w = Writer(out / f"{idx:02d}_{task}_{harness}.mp4")
    w.write(title_card(title, lines, "Full stack: scripted policy -> python kernel -> episode server -> SDK -> simulated arm. "
                                     "Calibration: the simulator's own."), 75)  # fmt: skip
    state = {}
    orig = runner.make_episode

    def make(*a, **k):
        S, ep, t = orig(*a, **k)
        rec = Recorder(S, w, title, every=every)
        rec.attach(ep)
        rec.note = ep.instruction
        state.update(rec=rec, S=S, ep=ep, t=t)
        if t.disturb:
            dist = ep._disturbance

            def flash(e):
                if dist.get("done") and not state.get("flashed"):
                    state["flashed"] = True
                    rec.flash = ("A person pushed the cube 6 cm!", 40)
                    rec.note = "disturbance: the cube moved while the gripper came down; watch the retry"

            ep.hooks.append(flash)
        rec.frame(20)
        return S, ep, t

    runner.make_episode = make
    from amp101 import agent as agent_mod

    orig_llm = agent_mod.scripted_llm

    def slow_llm(cells):  # recording renders every control step: give each cell more than the default 10 minutes
        inner = orig_llm(cells)

        def call(system, messages, tools):
            content, u, stop = inner(system, messages, tools)
            for c in content:
                if c.get("name") == "python":
                    c["input"]["timeout_s"] = 3600
            return content, u, stop

        return call

    agent_mod.scripted_llm = slow_llm
    try:
        r = runner.run(task=task, seed=seed, harness=harness, policy="scripted", out=str(out / "episodes"), log=lambda *x: None)
    finally:
        runner.make_episode = orig
        agent_mod.scripted_llm = orig_llm
    rec = state["rec"]
    rec.label = "episode over"
    rec.note = f"{'SUCCESS' if r['success'] else 'FAILED'} (scored on the simulator's ground truth): {r['steps']} steps = {r['sim_motion_s']} s of motion"
    rec.frame(75)
    w.close()
    print(task, harness, r["success"])
    return r


SCENES = [
    ("pick_place", 201, "assistive", "2  Verified pick and place", ["ep.pick_verified(cube): grasp candidates, lift test, gripper + wrist check",
                                                                     "ep.place_verified(target=plate): place, look again, confirm on the plate"]),
    ("recover", 201, "assistive", "3  Recovery", ["A person pushes the cube while the gripper comes down.",
                                                   "The grasp closes on air, the harness notices, looks again and re-grasps."]),
    ("stack", 200, "assistive", "4  Stacking", ["Yellow cube on top of the blue cube."]),
    ("sort", 201, "assistive", "5  Sorting", ["Both red cubes on the green plate,", "the blue cube on the purple plate."]),
    ("pick_place", 200, "basic", "6  Basic harness (no helpers)", ["Hand-written timed TCP waypoints: preview -> execute, gripper,",
                                                                   "the way AMP1's basic harness works (orange = previewed path)."]),
]


def stills(out: Path):
    from amp101.runner import make_episode

    S, ep, t = make_episode("config/sim.yaml", "sort", 201, "assistive")
    w = Writer(out / "_stills.mp4")
    rec = Recorder(S, w, "5  Sorting", every=3)
    rec.attach(ep)
    rec.note = ep.instruction
    rec.label = "ep.pick_verified('obj1')"
    cv2.imwrite(str(out / "still_1.jpg"), rec.compose())
    print(ep.pick_verified([o.id for o in ep.tracker.all() if o.label.startswith("red")][0]))
    cv2.imwrite(str(out / "still_2.jpg"), rec.compose())
    cv2.imwrite(str(out / "still_title.jpg"), title_card("1  Calibration", ["line one", "line two"], "sub"))
    w.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="videos")
    p.add_argument("--only", default=None)
    p.add_argument("--stills", action="store_true")
    p.add_argument("--join", action="store_true", help="only join the finished scene files")
    a = p.parse_args()
    os.chdir(ROOT)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.stills:
        return stills(out)
    if not a.join:
        only = set(a.only.split(",")) if a.only else None
        if only is None or "calibration" in only:
            scene_calibration(out)
        for i, (task, seed, harness, title, lines) in enumerate(SCENES, start=2):
            if only is None or task in only or f"{task}_{harness}" in only:
                scene_task(out, i, task, seed, harness, title, lines, every=2 if task == "sort" else 1)  # sorting is long: 2x faster
    parts = sorted(p for p in out.glob("[0-9][0-9]_*.mp4") if ".part" not in p.name)
    (out / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in parts))
    tmp = out / "so101_amp_demo.part.mp4"
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(out / "list.txt"), "-c", "copy", str(tmp)]).returncode == 0:
        tmp.rename(out / "so101_amp_demo.mp4")
        print("demo:", out / "so101_amp_demo.mp4")


if __name__ == "__main__":
    main()
