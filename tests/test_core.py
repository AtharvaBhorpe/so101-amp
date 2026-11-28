"""Fast checks of the pieces, all in the simulator: `pytest -q tests`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amp101 import geom, motion  # noqa: E402
from amp101.calib import solve  # noqa: E402
from amp101.kinematics import Kinematics, approach_from_pitch, jaw_from_yaw  # noqa: E402


def test_ik_roundtrip():
    k = Kinematics()
    rng = np.random.default_rng(0)
    for _ in range(10):
        p = np.array([rng.uniform(0.14, 0.28), rng.uniform(-0.12, 0.12), rng.uniform(0.02, 0.06)])
        a = approach_from_pitch(p[:2], 90)
        r = k.ik(p, a, jaw_from_yaw(a, rng.uniform(-80, 80)))
        assert r.ok, r.reason
        assert np.linalg.norm(k.fk(r.q)[:3, 3] - p) < 0.002


def test_ax_xb():
    rng = np.random.default_rng(1)
    X = geom.T_from_vec(np.r_[rng.normal(0, 0.5, 3), rng.normal(0, 0.05, 3)])
    As, Bs = [], []
    for _ in range(12):
        A = geom.T_from_vec(np.r_[rng.normal(0, 0.6, 3), rng.normal(0, 0.1, 3)])
        As.append(A)
        Bs.append(geom.inv(X) @ A @ X)
    Xh = solve.solve_ax_xb(As, Bs)
    assert geom.rot_err_deg(Xh[:3, :3], X[:3, :3]) < 0.1 and np.linalg.norm(Xh[:3, 3] - X[:3, 3]) < 1e-3


def test_table_map_fit():
    rng = np.random.default_rng(2)
    pts = rng.uniform([0.1, -0.15], [0.35, 0.15], (16, 2))
    err = np.column_stack([0.004 + 0.02 * pts[:, 0], -0.003 + 0.01 * pts[:, 1], 0.002 * np.ones(16)])
    fit = solve.fit_correction(pts, err)
    assert fit["rms_after_mm"] < 0.2 and fit["order"] == 2
    assert np.allclose(solve.predict_correction(fit, [0.2, 0.0]), [0.008, -0.003, 0.002], atol=5e-4)


def test_preview_flags_speed_and_reach():
    k = Kinematics()
    q0 = np.array([0.0, -1.70, 0.35, 1.45, 0.0])
    far = motion.plan_waypoints(k, q0, [{"t": 3.0, "pos": [0.6, 0, 0.05], "quat": motion.top_down([0.6, 0, 0.05])[3:]}], 0.05)
    assert not far["ok"] and any(i["kind"] == "unreachable" for i in far["issues"])
    fast = motion.plan_waypoints(k, q0, [{"t": 0.2, "pos": [0.25, 0.1, 0.05], "quat": motion.top_down([0.25, 0.1, 0.05])[3:]}], 0.05)
    assert any(i["kind"] in ("velocity", "orientation") for i in fast["issues"])


def test_perception_against_truth():
    from amp101 import perception as P
    from amp101.cameras import CameraModel
    from amp101.robot.sim import Box, SimWorld

    w = SimWorld(seed=3)
    w.add_box(Box("red", (40, 40, 200), (0.03, 0.03, 0.03), (0.22, 0.05), 0.3))
    w.add_box(Box("plate", (60, 180, 60), (0.09, 0.09, 0.005), (0.18, -0.12), 0.0, kind="plate"))
    cam = w.cameras["scene"]
    objs, _ = P.perceive(w.render("scene"), CameraModel(cam.K, cam.dist, cam.size), cam.T_world_cam, 0.0, w.kin_true.capsules(w.q_link()), ((0, 0.45), (-0.3, 0.3)))
    red = [o for o in objs if o.label.startswith("red")][0]
    assert np.linalg.norm(red.center[:2] - [0.22, 0.05]) < 0.008
    assert abs(red.size[2] - 0.03) < 0.008


def test_verified_pick_place_in_sim():
    from amp101.runner import make_episode

    S, ep, task = make_episode("config/sim.yaml", "pick_place", 201, "assistive")
    objs = ep.objects()
    cube = [o["id"] for o in objs if o["label"].startswith("red")][0]
    plate = [o["id"] for o in objs if o["size"][0] > 0.06][0]
    assert ep.pick_verified(cube)["ok"]
    assert ep.place_verified(target=plate)["ok"]
    assert task.success(S.world)


def test_wrist_check_moves_the_box_onto_the_object():
    from amp101.runner import make_episode

    S, ep, task = make_episode("config/sim.yaml", "pick_place", 206, "assistive", calibration="truth")
    cube = next(o for o in ep.objects() if o["label"].startswith("red"))["id"]
    truth = np.array(next(b for b in ep._truth()["boxes"] if b["id"] == "cube")["xy"], float)
    ep.run(ep.plan_pick(cube, ep.grasps(cube)["best"], None, "hover"))
    ep.tracker.get(cube).center[:2] += [0.008, -0.006]  # the model has it 1 cm off
    wc = ep.wrist_check(cube)
    assert wc["applied"], wc
    assert np.linalg.norm(ep.tracker.get(cube).center[:2] - truth) < 0.005
    assert ep.pick_verified(cube, wrist_check=True)["ok"]


def test_stack_lines_up_and_is_seen_on_top():
    """A cube turned 55 deg against its base goes down with its sides lined up, and perception
    reads it standing on the base, not as one tall box on the table."""
    import math

    from amp101.runner import make_episode

    S, ep, task = make_episode("config/sim.yaml", "stack", 0, "assistive")
    b = {x.id: x for x in S.world.boxes}
    b["base"].yaw, b["top"].yaw = math.radians(30), math.radians(-25)
    ep.reperceive()
    col = {o.label.split()[0]: o.id for o in ep.tracker.all()}
    assert ep.pick_verified(col["yellow"])["ok"]
    p = ep.place_verified(target=col["blue"])
    assert p["ok"] and p["chosen"]["yaw_aligned"]
    assert task.success(S.world)
    assert abs((math.degrees(b["top"].yaw - b["base"].yaw) + 45) % 90 - 45) < 8
    assert p["attempts"][-1]["relation"]["on_top"]


def test_ground_truth_not_callable_by_the_agent():
    import pytest

    from amp101.episode import HarnessError
    from amp101.runner import make_episode

    S, ep, task = make_episode("config/sim.yaml", "pick_place", 0, "basic")
    with pytest.raises(HarnessError):
        ep.call("_truth")


def test_checkerboard_keeps_its_origin_when_turned():
    import cv2

    from amp101.calib.markers import Board, _chess_corners

    img = np.full((500, 700), 255, np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                img[75 + r * 50 : 125 + r * 50, 100 + c * 50 : 150 + c * 50] = 0
    a, b = _chess_corners(img, (9, 6)), _chess_corners(cv2.rotate(img, cv2.ROTATE_180), (9, 6))
    assert np.allclose(a[0], [699, 499] - b[0], atol=2)  # the same physical corner comes first both ways
    assert Board(chess=(9, 6), size=0.025).corners(1000 + 9 + 2).tolist() == [[0.05, 0.1, 0.0]]


def test_depth_height_is_measured_against_the_table_beside_the_object():
    from amp101.perception import blob_height

    h = np.full((200, 200), 0.009)  # the whole table reads 9 mm high: stereo bias
    comp = np.zeros((200, 200), np.uint8)
    comp[80:120, 80:120] = 1
    h[comp > 0] += 0.03
    assert abs(blob_height(h, comp, comp * 255, np.zeros((200, 200), bool)) - 0.03) < 1e-6
    h[:] = np.nan
    assert blob_height(h, comp, comp * 255, np.zeros((200, 200), bool)) is None


def test_viewer_map_geometry():
    from amp101.view import footprint, to_map

    assert np.allclose(to_map([0.2, 0.1]), [[-100, -200]])  # forward is up, the robot's left is left
    f = footprint({"obb": {"center": [0.3, 0, 0.01], "size": [0.06, 0.03, 0.02], "yaw_deg": 90}})
    assert np.allclose(np.ptp(f, axis=0), [0.03, 0.06])


def test_something_standing_on_an_agent_object_is_still_seen():
    from amp101.perception import Obj, Tracker

    tr = Tracker()
    tr.agent["mat"] = Obj("mat", "mat", (20, 20, 20), np.array([0.3, 0.0, 0.0015]), np.array([0.10, 0.05, 0.003]), 0.0, 0.0, source="agent")
    cube = Obj("", "pink", (255, 0, 150), np.array([0.32, 0.0, 0.015]), np.array([0.03, 0.03, 0.03]), 0.0, 0.0)
    same = Obj("", "black", (20, 20, 20), np.array([0.3, 0.0, 0.002]), np.array([0.10, 0.05, 0.004]), 0.0, 0.0)
    tr.update([cube, same], None, now=0.0)
    assert [o.label for o in tr.objects.values()] == ["pink"]  # the cube on the mat is kept, the mat's own detection is not
