"""The real SO-101 follower through LeRobot (`lerobot.robots.so_follower.SO101Follower`).

Angles: LeRobot with `use_degrees=True` reports, per joint, degrees from the middle of the range
recorded by `lerobot-calibrate` (wrist_roll: from the pose it was in then). so101_new_calib.urdf
puts its zeros there, and LeRobot's own RobotKinematics uses these degrees as its joint angles
(deg2rad and nothing more). How well the zeros match therefore depends on moving every joint to
both of its stops during lerobot-calibrate. The scene calibration estimates what is left for
shoulder_lift, elbow_flex and wrist_flex; shoulder_pan and wrist_roll cannot be seen that way, and
`amp calibrate check-joints` is the check for them (`joint_sign`, `joint_offset_deg` in
config/robot.yaml fix a follower that disagrees). The gripper is LeRobot's 0..100
range, mapped to an opening 0 (closed) .. 1 (open) with `gripper_closed`/`gripper_open`.

Execution streams interpolated goals at `rate_hz` and reads positions every few steps. A joint
that falls more than `stall_deg` behind its goal for `stall_s` stops the motion where it is:
that is how the arm says something is in the way (the soft servos do not stop by themselves).
After each motion, sag is corrected: the joints are read and the goal is nudged by the
remaining error, up to `settle_corrections` times.
"""

import math
import time

import numpy as np

from ..kinematics import ARM_JOINTS
from .base import MoveResult, Robot


class LeRobotSO101(Robot):
    name = "so101"

    def __init__(self, cfg: dict):
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as e:  # older LeRobot layout
            try:
                from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
            except ImportError:
                raise RuntimeError("LeRobot is not installed: pip install 'lerobot[feetech]'") from e
        self.cfg = cfg
        rc = SO101FollowerConfig(port=cfg["port"], id=cfg.get("id", "follower"), use_degrees=True,
                                 max_relative_target=float(cfg["max_relative_target_deg"]) if cfg.get("max_relative_target_deg") else None, disable_torque_on_disconnect=True)  # fmt: skip
        self.robot = SO101Follower(rc)
        for attempt in range(3):  # the bus sometimes times out on the first torque command
            try:
                self.robot.connect(calibrate=False)
                break
            except ConnectionError:
                try:
                    self.robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
                if attempt == 2:
                    raise
                time.sleep(0.3)
        if not self.robot.is_calibrated:
            self.robot.disconnect()
            raise RuntimeError(f"the follower '{rc.id}' has no LeRobot motor calibration: run `lerobot-calibrate --robot.type=so101_follower "
                               f"--robot.port={cfg['port']} --robot.id={rc.id}` first (see README, step 1)")  # fmt: skip
        self.sign = np.array(cfg.get("joint_sign", [1, 1, 1, 1, 1]), dtype=float)
        self.offset = np.radians(np.array(cfg.get("joint_offset_deg", [0, 0, 0, 0, 0]), dtype=float))
        self.g_closed = float(cfg.get("gripper_closed", 0.0))
        self.g_open = float(cfg.get("gripper_open", 100.0))
        self.rate = float(cfg.get("rate_hz", 50))
        self.stall = math.radians(float(cfg.get("stall_deg", 8)))
        self.stall_s = float(cfg.get("stall_s", 0.35))
        self.settle_n = int(cfg.get("settle_corrections", 2))
        self._last_goal = None
        self._last_grip = None

    # ------------------------------------------------------------------ conversions

    def _to_rad(self, obs) -> tuple[np.ndarray, float]:
        deg = np.array([obs[f"{m}.pos"] for m in ARM_JOINTS], dtype=float)
        q = np.radians(deg) * self.sign + self.offset
        g = float(np.clip((float(obs["gripper.pos"]) - self.g_closed) / (self.g_open - self.g_closed), 0.0, 1.0))
        self._last = {"q": q, "gripper": g, "t": time.time()}  # every reading, also those a motion takes: what peek() returns
        return q, g

    def peek(self) -> dict:
        return getattr(self, "_last", None) or self.read()

    def _action(self, q, g) -> dict:
        deg = np.degrees((np.asarray(q, float) - self.offset) * self.sign)
        act = {f"{m}.pos": float(v) for m, v in zip(ARM_JOINTS, deg)}
        act["gripper.pos"] = float(self.g_closed + np.clip(g, 0, 1) * (self.g_open - self.g_closed))
        return act

    # ------------------------------------------------------------------ interface

    def read(self) -> dict:
        q, g = self._to_rad(self.robot.get_observation())
        return {"q": q, "gripper": g, "t": time.time()}

    def execute(self, path, gripper, dt, stall_check=True) -> MoveResult:
        path = np.atleast_2d(np.asarray(path, float))
        gripper = np.asarray(gripper, float)
        t0 = time.time()
        # resample to the control rate, so the bus gets small steps whatever the caller's dt
        n = max(1, int(round(dt * self.rate)))
        fine_q = [path[0]]
        fine_g = [gripper[0]]
        fine_i = [0]
        for i in range(1, len(path)):
            for k in range(1, n + 1):
                s = k / n
                fine_q.append(path[i - 1] + (path[i] - path[i - 1]) * s)
                fine_g.append(gripper[i - 1] + (gripper[i] - gripper[i - 1]) * s)
                fine_i.append(i)
        period = 1.0 / self.rate
        behind_since = None
        next_t = time.time()
        lag_n = int(round(0.15 * self.rate))  # measured: the servos trail a moving goal by 0.15 s
        for k, (q, g, i) in enumerate(zip(fine_q, fine_g, fine_i)):
            self.robot.send_action(self._action(q, g))
            self._last_goal, self._last_grip = q, g
            next_t += period
            if stall_check and (i % 2 == 0):
                now_q, _ = self._to_rad(self.robot.get_observation())
                lag = np.abs(now_q - fine_q[max(0, k - lag_n)])  # against where the goal was one servo lag ago
                j = int(np.argmax(lag))
                if lag[j] > self.stall:
                    behind_since = behind_since or time.time()
                    if time.time() - behind_since > self.stall_s:
                        self.hold()
                        return MoveResult(False, max(0, i - 1), f"blocked: {ARM_JOINTS[j]} {math.degrees(lag[j]):.0f} deg behind its goal for "
                                          f"{self.stall_s:.2f} s (something in the way, or too fast)", now_q, self.read()["gripper"], time.time() - t0)  # fmt: skip
                else:
                    behind_since = None
            time.sleep(max(0.0, next_t - time.time()))
        self._settle(fine_q[-1], fine_g[-1])
        r = self.read()
        return MoveResult(True, len(path) - 1, "", r["q"], r["gripper"], time.time() - t0)

    def _settle(self, q_goal, g):
        """Soft servos stop short under load: nudge the goal by the remaining error."""
        time.sleep(0.25)
        goal = np.asarray(q_goal, float).copy()
        for _ in range(self.settle_n):
            err = q_goal - self.read()["q"]
            if np.max(np.abs(err)) < math.radians(0.6):
                break
            goal = goal + np.clip(err, -math.radians(4), math.radians(4))
            self.robot.send_action(self._action(goal, g))
            time.sleep(0.3)

    def grip(self, target: float, timeout: float = 1.5) -> dict:
        r0 = self.read()
        q = r0["q"] if self._last_goal is None else self._last_goal
        self.robot.send_action(self._action(q, target))
        t0, last, still = time.time(), r0["gripper"], 0
        while time.time() - t0 < timeout:
            time.sleep(0.05)
            g = self.read()["gripper"]
            still = still + 1 if abs(g - last) < 0.004 else 0
            last = g
            if abs(g - target) < 0.02 or still >= 6:
                break
        closing = target < r0["gripper"] - 0.02
        stalled = closing and last > target + 0.05
        if stalled:  # hold what it has with moderate force instead of fighting it at full current
            self.robot.send_action(self._action(q, max(target, last - 0.08)))
        self._last_grip = last
        return {"gripper": float(last), "stalled": bool(stalled)}

    def hold(self) -> None:
        q, g = self._to_rad(self.robot.get_observation())
        self.robot.send_action(self._action(q, g))
        self._last_goal = q

    def stop(self) -> None:
        self.hold()

    def torque(self, on: bool) -> None:
        if on:
            self.robot.bus.enable_torque()
        else:
            self.robot.bus.disable_torque()

    def close(self) -> None:
        try:
            self.robot.disconnect()
        except Exception:
            pass
