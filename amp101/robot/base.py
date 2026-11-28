"""What every robot backend provides. The harness above never talks to motors directly."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MoveResult:
    ok: bool
    reached: int  # index of the last waypoint executed
    reason: str = ""  # why it stopped early: "blocked: elbow_flex 9 deg behind for 0.4 s", ...
    q_end: np.ndarray = field(default_factory=lambda: np.zeros(5))
    gripper_end: float = 0.0
    duration_s: float = 0.0


class Robot:
    """Joint-space robot: five arm joints in radians (URDF convention) and a gripper opening
    0 (closed) .. 1 (fully open)."""

    name = "robot"

    def read(self) -> dict:
        """{"q": (5,) rad as the encoders report, "gripper": 0..1, "t": seconds}"""
        raise NotImplementedError

    def peek(self) -> dict:
        """The last reading, without touching the motors: for a viewer while a motion owns the bus."""
        return self.read()

    def execute(self, path: np.ndarray, gripper: np.ndarray, dt: float, stall_check: bool = True) -> MoveResult:
        """Follow joint waypoints `path` (N, 5), one every `dt` seconds, with gripper openings
        `gripper` (N,). Stops early, holding where it is, when a joint falls far behind its goal
        (something is in the way) and says which."""
        raise NotImplementedError

    def grip(self, target: float, timeout: float = 1.5) -> dict:
        """Move the jaws to `target` opening; returns {"gripper": final opening, "stalled": bool}:
        stalled while closing means the jaws met something."""
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def torque(self, on: bool) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass
