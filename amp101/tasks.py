"""Tasks: an instruction, a randomised simulator layout, a success check on the simulator's ground
truth, and an optional disturbance (something a person does mid-episode) to test recovery.
On the real robot only the instruction is used, and success is judged by a person (bench --real
asks for y/n after each episode)."""

import math
from dataclasses import dataclass, field

import numpy as np

from .robot.sim import Box

COLORS = {"red": (40, 40, 210), "blue": (200, 90, 40), "yellow": (40, 200, 225), "green": (60, 180, 60), "orange": (30, 130, 240), "purple": (160, 60, 130)}


@dataclass
class Task:
    name: str
    instruction: str
    max_steps: int = 3000
    layout: callable = None
    success: callable = None
    disturb: callable = None  # (world, rng, ep) -> description, called once after the first grasp
    tags: list = field(default_factory=list)


def _free_xy(rng, placed, r_min=0.065, x=(0.15, 0.32), y=(-0.16, 0.16)):
    for _ in range(400):
        p = np.array([rng.uniform(*x), rng.uniform(*y)])
        if all(np.linalg.norm(p - q) > r_min for q in placed):
            placed.append(p)
            return p
    raise RuntimeError("no room on the table")


def _cube(name, color, rng, placed, size=None):
    s = size or rng.uniform(0.024, 0.032)
    return Box(name, COLORS[color], (s, s, s), tuple(_free_xy(rng, placed)), rng.uniform(-math.pi / 4, math.pi / 4))


def _plate(name, color, rng, placed, size=0.09):
    return Box(name, COLORS[color], (size, size, 0.005), tuple(_free_xy(rng, placed, 0.09)), 0.0, kind="plate")


def on(world, a: str, b: str, tol=0.01) -> bool:
    A = next(x for x in world.boxes if x.id == a)
    B = next(x for x in world.boxes if x.id == b)
    inside = abs(A.xy[0] - B.xy[0]) <= B.size[0] / 2 + tol and abs(A.xy[1] - B.xy[1]) <= B.size[1] / 2 + tol
    return bool(inside and abs(A.z - (B.z + B.size[2])) < 0.006 and not A.held)


def layout_pick_place(world, rng):
    placed = []
    world.add_box(_plate("plate", "green", rng, placed))
    world.add_box(_cube("cube", "red", rng, placed))


def layout_distractors(world, rng):
    placed = []
    world.add_box(_plate("plate", "green", rng, placed))
    world.add_box(_cube("cube", "red", rng, placed))
    for i, c in enumerate(rng.choice(["blue", "yellow", "purple"], 2, replace=False)):
        world.add_box(_cube(f"d{i}", c, rng, placed))


def layout_sort(world, rng):
    placed = []
    world.add_box(_plate("plate_a", "green", rng, placed))
    world.add_box(_plate("plate_b", "purple", rng, placed))
    world.add_box(_cube("red1", "red", rng, placed))
    world.add_box(_cube("blue1", "blue", rng, placed))
    world.add_box(_cube("red2", "red", rng, placed))


def layout_stack(world, rng):
    placed = []
    world.add_box(_cube("base", "blue", rng, placed, 0.032))
    world.add_box(_cube("top", "yellow", rng, placed, 0.026))


def knock(world, rng, ep=None, name="cube"):
    b = next(x for x in world.boxes if x.id == name)
    if b.held:
        return None
    ang = rng.uniform(0, 2 * math.pi)
    b.xy = (float(np.clip(b.xy[0] + 0.06 * math.cos(ang), 0.14, 0.32)), float(np.clip(b.xy[1] + 0.06 * math.sin(ang), -0.17, 0.17)))
    b.yaw += rng.uniform(-0.6, 0.6)
    return f"a person pushed the {name} 6 cm"


TASKS = {
    "pick_place": Task("pick_place", "Put the red cube on the green plate.", layout=layout_pick_place, success=lambda w: on(w, "cube", "plate")),
    "distractors": Task("distractors", "Put the red cube on the green plate.", layout=layout_distractors, success=lambda w: on(w, "cube", "plate")),
    "sort": Task("sort", "Put both red cubes on the green plate and the blue cube on the purple plate.", max_steps=6000, layout=layout_sort,
                 success=lambda w: on(w, "red1", "plate_a") and on(w, "red2", "plate_a") and on(w, "blue1", "plate_b")),  # fmt: skip
    "stack": Task("stack", "Stack the yellow cube on top of the blue cube.", layout=layout_stack, success=lambda w: on(w, "top", "base")),
    "recover": Task("recover", "Put the red cube on the green plate.", layout=layout_pick_place, success=lambda w: on(w, "cube", "plate"),
                    disturb=knock, tags=["disturbance"]),  # fmt: skip
}


def setup(world, task: Task, seed: int):
    rng = np.random.default_rng(1000 + seed)
    world.boxes.clear()
    task.layout(world, rng)
    return rng
