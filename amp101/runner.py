"""Run one episode end to end: set up the robot (simulated task layout or the real arm), serve the
episode, start the agent's kernel, let a policy (Claude, or a scripted baseline) act, score it.

Results go to <out>/<episode>/: transcript.jsonl, report.json, images/, result.json, final.jpg."""

import json
import secrets
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import agent as agent_mod
from .episode import Episode
from .kernel import Kernel
from .server import serve
from .session import Session, load_config
from .tasks import TASKS, setup


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def workspace_note(ws: Path | None) -> str | None:
    """AMP1+: the memory folder, one line in the prompt pointing to it."""
    if ws is None:
        return None
    files = sorted(p.relative_to(ws).as_posix() for p in Path(ws).rglob("*") if p.is_file())
    if not files:
        return None
    return ("## Your workspace\n\n`./workspace` holds notes and code you wrote after earlier practice episodes on this robot: "
            f"{', '.join(files[:30])}. Read it first (`print(open('workspace/notes.md').read())`, `import sys; sys.path.insert(0, 'workspace')`). "
            "Edits you make during this episode are not kept.")  # fmt: skip


DEFAULT_AGENT_CMD = "claude -p {prompt} --allowedTools Bash,Read,Write,Edit"

HOW_TO_RUN = """# You drive a robot arm from this folder

Every action is a Python cell sent to a persistent kernel (variables survive between cells;
`rh`, `ep`, `np`, `Image`, `show` are preloaded):

    amp py 'objs = ep.objects(); [print(o.id, o.label, o.centroid.round(3)) for o in objs]'
    amp py -f scratch.py          # a longer cell from a file you wrote

`show(img, caption)` saves a picture and prints `[image: /path.jpg]`: open that file to look at
it. Look at the cameras before every motion and after it. When the task is done and checked
from fresh images, or cannot be done, run `amp py 'ep.finish("why")'`, then write `report.json`
here: {"outcome_belief": "success" | "failure" | "unsure", "interpretation", "plan", "lessons"}.

What follows is the full guide and the SDK reference.

"""


def agent_env(work: Path, kernel_port: int, key: str) -> dict:
    """The environment a coding agent's shell needs so that `amp py` reaches this episode's kernel."""
    import os
    import sys

    root = Path(__file__).resolve().parents[1]
    b = work / ".bin"
    b.mkdir(exist_ok=True)
    (b / "amp").write_text(f'#!/bin/sh\nPYTHONPATH="{root}" exec "{sys.executable}" -m amp101.cli "$@"\n')
    (b / "amp").chmod(0o755)
    return {**os.environ, "PATH": f"{b}{os.pathsep}{os.environ.get('PATH', '')}", "AMP_KERNEL_PORT": str(kernel_port), "AMP_AUTHKEY": key,
            "AMP_WORKDIR": str(work)}  # fmt: skip


def serve_kernel(kern, port: int, key: str):
    """Offer a Kernel to `amp py` (what `amp kernel` does), on a thread."""
    from multiprocessing.connection import Listener

    lis = Listener(("127.0.0.1", port), authkey=key.encode() + b"-kernel")

    def loop():
        while True:
            try:
                conn = lis.accept()
            except OSError:
                return
            except Exception:  # a caller with the wrong key
                continue
            try:
                code, timeout = conn.recv()
                conn.send(kern.run(code, timeout))
            except (EOFError, OSError):
                pass
            finally:
                conn.close()

    threading.Thread(target=loop, daemon=True).start()
    return lis


def run_cli_agent(agent_cmd: str, prompt: str, cwd: Path, env: dict, timeout_s: float, log_file: Path) -> int | None:
    """Run a coding agent non-interactively: `{prompt}` in the command is replaced by the prompt
    (appended if absent). Returns its exit code, None if it ran out of time."""
    import shlex
    import subprocess

    args = shlex.split(agent_cmd)
    args = [prompt if a == "{prompt}" else a for a in args] if "{prompt}" in args else args + [prompt]
    with open(log_file, "w") as f:
        try:
            return subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            return None
        except FileNotFoundError:
            raise SystemExit(f"agent command not found: {args[0]!r} (set --agent-cmd)")


def make_episode(config: str, task_name: str | None, seed: int, harness: str, overlays=(), calibration: str = "truth", instruction: str | None = None):
    cfg = load_config(config)
    task = TASKS.get(task_name) if task_name else None
    if cfg["robot"]["kind"] != "sim" and calibration in ("truth", "calibrate"):
        raise SystemExit(f"--calibration {calibration} is for the simulator; on the real arm calibrate first (amp calibrate all) and use files")
    S = Session(cfg, calibration=calibration) if cfg["robot"]["kind"] != "sim" else None
    if S is None:
        from .robot.sim import SimWorld

        world = SimWorld(seed=seed, errors=bool(cfg["robot"].get("errors", True)), tool=cfg["robot"].get("tool", "stock"))
        if task:
            setup(world, task, seed)
        S = Session(cfg, world=world, calibration="truth" if calibration == "truth" else ("files" if calibration == "files" else "none"))
        if calibration == "calibrate":  # what the real setup does: calibrate from scratch, then work
            from .calib import procedures as P

            P.calibrate_scene(S, n_poses=30, seed=seed)
            P.calibrate_wrist(S, n_poses=16, seed=seed + 1)
            try:
                P.calibrate_table_map(S)
            except ValueError:
                pass
            S.home()
            S.world.t = 0.0
    if "nomap" in overlays:
        S.table_map = None
    ep = Episode(S, instruction or (task.instruction if task else ""), max_steps=task.max_steps if task else 200000, harness=harness, wall_limit_s=3600 if task else 24 * 3600,  # a served instruction is a workbench, not a scored task
                
                 overlays=[o for o in overlays if o != "nomap"])  # fmt: skip
    if task and task.disturb:
        rng = np.random.default_rng(seed + 77)
        state = {"done": False, "what": None}

        def hook(e):
            if state["done"] or S.world is None:
                return
            T = S.kin.fk(S.robot.read()["q"])
            b = next(x for x in S.world.boxes if x.id == "cube")
            if not b.held and np.hypot(T[0, 3] - b.xy[0], T[1, 3] - b.xy[1]) < 0.05 and T[2, 3] < 0.12:
                state["what"] = task.disturb(S.world, rng, e)
                state["done"] = True

        ep.hooks.append(hook)
        ep._disturbance = state
    return S, ep, task


def score(S, ep, task) -> dict:
    if task is None or S.world is None:
        return {"success": None}
    return {"success": bool(task.success(S.world)), "truth": ep._truth()}


def run(config="config/sim.yaml", task="pick_place", seed=0, harness="basic", overlays=(), calibration="truth", policy="claude", model="claude-opus-5-5",
        out="runs/episodes", workspace: Path | None = None, thinking_budget=None, scripted_cells=None, max_turns=150, wall_limit_s=2400, log=print,
        agent_cmd: str | None = None) -> dict:  # fmt: skip
    """policy: "claude" (Anthropic API), "scripted" (a fixed program), or "cli": a coding agent
    (Claude Code, Codex, pi, ...) started with `agent_cmd` in the episode's folder; it acts
    through `amp py` and needs no API key of ours."""
    t0 = time.time()
    S, ep, t = make_episode(config, task, seed, harness, overlays, calibration)
    ep.wall_limit_s = wall_limit_s
    name = f"{task}_s{seed}_{harness}{'_' + '_'.join(overlays) if overlays else ''}_{policy}_{int(time.time())}"
    outdir = (Path(out) / name).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    stop = threading.Event()
    key = secrets.token_hex(16)  # one key per episode, shared with its kernel only
    listener, _ = serve(ep, ("127.0.0.1", port), authkey=key.encode(), stop_event=stop, verbose=False)
    work = outdir / "work"
    work.mkdir(exist_ok=True)
    if workspace is not None and Path(workspace).exists():
        import shutil

        shutil.copytree(workspace, work / "workspace", dirs_exist_ok=True)
    kern = Kernel(work, env={"AMP_PORT": str(port), "AMP_AUTHKEY": key})
    klis = None
    try:
        system = agent_mod.system_prompt(harness, workspace_note(work / "workspace" if workspace else None), overlays)
        if policy == "cli":
            for f in ("AGENTS.md", "CLAUDE.md"):  # the files coding agents read on their own
                (work / f).write_text(HOW_TO_RUN + system)
            kport = free_port()
            klis = serve_kernel(kern, kport, key)
            prompt = (f"Read AGENTS.md in this folder first: it says how you act. Instruction for the robot: {ep.instruction} "
                      "Work until the task is done and verified, then finish the episode and write report.json as AGENTS.md says.")  # fmt: skip
            code = run_cli_agent(agent_cmd or DEFAULT_AGENT_CMD, prompt, work, agent_env(work, kport, key), wall_limit_s, outdir / "agent.log")
            if not ep.over:
                ep.finish("the agent ran out of time" if code is None else f"the agent exited (code {code}) without finishing")
            rep = None
            if (work / "report.json").exists():
                try:
                    rep = json.loads((work / "report.json").read_text())
                except ValueError:
                    pass
            res = {"report": rep, "turns": 0, "usage": {}, "ended": ep.end_reason}
        else:
            llm = agent_mod.anthropic_llm(model, thinking_budget=thinking_budget) if policy == "claude" else agent_mod.scripted_llm(scripted_cells or SCRIPTED[harness])
            res = agent_mod.run_episode(ep, kern, llm, system, outdir, max_turns=max_turns, log=log)
    finally:
        if klis is not None:
            klis.close()
        kern.close()
        stop.set()
        listener.close()
    sc = score(S, ep, t)
    cam = S.cfg["calibration"]["scene_camera"]
    cv2.imwrite(str(outdir / "final.jpg"), S.frame(cam))
    result = {"episode": name, "task": task, "seed": seed, "harness": harness, "overlays": list(overlays), "calibration": calibration, "policy": policy,
              "model": model if policy == "claude" else (agent_cmd or DEFAULT_AGENT_CMD).split()[0] if policy == "cli" else None, "success": sc["success"], "steps": ep.step, "sim_motion_s": round(ep.step * S.dt, 1),
              "turns": res["turns"], "usage": res["usage"], "ended": res["ended"], "wall_s": round(time.time() - t0, 1),
              "calls": len(ep.log), "disturbance": getattr(ep, "_disturbance", {}).get("what"), "report_belief": (res["report"] or {}).get("outcome_belief")}  # fmt: skip
    (outdir / "result.json").write_text(json.dumps({**result, "truth": sc.get("truth")}, indent=1))
    S.close()
    return result


# the scripted baselines: what a fixed program does with the same SDK (no model in the loop)
SCRIPTED = {
    "assistive": [
        """objs = ep.objects(); inst = ep.observe()["instruction"].lower()
targets = []
for o in objs: print(o.id, o.label, o.centroid.round(3), o.state)""",
        """import re
def by_colour(c, flat):
    return [o for o in ep.objects() if o.label.startswith(c) and ((max(o.size[:2]) > 0.06) == flat)]
pairs = []
if "stack" in inst:
    pairs = [(by_colour("yellow", False)[0].id, by_colour("blue", False)[0].id)]
else:
    for m in re.finditer(r"(?:the |both )?(red|blue|yellow) cubes? on the (green|purple) plate", inst):
        plate = by_colour(m.group(2), True)[0].id
        pairs += [(o.id, plate) for o in by_colour(m.group(1), False)]
print(pairs)""",
        """log = []
for cube, plate in pairs:
    for attempt in range(3):
        ep.reperceive()
        r = ep.pick_verified(cube)
        log.append(("pick", cube, r.ok, r.message))
        if not r: continue
        p = ep.place_verified(r.object, target=plate)
        log.append(("place", cube, p.ok, p.message))
        if p.ok is not False: break
    ep.home()
print(log)""",
    ],
    "basic": [
        """objs = ep.objects(); inst = ep.observe()["instruction"].lower()
for o in objs: print(o.id, o.label, o.centroid.round(3), o.state)""",
        """import re
def by_colour(c, flat):
    return [o for o in ep.objects() if o.label.startswith(c) and ((max(o.size[:2]) > 0.06) == flat)]
pairs = []
if "stack" in inst:
    pairs = [(by_colour("yellow", False)[0].id, by_colour("blue", False)[0].id)]
else:
    for m in re.finditer(r"(?:the |both )?(red|blue|yellow) cubes? on the (green|purple) plate", inst):
        plate = by_colour(m.group(2), True)[0].id
        pairs += [(o.id, plate) for o in by_colour(m.group(1), False)]
def go(pose, t):
    pv = ep.preview([rh.waypoint(t, pose)])
    if not pv["ok"]:
        pv = ep.preview([rh.waypoint(pv.get("min_duration", t) * 1.2, pose)])
    if pv["ok"]: ep.execute(pv)
    return pv["ok"]
def pick(oid):
    o = ep.objects()[oid]
    yaw = o.obb.yaw_deg + 90
    z = o.bottom_z + max(0.012, 0.5 * o.size[2])
    ok = go(rh.top_down([*o.centroid[:2], o.top_z + 0.07], yaw), 3.0)
    ep.gripper(False)
    ok = ok and go(rh.top_down([*o.centroid[:2], z], yaw), 2.0)
    ep.gripper(True)
    held = ep.observe()["held"]
    go(rh.top_down([*o.centroid[:2], o.top_z + 0.08], yaw), 1.5)
    return ok and held is not None
def place(oid, target):
    t = ep.objects()[target]; h = ep.objects()[oid]
    yaw = rh.finger_yaw(ep.observe()["robot"]["tcp_pose"])
    z = t.top_z + max(0.012, 0.5 * h.size[2]) + 0.008
    go(rh.top_down([*t.centroid[:2], z + 0.07], yaw), 3.0)
    go(rh.top_down([*t.centroid[:2], z], yaw), 1.5)
    ep.gripper(False)
    go(rh.top_down([*t.centroid[:2], z + 0.07], yaw), 1.2)
print(pairs)""",
        """log = []
for cube, plate in pairs:
    for attempt in range(2):
        try:
            if pick(cube):
                place(cube, plate); log.append((cube, "placed")); break
            ep.gripper(False); log.append((cube, "missed"))
        except rh.HarnessError as e:
            log.append((cube, str(e)[:120])); ep.home()
    ep.home()
print(log)""",
    ],
}
