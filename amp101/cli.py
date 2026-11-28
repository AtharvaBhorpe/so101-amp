"""`amp`: the command line.

  amp doctor [--config C]                     check the setup: imports, config, cameras, robot
  amp markers [--out DIR]                     printable marker board, gripper marker, ChArUco board
  amp calibrate STEP [--config C]             motors | check-joints | intrinsics --camera NAME | scene | wrist | table-map | relocalize | check | all
  amp serve [--config C] [--task T --seed N] [--instruction "..."] [--harness basic|assistive]
                                              serve an episode (for Claude Code: then `amp kernel` and `amp py`)
  amp view                                    Rerun viewer: the arm's twin, cameras, depth points and the scene model (needs `amp serve`)
  amp kernel                                  the persistent Python kernel Claude Code talks to
  amp py "CODE" | -f FILE                     run a cell in that kernel; prints output and image paths
  amp agent [--config C] (--task T | --instruction "...") [--harness H] [--model M]
                                              one full AMP1 episode with Claude through the API
  amp bench ...                               benchmark and ablations (bench/run_bench.py)
  amp practice ...                            AMP1+ practice with debriefs (bench/practice.py)
"""

import argparse
import json
import os
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PORT = int(os.environ.get("AMP_KERNEL_PORT", "6012"))


def _kernel_key() -> bytes:
    from .rh import AUTHKEY

    return AUTHKEY + b"-kernel"


def _session(config, calibration="files"):
    from .session import Session, load_config

    return Session(load_config(config), calibration=calibration)


def cmd_doctor(a):
    ok = True
    for mod in ("numpy", "cv2", "scipy", "yaml", "PIL"):
        try:
            __import__(mod)
            print(f"ok   {mod}")
        except ImportError:
            ok = False
            print(f"MISS {mod}: pip install -e .")
    import cv2

    print(f"ok   OpenCV {cv2.__version__}, aruco {'yes' if hasattr(cv2, 'aruco') else 'NO: pip install opencv-contrib-python'}")
    from .session import load_config

    cfg = load_config(a.config)
    print(f"ok   config {a.config}: robot {cfg['robot']['kind']}")
    if cfg["robot"]["kind"] != "sim":
        try:
            import lerobot  # noqa: F401

            print("ok   lerobot")
        except ImportError:
            ok = False
            print("MISS lerobot: pip install 'lerobot[feetech]'")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("note ANTHROPIC_API_KEY is not set (needed for `amp agent`, bench --policy claude, practice)")
    try:
        S = _session(a.config)
        print(f"ok   robot: q = {S.robot.read()['q'].round(3).tolist()}")
        for n in S.cams:
            print(f"ok   camera {n}: {S.frame(n).shape}  intrinsics rms {S.models[n].rms_px}")
        print(f"ok   calibration found: {S.load_calibration()}")
        S.close()
    except Exception as e:
        ok = False
        print(f"FAIL {type(e).__name__}: {e}")
    print("all good" if ok else "fix the lines above")


def cmd_markers(a):
    import runpy

    sys.argv = ["print_markers", "--out", a.out] + (["--config", a.config] if a.config else [])
    runpy.run_path(str(ROOT / "scripts" / "print_markers.py"), run_name="__main__")


def cmd_calibrate(a):
    from .calib import procedures as P

    if a.step == "motors":  # before connecting: an uncalibrated follower refuses to connect
        from .session import load_config

        rc = load_config(a.config)["robot"]
        print(f"run LeRobot's own motor calibration:\n  lerobot-calibrate --robot.type=so101_follower --robot.port={rc.get('port')} --robot.id={rc.get('id', 'follower')}\n"
              "move every joint to both of its stops when it asks: the joint zeros are the middles of those ranges")  # fmt: skip
        return
    S = _session(a.config, "files")
    try:
        steps = ["scene", "wrist", "table-map"] if a.step == "all" else [a.step]
        for st in steps:
            t0 = time.time()
            if st == "intrinsics":
                r = P.calibrate_intrinsics(S, a.camera)
            elif st == "scene":
                r = P.calibrate_scene(S, n_poses=a.poses or 30)
            elif st == "wrist":
                r = P.calibrate_wrist(S, n_poses=a.poses or 20)
            elif st == "table-map":
                r = P.calibrate_table_map(S)
            elif st == "depth":
                r = P.calibrate_depth(S)
            elif st == "relocalize":
                r = P.relocalize(S)
            elif st == "check":
                r = P.check_scene(S)
            elif st == "check-joints":
                r = P.check_joints(S)
            else:
                raise SystemExit(f"unknown step {st}")
            print(f"{st} ({time.time() - t0:.0f} s):", json.dumps(r, indent=1, default=str))
    finally:
        S.close()


def cmd_serve(a):
    from .episode import Episode
    from .runner import make_episode
    from .server import serve

    import signal

    def _stop(*_):  # started with `&`, a shell ignores ctrl-c for it: make INT and TERM both park the arm and close
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    S, ep, task = make_episode(a.config, a.task, a.seed, a.harness, a.overlay or (), a.calibration, a.instruction)
    stop = threading.Event()
    serve(ep, stop_event=stop)
    print("ctrl-c to end")
    try:
        while not ep.over:
            time.sleep(0.5)
        print(f"episode over: {ep.end_reason}")
        if task is not None and S.world is not None:
            print("success:", task.success(S.world))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        S.close()


def cmd_view(a):
    from .view import run

    run(a.hz, not a.no_perceive)


def cmd_kernel(a):
    from .kernel import Kernel

    work = Path(a.workdir).resolve()
    k = Kernel(work)
    lis = Listener(("127.0.0.1", KERNEL_PORT), authkey=_kernel_key())
    print(f"kernel ready in {work} on port {KERNEL_PORT}", flush=True)
    while True:
        conn = lis.accept()
        try:
            code, timeout = conn.recv()
            conn.send(k.run(code, timeout))
        except EOFError:
            pass
        finally:
            conn.close()


def cmd_py(a):
    code = Path(a.file).read_text() if a.file else a.code
    c = Client(("127.0.0.1", KERNEL_PORT), authkey=_kernel_key())
    c.send((code, a.timeout))
    out = c.recv()
    c.close()
    if out.get("stdout"):
        print(out["stdout"], end="")
    if out.get("stderr"):
        print("[stderr]\n" + out["stderr"], end="")
    if out.get("error"):
        print("ERROR:\n" + out["error"])
    for im in out.get("images", []):
        print(f"[image: {Path(a.workdir).resolve() / im['path']}]" + (f" {im['caption']}" if im.get("caption") else ""))


def cmd_agent(a):
    from .runner import run

    r = run(config=a.config, task=a.task, seed=a.seed, harness=a.harness, overlays=a.overlay or (), calibration=a.calibration, policy="cli" if a.agent_cmd else "claude", agent_cmd=a.agent_cmd,
            model=a.model, out=a.out, workspace=Path(a.workspace) if a.workspace else None, thinking_budget=a.thinking)  # fmt: skip
    print(json.dumps(r, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="amp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor")
    d.add_argument("--config", default="config/robot.yaml")
    m = sub.add_parser("markers")
    m.add_argument("--out", default="markers")
    m.add_argument("--config", help="print the board this config describes")
    c = sub.add_parser("calibrate")
    c.add_argument("step", choices=["motors", "check-joints", "intrinsics", "scene", "depth", "wrist", "table-map", "relocalize", "check", "all"])
    c.add_argument("--config", default="config/robot.yaml")
    c.add_argument("--camera", default="scene")
    c.add_argument("--poses", type=int)
    for name in ("serve", "agent"):
        s = sub.add_parser(name)
        s.add_argument("--config", default="config/robot.yaml")
        s.add_argument("--task")
        s.add_argument("--instruction")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--harness", default="assistive", choices=["basic", "assistive"])
        s.add_argument("--overlay", action="append", help="no_perception | no_calibration | wrist_only | scene_only | nomap")
        s.add_argument("--calibration", default="files", choices=["files", "truth", "calibrate", "none"])
        if name == "agent":
            s.add_argument("--model", default=os.environ.get("AMP_MODEL", "claude-opus-5-5"))
            s.add_argument("--thinking", type=int, default=None, help="extended thinking budget (tokens)")
            s.add_argument("--workspace", help="AMP1+ memory folder")
            s.add_argument("--agent-cmd", help="drive the episode with a coding agent instead of the API, e.g. 'claude -p {prompt} --allowedTools Bash,Read,Write,Edit'")
            s.add_argument("--out", default="runs/episodes")
    v = sub.add_parser("view")
    v.add_argument("--hz", type=float, default=8.0)
    v.add_argument("--no-perceive", action="store_true", help="show the scene model as the agent last saw it, instead of looking again every 2 s")
    k = sub.add_parser("kernel")
    k.add_argument("--workdir", default=os.environ.get("AMP_WORKDIR", "workspace"))
    y = sub.add_parser("py")
    y.add_argument("code", nargs="?")
    y.add_argument("-f", "--file")
    y.add_argument("--timeout", type=float, default=600)
    y.add_argument("--workdir", default=os.environ.get("AMP_WORKDIR", "workspace"))
    sub.add_parser("bench", add_help=False)
    sub.add_parser("practice", add_help=False)
    args, rest = p.parse_known_args(argv)
    if args.cmd == "bench":
        sys.path.insert(0, str(ROOT))
        from bench.run_bench import main as bench_main

        return bench_main(rest)
    if args.cmd == "practice":
        sys.path.insert(0, str(ROOT))
        from bench.practice import main as practice_main

        return practice_main(rest)
    os.chdir(ROOT)
    {"doctor": cmd_doctor, "markers": cmd_markers, "calibrate": cmd_calibrate, "serve": cmd_serve, "kernel": cmd_kernel, "view": cmd_view, "py": cmd_py, "agent": cmd_agent}[args.cmd](args)


if __name__ == "__main__":
    main()
