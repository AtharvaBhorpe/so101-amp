"""Benchmark and ablations: tasks x variants x seeds, scored on the simulator's ground truth (or by
the operator on the real arm), summarised with Wilson 95% intervals.

  amp bench --tasks pick_place,distractors,recover --variants assistive,basic --episodes 10 --policy claude
  amp bench --variants assistive,assistive+nomap,basic,basic+no_perception --policy scripted
  amp bench --config config/robot.yaml --tasks pick_place --episodes 5   # real arm: you judge each episode

A variant is a harness (basic | assistive) plus overlays joined by "+":
  no_perception   no objects (the agent works from images and the robot state only)
  no_calibration  no camera poses (no annotate, no pick(), no 3D from pixels)
  wrist_only / scene_only   one camera
  nomap           no table correction map (the calibration's step 4 switched off)
and a calibration source with --calibration: truth (the simulator's), calibrate (run the full
calibration at the start of each episode, as on the real setup), files.

Outputs in --out: results.jsonl (one line per episode), summary.json and summary.md.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amp101 import runner  # noqa: E402
from amp101.tasks import TASKS  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def parse_variant(v: str) -> tuple[str, list[str]]:
    parts = v.split("+")
    return parts[0], parts[1:]


def summarise(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        key = (r["variant"], r["task"])
        out.setdefault(key, []).append(r)
    table = []
    for (variant, task), rs in sorted(out.items()):
        scored = [r for r in rs if r["success"] is not None]
        k, n = sum(bool(r["success"]) for r in scored), len(scored)
        lo, hi = wilson(k, n)
        ok = [r for r in scored if r["success"]]
        table.append({"variant": variant, "task": task, "n": n, "success": k, "rate": round(k / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)],
                      "motion_s_mean_success": round(sum(r["sim_motion_s"] for r in ok) / len(ok), 1) if ok else None,
                      "turns_mean": round(sum(r["turns"] for r in rs) / len(rs), 1), "sdk_calls_mean": round(sum(r["calls"] for r in rs) / len(rs), 1),
                      "tokens_mean": round(sum(r["usage"].get("input_tokens", 0) + r["usage"].get("output_tokens", 0) for r in rs) / len(rs)),
                      "wall_s_mean": round(sum(r["wall_s"] for r in rs) / len(rs), 1),
                      "belief_matches": sum((r.get("report_belief") == "success") == bool(r["success"]) for r in scored)})  # fmt: skip
    by_variant = {}
    for v in sorted({r["variant"] for r in rows}):
        scored = [r for r in rows if r["variant"] == v and r["success"] is not None]
        k, n = sum(bool(r["success"]) for r in scored), len(scored)
        by_variant[v] = {"n": n, "success": k, "rate": round(k / n, 3) if n else None, "ci95": [round(x, 3) for x in wilson(k, n)]}
    return {"by_variant": by_variant, "by_task": table}


def markdown(summary: dict) -> str:
    lines = ["| variant | n | success | 95% CI |", "|---|---|---|---|"]
    for v, s in summary["by_variant"].items():
        lines.append(f"| {v} | {s['n']} | {s['rate']} | {s['ci95'][0]}–{s['ci95'][1]} |")
    lines += ["", "| variant | task | n | success | 95% CI | motion s (successes) | turns | SDK calls | tokens | wall s | belief right |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for t in summary["by_task"]:
        lines.append(f"| {t['variant']} | {t['task']} | {t['n']} | {t['rate']} | {t['ci95'][0]}–{t['ci95'][1]} | {t['motion_s_mean_success']} | {t['turns_mean']} | "
                     f"{t['sdk_calls_mean']} | {t['tokens_mean']} | {t['wall_s_mean']} | {t['belief_matches']}/{t['n']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="amp bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config/sim.yaml")
    p.add_argument("--tasks", default="pick_place,distractors,stack,recover")
    p.add_argument("--variants", default="assistive,basic")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=200, help="evaluation seeds start here (practice uses 100+)")
    p.add_argument("--policy", default="scripted", choices=["scripted", "claude", "cli"], help="cli: a coding agent (--agent-cmd), no API key")
    p.add_argument("--agent-cmd", help=f"for --policy cli; default: {runner.DEFAULT_AGENT_CMD!r}")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--thinking", type=int, default=None)
    p.add_argument("--calibration", default=None, choices=["truth", "calibrate", "files"], help="default: truth in the simulator, files on the real arm")
    p.add_argument("--workspace", help="AMP1+ memory folder given to every episode")
    p.add_argument("--out", default=f"runs/bench/{time.strftime('%Y%m%d_%H%M%S')}")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from amp101.session import load_config

    real = load_config(a.config)["robot"]["kind"] != "sim"
    a.calibration = a.calibration or ("files" if real else "truth")
    rows = []
    res_file = out / "results.jsonl"
    if res_file.exists():
        rows = [json.loads(l) for l in res_file.read_text().splitlines() if l.strip()]
    done = {(r["variant"], r["task"], r["seed"]) for r in rows}
    for variant in a.variants.split(","):
        harness, overlays = parse_variant(variant)
        for task in a.tasks.split(","):
            if task not in TASKS:
                raise SystemExit(f"unknown task {task}; have {list(TASKS)}")
            for i in range(a.episodes):
                seed = a.first_seed + i
                if (variant, task, seed) in done:
                    continue
                if real:
                    input(f"[{variant} {task} seed {seed}] set the table up for: {TASKS[task].instruction!r} (arm at home), then press enter ")
                t0 = time.time()
                r = runner.run(config=a.config, task=task, seed=seed, harness=harness, overlays=overlays, calibration=a.calibration, policy=a.policy,
                               model=a.model, out=str(out / "episodes"), workspace=Path(a.workspace) if a.workspace else None,
                               thinking_budget=a.thinking, log=lambda *x: None, agent_cmd=a.agent_cmd)  # fmt: skip
                if real:
                    ans = input(f"[{variant} {task} seed {seed}] did it succeed? (y/n) ").strip().lower()
                    r["success"] = ans.startswith("y")
                r["variant"] = variant
                rows.append(r)
                with open(res_file, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{variant:28s} {task:12s} seed {seed}: {'OK ' if r['success'] else 'FAIL'} steps {r['steps']:5d} turns {r['turns']:3d} "
                      f"({time.time() - t0:.0f} s){'  disturbed' if r.get('disturbance') else ''}", flush=True)  # fmt: skip
    s = summarise(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(markdown(s))
    print(markdown(s))
    return s


if __name__ == "__main__":
    main()
