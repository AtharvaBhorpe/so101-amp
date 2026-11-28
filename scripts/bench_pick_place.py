"""Repeat the logged pick and place N times, alternating between two targets, and summarise:
    python scripts/bench_pick_place.py --out runs/bench/NAME --n 8 --targets 820,330 460,250 [--wrist-check]
`amp serve` must be running. Writes one rollout folder per trial and summary.md."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

a = argparse.ArgumentParser()
a.add_argument("--out", required=True)
a.add_argument("--n", type=int, default=8)
a.add_argument("--colour", default="pink")
a.add_argument("--targets", nargs="+", default=["820,330", "460,250"])
a.add_argument("--wrist-check", action="store_true")
a = a.parse_args()
out, rows = Path(a.out), []
for i in range(a.n):
    d = out / f"trial_{i + 1:02d}"
    cmd = [sys.executable, str(Path(__file__).with_name("rollout_pick_place.py")), "--out", str(d), "--colour", a.colour, "--target-pixel", a.targets[i % len(a.targets)]]
    r = subprocess.run(cmd + (["--wrist-check"] if a.wrist_check else []), capture_output=True, text=True)
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {"success": False, "error": (r.stderr or r.stdout)[-300:]}
    rows.append(res)
    print(f"trial {i + 1}: success={res.get('success')} pick={res.get('pick_ok')} place={res.get('place_ok')} error_mm={res.get('place_error_mm')} s={res.get('total_seconds')} {res.get('error', '')}", flush=True)
ok = [r for r in rows if r.get("success")]
err = np.array([r["place_error_mm"] for r in rows if r.get("place_error_mm") is not None])
first = sum(1 for r in rows if r.get("pick_ok") and sum(1 for x in r.get("pick_attempts", []) if x["stage"] == "lift_test") == 1)
lines = [f"# Pick and place on the real arm: {len(ok)}/{len(rows)} succeeded", "",
         f"- object: {a.colour} cube, alternating targets (scene-camera pixels): {', '.join(a.targets)}; wrist check: {'on' if a.wrist_check else 'off'}",
         f"- picked on the first grasp: {first}/{len(rows)}",
         f"- place error: median {np.median(err):.1f} mm, worst {err.max():.1f} mm ({len(err)} measured)" if len(err) else "- place error: not measured",
         f"- time per trial: median {np.median([r['total_seconds'] for r in rows if 'total_seconds' in r]):.0f} s", "",
         "| trial | success | pick | place | place error (mm) | seconds | note |", "|---|---|---|---|---|---|---|"]  # fmt: skip
lines += [f"| {i + 1} | {r.get('success')} | {r.get('pick_ok')} | {r.get('place_ok')} | {r.get('place_error_mm', '')} | {r.get('total_seconds', '')} | {r.get('pick_message', r.get('error', ''))} {r.get('place_message', '')} |" for i, r in enumerate(rows)]
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:6]))
