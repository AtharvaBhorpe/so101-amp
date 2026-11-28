"""One logged pick and place on a served episode (`amp serve` must be running):
    python scripts/rollout_pick_place.py --out runs/rollouts/NAME --colour pink --target-pixel 760,300 [--wrist-check]
Writes log.jsonl (every SDK call: arguments, reply, seconds), numbered pictures, and result.json."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from amp101 import rh

a = argparse.ArgumentParser()
a.add_argument("--out", required=True)
a.add_argument("--colour", default="pink")
a.add_argument("--target-pixel", default="760,300", help="where to put it: a pixel of the scene camera, read at table height")
a.add_argument("--wrist-check", action="store_true")
a = a.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
ep, t00, n_img = rh.connect(), time.time(), 0
logf = (out / "log.jsonl").open("w")


def slim(v):
    if isinstance(v, np.ndarray):
        return f"<array {v.shape}>"
    if isinstance(v, dict):
        return {k: slim(x) for k, x in v.items() if k not in ("q", "segments", "tcp_fk", "t")}
    if isinstance(v, (list, tuple)):
        return [slim(x) for x in v[:12]]
    return round(v, 4) if isinstance(v, float) else v


def call(name, *args, **kw):
    t0 = time.time()
    try:
        r = ep._call(name, *args, **kw)
        err = None
    except Exception as e:  # a refusal is a result too
        r, err = None, f"{type(e).__name__}: {e}"
    logf.write(json.dumps({"t": round(t0 - t00, 2), "call": name, "args": slim(list(args)), "kwargs": slim(kw), "seconds": round(time.time() - t0, 2),
                           "reply": slim(r), "error": err}, default=str) + "\n")  # fmt: skip
    logf.flush()
    if err:
        raise RuntimeError(err)
    return r


def picture(tag, cam="scene", **kw):
    global n_img
    n_img += 1
    f = out / f"{n_img:02d}_{tag}.jpg"
    cv2.imwrite(str(f), cv2.cvtColor(np.asarray(call("annotate", cam, **kw)), cv2.COLOR_RGB2BGR))
    return f.name


res = {"wrist_check": a.wrist_check, "started": time.strftime("%H:%M:%S")}
call("home")
objs = call("reperceive")
picture("before")
obj = next(o for o in objs if a.colour in o["label"] and o["state"] == "visible")
u, v = [float(x) for x in a.target_pixel.split(",")]
target = call("pick", "scene", u, v)["point"]
res.update(object=obj["id"], object_label=obj["label"], start_xy=obj["obb"]["center"][:2], start_yaw=obj["obb"]["yaw_deg"], target_xy=target[:2])
best = call("grasps", obj["id"])["best"]
pv = call("plan_pick", obj["id"], best)
look = {k: pv[k] for k in ("tcp_fk", "ok", "grasp")}
picture("look_before_pick", plan=look)
picture("look_before_pick_zoom", plan=look, zoom=True)
t0 = time.time()
pk = call("pick_verified", obj["id"], **({"wrist_check": True} if a.wrist_check else {}))
res.update(pick_ok=pk["ok"], pick_message=pk["message"], pick_attempts=pk["attempts"], pick_seconds=round(time.time() - t0, 1), wrist=pk.get("wrist_check"))
picture("after_pick_wrist", "wrist")
picture("after_pick")
if pk["ok"]:
    t0 = time.time()
    pl = call("place_verified", None, None, target)
    res.update(place_ok=pl["ok"], place_message=pl["message"], place_attempts=pl["attempts"], place_seconds=round(time.time() - t0, 1))
call("home")
objs = call("reperceive")
picture("after")
end = [o for o in objs if a.colour in o["label"] and o["state"] == "visible"]
if end:
    e = min(end, key=lambda o: np.hypot(*(np.array(o["obb"]["center"][:2]) - target[:2])))
    res.update(end_xy=e["obb"]["center"][:2], place_error_mm=round(float(np.hypot(*(np.array(e["obb"]["center"][:2]) - target[:2]))) * 1000, 1))
res.update(success=bool(res.get("pick_ok") and res.get("place_ok") and res.get("place_error_mm", 999) < 40), total_seconds=round(time.time() - t00, 1),
           robot_steps=call("observe")["step"])  # fmt: skip
(out / "result.json").write_text(json.dumps(slim(res), indent=1, default=str))
print(json.dumps(slim(res), indent=1, default=str))
