"""The agent's persistent Python kernel (AMP1's `python` tool): a child process that keeps its
variables between cells, with `rh`, `ep`, `np`, `Image` and `show` preloaded. A cell that runs
past its timeout is interrupted (SIGINT), not killed, so the kernel's state survives.

`show(x, caption)` saves an image under images/ and attaches it to the cell's result."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CHILD = r'''
import io, json, os, sys, traceback, contextlib, signal, time
from pathlib import Path
# replies go on a private copy of stdout; anything printed below Python (C libraries) goes to the log instead
out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdout = sys.__stdout__ = os.fdopen(1, "w", buffering=1)
import numpy as np
from PIL import Image
sys.path.insert(0, os.environ["AMP_ROOT"])
from amp101 import rh
WORK = Path.cwd()
(WORK / "images").mkdir(exist_ok=True)
_shown = []
_n = [0]

def show(x, caption=None):
    if isinstance(x, (str, Path)):
        img = Image.open(WORK / x if not os.path.isabs(str(x)) else x)
    elif isinstance(x, Image.Image):
        img = x
    else:
        a = np.asarray(x)
        if a.dtype != np.uint8:
            a = np.clip(a * (255 if a.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        img = Image.fromarray(a)
    _n[0] += 1
    rel = f"images/{_n[0]:03d}_{int(time.time())}.jpg"
    img.convert("RGB").save(WORK / rel, quality=90)
    _shown.append({"path": rel, "caption": caption})
    print(f"[shown {rel}{': ' + caption if caption else ''}]")
    return rel

G = {"rh": rh, "np": np, "Image": Image, "show": show, "__name__": "__main__"}
if os.environ.get("AMP_CONNECT", "1") == "1":
    for _ in range(60):  # started together with `amp serve`, which takes about 15 s to come up
        try:
            G["ep"] = rh.connect()
            break
        except ConnectionRefusedError:
            time.sleep(1)
        except Exception as e:
            print(f"could not connect to the episode server: {e}", file=sys.stderr)
            break
signal.signal(signal.SIGINT, signal.default_int_handler)
for line in sys.stdin:
    msg = json.loads(line)
    _shown.clear()
    buf_o, buf_e = io.StringIO(), io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf_o), contextlib.redirect_stderr(buf_e):
            exec(compile(msg["code"], "<cell>", "exec"), G)
    except KeyboardInterrupt:
        err = "KeyboardInterrupt: the cell ran past its timeout and was interrupted"
    except BaseException:
        err = traceback.format_exc(limit=6)
    out.write(json.dumps({"stdout": buf_o.getvalue(), "stderr": buf_e.getvalue(), "error": err, "images": list(_shown)}) + "\n")
    out.flush()
'''

ROOT = Path(__file__).resolve().parents[1]


class Kernel:
    def __init__(self, workdir: Path, connect: bool = True, env: dict | None = None):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.env = {**os.environ, "AMP_ROOT": str(ROOT), "AMP_CONNECT": "1" if connect else "0", "PYTHONUNBUFFERED": "1", **(env or {})}
        self._start()

    def _start(self):
        # stderr to a file: a pipe nobody reads fills up and blocks the kernel
        self.log = open(self.workdir / "kernel.log", "a")
        self.p = subprocess.Popen([sys.executable, "-c", CHILD], cwd=self.workdir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, env=self.env)  # fmt: skip

    def _log_tail(self) -> str:
        try:
            self.log.flush()
            return (self.workdir / "kernel.log").read_text()[-4000:]
        except OSError:
            return ""

    def run(self, code: str, timeout_s: float = 600) -> dict:
        if self.p.poll() is not None:
            self._start()
        try:
            self.p.stdin.write(json.dumps({"code": code}) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            self._start()
            return {"stdout": "", "stderr": "", "error": "the kernel had died and was restarted: variables are gone, run your setup again", "images": []}
        import selectors

        sel = selectors.DefaultSelector()
        sel.register(self.p.stdout, selectors.EVENT_READ)
        t0 = time.time()
        interrupted = False
        while True:
            if sel.select(timeout=0.5):
                line = self.p.stdout.readline()
                if not line:
                    tail = self._log_tail()
                    self._start()
                    return {"stdout": "", "stderr": tail, "error": "the kernel died and was restarted: variables are gone, run your setup again", "images": []}
                return json.loads(line)
            if not interrupted and time.time() - t0 > timeout_s:
                self.p.send_signal(signal.SIGINT)
                interrupted = True
            elif interrupted and time.time() - t0 > timeout_s + 120:  # deaf to the interrupt (stuck below Python)
                self.p.kill()
                self.p.wait()
                self._start()
                return {"stdout": "", "stderr": "", "error": f"the cell ran past {timeout_s:.0f} s and did not stop when interrupted: the kernel was restarted, "
                        "variables are gone", "images": []}  # fmt: skip

    def close(self):
        try:
            self.p.kill()
            self.p.wait(5)
        except Exception:
            pass
        self.log.close()
