"""AMP1+: learning from practice into a workspace (the paper's memory M), gradient-free.

  amp practice run  --task pick_place --out runs/practice/pp [--batch 4 --budget 48 --model ...]
  amp practice eval --task pick_place --out runs/practice/pp --episodes 20   (frozen workspace vs none)

The protocol is AMP1+'s few-shot practice (ml-amp docs/practice.md):
  * a round runs `batch` episodes from one workspace version, on practice seeds (100+), never on
    evaluation seeds (200+);
  * after the round a debrief agent sees the binary results, every transcript and report so far,
    and every earlier version; it edits ./workspace and decides keep, change or stop;
  * practice stops at "stop" or after `budget` episodes; the workspace freezes and is evaluated
    against the same agent without it.

The only feedback is success 0/1 per episode, as in the paper. No weights change: AMP1+ does no RL
or GRPO; the "update" is the model rewriting its own notes and code library from the outcomes.
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amp101 import agent as agent_mod  # noqa: E402
from amp101 import runner  # noqa: E402
from amp101.kernel import Kernel  # noqa: E402
from amp101.tasks import TASKS  # noqa: E402

DONE_TOOL = {"name": "done", "description": "End the debrief and save the workspace.",
             "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}, "decision": {"type": "string", "enum": ["keep", "change", "stop"]}},
                              "required": ["summary", "decision"]}}  # fmt: skip


def _state(out: Path) -> dict:
    f = out / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"round": 0, "episodes": 0, "version": 0, "status": "practising"}


def _save_state(out: Path, st: dict):
    (out / "state.json").write_text(json.dumps(st, indent=1))


def _snapshot(out: Path, ws: Path, n: int) -> Path:
    v = out / "versions" / f"v{n}"
    if v.exists():
        shutil.rmtree(v)
    shutil.copytree(ws, v)
    return v


def debrief(out: Path, ws: Path, results: list[dict], llm, max_turns: int = 60, log=print) -> dict:
    """One debrief: a fresh kernel (no robot) in a folder holding workspace/ and history/."""
    d = out / "debriefs" / f"r{_state(out)['round']}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copytree(ws, d / "workspace")
    shutil.copytree(out / "history", d / "history")
    if (out / "versions").exists():
        shutil.copytree(out / "versions", d / "history" / "versions")
    (d / "tmp").mkdir()
    k = Kernel(d, connect=False)
    lines = [f"Results of the {len(results)} practice episodes of this round (1 = success): "] + [
        f"- {r['episode']}: {int(bool(r['success']))} (steps {r['steps']}, ended: {r['ended']}, own belief: {r.get('report_belief')})" for r in results]
    system = (ROOT / "agent" / "debrief.md").read_text()
    messages = [{"role": "user", "content": "\n".join(lines) + "\n\nThe transcripts are in history/. Edit ./workspace, then call done()."}]
    tools = [t for t in agent_mod.TOOLS if t["name"] in ("python", "view_image")] + [DONE_TOOL]
    decision = {"decision": "keep", "summary": "(no decision: turn limit)"}
    for turn in range(max_turns):
        content, _, _ = llm(system, messages, tools)
        messages.append({"role": "assistant", "content": content})
        uses = [c for c in content if c.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Use python to edit ./workspace, then call done(summary, decision)."})
            continue
        res, finished = [], False
        for tu in uses:
            if tu["name"] == "done":
                decision, finished = tu["input"], True
                res.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "saved"})
            elif tu["name"] == "python":
                o = k.run(tu["input"].get("code", ""), 300)
                txt = (("ERROR:\n" + o["error"] + "\n") if o.get("error") else "") + (o.get("stdout") or "")[-20000:]
                res.append({"type": "tool_result", "tool_use_id": tu["id"], "content": txt or "(no output)"})
            else:
                p = d / tu["input"].get("path", "")
                res.append({"type": "tool_result", "tool_use_id": tu["id"], "content": [agent_mod._image_block(p)] if p.is_file() else f"no file {p}"})
        messages.append({"role": "user", "content": res})
        if finished:
            break
    k.close()
    if decision.get("decision") in ("change", "stop"):
        size = sum(f.stat().st_size for f in (d / "workspace").rglob("*") if f.is_file())
        if size > 60_000:
            log(f"workspace is {size} bytes, over the 60 KB limit: trimming is the debrief's job; keeping the previous version")
        else:
            shutil.rmtree(ws)
            shutil.copytree(d / "workspace", ws)
    (d / "decision.json").write_text(json.dumps(decision, indent=1))
    return decision


def debrief_cli(out: Path, ws: Path, results: list[dict], agent_cmd: str | None, log=print) -> dict:
    """The debrief done by a coding agent in the debrief folder: it edits ./workspace and writes decision.json."""
    d = out / "debriefs" / f"r{_state(out)['round']}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copytree(ws, d / "workspace")
    shutil.copytree(out / "history", d / "history")
    if (out / "versions").exists():
        shutil.copytree(out / "versions", d / "history" / "versions")
    lines = [f"Results of the {len(results)} practice episodes of this round (1 = success):"] + [
        f"- {r['episode']}: {int(bool(r['success']))} (steps {r['steps']}, ended: {r['ended']}, own belief: {r.get('report_belief')})" for r in results]
    how = ("\n\nYou have no python/done tools here: use your own file and shell tools in this folder instead. Instead of done(), write "
           'decision.json: {"decision": "keep" | "change" | "stop", "summary": "..."}.\n\n')  # fmt: skip
    for f in ("AGENTS.md", "CLAUDE.md"):
        (d / f).write_text((ROOT / "agent" / "debrief.md").read_text() + how + "\n".join(lines))
    import os

    runner.run_cli_agent(agent_cmd or runner.DEFAULT_AGENT_CMD, "Read AGENTS.md in this folder and do the debrief it describes.", d, dict(os.environ), 1800, d / "agent.log")
    try:
        decision = json.loads((d / "decision.json").read_text())
    except (OSError, ValueError):
        decision = {"decision": "keep", "summary": "(no decision.json written)"}
    if decision.get("decision") in ("change", "stop"):
        size = sum(f.stat().st_size for f in (d / "workspace").rglob("*") if f.is_file())
        if size > 60_000:
            log(f"workspace is {size} bytes, over the 60 KB limit: keeping the previous version")
        else:
            shutil.rmtree(ws)
            shutil.copytree(d / "workspace", ws)
    return decision


def practice(task: str, out: Path, batch: int = 4, budget: int = 48, policy: str = "claude", model: str = "claude-opus-5-5", harness: str = "assistive",
             config: str = "config/sim.yaml", episode_llm_cells=None, debrief_llm=None, log=print, calibration: str | None = None, agent_cmd: str | None = None) -> dict:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    ws = out / "workspace"
    ws.mkdir(exist_ok=True)
    (out / "history").mkdir(exist_ok=True)
    st = _state(out)
    llm = None if policy == "cli" else (debrief_llm or agent_mod.anthropic_llm(model))
    while st["status"] == "practising" and st["episodes"] < budget:
        st["round"] += 1
        v = _snapshot(out, ws, st["version"])
        results = []
        for i in range(batch):
            seed = 100 + st["episodes"] + i
            _setup_prompt(config, task, seed)
            r = runner.run(config=config, task=task, seed=seed, harness=harness, policy=policy, model=model, out=str(out / "episodes"),
                           workspace=v, scripted_cells=episode_llm_cells, log=lambda *a: None, calibration=_calib(config, calibration), agent_cmd=agent_cmd)  # fmt: skip
            _judge(config, r)
            results.append(r)
            ep_dir = out / "episodes" / r["episode"]
            h = out / "history" / r["episode"]
            h.mkdir(parents=True, exist_ok=True)
            for f in ("transcript.jsonl", "report.json", "result.json"):
                if (ep_dir / f).exists():
                    shutil.copy(ep_dir / f, h / f)
            if (ep_dir / "work" / "images").exists():
                shutil.copytree(ep_dir / "work" / "images", h / "images", dirs_exist_ok=True)
            new = not (out / "history" / "outcomes.csv").exists()
            with open(out / "history" / "outcomes.csv", "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["episode", "round", "workspace_version", "seed", "success", "steps"])
                w.writerow([r["episode"], st["round"], f"v{st['version']}", seed, int(bool(r["success"])), r["steps"]])
            log(f"round {st['round']} episode {i + 1}/{batch} seed {seed}: {'OK' if r['success'] else 'FAIL'}")
        st["episodes"] += batch
        dec = debrief_cli(out, ws, results, agent_cmd, log=log) if policy == "cli" else debrief(out, ws, results, llm, log=log)
        log(f"debrief round {st['round']}: {dec.get('decision')}: {dec.get('summary', '')[:200]}")
        if dec.get("decision") == "change":
            st["version"] += 1
        if dec.get("decision") == "stop":
            st["status"] = "frozen"
        _save_state(out, st)
    st["status"] = "frozen"
    _snapshot(out, ws, st["version"])
    _save_state(out, st)
    return st


def evaluate(task: str, out: Path, episodes: int = 20, policy="claude", model="claude-opus-5-5", harness="assistive", config="config/sim.yaml", log=print,
             calibration: str | None = None, agent_cmd: str | None = None) -> dict:  # fmt: skip
    """The frozen workspace against no workspace, on evaluation seeds (200+), paired by seed."""
    rows = {"with": [], "without": []}
    for i in range(episodes):
        for arm, wsp in (("with", out / "workspace"), ("without", None)):
            _setup_prompt(config, task, 200 + i)
            r = runner.run(config=config, task=task, seed=200 + i, harness=harness, policy=policy, model=model, out=str(out / "eval"), workspace=wsp,
                           log=lambda *a: None, calibration=_calib(config, calibration), agent_cmd=agent_cmd)  # fmt: skip
            _judge(config, r)
            rows[arm].append(r)
            log(f"eval seed {200 + i} {arm}: {'OK' if r['success'] else 'FAIL'}")
    s = {arm: {"rate": sum(bool(r["success"]) for r in rs) / len(rs), "n": len(rs),
               "calls_mean": sum(r["calls"] for r in rs) / len(rs), "turns_mean": sum(r["turns"] for r in rs) / len(rs)} for arm, rs in rows.items()}  # fmt: skip
    diff = [int(bool(a["success"])) - int(bool(b["success"])) for a, b in zip(rows["with"], rows["without"])]
    s["paired_difference"] = sum(diff) / len(diff)
    (out / "eval_summary.json").write_text(json.dumps(s, indent=1))
    return s


def _real(config) -> bool:
    from amp101.session import load_config

    return load_config(config)["robot"]["kind"] != "sim"


def _calib(config, calibration):
    return calibration or ("files" if _real(config) else "truth")


def _setup_prompt(config, task, seed):
    if _real(config):
        input(f"[{task} seed {seed}] set the table up for: {TASKS[task].instruction!r} (arm at home), then press enter ")


def _judge(config, r):
    """On the real arm the reward is a person's y/n (AMP1+'s binary success)."""
    if _real(config):
        r["success"] = input(f"[{r['episode']}] did it succeed? (y/n) ").strip().lower().startswith("y")


def main(argv=None):
    p = argparse.ArgumentParser(prog="amp practice", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "eval"])
    p.add_argument("--task", default="pick_place")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--budget", type=int, default=48)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--harness", default="assistive")
    p.add_argument("--config", default="config/sim.yaml")
    p.add_argument("--calibration", choices=["truth", "calibrate", "files"], help="default: truth in the simulator, files on the real arm")
    p.add_argument("--policy", default="claude", choices=["claude", "cli"], help="cli: a coding agent (--agent-cmd), no API key")
    p.add_argument("--agent-cmd")
    a = p.parse_args(argv)
    if a.what == "run":
        print(practice(a.task, Path(a.out), a.batch, a.budget, policy=a.policy, agent_cmd=a.agent_cmd, model=a.model, harness=a.harness, config=a.config, calibration=a.calibration))
    else:
        print(json.dumps(evaluate(a.task, Path(a.out), a.episodes, policy=a.policy, agent_cmd=a.agent_cmd, model=a.model, harness=a.harness, config=a.config, calibration=a.calibration), indent=1))


if __name__ == "__main__":
    main()
