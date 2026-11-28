"""The agent loop (AMP1's): one episode as a tool-use conversation between a model and the robot.
Four tools: python (the persistent kernel), view_image, finish_episode, submit_report. Talks to
the Anthropic Messages API over plain HTTPS (no SDK needed); any other provider plugs in as an
`llm(system, messages, tools) -> content blocks` function.

Old images are replaced by their paths once more than `max_images` are in the conversation
(AMP1 does the same to stay inside context limits)."""

import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

TOOLS = [
    {"name": "python", "description": "Run Python in your persistent kernel (variables survive between calls). Preloaded: rh (the robot SDK), ep (your episode), np, Image, show(x, caption). Returns stdout, stderr, the traceback if any, and the images you show()ed.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "timeout_s": {"type": "number", "default": 600}}, "required": ["code"]}},
    {"name": "view_image", "description": "Attach an image file from your working directory again (e.g. one saved earlier under images/).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "finish_episode", "description": "End the episode now, scored as it stands. Only after you have verified the task is done from fresh images, or when it has become impossible.",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}},
    {"name": "submit_report", "description": "Your required last action once the episode is over.",
     "input_schema": {"type": "object", "properties": {
         "outcome_belief": {"type": "string", "enum": ["success", "failure", "unsure"]}, "interpretation": {"type": "string"}, "plan": {"type": "string"},
         "steps": {"type": "array", "items": {"type": "object", "properties": {"what": {"type": "string"}, "why": {"type": "string"}, "result": {"type": "string"}}}},
         "key_images": {"type": "array", "items": {"type": "object", "properties": {"path": {"type": "string"}, "caption": {"type": "string"}}}},
         "diagnosis": {"type": "string"}, "lessons": {"type": "string"}}, "required": ["outcome_belief", "interpretation", "plan", "steps", "lessons"]}},
]  # fmt: skip


def system_prompt(harness: str = "basic", workspace_note: str | None = None, overlays=()) -> str:
    a = ROOT / "agent"
    parts = [(a / "prompt.md").read_text(), (a / "reference_basic.md").read_text()]
    if harness == "assistive":
        parts.append((a / "reference_assistive.md").read_text())
    for o in overlays:
        f = a / "overlays" / f"{o}.md"
        if f.exists():
            parts.append(f.read_text())
    if workspace_note:
        parts.append(workspace_note)
    return "\n\n".join(parts)


def anthropic_llm(model: str, max_tokens: int = 16000, thinking_budget: int | None = None, api_key: str | None = None):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("set ANTHROPIC_API_KEY")

    def call(system, messages, tools):
        body = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages, "tools": tools}
        if thinking_budget:
            body["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                     headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})  # fmt: skip
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    reply = json.loads(r.read())
                return reply["content"], reply.get("usage", {}), reply.get("stop_reason")
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                    time.sleep(2**attempt * 3)
                    continue
                raise RuntimeError(f"API error {e.code}: {e.read()[:500]}") from e
        raise RuntimeError("API kept failing")

    return call


def _image_block(path: Path, max_side: int = 1280) -> dict:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}


def _elide_images(messages, keep: int, paths: dict | None = None):
    """Replace all but the newest `keep` images by a pointer to their file (paths: id(block) -> file)."""
    paths = paths or {}
    seen = 0
    for m in reversed(messages):
        if not isinstance(m["content"], list):
            continue
        for blk in m["content"]:
            items = blk.get("content") if blk.get("type") == "tool_result" and isinstance(blk.get("content"), list) else None
            for lst in [items] if items else []:
                for i, c in enumerate(lst):
                    if c.get("type") == "image":
                        seen += 1
                        if seen > keep:
                            p = paths.get(id(c))
                            lst[i] = {"type": "text", "text": f"[older image elided: view_image('{p}') shows it again]" if p else "[older image elided]"}


def run_episode(ep, kernel, llm, system: str, outdir: Path, max_turns: int = 200, max_images: int = 24, log=print) -> dict:
    """Drive one episode to its end and the report. `ep` is the server-side Episode (for budget and
    ending), `kernel` the agent's Kernel. Returns {"report", "turns", "usage", "ended"}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    transcript = open(outdir / "transcript.jsonl", "a")
    messages = [{"role": "user", "content": f"Instruction: {ep.instruction}\n\nThe episode is ready. Begin."}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    report, over_told, t0 = None, False, time.time()
    img_paths = {}  # id(image block sent to the model) -> its file, for elision notes
    turns = 0
    for turns in range(1, max_turns + 1):
        content, u, stop = llm(system, messages, TOOLS)
        for k in usage:
            usage[k] += u.get(k, 0)
        messages.append({"role": "assistant", "content": content})
        transcript.write(json.dumps({"turn": turns, "role": "assistant", "content": [c for c in content if c.get("type") != "thinking"]}) + "\n")
        for c in content:
            if c.get("type") == "text" and c["text"].strip():
                log(f"[{turns}] {c['text'][:300]}")
        uses = [c for c in content if c.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Use your tools: python to act, finish_episode when done, submit_report once the episode is over."})
            continue
        results = []
        for tu in uses:
            name, inp = tu["name"], tu.get("input", {})
            blocks = []
            if name == "python":
                if ep.over and not over_told:
                    out = {"stdout": "", "stderr": "", "error": "EpisodeOver: the episode is over; write your report with submit_report", "images": []}
                else:
                    out = kernel.run(inp.get("code", ""), float(inp.get("timeout_s", 600)))
                text = ""
                if out.get("error"):
                    text += f"ERROR:\n{out['error'][-6000:]}\n"
                text += (out.get("stdout") or "")[-20000:]
                if out.get("stderr"):
                    text += "\n[stderr]\n" + out["stderr"][-4000:]
                blocks.append({"type": "text", "text": text or "(no output)"})
                for im in out.get("images", [])[:6]:
                    b = _image_block(kernel.workdir / im["path"])
                    b["_path"] = im["path"]
                    blocks.append(b)
                log(f"[{turns}] python: {inp.get('code', '')[:120]!r} -> {(out.get('error') or out.get('stdout') or '')[:160]!r}")
            elif name == "view_image":
                p = kernel.workdir / inp.get("path", "")
                blocks = [{**_image_block(p), "_path": inp.get("path", "")}] if p.is_file() else [{"type": "text", "text": f"no file {p}"}]
            elif name == "finish_episode":
                if not ep.over:
                    ep.finish(inp.get("reason", ""))
                blocks.append({"type": "text", "text": "The episode is over. Now call submit_report."})
            elif name == "submit_report":
                report = inp
                blocks.append({"type": "text", "text": "Report received. Thank you."})
            b = ep.budget()
            blocks.append({"type": "text", "text": f"[step {b['step']} of {b['max_steps']}, {b['steps_left']} left; wall {b['wall_left_min']} min left]"})
            results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": blocks})
        transcript.write(json.dumps({"turn": turns, "role": "tool", "content": [
            {"name": tu["name"], "input": tu.get("input"), "output": [b.get("text") if b.get("type") == "text" else f"[image {b.get('_path', '')}]" for b in r["content"]]}
            for tu, r in zip(uses, results)]}) + "\n")  # fmt: skip
        clean = []
        for r in results:
            blocks = []
            for b in r["content"]:
                nb = {k: v for k, v in b.items() if k != "_path"}
                if b.get("_path"):
                    img_paths[id(nb)] = b["_path"]
                blocks.append(nb)
            clean.append({**r, "content": blocks})
        messages.append({"role": "user", "content": clean})
        if report is not None:
            break
        if ep.over and not over_told:
            over_told = True
            messages[-1]["content"].append({"type": "text", "text": f"The episode is over ({ep.end_reason}). Write your report now with submit_report."})
        _elide_images(messages, max_images, img_paths)
    transcript.close()
    (outdir / "report.json").write_text(json.dumps(report, indent=1))
    return {"report": report, "turns": turns, "usage": usage, "ended": ep.end_reason, "wall_s": round(time.time() - t0, 1)}


def scripted_llm(cells: list[str]):
    """A stand-in model that runs fixed python cells, then finishes and reports: tests the loop
    and gives the scripted baseline of the benchmark the same plumbing as the real agent."""
    state = {"i": 0}

    def call(system, messages, tools):
        i = state["i"]
        state["i"] += 1
        if i < len(cells):
            return [{"type": "tool_use", "id": f"t{i}", "name": "python", "input": {"code": cells[i]}}], {}, "tool_use"
        if i == len(cells):
            return [{"type": "tool_use", "id": f"t{i}", "name": "finish_episode", "input": {"reason": "script done"}}], {}, "tool_use"
        return [{"type": "tool_use", "id": f"t{i}", "name": "submit_report", "input": {"outcome_belief": "unsure", "interpretation": "scripted", "plan": "scripted", "steps": [], "lessons": ""}}], {}, "tool_use"

    return call
