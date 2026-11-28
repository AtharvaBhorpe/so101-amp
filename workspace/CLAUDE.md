# Driving the SO-101 from Claude Code

You control a real (or simulated) SO-101 arm through a persistent Python kernel. This is the
AMP1 harness (agent/prompt.md has the full rules; agent/reference_basic.md and
agent/reference_assistive.md are the SDK reference: read them before acting).

## How to run code

Every action is a Python cell sent to the kernel, which keeps its variables between cells:

```bash
amp py 'objs = ep.objects(); [print(o.id, o.label, o.centroid.round(3), o.state) for o in objs]'
amp py 'show(ep.annotate("scene"), "ids"); show(ep.rgb("wrist"), "wrist")'
amp py -f scratch/plan.py
```

On this machine `amp` on PATH is a different program: write `../.venv/bin/amp py ...` from
`workspace/`, with no `cd` in front (`.claude/settings.json` runs exactly that command outside the
sandbox, since the kernel is on 127.0.0.1; a `cd` keeps it sandboxed and it fails).

Known routines live in `scratch/` (e.g. `scratch/cup_place.py` for the black cup); read their
docstring and run them with one `amp py` call instead of stepping by hand.

`show(...)` saves an image and prints `[image: /abs/path.jpg]`: open it with the Read tool to see
it. Look at the cameras before every motion and after it.

Preloaded in the kernel: `rh` (the SDK), `ep` (the episode), `np`, `Image`, `show`.

## The rules that matter most

- Read `ep.observe()["embodiment"]` first. Base frame: +x away from the robot, +y left, +z up.
- Look first, act, look again. A motion is final.
- Perception is RGB only: check every object box against the image (`ep.annotate("scene")`);
  fix wrong ones with `ep.segment`, `ep.define_object`, `ep.forget_object` instead of planning
  around them.
- Preview, `check_batch`, and draw the plan (`ep.annotate("scene", plan=pv, poses=[...])`) before
  `execute`. With the assistive harness prefer `ep.pick_verified` / `ep.place_verified`.
- If boxes stop matching the image: `ep.check_calibration()`, and `ep.relocalize_camera()` if the
  tripod moved.
- When done, verify from fresh images of both cameras, then `amp py 'ep.finish("done")'`.
- Write lessons worth keeping to `workspace/notes.md` (that is your memory between episodes).

## Starting a session (a person does this)

```bash
amp serve --config config/robot.yaml --instruction "put the red cube on the plate" &   # the episode
amp kernel --workdir workspace &                                                        # the kernel
cd workspace && claude
```

A new episode (`amp serve` started again) needs a new connection in the kernel: `amp py 'ep = rh.connect()'`.
