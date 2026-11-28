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

`show(...)` saves an image and prints `[image: /abs/path.jpg]`: open it with the Read tool to see
it. Look at the cameras before every motion and after it.

Preloaded in the kernel: `rh` (the SDK), `ep` (the episode), `np`, `Image`, `show`.

## The rules that matter most

- Read `ep.observe()["embodiment"]` first. Base frame: +x away from the robot, +y left, +z up.
- Look first, act, look again. A motion is final.
- Perception is colour plus, on the real top camera, stereo depth (anything standing 15 mm or more
  above the table becomes an object, whatever its colour). Check every object box against the
  image (`ep.annotate("scene")`); fix wrong ones with `ep.segment` (SAM3 on the real setup),
  `ep.define_object`, `ep.forget_object` instead of planning around them. Hands and things at
  the edge of the view show up as objects too.
- **Look before you move.** Plan, then `show(ep.annotate("scene", plan=pv))` and
  `show(ep.annotate("scene", plan=pv, zoom=True))`: the object's box must sit on the real object,
  the "grasp" pads on either side of it, the "now" pads on the real jaws, and no hand in reach.
  Only then run it. With the assistive harness prefer `ep.pick_verified` / `ep.place_verified`.
- From the rest pose the planner refuses (the arm lies folded on itself): `ep.home()` first.
- If boxes stop matching the image: `ep.check_calibration()`, and `ep.relocalize_camera()` if the
  tripod moved.
- When done, verify from fresh images of both cameras, then `amp py 'ep.finish("done")'`.
- Write lessons worth keeping to `workspace/notes.md` (that is your memory between episodes).

## Starting a session (a person does this)

```bash
amp serve --config config/robot.yaml --instruction "put the red cube on the plate" &   # the episode
amp kernel --workdir workspace &                                                        # the kernel
amp view &                                                                              # optional: the Rerun viewer
cd workspace && claude
```

A new episode (`amp serve` started again) needs a new connection in the kernel: `amp py 'ep = rh.connect()'`.
