# so101-amp: an agentic manipulation policy for the SO-101

A coding agent drives a LeRobot SO-101 arm by writing Python against a robot SDK. It looks at the
cameras before and after every motion, fixes what perception gets wrong, previews every plan drawn
on the real camera picture, and recovers when things go wrong. The design follows Apple's **AMP1**
(*On Agentic Manipulation Policies*, arXiv:2611.09892,
[code](https://github.com/apple-aiml-research/ml-amp)), scaled to a 5-joint hobby arm with a
parallel gripper, a top-down RGB-D camera and a wrist camera.

It was built at the Physical AI Hackathon (28 Nov 2026) and runs both in a bundled simulator and
on a real arm.

![An agent at work: the Rerun viewer on the left, the agent's chat on the right (16x speed)](docs/images/session_preview.gif)

**Video:** a 24-minute session of an agent moving a black cup that perception cannot see and then
stacking two cubes, with the Rerun viewer alongside. The
[release page](https://github.com/AtharvaBhorpe/so101-amp/releases/tag/hackathon-2026-11-28) has
the full recording and a 90-second version at 16x speed.

## Results on the real arm

| what | result | where |
|---|---|---|
| Scripted pick and place, 8 trials alternating between two targets | **8/8**, every pick on the first grasp, place error median 3.5 mm (worst 6.3 mm), 65 s per trial | [`runs/bench/pick_place_8/summary.md`](runs/bench/pick_place_8/summary.md) |
| Agent-driven: "pink cube on the black foam, then the blue cube on the bottom paper" | both done on the first try; the agent added the foam and the paper to the scene model itself | [`runs/demo_final/report.md`](runs/demo_final/report.md) |
| Agent-driven: two objects onto a small foam mat | one failed place (the jaws opened into a neighbour), then recovery from the picture; led to three harness fixes | [`runs/demo_two_cubes/report.md`](runs/demo_two_cubes/report.md) |
| Agent-driven: one cube onto the cardboard | done, 2.7 mm from the chosen spot; the agent waited for a hand to leave and survived a camera dropout | [`runs/demo_agent/report.md`](runs/demo_agent/report.md) |
| Agent-driven: a black cup and a two-cube stack (the video) | the agent measured the cup by hand from the pictures and wrote what it learned to `workspace/notes.md` | release page |
| Single logged rollouts, with and without the wrist check | all succeeded; every SDK call logged | [`runs/rollouts/`](runs/rollouts/) |
| Scene calibration | 2.4 px fit, 1.6 px on an independent check, repeatable to 1.5 mm | [docs/calibration.md](docs/calibration.md) |

Every demo was driven by a coding agent through the same `amp py` cells a person would use. The
reports list each step with the pictures the agent looked at.

![Pink cube on the black foam, mint block on the bottom paper: the end of the final demo](docs/images/final_state.jpg)

## How it works

```mermaid
flowchart LR
  A[coding agent<br/>Claude Code, Gemini, Codex, ...] -->|amp py cells| K[persistent kernel<br/>rh, ep, np, show]
  K -->|local RPC| E[episode server<br/>amp serve]
  E --> P[perception<br/>colour + stereo depth,<br/>SAM3 masks]
  E --> MO[motion<br/>timed TCP waypoints, IK,<br/>collision checks]
  E --> AS[assistive calls<br/>grasps, places,<br/>pick/place_verified]
  E --> C[calibration<br/>scene, depth, wrist]
  E --> R[robot<br/>LeRobot SO-101 or simulator]
  E -.->|polled| V[amp view<br/>Rerun viewer]
  W[(workspace/<br/>agent's notes)] -.-> A
```

- **The agent's loop.** Look (`ep.reperceive()`, `show(ep.annotate("scene"))`), plan
  (`ep.grasps`, `ep.plan_pick`, `ep.places`, `ep.plan_place`), **look before moving** (the plan
  drawn on a fresh camera picture), act (`ep.run`, `ep.pick_verified`, `ep.place_verified`), look
  again. The full rules are in [`agent/prompt.md`](agent/prompt.md) and
  [`workspace/AGENTS.md`](workspace/AGENTS.md).
- **The scene model is the agent's to correct.** Perception finds coloured objects by colour and
  anything 15 mm or taller by depth. Black, flat or oddly shaped things (a foam mat, a sheet of
  paper) are added by the agent with `ep.segment(cam, u, v)` (a SAM3 mask from one pixel) and
  `ep.define_object(...)`. Objects the agent adds are followed when they get pushed.
- **Look before you move.** `ep.annotate("scene", plan=pv)` draws the path, the jaws at "hover"
  and "grasp", and the jaws where the model thinks they are "now". `zoom=True` gives a 3x
  close-up. If the box is not on the object, a pad lands on it, or "now" is not on the real jaws,
  the agent fixes the model before anything moves.

| look before pick (close-up) | look before place | a plan refused (drawn red) |
|---|---|---|
| ![](docs/images/look_before_pick.jpg) | ![](docs/images/look_before_place.jpg) | ![](docs/images/refused_plan.jpg) |

## Hardware

| part | what was used | notes |
|---|---|---|
| arm | SO-101 follower on `/dev/ttyACM0` | motor calibration from [so_arm101_pgripper](https://github.com/AtharvaBhorpe/so_arm101_pgripper) |
| gripper | NormaCore pgripper, parallel jaws, 51 mm opening | tool point 104 mm out |
| wrist camera | Innomaker U20CAM-720P on the gripper, 1280x720 | intrinsics from the same repo; mount calibrated with AprilTags |
| top camera | Luxonis OAK-D Lite, 61.5 cm above the table, looking straight down | colour undistorted on the device, stereo depth aligned to it |
| GPU | RTX 5060 laptop, 8 GB | SAM3 (about 1 GB, 0.33 s per mask) |
| targets | plain 10x7 checkerboard (25 mm squares), AprilTag 25h9 tags 19.1 mm | nothing needs printing if you have these |

The simulator needs none of this.

## Install

Python 3.12 (LeRobot does not support newer).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[real,test]"     # LeRobot, depthai, Rerun, transformers; ".[test]" alone for the simulator
pytest -q tests                      # 13 tests, about 40 s, all simulated
```

For the real arm:

1. **Motor calibration.** Use the arm's existing LeRobot calibration. For this arm, copy
   `so_arm101_pgripper/config/hardware/so_arm101_pgripper_follower.json` to
   `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json`.
2. **SAM3.** Log in to Hugging Face with access to `facebook/sam3` (`hf auth login`). The weights
   download on first use. Without it, `ep.segment` falls back to colour flood-fill.
3. **Config.** Check `config/robot.yaml`: serial port, camera device, gripper, joint limits.
4. **Calibrate.** Follow [docs/calibration.md](docs/calibration.md): scene, depth and wrist.
5. **Check.** Run `amp doctor`. It switches torque on while it checks, so the arm holds its pose.

## Running it with a coding agent

Three processes, then any agent that can run shell commands and open image files:

```bash
cd so101-amp && source .venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2   # otherwise the server uses about 13 cores

amp serve --config config/robot.yaml --instruction "Pick the pink cube and place it on the black foam." &
amp view &                       # optional: the Rerun viewer
amp kernel --workdir workspace & # the agent's Python kernel; view and kernel wait for the server

cd workspace
claude          # or: gemini, codex, ... started from this shell (it needs the venv's `amp` on PATH)
```

The workspace holds the guide under the names agents look for: `AGENTS.md`, plus `CLAUDE.md` and
`GEMINI.md`. If your agent does not read it by itself, start with: *"Read AGENTS.md and the two
SDK references it names, then do the task in `ep.observe()["instruction"]`."*

The agent acts with shell commands like these:

```bash
amp py 'objs = ep.reperceive(); [print(o.id, o.label, o.centroid.round(3), o.state) for o in objs]'
amp py 'show(ep.annotate("scene"), "look")'    # prints the picture's path: the agent must open it
amp py -f scratch/plan.py
```

- **Permissions.** The agent needs to run shell commands and read images without asking each time.
- **New task.** Stop `amp serve` with Ctrl-C (it parks the arm and switches torque off), start it
  with the new instruction, then run `amp py 'ep = rh.connect()'` once.
- **`amp` name clash.** If another program called `amp` is on your PATH, call `.venv/bin/amp`
  explicitly.
- **Memory.** `workspace/notes.md` is the agent's memory between episodes (AMP1+). The one in
  this repository was written by agents during the hackathon.

**Unattended runs** (one episode, a benchmark, or AMP1+ practice) take the agent's
non-interactive command, with `{prompt}` replaced by the task:

```bash
amp agent    --agent-cmd 'claude -p {prompt} --allowedTools Bash,Read,Write,Edit' --task pick_place --config config/sim.yaml --calibration truth
amp bench    --policy cli --agent-cmd '...' --tasks pick_place,recover --variants assistive,basic --episodes 5
amp practice run --policy cli --agent-cmd '...' --task pick_place --out runs/practice/pp
```

With an Anthropic API key, `amp agent --instruction "..."` runs the built-in API loop instead.

## The Rerun viewer

`amp view` polls the episode server (8 Hz, and a perception refresh every 0.5 s while the arm is
idle) and never touches the arm or the cameras itself.

![Rerun viewer](docs/images/rerun_viewer.jpg)

- **Top camera with the model drawn on it:** object boxes, tag outlines, the newest plan and the
  recent tool path.
- **The scene model in 3D:** the arm's twin with the gripper's meshes, object boxes (green: from
  the camera, yellow: added by the agent, orange: held), and the plan with the jaws drawn at every
  step (hover a jaw for its step, height and turn).
- **Obstacle map from above** in millimetres, **live depth points**, the **wrist camera** with the
  model drawn on it, and a **table of the objects** with notes and the last motion.

The viewer's own MCP server (`rerun mcp`) works with it; `scripts/rerun_mcp.py` is a small client
that can take screenshots of each view.

## Logged rollouts and benchmarks on the real arm

```bash
python scripts/rollout_pick_place.py --out runs/rollouts/X --colour pink --target-pixel 820,330 [--wrist-check]
python scripts/bench_pick_place.py  --out runs/bench/X --n 8 --targets 820,330 460,250
```

Each rollout folder gets `log.jsonl` (every SDK call with arguments, reply and seconds), the
pictures (before, look-before-pick, after) and `result.json`. The benchmark repeats rollouts,
alternating between targets, and writes `summary.md`. `amp serve` must be running.

## What the real arm taught the harness

These came from running on hardware; the code handles each.

- **Servo lag.** The servos trail a moving goal by a steady 0.15 s, so the "something is in the
  way" check compares against where the goal was 0.15 s earlier.
- **Joint limits.** Wrist roll only reaches +56°. The planner uses the motors' calibrated limits,
  and grasps try both jaw directions, choosing the one the arm reaches exactly.
- **Start from home.** From the folded rest pose every plan is refused; start with `ep.home()`.
  Closing a session parks the arm before torque goes off.
- **Depth.** Stereo depth on a plain surface is good to about 1 cm, so an object's height is
  measured against the surface right next to it. `amp calibrate depth` removes the smooth bias
  (9 mm here).
- **Camera dropouts.** The OAK on USB 2 can drop its link. A picture older than 5 s is refused,
  and a look without depth falls back to colour.
- **Release clearance.** Opening the jaws to let go can swing a jaw into a neighbour. Place
  candidates and plans are checked with the jaws fully open.
- **Pushed objects.** Objects the agent added are checked against the picture with SAM3 on every
  look, and followed if they were pushed.
- **The wrist check** (`pick_verified(obj, wrist_check=True)`) re-measures the object from a hover
  pose with the wrist camera. It agrees with the top camera to 1–2 mm but did not reduce place
  error and adds about 15 s per pick, so it is off by default.

More in [docs/troubleshooting.md](docs/troubleshooting.md).

## The simulator, benchmark and practice

Everything also runs in a bundled simulator with rendered cameras, hidden joint offsets, servo sag,
backlash and a tripod camera that moves:

```bash
amp bench --policy scripted --variants assistive --tasks pick_place --episodes 2   # quick check, no agent
amp bench --tasks pick_place,distractors,stack,recover,sort --variants assistive,basic --episodes 10 --policy cli --agent-cmd '...'
amp practice run  --task pick_place --out runs/practice/pp --batch 4 --budget 48
amp practice eval --task pick_place --out runs/practice/pp --episodes 20
```

- **Tasks** (`amp101/tasks.py`): `pick_place`, `distractors` (three other cubes), `stack`, `sort`
  (three cubes, two plates), and `recover` (a "person" pushes the cube 6 cm while the gripper comes
  down).
- **Variants** are a harness plus overlays (`basic+no_perception`, `assistive+nomap`, ...).
- **Output:** `summary.md` with success rates and Wilson 95% intervals, motion time, turns, SDK
  calls and whether the agent's belief matched the outcome.
- **Scripted baseline** (a fixed program, not an agent; `results/scripted_bench_summary.md`): the
  assistive harness scores 15/15 and the basic harness 11/15.
- **Practice (AMP1+)** runs rounds of 4 episodes. After each round a debrief agent rewrites
  `workspace/` and decides keep, change or stop; the frozen workspace is then evaluated against
  none, paired by seed. Learning is gradient-free: no weights change.

## What maps to what in AMP1

| AMP1 (ml-amp) | here |
|---|---|
| `python` tool, persistent kernel, `rh`/`ep` preloaded | `amp101/kernel.py`, `amp101/rh.py` |
| prompt `agents/prompts/amp1.md` | `agent/prompt.md` |
| SDK reference | `agent/reference_basic.md`, `agent/reference_assistive.md`: same call names |
| timed TCP waypoints, min-jerk, IK per step, refusals with reasons | `amp101/motion.py` |
| scene model you can correct: `segment`, `define_object`, `forget_object`, `reperceive` | `amp101/perception.py`, `amp101/episode.py` |
| `annotate`, `render`, `closeup`, `render_plan` | `amp101/render.py` |
| assistive harness: `grasps`, `places`, `pick_verified`, `place_verified`, `verify_grasp` | `amp101/assist.py` |
| overlays (`no_perception`, `no_calibration`, `wrist_only`, `scene_only`) | `--overlay` and bench variants |
| AMP1+ workspace memory, practice, debrief, freeze, evaluate | `workspace/`, `bench/practice.py`, `agent/debrief.md` |
| camera self-calibration by the agent | `ep.check_calibration()`, `ep.relocalize_camera()`, `amp calibrate ...` |

## Layout

```
amp101/            SDK and harness: kinematics, motion, checks, perception, sam (SAM3), render,
                   episode, assist, calib/, robot/ (LeRobot driver, simulator), cameras (USB, OAK),
                   server, kernel, view (Rerun), agent loop, runner, tasks, cli
agent/             prompt, SDK references, overlays, debrief prompt
bench/             run_bench.py (benchmark, ablations), practice.py (AMP1+)
config/            robot.yaml (the real setup), sim.yaml, sim_pgripper.yaml, calib/ (this setup's calibration)
assets/            so101/ (URDF for kinematics), twin/ (URDF with meshes for the viewer)
scripts/           rollout_pick_place.py, bench_pick_place.py, rerun_mcp.py, print_markers.py, make_*.py
workspace/         the agent's guide (AGENTS.md, CLAUDE.md, GEMINI.md) and memory (notes.md)
runs/              the hackathon's logged rollouts, benchmark and demo reports
docs/              calibration.md, troubleshooting.md, images/
tests/             simulator tests
```

## Known limits

- **Objects tested on the real arm:** small cubes and blocks, and a cup handled by an agent on its
  own (see `workspace/notes.md`). Sorting and recovery ran in the simulator only.
- **Perception:** colour plus coarse depth. Black, flat, thin or transparent things need the
  agent to add them. A stack someone else built reads as one tall box until the agent fixes it.
- **Confirmation on flat zones:** `place_verified` on top of an agent-added flat object can report
  "could not confirm" even when it worked. The agent should judge from the picture.
- **Five joints:** the gripper cannot point straight down everywhere. Straight-down grasps reach
  about 27 cm from the base, leaning grasps about 38 cm.
- **Collisions:** there is no self-collision model beyond the gripper and wrist against the base
  and upper arm.
- **Cell timeouts:** a cell interrupted at its timeout does not stop a motion already sent.
- **Wrist calibration:** about 5 mm, limited by the arm's repeatability at close range.
  `amp calibrate table-map` has not been run on the real arm.
- **Viewer meshes:** they are referenced from `third_party/so_arm101_pgripper`, which is not
  included; see [docs/troubleshooting.md](docs/troubleshooting.md).

## Licence and acknowledgements

Apache License 2.0 ([LICENSE](LICENSE)). The design follows Apple's AMP1, and a few short passages
of the prompt and SDK references are adapted from Apple's `ml-amp` under its own licence; the
SO-101 URDF is TheRobotStudio's. Details and notices are in
[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). This project is not affiliated with or endorsed by
Apple.

## Citation

This project builds on the AMP paper. If you use it in research, please cite that paper:

```bibtex
@article{2026amp,
  title   = {On Agentic Manipulation Policies},
  author  = {Bagherieh, Omid and
             Appiah Balaji, Naveen Nikamanth and
             Chen, Chen and
             Gonzalez, Jesse T. and
             Heravi, Negin and
             Islam, Fahad and
             Li, Xueting and
             Regli, Jean-Baptiste and
             Ren, Kejia and
             {\v{S}}vec, Petr and
             Yoon, David J. and
             M{\"u}ller, Matthias and
             Koltun, Vladlen},
  journal = {arXiv preprint arXiv:2611.09892},
  url     = {https://arxiv.org/abs/2611.09892},
  year    = {2026}
}
```
