# so101-amp: an agentic manipulation policy for the SO-101

Claude controls a LeRobot SO-101 by writing Python against a robot SDK, looking at the cameras
before and after every motion, fixing what perception gets wrong, and recovering when things go
wrong. The design follows Apple's **AMP1** (*On Agentic Manipulation Policies*, arXiv:2611.09892,
[code](https://github.com/apple-aiml-research/ml-amp)) closely, scaled to a 5-joint hobby arm with
RGB cameras only, and adds the calibration a movable tripod camera needs.

> **Status (28 Nov 2026):** runs in the bundled simulator and on the real arm: SO-101 with the
> NormaCore pgripper, an OAK-D Lite looking straight down (colour + stereo depth) and the wrist
> camera. Five logged pick-and-place rollouts are in `runs/rollouts/`. On the real setup the scene
> calibration uses a plain checkerboard and one AprilTag on the gripper, `amp view` opens the
> Rerun viewer, and `amp calibrate wrist` and `table-map` have not been run. Parts of the text
> below still describe the first, simulator-only version (a tripod webcam, no depth).

```mermaid
flowchart LR
  M[Claude<br/>4 tools: python, view_image,<br/>finish_episode, submit_report] -->|cells| K[persistent kernel<br/>rh, ep, np, show]
  K -->|RPC| E[Episode server<br/>AMP1 SDK surface]
  E --> P[perception<br/>RGB + table plane]
  E --> MO[motion<br/>timed TCP waypoints,<br/>min-jerk, DLS IK, checks]
  E --> A[assistive<br/>grasps, places,<br/>pick/place_verified]
  E --> C[calibration<br/>scene, wrist, table map,<br/>relocalize]
  E --> R[robot backend<br/>LeRobot SO-101 or simulator]
  W[(workspace/<br/>AMP1+ memory)] -.-> M
```

## What maps to what in AMP1

| AMP1 (ml-amp) | here |
|---|---|
| `python` tool, persistent kernel, `rh`/`ep` preloaded | `amp101/kernel.py`, `amp101/rh.py` |
| prompt `agents/prompts/amp1.md` | `agent/prompt.md` (same structure, SO-101 facts) |
| SDK reference `_sdk_amp1_basic/reference.md` | `agent/reference_basic.md`: same call names |
| timed TCP waypoints, min-jerk, DLS IK per step, refusals with reasons | `amp101/motion.py` |
| scene model you can correct: `segment`, `define_object`, `forget_object`, `reperceive` | `amp101/perception.py`, `amp101/episode.py` |
| `annotate`, `render`, `closeup`, `render_plan` | `amp101/render.py` |
| assistive harness: `grasps`, `places`, `plan_pick`, `pick_verified`, `place_verified`, `verify_grasp` | `amp101/assist.py`, `agent/reference_assistive.md` |
| overlays (`no_perception`, `rgb_only`, `no_calibration`, `wrist_only`, `scene_only`) | `--overlay` / bench variants (`rgb_only` is always on: no depth) |
| AMP1+: `./workspace` memory, practice in batches of 4, debrief (keep/change/stop), freeze, evaluate | `bench/practice.py`, `agent/debrief.md` |
| camera self-calibration by the agent | `ep.check_calibration()`, `ep.relocalize_camera()` + the calibration suite |

**Learning is gradient-free, as in AMP1+.** The reward is success 0/1 per episode; it reaches the
model only through the debrief, which rewrites `./workspace` (notes and a Python library). There is
no RL or GRPO: those need the model's weights. If you want GRPO, the same `bench` episodes give you
grouped rollouts with binary rewards for an open-weight model you can fine-tune; that is a separate
project.

## Install

```bash
pip install -e ".[test]"            # simulator and harness
pip install -e ".[real]"            # + LeRobot for the real arm
export ANTHROPIC_API_KEY=...        # for amp agent / bench --policy claude / practice
pytest -q tests                     # 12 tests, ~1 min, all simulated
```

## The real setup, as run at the hackathon

Hardware: SO-101 follower with the NormaCore pgripper and its wrist camera
([so_arm101_pgripper](https://github.com/AtharvaBhorpe/so_arm101_pgripper), cloned to `third_party/`),
an OAK-D Lite looking straight down from 61 cm (colour + stereo depth), an RTX 5060 for SAM3.
Nothing was printed: the targets are a plain 10x7 checkerboard (25 mm squares) taped to the table,
one small AprilTag (25h9, 19.1 mm) on the back of the wrist camera mount, and a dozen more of
those tags taped flat around the board.

| step | command | what it gives | when to redo |
|---|---|---|---|
| motors | copy `third_party/so_arm101_pgripper/config/hardware/so_arm101_pgripper_follower.json` to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json` | LeRobot's calibration (it matches what is stored in the motors); joint limits and the wrist-roll offset are in `config/robot.yaml` | new arm |
| lenses | none | the OAK undistorts on the device and uses its factory intrinsics; the wrist camera uses the repo's `gripper_camera_calibration.yaml` | new camera |
| scene | `amp calibrate scene` (about 100 s, 30 poses) | the top camera in the base frame, three joint offsets, the table plane | camera or robot moved |
| depth | `amp calibrate depth` (table bare) | removes stereo's smooth bias against the table plane (9 mm here) | after scene |
| wrist | `amp calibrate wrist` (about 100 s, 30 poses) | the wrist camera's mount, from the taped tags as surveyed by the top camera | camera re-mounted |
| check | `amp calibrate check`, or `ep.annotate("scene")`: the "now" pads must sit on the real jaws | model against camera | any time |

Results on this setup: scene calibration 2.4 px (1.6 px on an independent check) and repeatable to
1.5 mm between two runs; wrist mount good to about 5 mm on fresh poses (13 mm with the URDF's
nominal mount). `amp calibrate table-map` has not been run.

Running it:

```bash
amp serve --config config/robot.yaml --instruction "Put the pink cube on the cardboard." &
amp view &                                   # Rerun: twin, cameras with the model drawn on them, obstacle map, depth points
python scripts/rollout_pick_place.py --out runs/rollouts/X --colour pink --target-pixel 820,330   # one logged pick and place
python scripts/bench_pick_place.py --out runs/bench/X --n 8                                        # repeated, with summary.md
amp kernel --workdir runs/demo_agent &       # then a coding agent acts with `amp py '...'` (workspace/AGENTS.md)
```

What was measured (28 Nov 2026):

- `runs/bench/pick_place_8/summary.md`: **8/8** scripted pick and place, every pick on the first
  grasp, place error median 3.5 mm (worst 6.3 mm), 65 s per trial.
- `runs/rollouts/`: seven single rollouts with and without the wrist check, each with every SDK
  call logged. The wrist check (`pick_verified(obj, wrist_check=True)`, SAM3 mask in the wrist
  picture) agrees with the top camera to 1-2 mm on the board, did not reduce the place error, and
  adds about 15 s per pick: it is off by default.
- `runs/demo_agent/report.md`: one episode driven by a coding agent, including a stop for a hand
  in the picture and a camera dropout.

What the real arm taught the harness: the servos trail a moving goal by 0.15 s (the stall check
compares against the delayed goal); wrist roll only reaches +56 deg, so grasps try both jaw
directions; from the folded rest pose the planner refuses, so everything starts with `home()`;
closing a session parks the arm before torque goes off; stereo depth on a plain white table is
good to about 1 cm, so object heights are taken against the table next to the object; the OAK's
USB 2 link can drop, so a picture older than 5 s is refused.

## Running the agent

```bash
amp agent --config config/robot.yaml --instruction "Put the red cube on the green plate." --harness assistive
amp agent --config config/sim.yaml --task recover --seed 3          # simulator; a person pushes the cube mid-task
```

Each episode writes `runs/episodes/<name>/`: `transcript.jsonl` (every cell and its output),
`report.json` (the agent's own report), `work/images/` (everything it looked at), `result.json`.

**With Claude Code instead of the API loop:**

```bash
amp serve --config config/robot.yaml --instruction "..." &
amp kernel --workdir workspace &
cd workspace && claude          # workspace/CLAUDE.md tells it to act through `amp py '...'`
```

## Without an API key: a coding agent as the policy

Any coding agent that can run shell commands can drive the arm through `amp py` (Claude Code,
Codex, pi, ...). Two ways:

```bash
# interactive: you watch and talk to it
amp serve --config config/robot.yaml --instruction "put the red cube on the plate" &
amp kernel --workdir workspace &
cd workspace && claude            # or codex, pi, ...: workspace/AGENTS.md and CLAUDE.md say how to act

# unattended: one episode, a benchmark, or practice, each episode in its own folder
amp agent    --agent-cmd 'claude -p {prompt} --allowedTools Bash,Read,Write,Edit' --task pick_place --config config/sim.yaml --calibration truth
amp bench    --policy cli --agent-cmd '...' --tasks pick_place,recover --variants assistive,basic --episodes 5
amp practice run --policy cli --agent-cmd '...' --task pick_place --out runs/practice/pp
```

`--agent-cmd` is your agent's non-interactive command; `{prompt}` is replaced by the task prompt
(appended when absent). The agent starts in the episode's folder, which holds `AGENTS.md` and
`CLAUDE.md` (the full guide and SDK reference) and has `amp` on its PATH. It must be allowed to
run shell commands and read and write files there without asking. Turn and token counts are not
recorded in this mode.

## Benchmark and ablations

```bash
amp bench --tasks pick_place,distractors,stack,recover,sort --variants assistive,basic --episodes 10 --policy claude
amp bench --variants assistive,assistive+nomap,basic,basic+no_perception --calibration calibrate --policy claude
amp bench --policy scripted ...          # the same tasks with a fixed program: a floor for Claude to beat
```

Tasks (`amp101/tasks.py`): `pick_place`, `distractors` (three other cubes), `stack`, `sort`
(three cubes, two plates), `recover` (a "person" pushes the cube 6 cm while the gripper comes
down). Variants are a harness plus overlays (`basic+no_perception`, `assistive+nomap`, ...);
`--calibration calibrate` runs the full calibration at the start of every episode, as on the real
setup. Output: `summary.md` with success rates and Wilson 95% intervals, motion time, turns, SDK
calls, tokens, and whether the agent's own belief matched the outcome. On the real arm the bench
asks you to judge each episode (y/n).

### First numbers (simulator, scripted baseline, not Claude)

A fixed program using the same SDK, 3 seeds per task, true calibration (`results/scripted_bench_summary.md`):
assistive harness **15/15** (pick_place, distractors, sort, stack, recover: 3/3 each); basic harness
(hand-written top-down waypoints, no checks) **11/15** (sort 0/3, recover 2/3). These are a floor
and a test of the harness, not of the agent: the program cannot look at images, fix perception or
re-plan. Run `--policy claude` for the real comparison.

## Practice (AMP1+)

```bash
amp practice run  --task pick_place --out runs/practice/pp --batch 4 --budget 48
amp practice eval --task pick_place --out runs/practice/pp --episodes 20
```

Rounds of 4 episodes on practice seeds (100+); after each, a debrief agent reads the outcomes,
transcripts and reports in `history/`, edits `workspace/`, and decides keep, change or stop; at stop
or after 48 episodes the workspace freezes and is evaluated against no workspace on evaluation seeds
(200+), paired by seed. The debrief kernel is not sandboxed (AMP1's is): run it on a machine you
do not mind it writing to.

## Layout

```
amp101/            kinematics, motion, checks, perception, render, episode (SDK), assist, calibration,
                   robot/ (LeRobot driver, simulator), server, kernel, agent loop, runner, tasks, cli
agent/             prompt, SDK references, overlays, debrief prompt
bench/             run_bench.py (benchmark, ablations), practice.py (AMP1+)
config/            robot.yaml (real), sim.yaml
scripts/           print_markers.py, rollout_pick_place.py, bench_pick_place.py, rerun_mcp.py
workspace/         CLAUDE.md for the Claude Code mode; the AMP1+ memory goes here
tests/
```

## Known limits

- On the real arm only one object (a 3 cm cube) has been picked and placed; stacking, sorting and
  recovery ran in the simulator only. `amp doctor` switches torque on while it checks.
- RGB-only perception: coloured, box-like objects work best. Grey, black, white and thin things are
  for the agent to add with `segment`/`define_object`, as AMP1's prompt asks it to. Boxes are
  lifted from their outline and their lit top face (a cube and a wider, flatter box can have the
  same outline). Stacks are read correctly when the harness built them (it remembers what it put
  on what); a stack someone else built reads as one tall box until the agent fixes it.
- Placing turns the jaws so the held object's sides line up with the target's, using the object's
  turn in the jaws when it was gripped (snapped to the jaws, which square a box up as they close).
  There is no in-hand slip sensing: a box that turns in the jaws afterwards is placed turned, and
  `place_verified` reports the misalignment it sees (`yaw_error_deg`).
- No self-collision model beyond the gripper and wrist against the base and upper arm.
- A cell interrupted at its timeout does not stop a motion already sent: the arm finishes it, and
  the next SDK call waits for it.
- Five joints: straight-down grasps reach to about 27 cm from the base, leaning grasps to ~38 cm.
- The simulator's physics is deliberately simple (no pushing, toppling or sliding).
- The SO-101 URDF (`assets/so101/`) is TheRobotStudio's, Apache-2.0.
