# Troubleshooting

Problems met on the real setup, what they look like, and what to do.

## Starting up

| symptom | cause | fix |
|---|---|---|
| `amp view` or `amp kernel`: `ConnectionRefusedError` | the server was not up yet (it takes about 15 s to open the arm and cameras) | both now wait up to a minute; otherwise start them after `episode served on 127.0.0.1:6011` |
| `amp kernel`: `Address already in use` | a kernel is already running | use that one, or `pkill -f "bin/amp kernel"` |
| `amp serve`: `Could not connect on port '/dev/ttyACM0'` / `Device or resource busy` | another `amp serve` (or calibration) holds the arm | `pkill -f "bin/amp serve"` (it parks the arm first) |
| `NameError: name 'ep' is not defined` in `amp py` | the kernel started before the server, or the server was restarted | `amp py 'ep = rh.connect()'` |
| `amp py` runs a different program | another tool called `amp` is on PATH | call `.venv/bin/amp` |
| `amp serve` uses about 13 CPU cores | unbounded numpy/OpenCV thread pools | `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2` |
| the episode ends with "step budget used up" | an old server from before this was fixed | restart `amp serve`: a served instruction now gets 200 000 steps and 24 h |

**Keeping the processes alive.** Processes started from an agent's shell may be ended when the
agent's turn ends. To keep them running independently, use user services:

```bash
B=$PWD/.venv/bin
systemd-run --user --unit=amp-serve --working-directory=$PWD --setenv=PATH=$B:$PATH --setenv=OMP_NUM_THREADS=2 \
  $B/amp serve --config config/robot.yaml --instruction "..."
systemctl --user stop amp-serve      # parks the arm and switches torque off
```

## The arm

| symptom | cause | fix |
|---|---|---|
| every plan refused from the rest pose ("forearm would hit base") | the folded rest pose fails the self-collision check | `ep.home()` first |
| motion stops: "wrist_roll ... behind its goal" | a goal beyond the joint's real range (wrist roll reaches +56° only) | the limits are in `config/robot.yaml`; grasps already try both jaw directions |
| motion stops: "... behind its goal" on fast moves | servo lag (0.15 s) | handled in the stall check; slow down if it still happens |
| `TypeError` from LeRobot's `ensure_safe_goal_position` | `max_relative_target_deg` given as an integer | fixed in the driver; write it as a float if you patch the driver |
| the arm drops when a session ends | torque off at a raised pose | sessions now park the arm first; `amp doctor` and `check-joints` still switch torque, so hold the arm |
| "closed on nothing" | the object's box is off | look at `ep.annotate("scene", plan=pv, zoom=True)`; fix with `ep.segment` or `ep.define_object` |

## Perception

| symptom | cause | fix |
|---|---|---|
| a black or flat object is missing | no colour and no depth on it | `ep.segment("scene", u, v)` on a pixel of it; for flat things, rebuild it as a 3 mm sheet with `ep.define_object` |
| an object's box is far too tall | `segment` without depth, or an object on a surface with no depth (black foam) | the height now comes from depth where there is depth; otherwise set it with `define_object` |
| a hand or a bottle appears as an object | anything 15 mm or taller is an object | expected; objects out of sight are dropped after 10 s |
| a false orange object on the gripper | the gripper is wider than the arm model | masked out; if it returns, report the pose |
| an added object stays where it was after being pushed | (fixed) | agent-added objects are followed with SAM3 on every look; if one moved too far it is marked "not where the model has it any more" |
| "could not confirm" after a place on an agent-added flat object | detections on it are compared with the agent's object | judge from the picture |
| SAM3 is not available | no GPU, no Hugging Face access, or out of memory | `ep.segment` falls back to colour flood-fill; check `hf auth whoami` |

## Cameras

| symptom | cause | fix |
|---|---|---|
| depthai `X_LINK_ERROR`, then "the OAK camera has sent no picture for 5 s" | the OAK's USB link dropped (it is on USB 2) | it reconnects by itself; use a USB 3 port and cable, no hub |
| depth holes on the left edge of the top view | only one stereo camera sees that strip | keep the workspace away from the left edge, or move the camera |
| depth streaks on a plain table | stereo needs texture | a matte, patterned surface helps; rerun `amp calibrate depth` after changing the surface |
| the wrist camera is `/dev/videoN` with a different N after a reboot | device numbering | set `cameras.wrist.device` in `config/robot.yaml` (`v4l2-ctl --list-devices`) |

## The viewer

| symptom | cause | fix |
|---|---|---|
| the window shows a frozen picture | `amp view` or `amp serve` stopped; the Rerun window stays open | restart `amp view` |
| lag during motions | (fixed) the viewer waited for each motion | it now draws from the last motor readings during a motion |
| the arm's twin has no meshes | `assets/twin/so_arm101_pgripper.urdf` points at `third_party/so_arm101_pgripper` by absolute path | clone the repo there, and fix the paths with `sed -i "s#/home/oma/Projects/so101-amp#$PWD#g" assets/twin/so_arm101_pgripper.urdf` |
| the MCP screenshot times out | the Rerun window is on a hidden workspace and does not paint | show the window, then retry |
