# Calibrating the real setup

What the harness needs to know, and how it was measured at the hackathon, without printing
anything. The results are in `config/calib/`.

| what | how | file | redo when |
|---|---|---|---|
| motor zeros and ranges | LeRobot calibration from [so_arm101_pgripper](https://github.com/AtharvaBhorpe/so_arm101_pgripper) | `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json` | new arm, motors re-homed |
| joint limits, wrist-roll offset | from the same repo | `config/robot.yaml` (`joint_limits_rad`, `joint_offset_deg`) | as above |
| top camera lens | OAK factory calibration, undistorted on the device | none | never |
| wrist camera lens | `gripper_camera_calibration.yaml` from the same repo | `config/calib/wrist_camera_info.yaml` | camera or resolution changed |
| top camera pose, three joint offsets, table plane | `amp calibrate scene` | `scene_camera.json`, `robot.json`, `table.json` | camera or robot moved |
| depth bias | `amp calibrate depth` | `depth_bias.json` | after `scene`, or a new table surface |
| wrist camera mount | `amp calibrate wrist` | `wrist_camera.json`, `table_tags.json` | wrist camera re-mounted |
| quick check | `amp calibrate check`, or `ep.annotate("scene")` | none | any time |

Every `amp calibrate` step except `depth` and `check` moves the arm. Clear the table, keep people
out of reach, and keep a hand on the power switch. Each step reads `config/robot.yaml` and saves
into `config/calib/`; back that folder up before redoing a step.

![The model drawn over the top camera: object boxes, two zones the agent added (yellow), and the "now" pads on the real jaws](images/scene_model.jpg)

## 1. Motors

The arm's motor calibration was done with the pgripper repo's own tool and is stored in the motors.
LeRobot needs the same numbers in its own file:

```bash
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower
cp third_party/so_arm101_pgripper/config/hardware/so_arm101_pgripper_follower.json \
   ~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json
```

`config/robot.yaml` has two things from the same repo:

- **Joint limits** 3° inside each stop. Wrist roll is one-sided: −157° to +56°.
- **A −50.55° wrist-roll offset,** because that joint's range is not centred on its zero.

To check the joint directions, run `amp calibrate check-joints`: torque goes off (hold the arm),
and each angle must rise when the joint moves the way it prints. A joint that falls needs
`joint_sign: -1` in the config.

## 2. Scene: the top camera, the arm and the table

**Targets:**

- **Table:** a plain checkerboard taped flat in front of the arm. Here: 10 x 7 squares of 25 mm,
  which is `board: {chess: [9, 6], size: 0.025}` (inner corners).
- **Gripper:** one AprilTag (family 25h9) stuck flat on the back of the wrist camera mount, where
  the top camera sees it when the arm reaches forward. Here: id 2 with a 19.1 mm black square,
  which is `gripper_marker: {id: 102, size: 0.0191}` (tag ids are 100 + id).

Then:

```bash
amp calibrate scene      # about 100 s, 30 poses
```

The arm visits poses where the tag faces up. It solves the camera's pose in the robot's frame,
offsets for shoulder lift, elbow and wrist flex, and where the board (and so the table) lies.

**Result here:** 2.4 px over 24 views; 1.6 px on the independent `amp calibrate check`; two runs
1.5 mm apart; table tilt 0.8°.

**If the camera moves later:** `amp calibrate relocalize` finds it again from one picture of the
board, with no motion, or the agent can call `ep.relocalize_camera()`.

**If the board is covered** (it was, by cardboard, for the last demos): uncover it only to
recalibrate or relocalize.

## 3. Depth

Stereo depth on a plain surface reads too far by a smooth, position-dependent amount. With the
table bare:

```bash
amp calibrate depth      # two seconds, no motion
```

It fits that bias against the calibrated table plane and removes it from every depth reading.

**Result here:** a 9 mm bias removed, about 4 mm spread left (worst 11 mm). That is enough to
find anything 15 mm or taller and to measure an object's height against the surface beside it.
Redo it when the surface changes; for example, it was redone with cardboard over the board.

## 4. Wrist camera mount

The URDF's nominal mount is 3.7° and about 20 mm off on this gripper. A plain checkerboard does
not work for the wrist camera: close up it never sees the whole board, and a partial view cannot
be identified. Loose AprilTags can be, one by one.

1. Tape 8–12 of the 19.1 mm tags flat around the workspace, spread over about 20 x 15 cm. Tape
   the white margin only. Keep the gripper tag where it is.
2. Run:

   ```bash
   amp calibrate wrist      # about 100 s, 30 poses
   ```

   The top camera surveys where the tags lie, the arm visits poses where the wrist camera sees at
   least two of them, and the mount is solved from those views.

**Result here:** the wrist camera places the tags a median of 5.2 mm (worst 11.9 mm) from where
the top camera surveyed them, on eight fresh poses not used in the fit. With the nominal mount it
was 13.1 mm (worst 25 mm). The fit reports about 13 px, which the tool labels "poor"; at
10–25 cm that is roughly the arm's own repeatability.

**Afterwards:** the tags are not used and can be covered or removed. The nominal mount is kept
in `wrist_camera.nominal.json`.

## 5. Checking

- **`amp calibrate check`:** the model's gripper tag against the camera's, in pixels.
- **`ep.annotate("scene")`:** the white "now" pads are where the model puts the jaws. They must
  sit on the real jaws in the picture.
- **The Rerun viewer:** the arm's twin must overlap the real arm in the depth points.

## Not done

- **`amp calibrate table-map`** (a smooth correction of where the gripper lands near the table,
  measured with the wrist camera) has not been run on the real arm.
- **Lens calibration** (`amp calibrate intrinsics --camera ...`) needs a printed ChArUco board.
  Neither camera needed it here.
