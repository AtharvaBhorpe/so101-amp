# SDK reference

<!-- Call names, signatures and some table rows follow Apple's AMP1 SDK reference
(github.com/apple-aiml-research/ml-amp), adapted under Apple's licence (ACKNOWLEDGEMENTS.md). -->

`rh` is the SDK, `ep` your episode. Every call is a method of `ep` unless written `rh.…`.
Everything is free (no steps) except calls marked **motion**. A refused call raises
`rh.HarnessError` whose message says what to fix; after the episode ends every call raises
`rh.EpisodeOver`.

## The robot

`emb = ep.observe()["embodiment"]`: `cameras` (name, width, height, role `scene`/`wrist`),
`arms` (joints, `q_min`, `q_max`, `q_home`, radians), `end_effectors[0]["gripper"]` (`max_width_m`
the widest object the jaws close on, `closed_empty`, `held_below`), `workspace` (`box`
[xmin, xmax, ymin, ymax, zmin, zmax], `table_z`).

## Seeing

| call | returns |
|---|---|
| `observe()` | `instruction`, `step`, `steps_left`, `max_steps`, `control_dt`, `embodiment`, `robot` {`q`, `gripper_cmd`, `gripper_measured`, `gripper_gap_m`, `tcp_pose`, `ee_pose`, ...}, `cameras` {name: `K`, `T_world_cam`}, `held` (None or {`object`, `reason`}), `last_chunk` {`kind`, `status` done/stopped, `n_steps`, `message`, `dropped`}, `objects`, `perception_notes`, `calibration` |
| `rgb(cam)` | uint8 (H, W, 3) RGB |
| `camera(cam)` | `rh.Camera`: `.project(xyz) -> (uv, z)`, `.ray(u, v) -> (direction, origin)`, `.to_plane(u, v, z_world)`, `.K`, `.T_world_cam` (a wrist camera's pose is where it is now) |
| `pick(cam, u, v, height_m=0)` | `{"point"}` where the pixel's ray meets the horizontal plane `height_m` above the table; on a depth camera also `depth_point` and `height_above_table_m` (what stereo measured there, about ±1 cm) |
| `object_at(point, max_dist=0.03)` | `{"id", "distance_m"}` |
| `object_at_pixel(cam, u, v)` | `{"id", "point"}`: the first object box the pixel's ray enters |
| `depth(cam)` | metres along the optical axis per pixel (NaN where unknown); raises on a camera without depth |
| `height_map(cam)` | height above the table per pixel in metres (NaN where unknown), from depth and the camera's calibration |

## Objects

`objects()` → `Objects`, a list of `Obj` also indexed by id (`objs["obj3"]`, `.get`, `.ids()`,
`.notes`, `.find(label=, color=, kind=, near=, min_size=, max_size=)`, `.nearest(point)`).
`Obj`: `.id`, `.label` (`"red · 3x3x3 cm"`), `.color` (RGB), `.source` (`perception`/`agent`),
`.centroid`, `.aabb`, `.size`, `.top` (top-face centre), `.top_z`, `.bottom_z`, `.obb`
(`rh.OBB`: `.center`, `.size`, `.yaw_deg`, `.long_axis`, `.short_axis`, `.corners()`),
`.state` (`visible`, `hidden` = not seen in the last look, kept where it was, `held`), `.note`.
Perception refreshes after every motion; an object out of sight keeps its id for 10 s (longer while the gripper hides it).

### Fixing perception (no steps)

| call | does |
|---|---|
| `segment(cam, u, v, color_tol=None, label=None)` | grows one object from a pixel by colour (`color_tol` 0.08..0.2) and fits a box standing on the table → `Obj` |
| `define_object(obb={"center","size","yaw_deg"} or aabb=[[lo],[hi]], label=None, replace=[])` | adds an object from a box you measured (e.g. with the wrist camera); `replace` drops wrong ids → `Obj` |
| `forget_object(id)` | drops a phantom; perception does not re-add it there |
| `reperceive()` | looks again now → `Objects` |

Agent objects persist and suppress perceived ones that overlap them.

## Rendering (no steps)

| call | returns |
|---|---|
| `annotate(cam, points=(), boxes=(), plan=None, poses=(), objects=True, zoom=None)` | look before you move: the jaws as the model has them now ("now"), a pick plan's jaws at "hover" and "grasp", and with `zoom` (True, an object or xyz) a 3x close-up. The real image with 3D items drawn on it: object boxes and ids, `points` (xyz or `{"xyz","label"}`), a preview's TCP path (`plan=`), gripper `poses` (Pose7s: the finger pads drawn) |
| `render(view="iso", plan=None, ghost_q=(), highlight=(), points=())` | the scene model from a virtual view: `"iso"`, `"top"`, `"front"`, `"side"`, `"back"` or `{"target", "azimuth_deg", "elevation_deg", "distance"}` |
| `views()` | iso, top, front and side in one grid |
| `closeup(obj)` | virtual views around one object plus crops of the real cameras around it |
| `render_plan(preview)` | a plan's TCP path with ghost arms |
| `rh.crop(img, uv, size)`, `rh.grid(images, cols, titles)` | image helpers |

## Motion

| call | effect |
|---|---|
| `preview(waypoints)` | checks a TCP trajectory without moving: `ok`, `issues` (`kind`, `severity`, `message`, `step`), `duration`, `min_duration`, `q` (per control step), `tcp_fk`, `n_steps` |
| `execute(preview)` | **motion**; refused while the preview has an error |
| `move_to(pose7, duration=3.0, gripper=None)` | **motion**: one waypoint: preview, refuse on errors, execute |
| `gripper(closed, duration=1.0)` | **motion**: True/1 close, False/0 open |
| `hold(seconds)`, `home(duration=3.0)` | **motion** (`home` lifts first when low) |
| `move_joints(q, duration=2.0)` | **motion**: a joint-space move, checked against the scene |
| `stop()` | abort |

Waypoint: `{"t": seconds from now, "pos": [x,y,z], "quat": [qw,qx,qy,qz], "gripper": 0|1}`, `t`
increasing, at most 60. `rh.waypoint(t, pose7, gripper)`, `rh.waypoint_top_down(t, pos, yaw_deg,
gripper)`. Interpolation is min-jerk; IK runs at every control step. Issue kinds: `unreachable`,
`orientation` (the 5-joint arm cannot point that way: warning from 6°, error from 20°), `velocity`
(lengthen `t` past `min_duration`), `joint_limit`, `singular`, and with something held
`collision` (the held object against the scene). **Previews do not check the arm against
objects**: `check_batch(pv["q"][::5])`. A preview is made from the current state: after any
motion, preview again.

## Kinematics and checks (no steps)

| call | returns |
|---|---|
| `fk(q=None)` | `{"tcp_pose", "ee_pose", "links"}` |
| `ik(tcp, seed=None, max=4)` | `{"reachable", "solutions": [{"q", "pos_err_mm", "rot_err_deg", "limit_margin_rad", "singular", "ok"}]}` |
| `ik_batch(tcps)` | one `ik` per pose |
| `check(q=None, tcp=None, held=None, ignore=())` | `{"collision_free", "in_limits", "contacts": [{"link", "obstacle", "clearance_m"}]}` against the table and the object boxes; `held=False` nothing held, `ignore` ids (the object you are about to grasp) |
| `check_batch(qs, held=None, ignore=())` | one `check` per joint vector |
| `robot(q=None)` | the arm's collision capsules |

## Calibration (no steps)

| call | does |
|---|---|
| `check_calibration()` | where the model puts the gripper marker against where the scene camera sees it: `{"ok", "error_px"}` (the marker must face the camera) |
| `relocalize_camera()` | the tripod moved: re-finds the scene camera from the table's marker board |

## Flow

`budget()` → `{"step", "steps_left", "max_steps", "motion_s_left", "wall_left_min"}`;
`status()`; `finish()` (prefer the `finish_episode` tool).

## Example

```python
obs = ep.observe(); print(obs["instruction"], ep.budget())
objs = ep.objects()
for o in objs: print(o.id, o.label, o.centroid.round(3), o.state)
show(ep.annotate("scene"), "ids"); show(ep.rgb("wrist"), "wrist")
cube = objs.find(color="red")[0]
above = rh.top_down(cube.top + [0, 0, 0.06], yaw_deg=cube.obb.yaw_deg + 90)
grasp = rh.top_down([*cube.centroid[:2], cube.bottom_z + 0.6 * cube.size[2]], yaw_deg=cube.obb.yaw_deg + 90)
pv = ep.preview([rh.waypoint(2.5, above, gripper=0), rh.waypoint(4.0, grasp)])
bad = [c for c in ep.check_batch(pv["q"][::4], ignore=[cube.id]) if not c["collision_free"]]
print(pv["ok"], rh.explain(pv), bad[:1])
show(ep.annotate("scene", plan=pv, poses=[grasp]), "plan")
if pv["ok"] and not bad:
    ep.execute(pv); ep.gripper(True)
    print(ep.observe()["robot"]["gripper_measured"], ep.observe()["held"])
```
