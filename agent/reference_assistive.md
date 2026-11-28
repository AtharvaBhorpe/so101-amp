# Acting with this robot: the assistive calls

<!-- Call names and some rows follow Apple's AMP1 assistive reference
(github.com/apple-aiml-research/ml-amp), adapted under Apple's licence (ACKNOWLEDGEMENTS.md). -->

Besides timed waypoints, this harness plans picks, places and moves for you. Examine a candidate
before taking it (draw it with `annotate(cam, poses=[c["tcp"]])` or `annotate(cam, grasps=cands)`);
do not take the first one unexamined.

| call | returns |
|---|---|
| `grasps(obj, max=8)` | `Candidates` (best first): `.feasible`, `.best` (None if none), `.message`, `.table()`. Each: `tcp` (Pose7, fingers open), `pregrasp`, `width`, `score`, `ok`, `reachable`, `collision_free`, `closure` (expected `gripper_measured` when holding), `pitch` (90 = straight down), `open` (how far the jaws open for it, 0..1: just wider than the side, so they fit between neighbours), `approach_m` (the straight approach, shorter where 6 cm is out of reach), `notes` |
| `places(obj=None, target=None, point=None)` | place candidates for the held object on a `target` object or at a table `point` [x, y]: `tcp`, `object_center`, `release_height`, `ok`, `notes`, `yaw_aligned`, `held_yaw_deg`. With a target, the first candidates turn the jaws so the held object's sides line up with the target's (the object's turn in the jaws is recorded when it is gripped) |
| `check_grasp(obj, tcp)`, `check_place(obj, tcp, target=)` | evaluate your own pose |
| `plan_pick(obj, grasp, options=None, stop_after=None, lift_test_m=None)` | a plan (`ok`, `plan_id`, `issues`, `segments`, `duration`, `n_steps`): lift-over transit, open, approach, close, lift. `stop_after="lift_test"` lifts only 1.5 cm; `"close"` stops at the close |
| `plan_place(obj, place, target=, point=)` | transit with the held object, descend, release, retreat |
| `plan_lift(height_m=0.10)`, `plan_release(retreat_m=0.06)`, `plan_move(tcp)` | the pieces |
| `run(plan)` | **motion**: executes a plan, or raises naming its errors |
| `lift(...)`, `release(...)`, `move(tcp)` | **motion**: plan + run |
| `verify_grasp(expected_closure=None)` | `{"ok", "why", "gripper_measured", "gripper": closed/empty/jammed, "wrist_points"}` |
| `wrist_check(obj)` | from a hover pose: finds the object in the wrist camera's picture, fits its box there and moves the model's box onto it; returns `{applied, dx_mm, dy_mm, dyaw_deg, fit}` or why it declined. Position and turn only: height and size stay. `pick_verified(obj, wrist_check=True)` does it before every grasp. On the real arm it needs `amp calibrate wrist` first: with the nominal mount it shifts every grasp by about 6 mm |
| `pick_verified(obj, max_tries=3, ...)` | **motion**: for each try: plan_pick(stop_after="lift_test") → run → verify_grasp; if held, lift and verify again, otherwise release and try the next candidate (re-asking `grasps` after each failure). → `Verified` (`.ok`, `.object`, `.chosen`, `.message`, `.attempts`) |
| `place_verified(obj=None, target=None, point=None, max_tries=2)` | **motion**: places → plan_place → run, then checks nothing is held, looks again (going home if the arm hides the spot) and requires the object at the predicted place and, with a target, on it. `.ok` is True, False, or None for "could not confirm": then look yourself. With a target, `attempts[-1].relation.yaw_error_deg` says how well the sides line up as seen |
| `rh.relation(a, b)` | `{"on_top", "inside", "overlap", "ok"}` from two objects' boxes |

Planned motions check the arm and the held object against the table and the object boxes. A plan
is valid only from the state it was made in: after any motion, plan again. The box checks are a
hint, not proof: look at the images.

```python
res = ep.pick_verified("obj3")
print(res)
if res:
    pl = ep.place_verified(res.object, target="obj5")
    print(pl)
show(ep.annotate("scene"), "after")
```
