# Agent-driven episode with two objects and a placing zone (28 Nov 2026)

Instruction: **Put the pink cube and the blue cube on the black foam.** Driven by a coding agent (Claude Code)
through `amp kernel` / `amp py`. Outcome: **both objects end on the foam, after one failed place and a recovery.**
The "blue cube" is a pale mint foam block; the placing zone is a flat black foam sheet, about 10 x 5 cm, 1 mm thick.

| step | what the agent did | what it saw | picture |
|---|---|---|---|
| 1 | `home()`, `reperceive()`, model drawn on the top view | pink cube by colour, mint block by depth only; **the black foam is not in the model** (black, flat) | `images/001_1795885487.jpg` |
| 2 | `ep.segment("scene", u, v)` on the foam (SAM3 mask) | a box in the right place but 6 cm tall; depth at three pixels says about 1 mm | `images/002_1795885510.jpg` |
| 3 | replaced it with `ep.define_object` built from the foam's four corners, 3 mm high | yellow box exactly on the foam | `images/003_1795885527.jpg` |
| 4 | two spots along the foam; `grasps`, `plan_pick` for the pink cube, look before moving | **plan drawn in red: refused**, "fixed jaw would hit" the mint block next to it | `images/004_1795885548.jpg` |
| 5 | tried the other grasp (jaws turned 90 deg), looked again | accepted; pads clear of the neighbour | `images/006_1795885560.jpg`, `images/007_1795885561.jpg` |
| 6 | `pick_verified`, `place_verified(point=far spot)` | held first try; placed. The harness says "could not confirm", the picture shows the cube on its spot | `images/008_1795885616.jpg` |
| 7 | same for the mint block, to the near spot | held first try; **after the place the foam is pushed and turned 25 deg and the block lies on its side beside it** | `images/011_1795885696.jpg`, `images/012_1795885697.jpg` |
| 8 | rebuilt the model from the picture: forgot the stale boxes, redefined the foam from its new corners, segmented the cube and the block | three boxes that match the picture | `images/014_1795885950.jpg` |
| 9 | picked the block from its side, chose the place candidate with the jaws **across** the foam, looked before placing | pads on either side of the foam, away from the pink cube | `images/015_1795885978.jpg`, `images/018_1795886041.jpg` |
| 10 | ran the place, `home()`, looked | **both on the foam**; the block touches the cube and overhangs the foam's end a little; the foam did not move | `images/019_1795886067.jpg`, `images/020_1795886067.jpg` |

## What this episode showed

- **Why the first place failed.** The spot was 5 cm from the pink cube and the jaws released along the line
  towards it. Opening to full width swung a jaw into the cube, which pushed the light foam. The planner checks
  the jaws at the grasp width, not at the width they open to on release.
- **`segment` had no way to know height from above.** It guessed 6 cm for a 1 mm sheet and 10 cm for a 3 cm cube.
  It now takes the height from depth; after that change the same call returned 4.6 x 4.0 x 2.5 cm for the cube.
- **Confirmation on top of an agent-defined object does not work.** Detections that overlap an object the agent
  added are dropped (so the agent's box wins), which also hides anything placed on it: `place_verified` returns
  "could not confirm" and the agent has to judge from the picture, as it did here.

## Follow-up: the three problems above, corrected and re-run (`runs/demo_two_cubes_2/`)

- **Agent-added objects are followed.** On every look, each one is checked against the picture with a SAM3 mask
  from a point inside its box; if the mask no longer covers the box, the surroundings are searched for a mask of
  the same size and colour and the box is moved there. Test on the real table: the foam's box was put 33 mm off
  and 25 deg turned on purpose; one look later it was back within 1.2 mm and 0.2 deg (`images/003…`, `images/004…`).
- **Release clearance is checked.** Place candidates and place plans are now also checked with the jaws fully
  open, and refused with "the jaws would open into …" when they would swing into a neighbour.
- **Things standing on an agent-added object stay in the model.** A detection is only dropped when it is the same
  thing as the agent's object (same place, height and length).

Re-run: with the pink cube already on the foam, the mint block was picked and placed on the foam's free end in one
go; the foam did not move, and both objects are listed as visible afterwards (`images/008…`). Still wrong: the
block's box on the black foam comes out 12 cm tall, because depth has nothing to compare against on the foam.
