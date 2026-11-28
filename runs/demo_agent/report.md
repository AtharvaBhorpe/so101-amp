# Agent-driven episode on the real arm (28 Nov 2026)

Instruction: **Put the pink cube on the cardboard.** Driven by a coding agent (Claude Code) through
`amp kernel` / `amp py`, following `workspace/AGENTS.md`. Outcome: **done, cube 2.7 mm from the chosen spot.**

| step | what the agent did | what it saw | picture |
|---|---|---|---|
| 1 | read the embodiment, `ep.home()`, `ep.reperceive()`, drew the model on the top view | one object, `pink · 4x3x2 cm`, box on the cube; "now" pads on the real jaws | `images/001_1795884430.jpg` |
| 2 | the cardboard is flat, so not an object: chose a free spot on it from the picture with `ep.pick("scene", 850, 330)`; `ep.grasps`, `ep.plan_pick`, look before moving | plan accepted; pads on either side of the cube; **a hand next to the arm** | `images/003_1795884590.jpg`, `images/004_1795884590.jpg` |
| 3 | did not move; waited, looked again, re-planned | hand gone | `images/005_1795884621.jpg` |
| 4 | `ep.pick_verified(cube)` | the top camera's USB link dropped during the lift and the server stopped (see below) | |
| 5 | after the restart: looked again (the cube had been put back elsewhere), re-planned, looked before moving | box on the cube, pads on either side, nobody in reach | `images/006_1795884835.jpg`, `images/007_1795884846.jpg`, `images/008_1795884846.jpg` |
| 6 | `ep.pick_verified(cube)` | held on the first grasp (jaws stop at 30 mm), cube in the wrist view | `images/009_1795884870.jpg` |
| 7 | `ep.place_verified(point=target)`, `ep.home()`, `ep.reperceive()` | placed; perception finds it 2.7 mm from the target | `images/010_1795884894.jpg`, `images/011_1795884895.jpg` |

## What went wrong, and what was changed because of it

- **Camera dropout (step 4).** The OAK-D Lite lost its USB 2 link mid-episode. The camera thread used to stop
  for good on that, which would have left a frozen picture. Now it keeps asking while depthai reconnects, a
  picture older than 5 s raises instead of being planned on, and a look without depth falls back to colour.
- **Step budget.** The same served episode had already run the 8-trial benchmark and hit the 4000-step budget
  meant for scored tasks, which ended it. A served free instruction now gets 200 000 steps and 24 h.
