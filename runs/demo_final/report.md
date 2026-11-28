# Final agent-driven demo on the real arm (28 Nov 2026)

Instruction: **Pick the pink cube and place it on the black foam, then pick the blue cube and place it on the
bottom white paper.** Driven by a coding agent (Claude Code) through `amp kernel` / `amp py`.
Outcome: **both done, each on the first try, no retries and nothing pushed.** Surface: brown cardboard over the
checkerboard. The "blue cube" is the pale mint block.

| step | what the agent did | what it saw | picture |
|---|---|---|---|
| 1 | `home()`, `reperceive()`, model drawn on the top view | pink cube (colour, height from depth) and mint block (depth only); the foam and the papers are not in the model | `images/001_1795887490.jpg` |
| 2 | added the two zones the task names: SAM3 mask at a pixel on each (`ep.segment`), turned into 3 mm sheets (`ep.define_object`) | yellow boxes exactly on the black foam and on the bottom paper | `images/002_1795887510.jpg` |
| 3 | `grasps`, `plan_pick` for the pink cube, look before moving | plan accepted, pads on either side of the cube, nobody in reach | `images/003_1795887526.jpg`, `images/004_1795887527.jpg` |
| 4 | `pick_verified`; `places(target=foam)`, `plan_place`, look before placing | held on the first grasp; place pads on the foam, clear of everything | `images/005_1795887560.jpg`, `images/006_1795887579.jpg` |
| 5 | ran the place, `home()`, `reperceive()` | cube on the foam, 12 mm from its centre; the foam did not move; the cube is still listed as visible | `images/007_1795887612.jpg` |
| 6 | `grasps`, `plan_pick` for the mint block, look before moving | accepted; the block's box sits a little high on it (outline from depth), the pads still straddle it | `images/008_1795887627.jpg`, `images/009_1795887627.jpg` |
| 7 | `pick_verified`; `places(target=paper)`, `plan_place`, look before placing | held on the first grasp; path and pads clear | `images/010_1795887664.jpg`, `images/011_1795887674.jpg` |
| 8 | ran the place, `home()`, `reperceive()`, checked both centres against the zones' outlines | block on the bottom paper, 12 mm from its centre; both centres inside their zones | `images/012_1795887703.jpg`, `images/013_1795887703.jpg`, `images/014_1795887703.jpg` |
