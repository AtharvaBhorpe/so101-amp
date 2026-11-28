# Notes between episodes

## Running cells
- `amp` on PATH is a different program here. Use `../.venv/bin/amp py '...'` from `workspace/`.

## Black round cup (open flush-mount box, ~6.4 cm across, rim ~4.5 cm above the table)
- Perception does not see it (black, depth is NaN over it). Measure it by hand: fit the rim circle
  in the scene image with `ep.pick("scene", u, v, height_m=h)` and find `h` by matching the rim
  against the wrist camera from a leaning view pose. Trust the scene camera for position; the
  wrist projection was off by about 6 mm.
- Too wide for the jaws (max 4.6 cm): grasp the rim wall, one jaw inside and one outside,
  top-down, closing along the line from the base through the cup centre, TCP about 1.5 cm below
  the rim. Take the wall nearest the base so the cup hangs beyond the TCP and far targets stay
  in reach. Avoid the two side tabs and the four screw bosses on the diagonals.
- Holding the thin wall reads `gripper_measured` ≈ 0.96, the same as empty, and `held` stays
  None. Judge the hold from the wrist image (cup keeps its place between the jaws while the
  table moves away), not from the reading.
- Place: TCP = target centre minus 3.1 cm along the radial direction, release with the TCP
  about 4 mm higher than at the pick, open, go straight up 6 cm before leaving.
- To restore the cup's orientation too, place with the same jaw yaw it was first picked with.
- A round trip (pick, place, pick, place back) left it about 1 cm off: ~9 mm toward the base and
  ~7 mm to +y. Aim about 1 cm further out than the computed TCP if it must land exactly.
- A 6 cm straight retreat needs t ≥ 3.5 s, or the preview is refused.

## Reach
- Straight down only works low: at x ≈ 0.2 the tool cannot point down above z ≈ 0.08. For a
  wrist-camera look use a leaning pose, e.g. TCP [0.16, 0.04, 0.14] with the approach leaning
  50° away from the base (`rh.pose_from_axes(pos, approach, closing)`).

## Black cup, second run (cup at (0.209, 0.054) -> top white paper (0.336, -0.111)): worked
- Rim fit in the scene image: pick() at height 0.045 over the rim's edge pixels gives 6.45 cm, so the
  rim top is at z ≈ 0.050.
- A top-down hover at 0.12 above the cup (x ≈ 0.18) is out of reach, and so is a Cartesian
  preview there from home. Use `move_joints` to the IK solution of a top-down hover at z 0.075
  instead (define the cup with `define_object` first so the path is checked against it).
- Find the screw bosses from the hover with the wrist camera: project rim points every 15°
  (`camera("wrist").project`) and read the angles off. This time they were at ~165° and 255°, so
  the grasp went on the wall at 210° (closing yaw 30°), not on the radial line (195°).
- The first close stopped at a 3.7 cm gap (0.28). A 2 cm lift then finished the close (0.96) and
  the cup was held, turned a little in the jaws. Check the hold by lifting to 0.075 and looking.
- Place: yaw = radial angle of the target, TCP = target - 2.6 cm radially, release at z 0.039
  (about 10° lean, preview warns only), open, straight up to 0.075 in 3.5 s. It landed centred.
- `amp` on PATH is missing and the sandbox hides ../.venv, so run ../.venv/bin/amp unsandboxed.
- Third run (cup turned): the screw bosses line up with the two side tabs and sit 90° apart
  (tab angle + 0/90/180/270). Read the tab angle off the scene image and grasp at tab + 45° on the
  base side. 245° hit a tab and 190° a boss; 162° worked. The stall-then-seat close happened again
  (0.28, then 0.96 after the lift), so expect it. The whole run took ~2.5 min.
- scratch/cup_place.py does the whole cup task in 1–2 calls (see its docstring). Landings were
  12–13 mm to +y in three runs, so PLACE_BIAS now aims 12 mm to -y (tested: landed within 2 mm). The wrist survey
  is still worth a look if the cup has turned: the suggested angle is only a guess.
- Grasp angle without the wrist camera: in 7 runs a grasp at (scene tab angle + 75..135°) on the
  base-facing side was clear of the bosses; tab + ~105° is the safe pick. The tab angle comes from
  cup_measure()["tab_deg"]. Check the wrist feed is live (two frames 1 s apart must differ); a
  frozen feed makes the hold check pass on nothing.

## Pink cube (≈4.4 x 3.7 x 4.4 cm, shiny tape)
- Grasps that worked: straight down near the table (x ≈ 0.27), closing across the 3.7 cm side;
  the jaw gap reads ≈0.037 while held. Use the gap, not `held`/`verify_grasp`, as the hold check.
- Lifting it off the blue block at x ≈ 0.31 failed 3 times: closed at 0.037, slid out on the lift
  (gap → 0). Out there top-down is ~8° out of reach, so the grasp leans and only the upper edges
  bite. Build stacks closer in (x ≤ 0.27) if they must be taken apart again.
- Blue block (5.7 x 3.8 x 2.3) does not fit in the black cup (6.9 cm diagonal vs ~6 cm inside).
