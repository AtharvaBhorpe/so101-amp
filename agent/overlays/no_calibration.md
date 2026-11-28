**No camera calibration.** Observations give each camera's name and image size but no
intrinsics or poses: `camera()`, `pick()`, `annotate()` and `object_at_pixel()` are refused, so a
pixel cannot be turned into a 3D point. What remains: the images, the robot's state, its
kinematics (`fk`, `ik`) and checks. You may calibrate yourself from what you see.
