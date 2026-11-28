"""Print the calibration targets at true size (300 dpi PNGs; print at 100 %, "actual size").

  board.png          the 3x4 ArUco grid that lies on the table (A4 landscape: 26 x 19 cm of markers)
  gripper_marker.png ArUco id 40, 3 cm: tape it flat on the gripper's outer face
  charuco.png        the ChArUco board for lens calibration (stick it on something flat)

Measure each printed marker's black square with a ruler and put the real sizes in
config/robot.yaml (calibration.board.size / .sep, gripper_marker.size, charuco.square / .marker).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amp101.calib.markers import DICT, Board, charuco_board  # noqa: E402

DPI = 300
MM = DPI / 25.4


def px(m: float) -> int:
    return int(round(m * 1000 * MM))


def board_png(b: Board) -> np.ndarray:
    w, h = b.extent
    margin = px(0.01)
    img = np.full((px(h) + 2 * margin, px(w) + 2 * margin), 255, np.uint8)
    for mid in b.ids:
        c = b.corners(mid)
        x0, y_top = c[0, 0], c[0, 1]  # top-left corner, board frame (y up)
        u0, v0 = margin + px(x0), margin + px(h - y_top)
        img[v0 : v0 + px(b.size), u0 : u0 + px(b.size)] = cv2.aruco.generateImageMarker(DICT, mid, px(b.size))
    cv2.putText(img, f"SO-101 table board, ids {b.ids[0]}-{b.ids[-1]}: any orientation; tape it flat; it must not move after calibration", (margin, img.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)  # fmt: skip
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="markers")
    p.add_argument("--config", help="take the board's rows, cols, marker size and gap from this config (calibration.board)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board = Board()
    if a.config:
        from amp101.session import load_config

        board = Board(**load_config(a.config)["calibration"]["board"])
    w, h = board.extent
    fits = w <= 0.277 + 1e-9 and h <= 0.190 + 1e-9  # A4 landscape less 1 cm a side that printers cannot reach
    tight = fits and (w > 0.267 or h > 0.180)
    print(f"board: {board.rows} x {board.cols} markers of {board.size * 1000:.0f} mm, {w * 100:.1f} x {h * 100:.1f} cm: "
          + ("TOO BIG for A4 at 100 %: fewer or smaller markers" if not fits else
             "fits A4 landscape, only just: print at 100 % ('actual size'), never 'fit to page'; the white border gets cut a little" if tight else
             "fits A4 landscape at 100 %"))  # fmt: skip
    cv2.imwrite(str(out / "board.png"), board_png(board))
    gm = np.full((px(0.05), px(0.05)), 255, np.uint8)
    o = (gm.shape[0] - px(0.03)) // 2
    gm[o : o + px(0.03), o : o + px(0.03)] = cv2.aruco.generateImageMarker(DICT, 40, px(0.03))
    cv2.imwrite(str(out / "gripper_marker.png"), gm)
    b = charuco_board()
    cv2.imwrite(str(out / "charuco.png"), b.generateImage((px(0.035 * 7) + 2 * px(0.01), px(0.035 * 5) + 2 * px(0.01)), marginSize=px(0.01)))
    for f in sorted(out.glob("*.png")):
        print(f"{f}  (print at 100 %, {DPI} dpi)")


if __name__ == "__main__":
    main()
