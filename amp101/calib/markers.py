"""The printed targets: a grid of ArUco markers lying on the table, one small marker taped to the
gripper, and a ChArUco board for lens calibration. scripts/print_markers.py prints them at the
sizes below; measure the printed markers with a ruler and put the real sizes in config/robot.yaml.

Board frame: origin at the bottom-left outer corner of the bottom-left marker (row 0, column 0,
as the page lies the right way up), x to the right, y up the page, z out of the table.
Marker id = first_id + row * cols + col. Corners in ArUco order: top-left, top-right,
bottom-right, bottom-left.
"""

from dataclasses import dataclass

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
TAG_ID = 100  # AprilTag 25h9 tags are reported as 100 + their id
CHESS_ID = 1000  # a checkerboard's inner corners as 1000 + index, one point each
CHESS = None  # (inner corners along, across) of the checkerboard to look for; set from the config's board
CHARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)  # a separate dictionary: never mistaken for the table grid


@dataclass
class Board:
    rows: int = 3
    cols: int = 4
    size: float = 0.05
    sep: float = 0.02
    first_id: int = 0
    chess: tuple | None = None  # a plain checkerboard instead: (inner corners along, across), `size` = one square
    thickness: float = 0.0  # what the board is glued on: the table lies this far under it

    @property
    def ids(self) -> list[int]:
        if self.chess:
            return [CHESS_ID + i for i in range(self.chess[0] * self.chess[1])]
        return [self.first_id + i for i in range(self.rows * self.cols)]

    def corners(self, marker_id: int) -> np.ndarray:
        """(4, 3) corners of one marker in the board frame; (1, 3) for a checkerboard's inner corner."""
        if self.chess:
            r, c = divmod(marker_id - CHESS_ID, self.chess[0])
            return np.array([[c * self.size, (self.chess[1] - 1 - r) * self.size, 0.0]])
        i = marker_id - self.first_id
        r, c = divmod(i, self.cols)
        p = self.size + self.sep
        cx, cy, s = c * p + self.size / 2, r * p + self.size / 2, self.size / 2
        return np.array([[cx - s, cy + s, 0], [cx + s, cy + s, 0], [cx + s, cy - s, 0], [cx - s, cy - s, 0]])

    @property
    def extent(self) -> tuple[float, float]:
        if self.chess:
            return (self.chess[0] - 1) * self.size, (self.chess[1] - 1) * self.size
        return self.cols * self.size + (self.cols - 1) * self.sep, self.rows * self.size + (self.rows - 1) * self.sep


@dataclass
class TagField:
    """Loose tags lying on the table, each where the scene camera measured it: stands in for a Board
    when the wrist camera cannot see a whole board. `tags`: {id: (4, 3) corners in the base frame}."""

    tags: dict

    @property
    def ids(self) -> list[int]:
        return sorted(self.tags)

    def corners(self, marker_id: int) -> np.ndarray:
        return np.asarray(self.tags[marker_id], float)


def square_corners(size: float) -> np.ndarray:
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])


_detector = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())
_detector_params = _detector.getDetectorParameters()
_detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_detector.setDetectorParameters(_detector_params)


_tag_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9), _detector_params)


def _chess_corners(gray, pattern) -> np.ndarray | None:
    ok, c = cv2.findChessboardCornersSB(gray, pattern)
    if not ok:
        return None
    c = c.reshape(-1, 2).astype(np.float64)
    # the detector may start from either end: start at the end whose outer corner square is black
    # (opposite corner squares differ when the board has an odd and an even number of inner corners)
    n = pattern[0]
    a = c[0] - 0.5 * (c[1] - c[0]) - 0.5 * (c[n] - c[0])
    b = c[-1] - 0.5 * (c[-2] - c[-1]) - 0.5 * (c[-1 - n] - c[-1])
    h, w = gray.shape
    val = [float(gray[int(np.clip(p[1], 0, h - 1)), int(np.clip(p[0], 0, w - 1))]) for p in (a, b)]
    return c[::-1] if val[0] > val[1] else c


def detect(img, chess: bool = True) -> dict[int, np.ndarray]:
    """Markers in an image: {id: (4, 2) pixel corners} for ArUco 4x4 (id) and AprilTag 25h9
    (TAG_ID + id), and {CHESS_ID + i: (1, 2)} for the checkerboard's inner corners."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    out = {}
    for det, base in ((_detector, 0), (_tag_detector, TAG_ID)):
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            out.update({base + int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)})
    if CHESS and chess:
        c = _chess_corners(gray, tuple(CHESS))
        if c is not None:
            out.update({CHESS_ID + i: p.reshape(1, 2) for i, p in enumerate(c)})
    return out


def board_points(board: Board, dets: dict) -> tuple[np.ndarray, np.ndarray]:
    """Matched (N, 3) board-frame points and (N, 2) pixels for the board's markers in `dets`."""
    obj, img = [], []
    for mid in board.ids:
        if mid in dets:
            obj.append(board.corners(mid))
            img.append(dets[mid])
    if not obj:
        return np.zeros((0, 3)), np.zeros((0, 2))
    return np.vstack(obj), np.vstack(img)


def charuco_board(squares=(7, 5), square: float = 0.035, marker: float = 0.026):
    return cv2.aruco.CharucoBoard(squares, square, marker, CHARUCO_DICT)
