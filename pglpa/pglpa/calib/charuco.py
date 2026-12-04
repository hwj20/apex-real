"""The ChArUco board that calibrates the ground-truth camera's intrinsics (plan §1, M0). DICT_5X5 so its markers are
never read as the scene's 36h11 tags. Printed at 100 % on Letter: 8 x 10 squares of 25 mm (measure one after
printing and pass --square if the printer scaled it)."""
import cv2

SQUARES = (8, 10)
SQUARE = 0.025
MARKER = 0.018
DICT = cv2.aruco.DICT_5X5_100


def board(square: float = SQUARE):
    return cv2.aruco.CharucoBoard(SQUARES, square, square * MARKER / SQUARE, cv2.aruco.getPredefinedDictionary(DICT))
