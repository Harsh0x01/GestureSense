"""
GestureSense — shared detector layer (MediaPipe Tasks API)
==========================================================
Why this file exists
--------------------
MediaPipe's pip wheels for Windows / Python 3.13 ship only the *new* Tasks
API (`mediapipe.tasks`); the legacy `mp.solutions` module (used in earlier
stages) is no longer included. To keep the whole project working and
portable, every capture script routes through this one module.

It wraps `HandLandmarker` and `FaceLandmarker` and returns *plain Python
lists of points*, so everything downstream (`gestures.py`,
`face_expression.py`, `fusion.py`) never touches MediaPipe directly.

Output contract
---------------
    HandDetector.detect(rgb) -> list[HandDetection]
        HandDetection.landmarks : list of 21 points, each with .x/.y/.z
                                  (normalized 0..1 coordinates)
        HandDetection.handedness: "Left" / "Right"
        HandDetection.score     : confidence

    FaceDetector.detect(rgb) -> list[FaceDetection]
        FaceDetection.landmarks : list of 468 points
        FaceDetection.blendshapes: {name: score}  (52 ARKit-style coeffs)
        FaceDetection.matrix    : 4x4 ndarray rigid transform of the face
                                  (pose: yaw/pitch/roll — see head_pose.py)
"""

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# The 21-point hand skeleton, as index pairs (same graph the old
# mp.solutions.HAND_CONNECTIONS provided). Draw these to visualize a hand.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]


def _require_model(filename):
    path = os.path.join(_MODEL_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing model {path}. Download it from "
            "https://storage.googleapis.com/mediapipe-models/ ... and place "
            f"it in {_MODEL_DIR}/")
    return path


class HandDetection:
    __slots__ = ("landmarks", "handedness", "score")

    def __init__(self, landmarks, handedness, score):
        self.landmarks = landmarks
        self.handedness = handedness
        self.score = score


class FaceDetection:
    __slots__ = ("landmarks", "blendshapes", "matrix")

    def __init__(self, landmarks, blendshapes, matrix=None):
        self.landmarks = landmarks
        self.blendshapes = blendshapes
        self.matrix = matrix


def _as_matrix(raw):
    """MediaPipe returns the transform as a Matrix container (or ndarray).
    Normalize either into a plain 4x4 float ndarray."""
    data = getattr(raw, "data", raw)
    return np.asarray(data, dtype=float).reshape(4, 4)


def _to_image(rgb_bgr_ish):
    """Wrap an OpenCV (BGR) frame as a MediaPipe Image."""
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_bgr_ish)


class HandDetector:
    """Wraps MediaPipe's HandLandmarker (Tasks API, VIDEO running mode)."""

    def __init__(self, num_hands=2):
        opts = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=_require_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def close(self):
        self._landmarker.close()

    def detect(self, rgb_frame, timestamp_ms):
        """rgb_frame: HxWx3 uint8 array in RGB order. Returns [HandDetection]."""
        result = self._landmarker.detect_for_video(
            _to_image(rgb_frame), timestamp_ms)
        detections = []
        for i, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[i][0].category_name if i < len(
                result.handedness) else "unknown"
            score = result.handedness[i][0].score if i < len(
                result.handedness) else 0.0
            detections.append(HandDetection(landmarks, handedness, score))
        return detections


class FaceDetector:
    """Wraps MediaPipe's FaceLandmarker incl. expression blendshapes."""

    def __init__(self, num_faces=1):
        opts = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=_require_model("face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        self._landmarker.close()

    def detect(self, rgb_frame, timestamp_ms):
        """Returns [FaceDetection]. blendshapes: {name: 0..1 score}."""
        result = self._landmarker.detect_for_video(
            _to_image(rgb_frame), timestamp_ms)
        detections = []
        matrices = list(result.facial_transformation_matrixes or [])
        for i, landmarks in enumerate(result.face_landmarks):
            blendshapes = {}
            if i < len(result.face_blendshapes):
                blendshapes = {c.category_name: c.score
                               for c in result.face_blendshapes[i]}
            matrix = _as_matrix(matrices[i]) if i < len(matrices) else None
            detections.append(FaceDetection(landmarks, blendshapes, matrix))
        return detections


def draw_hand(frame, detection):
    """Draw the 21 landmarks + skeleton for one hand on an RGB frame."""
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in detection.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for (x, y) in pts:
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)


def bbox_of(landmarks):
    """Normalized bounding box (x_min, y_min, x_max, y_max) of a landmark set."""
    xs = [p.x for p in landmarks]
    ys = [p.y for p in landmarks]
    return (min(xs), min(ys), max(xs), max(ys))
