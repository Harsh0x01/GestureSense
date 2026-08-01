"""
GestureSense — Stage 5b: ML gesture classifier (drop-in for gestures.py)
========================================================================
Two parts:

1. Feature engineering shared by training and inference.
   `build_features(landmarks)` turns 21 raw normalized points into 40 numbers:
   for each non-wrist landmark we keep (x, y) measured RELATIVE to the wrist,
   then divide everything by hand size (wrist -> middle-MCP distance):
       * translation-invariant  (hand position on screen doesn't matter)
       * scale-invariant        (near vs far from camera doesn't matter)
       * rotation-invariant     (optional, ON by default) -- the whole hand
         is rotated so the wrist -> middle-PIP axis points straight up
         BEFORE measuring. This is the upgrade over the stage-5 baseline
         (which relied on augmentation to fake rotation invariance): the
         model now sees the same numbers for a peace sign held upright or
         sideways, so it generalizes with far fewer samples.
       * z dropped              (depth is noisy; x/y carry the shape)

2. `MLGestureClassifier` — API-compatible with `gestures.classify_gesture`.
   It takes the same 21-point landmark list and returns the same strings
   (fist/open_palm/thumbs_up/peace/pointing/ok/unknown), so swapping it in is
   a one-line change:
       from gestures import classify_gesture      # rule-based
       ml = MLGestureClassifier("models/gesture_rf.joblib")
       name = ml.predict(landmarks)               # ML-based
   Low-confidence predictions (max prob < CONFIDENCE_MIN) -> "unknown".
   If the model was trained with `--calibrate`, the probabilities are
   well-calibrated, so this threshold really means "95% sure".

3. `EnsembleGestureClassifier` — votes the rules against the ML model:
       * both agree       -> that label
       * rules unsure but ML confident -> trust the ML
       * both disagree with confidence -> "unknown" (too ambiguous to trust)
   This is the "best of both worlds" classifier used by stage 5.
"""

import math

import joblib
import numpy as np

from gestures import classify_gesture

# Which landmarks to keep as features (index -> (x, y) relative to wrist).
WRIST = 0
MIDDLE_MCP = 9
MIDDLE_PIP = 10          # reference axis for rotation normalization
FEATURE_LANDMARKS = range(1, 21)   # all non-wrist landmarks

# Human-readable names, in the exact order build_features() emits them.
FEATURE_COLUMNS = [f"lm{i}_{ax}"
                   for i in FEATURE_LANDMARKS for ax in ("x", "y")]

CONFIDENCE_MIN = 0.6  # below this probability, call it "unknown"


def build_features(landmarks, rotate_normalize=True):
    """landmarks: 21 points with .x/.y/.z (normalized). Returns list[float]."""
    wrist_x, wrist_y = landmarks[WRIST].x, landmarks[WRIST].y
    hand_size = math.hypot(landmarks[MIDDLE_MCP].x - wrist_x,
                           landmarks[MIDDLE_MCP].y - wrist_y)
    if hand_size <= 1e-6:
        return [0.0] * (2 * len(FEATURE_LANDMARKS))

    pts = []
    for i in FEATURE_LANDMARKS:
        pts.append((landmarks[i].x - wrist_x) / hand_size)
        pts.append((landmarks[i].y - wrist_y) / hand_size)

    if not rotate_normalize:
        return pts

    # Reference axis: wrist -> middle PIP. Rotate the hand so this axis
    # points straight up (the "0, -1" direction).
    rx = (landmarks[MIDDLE_PIP].x - wrist_x) / hand_size
    ry = (landmarks[MIDDLE_PIP].y - wrist_y) / hand_size
    theta = math.atan2(ry, rx)                 # current axis angle
    phi = -math.pi / 2.0 - theta               # rotation to "straight up"
    c, s = math.cos(phi), math.sin(phi)

    out = []
    for i in range(0, len(pts), 2):
        x, y = pts[i], pts[i + 1]
        out.append(x * c - y * s)              # rotate (x, y) by phi
        out.append(x * s + y * c)
    return out


class MLGestureClassifier:
    """Thin wrapper making a trained RandomForest look like a rule function."""

    def __init__(self, model_path):
        self._model = joblib.load(model_path)
        self.classes_ = self._model.classes_

    @classmethod
    def load(cls, model_path):
        return cls(model_path)

    def predict(self, landmarks):
        """Returns one of: fist, open_palm, thumbs_up, peace, ..., unknown."""
        features = [build_features(landmarks)]
        probs = self._model.predict_proba(features)[0]
        best_idx = int(np.argmax(probs))
        best_label = self._model.classes_[best_idx]
        best_conf = probs[best_idx]
        return best_label if best_conf >= CONFIDENCE_MIN else "unknown"

    def predict_proba(self, landmarks):
        """Expose raw probabilities for debugging."""
        features = [build_features(landmarks)]
        return self._model.predict_proba(features)[0]


class EnsembleGestureClassifier:
    """Rule-based + ML vote (see module docstring for the decision table)."""

    def __init__(self, model_path=None, ml=None, conf_min=CONFIDENCE_MIN):
        self._ml = ml or MLGestureClassifier(model_path)
        self._rule = classify_gesture
        self._conf_min = conf_min

    @property
    def classes_(self):
        return self._ml.classes_

    def predict(self, landmarks):
        probs = self._ml.predict_proba(landmarks)
        best_idx = int(np.argmax(probs))
        ml_label = self._ml.classes_[best_idx]
        ml_conf = probs[best_idx]
        rule = self._rule(landmarks)
        if rule == ml_label:
            return rule
        if rule == "unknown" and ml_conf >= self._conf_min:
            return ml_label
        return "unknown"

    def predict_proba(self, landmarks):
        return self._ml.predict_proba(landmarks)
