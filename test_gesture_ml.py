"""GestureSense — tests for the ML layer (gesture_ml.py).

Run:  python test_gesture_ml.py
"""

import math
import os
import tempfile

import joblib
from sklearn.ensemble import RandomForestClassifier

from gesture_ml import (MLGestureClassifier, EnsembleGestureClassifier,
                        build_features, FEATURE_COLUMNS)
from test_gestures import _expect

# Number of features = 20 landmarks * (x, y).
EXPECTED_FEATURES = 40


class Pt:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def _allclose(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def _pts(coords):
    """coords: list of (x, y) tuples -> list of Pt."""
    return [Pt(x, y) for x, y in coords]


def _open_hand():
    """A roughly upright open hand (palm facing camera, fingers up)."""
    return _pts([
        (0.50, 0.90),   # 0 wrist
        (0.40, 0.65),   # 1 thumb CMC
        (0.38, 0.55),   # 2 thumb MCP
        (0.40, 0.47),   # 3 thumb IP
        (0.43, 0.40),   # 4 thumb tip
        (0.42, 0.35),   # 5 index MCP
        (0.38, 0.22),   # 6 index PIP
        (0.36, 0.10),   # 7 index DIP
        (0.35, 0.03),   # 8 index tip
        (0.50, 0.30),   # 9 middle MCP
        (0.50, 0.15),   # 10 middle PIP
        (0.50, 0.06),   # 11 middle DIP
        (0.50, 0.00),   # 12 middle tip
        (0.58, 0.35),   # 13 ring MCP
        (0.61, 0.22),   # 14 ring PIP
        (0.63, 0.10),   # 15 ring DIP
        (0.64, 0.03),   # 16 ring tip
        (0.67, 0.40),   # 17 pinky MCP
        (0.71, 0.30),   # 18 pinky PIP
        (0.74, 0.22),   # 19 pinky DIP
        (0.76, 0.18),   # 20 pinky tip
    ])


def _fist_hand():
    """Fingers curled down, resting near the palm."""
    return _pts([
        (0.50, 0.90), (0.42, 0.70), (0.40, 0.62), (0.41, 0.55),
        (0.43, 0.48), (0.42, 0.55), (0.40, 0.50), (0.39, 0.47),
        (0.38, 0.45), (0.50, 0.55), (0.50, 0.48), (0.50, 0.45),
        (0.50, 0.43), (0.58, 0.55), (0.60, 0.50), (0.61, 0.47),
        (0.62, 0.45), (0.65, 0.58), (0.67, 0.52), (0.68, 0.49),
        (0.69, 0.47),
    ])


def _rotate_about_wrist(landmarks, degrees):
    """Rotate every landmark around the wrist by `degrees`."""
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    wx, wy = landmarks[0].x, landmarks[0].y
    out = []
    for lm in landmarks:
        dx, dy = lm.x - wx, lm.y - wy
        out.append(Pt(wx + dx * c - dy * s, wy + dx * s + dy * c, lm.z))
    return out


class _FakeML:
    """Duck-typed stand-in for MLGestureClassifier (for ensemble tests)."""

    def __init__(self, classes_, probs_for):
        self.classes_ = classes_
        self._probs_for = probs_for

    def predict_proba(self, landmarks):
        return self._probs_for


def main():
    # --- build_features: shape and translation/rotation invariance ---------
    feats = build_features(_open_hand())
    _expect(len(feats), EXPECTED_FEATURES, "feature count")
    _expect(len(FEATURE_COLUMNS), EXPECTED_FEATURES, "column names count")

    shifted = _pts([(p[0] + 0.3, p[1] - 0.2) for p in
                    [(lm.x, lm.y) for lm in _open_hand()]])
    _expect(_allclose(build_features(shifted), feats),
            True, "translation invariance")

    for deg in (45, 90, 180, -30):
        rotated = _rotate_about_wrist(_open_hand(), deg)
        _expect(_allclose(build_features(rotated), feats),
                True, f"rotation invariance ({deg} deg)")

    # A degenerate hand (zero size) returns zeros, doesn't crash.
    degenerate = [Pt(0.5, 0.5)] * 21
    _expect(build_features(degenerate), [0.0] * EXPECTED_FEATURES,
            "degenerate hand -> zeros")

    # --- MLGestureClassifier: train a tiny forest, predict from it ---------
    open_feats = build_features(_open_hand())
    fist_feats = build_features(_fist_hand())
    X = [open_feats, fist_feats, open_feats, fist_feats]
    y = ["open_palm", "fist", "open_palm", "fist"]
    rf = RandomForestClassifier(n_estimators=10, random_state=1)
    rf.fit(X, y)

    tmp = tempfile.NamedTemporaryFile(suffix=".joblib", delete=False)
    joblib.dump(rf, tmp.name)
    tmp.close()
    try:
        ml = MLGestureClassifier(tmp.name)
        _expect(ml.predict(_open_hand()), "open_palm", "ML predicts open_palm")
        _expect(ml.predict(_fist_hand()), "fist", "ML predicts fist")
        probs = ml.predict_proba(_open_hand())
        _expect(len(probs), 2, "predict_proba has one value per class")
    finally:
        os.unlink(tmp.name)

    # --- Ensemble vote logic (rules injected as a fake ML) -----------------
    # Both agree -> label. Use real hands: rules and a perfect ML both say
    # open_palm for _open_hand().
    agree_ml = _FakeML(["fist", "open_palm"], [0.05, 0.95])
    ens = EnsembleGestureClassifier(ml=agree_ml)
    _expect(ens.predict(_open_hand()), "open_palm",
            "ensemble: rules + ML agree")

    # Rules say "unknown", ML confident -> trust ML.
    confident_ml = _FakeML(["fist", "open_palm"], [0.98, 0.02])
    weird = _fist_hand()  # rules don't know this one as a fist? force below
    ens = EnsembleGestureClassifier(ml=confident_ml)
    # monkeypatch the rule to be unsure, independent of hand shape
    ens._rule = lambda lm: "unknown"
    _expect(ens.predict(weird), "fist",
            "ensemble: rules unsure, ML confident -> ML")

    # Both disagree with confidence -> "unknown" (too ambiguous).
    tie_ml = _FakeML(["fist", "open_palm"], [0.51, 0.49])
    ens = EnsembleGestureClassifier(ml=tie_ml)
    ens._rule = lambda lm: "open_palm"
    _expect(ens.predict(_fist_hand()), "unknown",
            "ensemble: rules+ML disagree -> unknown")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
