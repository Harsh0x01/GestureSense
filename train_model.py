"""
GestureSense — Stage 5c: train the RandomForest gesture classifier
==================================================================
Reads data/gesture_samples.csv (collected with collect_data.py), trains a
RandomForest, evaluates it honestly, and saves the model to
models/gesture_rf.joblib. The model is then usable via
`gesture_ml.MLGestureClassifier` as a drop-in for the rule-based classifier.

Why RandomForest (and not a neural net)?
----------------------------------------
* You will realistically have a few hundred to a few thousand samples.
  A small NN can overfit that easily and needs hyperparameter fiddling;
  RandomForests are robust and get good results with zero tuning.
* Tabular features (40 floats per hand) are exactly what trees are good at.
* Training is ~seconds on a laptop CPU; no GPU.
* You get free diagnostics: per-class precision/recall, feature importances,
  and a confusion matrix.

Data augmentation (why we bother)
--------------------------------
The raw features are translation/scale-invariant and (with rotation
normalization, ON by default) rotation-invariant, but we still augment to
broaden the coverage of the model:
  * rotate each hand by [-30, -15, 15, 30] degrees around the wrist
  * mirror the hand (x flipped), making the model handedness-agnostic
This is cheap and teaches the model invariance it can't infer from a
handful of samples. Toggle with --no-augment.

Honest evaluation
-----------------
Instead of one lucky/unlucky split, we report *stratified 5-fold
cross-validation*: each sample is held out and predicted exactly once, so the
accuracy number is what you can realistically expect on new frames.

Calibrated probabilities (optional)
-----------------------------------
RandomForest probability estimates are notoriously overconfident. With
--calibrate the final model is wrapped in CalibratedClassifierCV (isotonic),
so `predict_proba` reflects real frequencies. That makes the
CONFIDENCE_MIN->"unknown" threshold in gesture_ml.py actually trustworthy.

Usage
-----
    python train_model.py                     # defaults
    python train_model.py --no-augment        # skip augmentation
    python train_model.py --calibrate         # calibrated probabilities
    python train_model.py --no-rotation       # features NOT rotation-aligned
    python train_model.py --data my.csv --out my_model.joblib
"""

import argparse
import csv
import os

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import StratifiedKFold

from gesture_ml import build_features, FEATURE_COLUMNS

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "gesture_samples.csv")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "gesture_rf.joblib")

AUGMENT_ROTATIONS = [0, 15, 30, -15, -30]   # degrees; 0 = original
AUGMENT_MIRROR = True
N_FOLDS = 5


def load_dataset(csv_path, rotate_normalize=True):
    """Return (X, y) engineered feature matrix from the raw-coordinate CSV."""
    if not os.path.exists(csv_path):
        raise SystemExit(
            f"No data at {csv_path}. Run `python collect_data.py` first "
            "and record some samples for each gesture (and 'unknown').")

    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    if len(rows) < 30:
        raise SystemExit(f"Only {len(rows)} samples — collect more first "
                         "(a few hundred is a good starting point).")

    class Pt:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)

    X, y = [], []
    for r in rows:
        landmarks = [Pt(r[f"x{i}"], r[f"y{i}"], r[f"z{i}"]) for i in range(21)]
        X.append(build_features(landmarks, rotate_normalize=rotate_normalize))
        y.append(r["label"])

    X, y = np.asarray(X, dtype=float), np.asarray(y)
    print(f"Loaded {len(X)} real samples across {sorted(set(y))} classes.")
    return X, y


# --- augmentation (pure NumPy, applied in feature space) --------------------
def _rotate2d(xy_pairs, angle_deg):
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    pts = xy_pairs.reshape(-1, 2)
    pts = pts @ np.array([[c, -s], [s, c]])
    return pts.reshape(-1)


def augment(X, y):
    """Return an augmented dataset: rotations + mirror of every sample."""
    out_x, out_y = [], []
    for feats, label in zip(X, y):
        for angle in AUGMENT_ROTATIONS:
            out_x.append(_rotate2d(feats, angle))
            out_y.append(label)
            if AUGMENT_MIRROR:
                mirrored = feats.copy()
                mirrored[0::2] *= -1                      # flip x, keep y
                out_x.append(_rotate2d(mirrored, angle))
                out_y.append(label)
    Xa = np.asarray(out_x, dtype=float)
    ya = np.asarray(out_y)
    print(f"After augmentation: {len(Xa)} samples "
          f"({len(AUGMENT_ROTATIONS) * (2 if AUGMENT_MIRROR else 1)}x).")
    return Xa, ya


def make_rf(calibrate=False):
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if not calibrate:
        return rf
    return CalibratedClassifierCV(
        rf, method="isotonic", cv=3, ensemble=True)


def main():
    ap = argparse.ArgumentParser(description="Train the gesture RandomForest.")
    ap.add_argument("--data", default=DEFAULT_CSV, help="input CSV path")
    ap.add_argument("--out", default=DEFAULT_MODEL, help="output .joblib path")
    ap.add_argument("--no-augment", action="store_true",
                    help="skip rotation/mirror augmentation")
    ap.add_argument("--calibrate", action="store_true",
                    help="calibrate probabilities (CalibratedClassifierCV)")
    ap.add_argument("--no-rotation", action="store_true",
                    help="features NOT rotation-normalized")
    args = ap.parse_args()

    rotate = not args.no_rotation
    X, y = load_dataset(args.data, rotate_normalize=rotate)
    if not args.no_augment:
        X, y = augment(X, y)

    # --- honest evaluation: stratified k-fold ------------------------------
    print(f"\nStratified {N_FOLDS}-fold cross-validation...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof = np.empty(len(y), dtype=object)     # out-of-fold predictions
    for train_idx, test_idx in skf.split(X, y):
        model = make_rf(calibrate=args.calibrate)
        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict(X[test_idx])

    print(f"Cross-validated accuracy: {accuracy_score(y, oof):.2%}")
    print("\nPer-class report (precision / recall / f1):")
    print(classification_report(y, oof, zero_division=0))

    print("Confusion matrix (rows = true, cols = predicted):")
    labels = sorted(set(y))
    cm = confusion_matrix(y, oof, labels=labels)
    width = max(8, max(len(l) for l in labels) + 2)
    print(" " * (width + 2) + "".join(f"{l:>{width}}" for l in labels))
    for row, l in zip(cm, labels):
        print(f"{l:>{width}}" + "".join(f"{c:>{width}}" for c in row))

    # --- final model: trained on EVERYTHING (the one you actually use) -----
    final = make_rf(calibrate=args.calibrate)
    final.fit(X, y)

    # Feature importances live on the base estimator; CalibratedClassifierCV
    # stores one per inner fold.
    if args.calibrate:
        base = final.calibrated_classifiers_[0].estimator
    else:
        base = final
    imps = sorted(zip(FEATURE_COLUMNS, base.feature_importances_),
                  key=lambda t: -t[1])
    print("\nTop feature importances (what the model leans on):")
    for name, imp in imps[:6]:
        print(f"  {name}: {imp:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(final, args.out)
    print(f"\nSaved model to {args.out}")
    if args.calibrate:
        print("NOTE: model is calibrated (isotonic) — 'unknown' threshold "
              "in gesture_ml.py is meaningful.")


if __name__ == "__main__":
    main()
