"""
GestureSense — Stage 5c: sample cleaner (SkeletonViewer)
========================================================
Browse the collected `gesture_samples.csv` one hand skeleton at a time and
delete bad samples ('d'). Great for removing frames where your hand was
half-out-of-frame or in the wrong pose.

How to use
----------
    python data_cleaner.py [data/gesture_samples.csv]

    <-  ->        previous / next sample
    d             delete the sample shown (mark it for removal)
    q / ESC       save and quit (rewrites the CSV)

The CSV is only rewritten when you quit, so pressing q without deleting
anything is a no-op.

Why a GUI instead of editing the CSV by hand?
---------------------------------------------
Rows are raw 0..1 normalized coordinates — unreadable as numbers. This tool
draws each sample as a skeleton so you can *see* what the model is going to
learn from, then drops the bad apples before training.
"""

import argparse
import csv
import os

import cv2
import numpy as np

from detectors import HAND_CONNECTIONS
from train_model import DEFAULT_CSV

WINDOW_W, WINDOW_H = 640, 480
PAD = 60


def _load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _points(row):
    return [(float(row[f"x{i}"]), float(row[f"y{i}"])) for i in range(21)]


def _draw(canvas, pts, label, index, total):
    """Draw one skeleton, fitted to the canvas, plus label + counter."""
    canvas.fill(20)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    scale = (min(WINDOW_W, WINDOW_H) - 2 * PAD) / span
    ox = (WINDOW_W - scale * (max(xs) + min(xs))) / 2.0
    oy = (WINDOW_H - scale * (max(ys) + min(ys))) / 2.0

    def to_px(p):
        return (int(ox + scale * p[0]),
                int(WINDOW_H - (oy + scale * p[1])))  # flip y -> screen coords

    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, to_px(pts[a]), to_px(pts[b]),
                 (90, 200, 90), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(canvas, to_px(p), 4, (70, 130, 255), -1, cv2.LINE_AA)

    cv2.putText(canvas, f"{label}  [{index + 1}/{total}]",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                1, cv2.LINE_AA)
    cv2.putText(canvas, "< -> browse   d = delete   q = save & quit",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200),
                1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Browse/delete gesture samples.")
    ap.add_argument("path", nargs="?", default=DEFAULT_CSV)
    args = ap.parse_args()

    if not os.path.exists(args.path):
        raise SystemExit(f"No such file: {args.path}")

    rows = _load(args.path)
    if not rows:
        raise SystemExit("CSV is empty — nothing to clean.")

    print(f"Loaded {len(rows)} samples from {args.path}")
    print("< -> browse, d = delete, q/ESC = save & quit")

    idx = 0
    while True:
        canvas = np.zeros((WINDOW_H, WINDOW_W, 3), dtype=np.uint8)
        _draw(canvas, _points(rows[idx]), rows[idx]["label"], idx, len(rows))
        cv2.imshow("GestureSense - Stage 5c: Sample cleaner", canvas)

        key = cv2.waitKey(0) & 0xFFFF
        if key in (ord("q"), 27):
            break
        if key == ord("d"):
            print(f"  deleted sample {idx + 1} ({rows[idx]['label']})")
            del rows[idx]
            if not rows:
                print("Deleted everything — CSV will be emptied on quit.")
                idx = 0
                continue
            idx = min(idx, len(rows) - 1)
        elif key in (ord(","), 81, 2424832):        # left arrow / comma
            idx = (idx - 1) % len(rows)
        elif key in (ord("."), 83, 2555904):        # right arrow / period
            idx = (idx + 1) % len(rows)

    cv2.destroyAllWindows()

    header = ["label"] + [f"{ax}{i}" for i in range(21) for ax in "xyz"]
    with open(args.path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Saved {len(rows)} samples back to {args.path}")


if __name__ == "__main__":
    main()
