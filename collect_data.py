"""
GestureSense — Stage 5a: gesture data collection
================================================
Records hand landmark coordinates + a class label to a CSV, to feed the
RandomForest trainer (`train_model.py`).

How to use
----------
    python collect_data.py

    Hold your hand in a pose and HOLD a key to record samples continuously:
        1 = fist        2 = open_palm     3 = thumbs_up
        4 = peace       5 = pointing      6 = ok
        7 = unknown      (any other / transitional pose — teaches the model
                           to say "unknown" instead of guessing)
    Other keys:
        c = start a fresh CSV (wipes data/gesture_samples.csv)
        q / ESC = quit

Why raw normalized coordinates?
-------------------------------
We save MediaPipe's raw normalized x,y,z (0..1, per landmark) plus the label.
The *feature engineering* (centering on the wrist, scaling by hand size) is
done later in `gesture_ml.py` — keeping raw data means we can change the
feature recipe without re-collecting anything.

Holding a key records one row per frame, so moving your hand slightly while
holding gives the classifier useful variety (rotations, positions, angles).
"""

import csv
import os
import time

import cv2

from detectors import HandDetector, draw_hand

CLASSES = {"1": "fist", "2": "open_palm", "3": "thumbs_up",
           "4": "peace", "5": "pointing", "6": "ok", "7": "unknown"}

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "gesture_samples.csv")

HEADER = ["label"] + [f"{ax}{i}" for i in range(21) for ax in "xyz"]


def _load_counts():
    """Count rows per class already in the CSV (once, at startup)."""
    counts = {k: 0 for k in CLASSES.values()}
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["label"] in counts:
                    counts[row["label"]] += 1
    return counts


def _append_row(label, landmarks):
    """Append one 63-coordinate row to the CSV (create header if new file)."""
    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        if new_file:
            writer.writeheader()
        row = {"label": label}
        for i, lm in enumerate(landmarks):
            row[f"x{i}"] = round(lm.x, 6)
            row[f"y{i}"] = round(lm.y, 6)
            row[f"z{i}"] = round(lm.z, 6)
        writer.writerow(row)


def main():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = HandDetector(num_hands=1)
    counts = _load_counts()   # loaded once; updated in memory as we record

    try:
        print(f"Recording to {CSV_PATH}")
        print("Keys: 1=fist 2=open_palm 3=thumbs_up 4=peace "
              "5=pointing 6=ok 7=unknown c=clear q=quit")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = hands.detect(rgb, int(time.perf_counter() * 1000))

            if detections:
                draw_hand(frame, detections[0])

            key = cv2.waitKey(1) & 0xFF
            char = chr(key) if key < 256 else ""
            if key == ord("q") or key == 27:
                break
            if char == "c":
                if os.path.exists(CSV_PATH):
                    os.remove(CSV_PATH)
                    counts = {k: 0 for k in CLASSES.values()}
                    print("CSV cleared.")
                continue

            if char in CLASSES and detections:
                _append_row(CLASSES[char], detections[0].landmarks)
                counts[CLASSES[char]] += 1
                print(f"+1 '{CLASSES[char]}'")

            info = "  ".join(f"{k}:{counts[k]}" for k in
                             ["fist", "open_palm", "thumbs_up", "peace",
                              "pointing", "ok", "unknown"])
            cv2.putText(frame, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "hold 1-7 to record | c=clear | q=quit",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("GestureSense - Stage 5a: Data collection", frame)
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
