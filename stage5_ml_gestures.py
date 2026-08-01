"""
GestureSense — Stage 5d: ML-powered gesture demo
================================================
The SAME loop as Stage 2, with the classifier swapped from rules to the
trained RandomForest. The only change is the classifier line:

    # rule-based:
    #   from gestures import classify_gesture
    #   name = classify_gesture(detection.landmarks)

    from gesture_ml import EnsembleGestureClassifier
    name = ensemble.predict(detection.landmarks)

`EnsembleGestureClassifier` (rules + ML, see gesture_ml.py) returns the same
strings (fist/open_palm/thumbs_up/peace/pointing/ok/unknown), so nothing else
in the pipeline changes. It shows the ML probability under the label and the
rule label in the corner — so you can see when the two disagree.

Run:  python stage5_ml_gestures.py      (press 'q' or ESC to quit)
"""

import os
import time

import cv2

from detectors import HandDetector, draw_hand, bbox_of

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "gesture_rf.joblib")


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"No model at {MODEL_PATH}.\n"
            "1) python collect_data.py    (record labeled samples)\n"
            "2) python train_model.py     (trains and saves the model)\n"
            "3) run this script again.")

    from gesture_ml import EnsembleGestureClassifier
    from gestures import classify_gesture
    ensemble = EnsembleGestureClassifier(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = HandDetector(num_hands=2)
    try:
        print("Live feed open. Press 'q' or ESC in the window to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = hands.detect(rgb, int(time.perf_counter() * 1000))

            for detection in detections:
                draw_hand(frame, detection)
                name = ensemble.predict(detection.landmarks)  # <-- the swap
                conf = max(ensemble.predict_proba(detection.landmarks))
                rule = classify_gesture(detection.landmarks)
                x_min, y_min, _, _ = bbox_of(detection.landmarks)
                label_y = max(24, int(y_min * frame.shape[0]) - 12)
                cv2.putText(frame, name,
                            (int(x_min * frame.shape[1]), label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 0, 255) if name == "unknown" else (0, 255, 0),
                            2, cv2.LINE_AA)
                cv2.putText(frame, f"conf: {conf:.0%} | rules: {rule}",
                            (int(x_min * frame.shape[1]), label_y + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

            cv2.putText(frame, f"hands: {len(detections)}   |   q / ESC to quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("GestureSense - Stage 5: ML gestures", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
