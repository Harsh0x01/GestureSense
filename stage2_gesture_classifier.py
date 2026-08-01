"""
GestureSense — Stage 2: live gesture overlay
============================================
Video capture loop that runs the hand detector and paints each detected
gesture's name above the hand. Classification lives in `gestures.py` (pure,
testable); detection lives in `detectors.py` (Tasks API wrapper).

Run:  python stage2_gesture_classifier.py      (press 'q' or ESC to quit)
"""

import time

import cv2

from detectors import HandDetector, draw_hand, bbox_of
from gestures import classify_gesture, describe_finger_state

GESTURE_COLOR = {"unknown": (0, 0, 255), "peace": (0, 255, 255)}


def draw_gesture_label(frame, landmarks, name):
    """Gesture name + raw finger states just above the hand's bounding box."""
    h, w = frame.shape[:2]
    x_min, y_min, _, _ = bbox_of(landmarks)
    label_y = max(24, int(y_min * h) - 12)

    color = GESTURE_COLOR.get(name, (0, 255, 0))
    cv2.putText(frame, f"gesture: {name}", (int(x_min * w), label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, describe_finger_state(landmarks),
                (int(x_min * w), label_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = HandDetector(num_hands=2)
    last_names = ["", ""]  # per-hand, so we only print when the label changes

    try:
        print("Live feed open. Press 'q' or ESC in the window to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab a frame.")
                break

            frame = cv2.flip(frame, 1)  # selfie view

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = hands.detect(rgb, int(time.perf_counter() * 1000))

            for hand_idx, detection in enumerate(detections):
                draw_hand(frame, detection)
                name = classify_gesture(detection.landmarks)
                draw_gesture_label(frame, detection.landmarks, name)

                if name != last_names[hand_idx]:
                    print(f"hand {hand_idx}: {name}")
                    last_names[hand_idx] = name

            status = (f"hands: {len(detections)}" if detections
                      else "hands: 0 (no hand detected -> unknown)")
            if not detections:
                last_names = ["", ""]  # reset so next detection prints again

            cv2.putText(frame, status + "  |  q / ESC to quit", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1,
                        cv2.LINE_AA)

            cv2.imshow("GestureSense - Stage 2: Gestures", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
