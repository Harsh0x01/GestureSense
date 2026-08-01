"""
GestureSense — Stage 1: hand landmark sanity check
===================================================
Proves the end-to-end pipeline works:
  OpenCV reads a webcam frame  ->  MediaPipe finds hand landmarks
  ->  landmarks drawn on the live feed  ->  one hand's coordinates printed.

Detection now goes through `detectors.py`, which wraps MediaPipe's Tasks API
(the modern `mediapipe.tasks` — the legacy `mp.solutions` module is not
shipped in current Windows/Python 3.13 wheels).

Run it, show your hand to the camera, press 'q' (or ESC) to quit.

Concepts
--------
* NORMALIZED coordinates: MediaPipe returns x, y in [0, 1] relative to the
  image width/height (0,0 = top-left). To draw you multiply back by the
  frame size:  pixel_x = x * width.
* The 21 hand landmarks: index 0 = wrist, then 4 points per finger —
  1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky (tip = highest).
* z = approximate depth relative to the wrist, in image-width units.
"""

import time

import cv2

from detectors import HandDetector, draw_hand, HAND_CONNECTIONS

PRINT_EVERY_N_FRAMES = 30  # print coords ~once a second instead of every frame

LANDMARK_LABELS = [
    "0 wrist", "1 thumb", "2 thumb", "3 thumb", "4 thumb_tip",
    "5 index", "6 index", "7 index", "8 index_tip",
    "9 middle", "10 middle", "11 middle", "12 middle_tip",
    "13 ring", "14 ring", "15 ring", "16 ring_tip",
    "17 pinky", "18 pinky", "19 pinky", "20 pinky_tip",
]


def main():
    cap = cv2.VideoCapture(0)  # 0 = first/default camera
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0. Try another index.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = HandDetector(num_hands=2)
    frame_count = 0
    print("Live feed open. Press 'q' or ESC in the window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab a frame from the camera.")
                break

            frame = cv2.flip(frame, 1)  # selfie view
            frame_count += 1

            # MediaPipe Tasks wants RGB; keep `frame` BGR for drawing/display.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = hands.detect(rgb, int(time.perf_counter() * 1000))

            for detection in detections:
                draw_hand(frame, detection)

                # Throttled print of the first hand's raw coordinates.
                if frame_count % PRINT_EVERY_N_FRAMES == 0:
                    print(f"\n--- frame {frame_count}: "
                          f"{len(detections)} hand(s) in frame ---")
                    for i, lm in enumerate(detection.landmarks):
                        print(f"  {LANDMARK_LABELS[i]:12s}  "
                              f"x={lm.x:6.3f}  y={lm.y:6.3f}  z={lm.z:+7.3f}")

            h, w = frame.shape[:2]
            cv2.putText(frame, f"hands: {len(detections)}   |   q / ESC to quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("GestureSense - Stage 1: Hand Landmarks", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
