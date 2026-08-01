"""
GestureSense — Stage 3: facial expression alongside hand gestures
=================================================================
Runs FaceLandmarker (478 landmarks + 52 blendshapes) and HandLandmarker on
the same live feed. Expressions come from `face_expression.py` (rules over
MediaPipe's blendshapes — see that module for the heuristic-vs-FER tradeoff).

New in this pass
----------------
* Temporal smoothing (`smoothing.StableLabel`) on gesture + expression so
  single noisy frames don't flip the labels on screen.
* A live metrics readout (smile/frown/brow/eye scores) at the bottom so you
  can see what the expression thresholds are actually looking at and tune
  `face_expression.py` to your face.

Performance
-----------
Detection runs on a downscaled copy (PROCESS_W); normalized landmarks are
re-projected onto the full-size display frame. PROCESS_EVERY_N_FRAMES skips
model inference on some frames and reuses the last result; set it to 2-3 if
the on-screen FPS meter is low.

Run:  python stage3_face_expression.py      (press 'q' or ESC to quit)
"""

import time

import cv2

from detectors import HandDetector, FaceDetector, draw_hand, bbox_of
from gestures import classify_gesture
from face_expression import classify_expression, expression_metrics
from smoothing import StableLabel

# --- tuning ----------------------------------------------------------------
PROCESS_W = 640             # detection resolution width (height auto-kept)
PROCESS_EVERY_N_FRAMES = 1  # set to 2/3 if the FPS meter shows low values
SMOOTH_WINDOW = 5           # frames of memory for the label smoothers

FACE_KEY_POINTS = [1, 0, 17, 13, 14, 33, 133, 263, 362, 159, 386, 70, 300]


def draw_face_points(frame, face):
    h, w = frame.shape[:2]
    for i in FACE_KEY_POINTS:
        p = face.landmarks[i]
        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, (255, 0, 0), -1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = HandDetector(num_hands=2)
    face = FaceDetector(num_faces=1)

    last_hands, last_faces = [], []
    gesture_smoother = StableLabel(SMOOTH_WINDOW)   # for the primary hand
    expr_smoother = StableLabel(SMOOTH_WINDOW)
    last_expr = None
    prev_ts = time.perf_counter()

    try:
        print("Live feed open. Press 'q' or ESC in the window to quit.")
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab a frame.")
                break
            frame = cv2.flip(frame, 1)
            frame_no += 1

            # --- detection (optionally frame-skipped) ----------------------
            if frame_no % PROCESS_EVERY_N_FRAMES == 0:
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (PROCESS_W, int(h * PROCESS_W / w)))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                ts = int(time.perf_counter() * 1000)
                last_hands = hands.detect(rgb, ts)
                last_faces = face.detect(rgb, ts)

            # --- classify (smoothed for the primary hand + face) -----------
            if last_hands:
                gesture = gesture_smoother.update(
                    classify_gesture(last_hands[0].landmarks))
            else:
                gesture_smoother.update(None)   # hand gone -> reset memory
                gesture = None

            if last_faces:
                expr = expr_smoother.update(
                    classify_expression(last_faces[0].blendshapes))
            else:
                expr_smoother.update(None)
                expr = None

            if expr != last_expr:
                print(f"expression: {expr}")
                last_expr = expr

            # --- draw -------------------------------------------------------
            for i, detection in enumerate(last_hands):
                draw_hand(frame, detection)
                label = gesture if i == 0 else classify_gesture(
                    detection.landmarks)
                x_min, y_min, _, _ = bbox_of(detection.landmarks)
                cv2.putText(frame, label,
                            (int(x_min * frame.shape[1]),
                             max(24, int(y_min * frame.shape[0]) - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 0, 255) if label == "unknown" else (0, 255, 0),
                            2, cv2.LINE_AA)

            if last_faces:
                draw_face_points(frame, last_faces[0])

            # --- status, FPS, and tuning readout ---------------------------
            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_ts)
            prev_ts = now
            cv2.putText(frame, f"fps: {fps:4.1f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.putText(frame,
                        f"gesture: {gesture}   expression: {expr}   |   "
                        f"q / ESC to quit",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)

            if last_faces:
                m = expression_metrics(last_faces[0].blendshapes)
                metric_txt = ("  ".join(
                    f"{k}:{m[k]:.2f}" for k in
                    ["smile", "frown", "brow_down", "brow_up", "wide_eyes"]))
                cv2.putText(frame, metric_txt, (10, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                            cv2.LINE_AA)

            cv2.imshow("GestureSense - Stage 3: Face + Hands", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        hands.close()
        face.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
