"""
GestureSense — Stage 6: dynamic signals demo (shared pipeline)
=============================================================
All the signals beyond the static pose classifiers, on one screen:

    * hand:  per-hand gesture labels + swipes / push / pull
    * face:  expression + yaw/pitch/roll + nod / shake / tilt + gaze

Uses the shared FramePipeline, so it shows exactly what stage 4 fuses —
but this stage is the *tuning* view: nothing is hidden, every signal has a
readout, and thresholds come from config.yaml.

Run:  python stage6_dynamic.py      (press 'q' or ESC to quit)
"""

import math
import time

import cv2

import config
from detectors import draw_hand, bbox_of
from gestures import classify_gesture
from pipeline import FramePipeline, create_detectors, run_live


def _draw(frame, pipe, state, ts_s, banner):
    h = frame.shape[0]

    # Per-hand raw labels + skeletons.
    for detection in pipe.last_hands:
        draw_hand(frame, detection)
        x_min, y_min, _, _ = bbox_of(detection.landmarks)
        cv2.putText(frame, classify_gesture(detection.landmarks),
                    (int(x_min * frame.shape[1]),
                     max(24, int(y_min * h) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

    pose = state.head_pose
    if pose:
        pose_txt = (f"yaw {math.degrees(pose['yaw_rad']):+5.0f} deg  "
                    f"pitch {math.degrees(pose['pitch_rad']):+5.0f} deg  "
                    f"roll {math.degrees(pose['roll_rad']):+5.0f} deg")
    else:
        pose_txt = "head: none"
    cv2.putText(frame, f"expr: {state.expression}   gaze: {state.gaze or '-'}",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 1,
                cv2.LINE_AA)
    cv2.putText(frame, pose_txt, (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"motion: {state.motion or '-'}   "
                       f"head motion: {state.head_motion or '-'}",
                (10, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 1,
                cv2.LINE_AA)

    name, ts = banner["name"], banner["ts"]
    if name and ts_s - ts <= 0.6:
        cv2.putText(frame, f"EVENT: {name}", (10, h - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                    cv2.LINE_AA)


def main():
    cfg = config.load_config()
    hands, face = create_detectors(cfg)
    pipe = FramePipeline(cfg, hand_detector=hands, face_detector=face)
    banner = {"name": None, "ts": 0.0}
    prev_ts = time.perf_counter()

    try:
        def process_frame(frame, ts_ms, ts_s):
            nonlocal prev_ts
            state, events = pipe.process(frame, ts_ms)
            for ev in events:
                print(f"[event] {ev.name}")
                if ev.name.startswith(("motion:", "nod", "shake", "tilt")):
                    banner["name"], banner["ts"] = ev.name, ts_s

            _draw(frame, pipe, state, ts_s, banner)

            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_ts)
            prev_ts = now
            cv2.putText(frame, f"fps: {fps:4.1f}   |   q / ESC to quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)
            return frame

        run_live(cfg, process_frame, "GestureSense - Stage 6: Dynamic signals")
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
