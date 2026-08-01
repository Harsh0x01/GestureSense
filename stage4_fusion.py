"""
GestureSense — Stage 4: fusion demo (shared pipeline)
=====================================================
Runs the full FramePipeline (hand + face + motion + head pose + gaze),
builds one CombinedState per frame, and dispatches events to an EventBus
whose rules are declared entirely in config.yaml:

    - on: "combo_enter:thumbs_up+happy"
      action: {action: print}
    - on: "combo_enter:*"
      action: {action: log_jsonl, path: data/combos.jsonl}
    - on: "combo_enter:peace+*"
      action: {action: key, key: arrow_right}      # (presentation nav)

Add or change triggers by editing config.yaml — no code changes needed.
The fused label (EXPRESSION + GESTURE) is painted large in the center.

Run:  python stage4_fusion.py      (press 'q' or ESC to quit)
"""

import time

import cv2

import config
from actions import make_action
from detectors import draw_hand, bbox_of
from events import EventBus
from gestures import classify_gesture
from pipeline import FramePipeline, create_detectors, run_live


def _draw_hands(frame, pipe):
    for detection in pipe.last_hands:
        draw_hand(frame, detection)
        x_min, y_min, _, _ = bbox_of(detection.landmarks)
        cv2.putText(frame, classify_gesture(detection.landmarks),
                    (int(x_min * frame.shape[1]),
                     max(24, int(y_min * frame.shape[0]) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)


def _draw_status(frame, state, now, banner_name, banner_ts):
    import math
    h, w = frame.shape[:2]

    shown_expr = state.expression if state.face_present else "no_face"
    shown_gest = state.gesture if state.hand_present else "no_hand"
    big = f"{shown_expr.upper()} + {shown_gest.upper()}"
    (tw, th), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cx = w // 2
    cv2.rectangle(frame, (cx - tw // 2 - 10, 20), (cx + tw // 2 + 10, 60),
                  (0, 0, 0), -1)
    cv2.putText(frame, big, (cx - tw // 2, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2, cv2.LINE_AA)

    pose = state.head_pose
    if pose:
        pose_txt = (f"yaw {math.degrees(pose['yaw_rad']):+5.0f}  "
                    f"pitch {math.degrees(pose['pitch_rad']):+5.0f}  "
                    f"roll {math.degrees(pose['roll_rad']):+5.0f} deg")
    else:
        pose_txt = "no face"
    cv2.putText(frame, f"gaze: {state.gaze or '-'}   |   head {pose_txt}",
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1,
                cv2.LINE_AA)
    cv2.putText(frame, f"motion: {state.motion or '-'}   "
                       f"head motion: {state.head_motion or '-'}",
                (10, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1,
                cv2.LINE_AA)

    if banner_name and now - banner_ts <= 0.6:
        cv2.putText(frame, f"EVENT: {banner_name}", (10, h - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                    cv2.LINE_AA)


def main():
    cfg = config.load_config()

    # Rules live in config.yaml: build the bus once, dispatch every frame.
    bus = EventBus()
    for rule in cfg.get("events", []):
        bus.subscribe(rule["on"], make_action(rule["action"]))

    hands, face = create_detectors(cfg)
    pipe = FramePipeline(cfg, hand_detector=hands, face_detector=face)
    banner = {"name": None, "ts": 0.0}
    prev_ts = time.perf_counter()

    try:
        def process_frame(frame, ts_ms, ts_s):
            nonlocal prev_ts
            state, events = pipe.process(frame, ts_ms)
            for ev in events:
                bus.dispatch(ev)
                print(f"[event] {ev.name}")
                if ev.name.startswith(("motion:", "combo_enter:", "nod",
                                       "shake", "tilt")):
                    banner["name"], banner["ts"] = ev.name, ts_s

            _draw_hands(frame, pipe)
            _draw_status(frame, state, ts_s, banner["name"], banner["ts"])

            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_ts)
            prev_ts = now
            cv2.putText(frame, f"fps: {fps:4.1f}   |   q / ESC to quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)
            return frame

        run_live(cfg, process_frame, "GestureSense - Stage 4: Fused state")
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
