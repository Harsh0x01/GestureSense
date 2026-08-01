"""
GestureSense — session recorder
===============================
Captures an annotated session to disk for later replay and verification:

    data/sessions/<timestamp>/
        session.mp4     the exact frames that were processed (same as shown)
        states.jsonl    the full CombinedState for every frame
        events.jsonl    every event that fired (combo enter/leave, motion...)

Because detection and annotation run through the shared FramePipeline, a
recording is a faithful ground-truth file: `replay.py --check` re-runs the
SAME pipeline over session.mp4 and reports where detection and annotation
agree — the project's deterministic integration test.

Usage
-----
    python recorder.py                    # record until 'q' / ESC
    python recorder.py --seconds 20       # auto-stop after 20 s
    python recorder.py --headless         # no preview window
    python recorder.py --out my_session   # custom output directory
"""

import argparse
import json
import os
import time
from datetime import datetime

import cv2

import config
from pipeline import FramePipeline, create_detectors

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "sessions")

FPS = 30
CODEC = "mp4v"       # falls back to MJPG (.avi) if the backend lacks mp4v


def _new_session_dir(out):
    base = out or os.path.join(
        SESSIONS_DIR, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(base, exist_ok=True)
    return base


def _open_writer(path, size):
    ext = os.path.splitext(path)[1]
    fourcc = cv2.VideoWriter_fourcc(*CODEC)
    writer = cv2.VideoWriter(path, fourcc, FPS, size)
    if not writer.isOpened() and ext == ".mp4":
        # Backend without mp4v: retry as MJPEG .avi.
        alt = path.replace(".mp4", ".avi")
        writer = cv2.VideoWriter(alt, cv2.VideoWriter_fourcc(*"MJPG"),
                                 FPS, size)
        if writer.isOpened():
            print(f"[recorder] mp4v unavailable, falling back to {alt}")
            return writer, alt
    return writer, path


def main():
    ap = argparse.ArgumentParser(description="Record an annotated session.")
    ap.add_argument("--seconds", type=float, default=None,
                    help="stop automatically after this many seconds")
    ap.add_argument("--headless", action="store_true",
                    help="record without showing a preview window")
    ap.add_argument("--out", default=None, help="output directory")
    args = ap.parse_args()

    cfg = config.load_config()
    session_dir = _new_session_dir(args.out)
    states_path = os.path.join(session_dir, "states.jsonl")
    events_path = os.path.join(session_dir, "events.jsonl")

    cap = cv2.VideoCapture(cfg["camera"]["index"])
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {cfg['camera']['index']}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])

    hands, face = create_detectors(cfg)
    pipe = FramePipeline(cfg, hand_detector=hands, face_detector=face)

    try:
        ok, probe = cap.read()
        if not ok:
            raise RuntimeError("Failed to grab a frame.")
        if cfg["camera"].get("flip", True):
            probe = cv2.flip(probe, 1)
        writer, video_name = _open_writer(
            os.path.join(session_dir, "session.mp4"), probe.shape[:2][::-1])

        n_frames = 0
        t0 = time.perf_counter()
        print(f"Recording to:  {session_dir}")
        print(f"  video:   {video_name}")
        print(f"  states:  {states_path}")
        print(f"  events:  {events_path}")
        print("Press 'q' or ESC to stop recording.")

        with open(states_path, "w", encoding="utf-8") as sfh, \
                open(events_path, "w", encoding="utf-8") as efh:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to grab a frame.")
                    break
                if cfg["camera"].get("flip", True):
                    frame = cv2.flip(frame, 1)

                ts_ms = int(time.perf_counter() * 1000)
                state, events = pipe.process(frame, ts_ms)
                writer.write(frame)
                sfh.write(json.dumps(state.as_dict()) + "\n")
                for ev in events:
                    efh.write(json.dumps(
                        {"name": ev.name, "ts": round(ev.ts, 4)}) + "\n")
                n_frames += 1

                if not args.headless:
                    shown = frame.copy()
                    cv2.putText(shown, f"REC {n_frames}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.imshow("GestureSense - recording", shown)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break

                if args.seconds and time.perf_counter() - t0 >= args.seconds:
                    print(f"Auto-stop after {args.seconds} s.")
                    break

        writer.release()
        dur = time.perf_counter() - t0
        print(f"Saved {n_frames} frames in {dur:.1f} s "
              f"({n_frames / max(dur, 1e-6):.1f} fps).")
    finally:
        pipe.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
