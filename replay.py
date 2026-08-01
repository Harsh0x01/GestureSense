"""
GestureSense — session replay & verification
============================================
Reads a session recorded by recorder.py:

    python replay.py --list                 list recorded sessions
    python replay.py <session_dir>          play the session back on screen
    python replay.py --check <session_dir>  HEADLESS: re-run detection over
                                            session.mp4 and diff it against
                                            the recorded states.jsonl

`--check` is the project's deterministic integration test: the same
FramePipeline that annotated the session is re-run over the exact same
frames, so agreement between the fresh detections and the recorded ground
truth measures how reproducible the whole stack is (and catches regressions
in gesture/expression/motion/head/gaze logic). It prints a per-field
agreement report and exits non-zero if anything is seriously off.
"""

import argparse
import glob
import json
import math
import os
import sys

import cv2

import config
from pipeline import FramePipeline, create_detectors

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "sessions")

AGREEMENT_FIELDS = ["gesture", "expression", "motion", "head_motion", "gaze"]
HEAD_POSE_TOL_RAD = 0.3


def list_sessions():
    paths = sorted(glob.glob(os.path.join(SESSIONS_DIR, "*", "session.mp4")))
    if not paths:
        print(f"No sessions in {SESSIONS_DIR}. Run recorder.py first.")
        return
    for p in paths:
        states = os.path.join(os.path.dirname(p), "states.jsonl")
        n = sum(1 for _ in open(states, encoding="utf-8")) \
            if os.path.exists(states) else 0
        print(f"  {os.path.relpath(p, SESSIONS_DIR):24s} {n} frames")


def _load_records(states_path):
    records = {}
    with open(states_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            records[rec["frame"]] = rec
    return records


def _matches(rec, new):
    """Per-field agreement between a recorded state and a fresh one."""
    out = {}
    for f in AGREEMENT_FIELDS:
        out[f] = (rec.get(f) or "") == (new.get(f) or "")
    rp = rec.get("head_pose") or {}
    np_ = new.get("head_pose") or {}
    out["head_pose"] = (not rp and not np_) or (
        bool(rp) and bool(np_) and all(
            abs(rp.get(k, 0.0) - np_.get(k, 0.0)) < HEAD_POSE_TOL_RAD
            for k in ("yaw_rad", "pitch_rad", "roll_rad")))
    return out


def analyze(cfg, session_dir):
    """Re-run the pipeline over session.mp4, return per-field agreement."""
    video = os.path.join(session_dir, "session.mp4")
    states = os.path.join(session_dir, "states.jsonl")
    if not os.path.exists(video) or not os.path.exists(states):
        raise SystemExit(f"Not a session dir: {session_dir}")

    records = _load_records(states)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video}")

    hands, face = create_detectors(cfg)
    pipe = FramePipeline(cfg, hand_detector=hands, face_detector=face)
    totals = {f: 0 for f in ["frame"] + list(AGREEMENT_FIELDS) + ["head_pose"]}
    agg = {f: 0 for f in AGREEMENT_FIELDS + ["head_pose"]}

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = int(frame_no / fps * 1000)
            state, _events = pipe.process(frame, ts_ms)
            if state.frame in records:
                totals["frame"] += 1
                for f, ok_field in _matches(records[state.frame],
                                            state.as_dict()).items():
                    agg[f] += int(ok_field)
                    totals[f] += 1
            frame_no += 1
    finally:
        pipe.close()
        cap.release()

    return frame_no, totals, agg


def report(frame_no, totals, agg):
    print(f"\nRe-ran detection over {frame_no} frames vs recorded ground truth")
    print(f"{'field':<14}{'agree':>8}{'checked':>9}{'rate':>8}")
    print("-" * 40)
    worst = 1.0
    for f in AGREEMENT_FIELDS + ["head_pose"]:
        rate = agg[f] / totals[f] if totals[f] else 0.0
        worst = min(worst, rate)
        print(f"{f:<14}{agg[f]:>8}{totals[f]:>9}{rate:>7.1%}")
    print("-" * 40)
    return worst


def play(session_dir, cfg=None):
    video = os.path.join(session_dir, "session.mp4")
    states = os.path.join(session_dir, "states.jsonl")
    if not os.path.exists(video):
        raise SystemExit(f"Not a session dir: {session_dir}")
    records = _load_records(states) if os.path.exists(states) else {}

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        delay = max(1, int(1000 / fps))
        frame_no = 1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rec = records.get(frame_no, {})
            combo = f"{rec.get('expression', '')} + {rec.get('gesture', '')}"
            cv2.putText(frame, combo, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(f"Replay: {os.path.basename(session_dir)}", frame)
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q") or key == 27:
                break
            frame_no += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Replay / verify a session.")
    ap.add_argument("session", nargs="?", default=None)
    ap.add_argument("--check", action="store_true",
                    help="re-run detection and report agreement")
    ap.add_argument("--list", action="store_true", help="list sessions")
    args = ap.parse_args()

    if args.list or args.session is None:
        list_sessions()
        return

    if args.check:
        worst = report(*analyze(config.load_config(), args.session)[1:])
        # Exit code reflects honesty: any field below 60% agreement fails.
        sys.exit(0 if worst >= 0.6 else 1)
    play(args.session)


if __name__ == "__main__":
    main()
