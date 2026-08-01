"""GestureSense — session replay/verification tests.

Checks the replay comparison logic and the end-to-end --check flow on a tiny
synthetic session (fake detectors keep it hermetic and fast).

Run:  python test_replay.py
"""

import json
import os
import tempfile

import cv2
import numpy as np

import config
import replay
from test_pipeline import FakeHandDetector, FakeFaceDetector

from test_gestures import _expect


def _make_session(directory, n_frames=6, w=160, h=120):
    """Write session.mp4 (solid frames) + matching states.jsonl."""
    session = os.path.join(directory, "session")
    os.makedirs(session, exist_ok=True)
    video = os.path.join(session, "session.mp4")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                             (w, h))
    if not writer.isOpened():
        raise RuntimeError("mp4v writer unavailable for test")
    black = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(n_frames):
        writer.write(black)
    writer.release()

    states = os.path.join(session, "states.jsonl")
    with open(states, "w", encoding="utf-8") as fh:
        for i in range(1, n_frames + 1):
            rec = {"gesture": "unknown", "expression": "neutral",
                   "timestamp": 0.0, "frame": i, "hand_present": False,
                   "face_present": False, "extras": {}, "combo":
                   "unknown+neutral", "motion": "", "head_pose": {},
                   "head_motion": "", "gaze": ""}
            fh.write(json.dumps(rec) + "\n")
    return session


def main():
    # --- pure comparison logic -------------------------------------------
    rec = {"gesture": "fist", "expression": "happy", "motion": "",
           "head_motion": "", "gaze": "", "head_pose": {}}
    _expect(all(replay._matches(rec, dict(rec)).values()), True,
            "identical records agree on every field")

    bad = dict(rec)
    bad["gesture"] = "peace"
    m = replay._matches(rec, bad)
    _expect(m["gesture"], False, "gesture mismatch detected")
    _expect(m["expression"], True, "other fields still agree")

    with_pose = dict(rec)
    with_pose["head_pose"] = {"yaw_rad": 0.1, "pitch_rad": 0.0,
                              "roll_rad": 0.0}
    m = replay._matches(with_pose, dict(with_pose))
    _expect(m["head_pose"], True, "pose within tolerance agrees")
    far = dict(with_pose)
    far["head_pose"] = {"yaw_rad": 2.0, "pitch_rad": 0.0, "roll_rad": 0.0}
    _expect(replay._matches(with_pose, far)["head_pose"], False,
            "pose beyond tolerance disagrees")
    _expect(replay._matches(with_pose, rec)["head_pose"], False,
            "pose present vs absent disagrees")

    # --- end-to-end --check with fake detectors --------------------------
    tmp = tempfile.mkdtemp(prefix="gs_replay_")
    session = _make_session(tmp)
    cfg = config.load_config()
    orig = replay.create_detectors
    replay.create_detectors = lambda cfg: (FakeHandDetector(),
                                           FakeFaceDetector())
    try:
        frame_no, totals, agg = replay.analyze(cfg, session)
    finally:
        replay.create_detectors = orig
    _expect(frame_no, 6, "all frames read back")
    _expect(totals["frame"], 6, "all frames compared")
    _expect(agg["gesture"], 6, "gesture agreed everywhere")
    _expect(agg["expression"], 6, "expression agreed everywhere")
    worst = replay.report(frame_no, totals, agg)
    _expect(worst, 1.0, "full agreement -> report worst = 1.0")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
