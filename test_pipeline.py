"""GestureSense — FramePipeline integration tests with FAKE detectors.

Exercises the whole fused pipeline (smoothing + motion + head pose + gaze +
state/event stream) without a camera or MediaPipe by injecting fake detectors
that return canned landmark/blendshape/matrix data.

Run:  python test_pipeline.py
"""

import os

import numpy as np

import config
from pipeline import FramePipeline
from test_gestures import Pt, _build_hand, _expect
from test_head_pose import _rot_matrix


def _frame(w=320, h=240):
    return np.zeros((h, w, 3), dtype=np.uint8)


class FakeHand:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.handedness = "Right"
        self.score = 0.99


class FakeFace:
    def __init__(self, blendshapes, matrix=None):
        self.landmarks = []
        self.blendshapes = blendshapes
        self.matrix = matrix


class FakeHandDetector:
    """Returns the next canned hand (None = hand lost) on each call."""
    def __init__(self, seq=None):
        self.seq = list(seq or [])
        self.i = 0

    def detect(self, rgb, ts_ms):
        item = self.seq[min(self.i, len(self.seq) - 1)] if self.seq else None
        self.i += 1
        return [FakeHand(item)] if item else []

    def close(self):
        pass


class FakeFaceDetector:
    def __init__(self, seq=None):
        self.seq = list(seq or [])
        self.i = 0

    def detect(self, rgb, ts_ms):
        item = self.seq[min(self.i, len(self.seq) - 1)] if self.seq else None
        self.i += 1
        return [FakeFace(item[0], item[1])] if item else []

    def close(self):
        pass


def _run(hand_seq, face_seq, n_frames, cfg=None, dt_ms=33):
    """Feed n_frames through the pipeline; return (states, all_events)."""
    cfg = cfg or config.load_config()
    pipe = FramePipeline(cfg, hand_detector=FakeHandDetector(hand_seq),
                         face_detector=FakeFaceDetector(face_seq))
    try:
        states, all_events = [], []
        for i in range(n_frames):
            state, events = pipe.process(_frame(), i * dt_ms)
            states.append(state)
            all_events += events
        return states, all_events
    finally:
        pipe.close()


def main():
    cfg = config.load_config()

    # --- no hand, no face ------------------------------------------------
    states, events = _run([], [], 4, cfg)
    _expect(states[-1].gesture, "unknown", "no hand -> unknown")
    _expect(states[-1].expression, "neutral", "no face -> neutral")
    _expect(states[-1].hand_present, False, "hand_present False")
    _expect(states[-1].face_present, False, "face_present False")
    _expect(events[0].name, "combo_enter:unknown+neutral",
            "first frame emits combo_enter")

    # --- static fist, hand stays -----------------------------------------
    fist = _build_hand(False, False, False, False, False)
    states, events = _run([fist] * 8, [], 8, cfg)
    _expect(states[-1].gesture, "fist", "fist smoothed to fist")
    _expect(any(e.name == "combo_enter:fist+neutral" for e in events),
            True, "combo changed to fist+neutral")

    # --- fast leftward movement -> swipe_left event ----------------------
    palm = _build_hand(True, True, True, True, True)
    moving = []
    for i in range(24):
        moved = [Pt(p.x - 0.05 * i, p.y, p.z) for p in palm]
        moving.append(moved)
    states, events = _run(moving, [], len(moving), cfg)
    _expect(any(e.name == "swipe_left" for e in events), True,
            "fast leftward hand -> swipe_left")

    # --- smiling face -> happy, with pose + gaze -------------------------
    smile = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}
    up_bs = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8,
             "eyeLookUpLeft": 0.6, "eyeLookUpRight": 0.6}
    m0 = _rot_matrix(0.0, 0.0, 0.0)
    m1 = _rot_matrix(0.0, 0.05, 0.0)     # pitch rising -> nod
    face_seq = [(up_bs, m0), (up_bs, m1)] * 6
    states, events = _run([], face_seq, 12, cfg)
    _expect(states[-1].expression, "happy", "smile -> happy (smoothed)")
    _expect(states[-1].gaze, "up", "gaze from eyeLookUp blendshapes")
    _expect("yaw_rad" in states[-1].head_pose, True, "head pose populated")
    _expect(any(e.name == "nod" for e in events), True,
            "rising pitch -> nod event")

    # --- face lost -> head pose cleared ----------------------------------
    states, events = _run([], [(smile, m0)] * 3 + [None] * 3, 6, cfg)
    _expect(states[-1].head_pose, {}, "face lost -> head pose cleared")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
