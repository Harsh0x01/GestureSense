"""
GestureSense — shared fused pipeline
====================================
Every live stage used to roll its own capture->detect->classify loop. This
module is the single place that combines ALL signals into one CombinedState
+ event stream, so the demos, the recorder, and the replay checker share
identical behavior:

    frame --> hand/face detection --> label smoothing --> motion / head / gaze
           --> CombinedState --> StateTracker events --> (state, events)

`FramePipeline` owns the detectors you hand it and NO camera: feed any frame
(webcam, saved file, test fixture) plus its timestamp and get
(state, events) back. This keeps it fully testable with fake detectors and
lets the recorder/replay checker reuse the exact same detection path.

`run_live` is the small blocking camera loop shared by the demos; the
pipeline itself never opens a window.

All thresholds come from `config.load_config()`, so tuning lives in one file.
"""

import time

import cv2

from events import Event, StateTracker
from face_expression import classify_expression
from fusion import make_state
from gaze import gaze_direction
from gestures import classify_gesture
from head_pose import HeadMotionDetector, yaw_pitch_roll
from motion import MotionTracker
from smoothing import StableLabel


def create_detectors(config):
    """Open real MediaPipe detectors sized per config (caller must close)."""
    from detectors import HandDetector, FaceDetector
    d = config.get("detectors", {})
    hands = HandDetector(num_hands=d.get("num_hands", 1))
    face = FaceDetector(num_faces=d.get("num_faces", 1))
    return hands, face


class FramePipeline:
    def __init__(self, config, hand_detector=None, face_detector=None):
        self.cfg = config
        self.hands = hand_detector          # may be None (modality off)
        self.face = face_detector
        self._frame_no = 0

        sm = config["smoothing"]
        self.gesture_smooth = StableLabel(sm["gesture_window"])
        self.expr_smooth = StableLabel(sm["expression_window"])

        self.motion = MotionTracker(**config["motion"])
        self.head = HeadMotionDetector(**config["head"])
        self.gaze_ths = config["gaze"]["threshold"]
        self.tracker = StateTracker()

        # Raw per-frame detections from the last process() call, exposed for
        # the display layer (drawing) without polluting the logged state.
        self.last_hands = []
        self.last_faces = []

    # -- the one method everything else calls ---------------------------------
    def process(self, frame_bgr, ts_ms):
        """One BGR frame in -> (CombinedState, list[Event])."""
        self._frame_no += 1
        h, w = frame_bgr.shape[:2]
        pw = self.cfg["processing"]["process_width"]
        if w != pw:
            small = cv2.resize(frame_bgr, (pw, max(1, int(h * pw / w))))
        else:
            small = frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts_s = ts_ms / 1000.0

        hand_dets = self.hands.detect(rgb, ts_ms) if self.hands else []
        face_dets = self.face.detect(rgb, ts_ms) if self.face else []
        self.last_hands = hand_dets
        self.last_faces = face_dets

        # --- dynamic hand signal -------------------------------------------
        hand_lms = hand_dets[0].landmarks if hand_dets else None
        motion_ev = self.motion.update(hand_lms, ts_s)

        # --- face signals (pose, head motion, gaze) ------------------------
        if face_dets:
            f = face_dets[0]
            ypr = (yaw_pitch_roll(f.matrix) if f.matrix is not None
                   else None)
            head_ev = self.head.update(ypr, ts_s)
            gaze = gaze_direction(f.blendshapes, self.gaze_ths) or ""
        else:
            ypr = None
            head_ev = self.head.update(None, ts_s)
            gaze = ""

        # --- smoothed static labels ----------------------------------------
        gesture = self.gesture_smooth.update(
            classify_gesture(hand_lms, **self.cfg["gestures"])
            if hand_lms else None)
        gesture = gesture or "unknown"
        expression = self.expr_smooth.update(
            classify_expression(face_dets[0].blendshapes,
                                self.cfg["expressions"])
            if face_dets else None)
        expression = expression or "neutral"

        state = make_state(
            gesture, expression, self._frame_no,
            hand_present=bool(hand_dets), face_present=bool(face_dets),
            handedness=(hand_dets[0].handedness if hand_dets else None),
            motion=motion_ev or "",
            head_pose=(dict(zip(("yaw_rad", "pitch_rad", "roll_rad"), ypr))
                       if ypr else {}),
            head_motion=head_ev or "",
            gaze=gaze,
        )

        events = self.tracker.update(state)
        for ev_name in (motion_ev, head_ev):
            if ev_name:
                events.append(Event(ev_name, ts=ts_s))
        return state, events

    def close(self):
        if self.hands:
            self.hands.close()
        if self.face:
            self.face.close()


def run_live(config, process_frame, title="GestureSense"):
    """Blocking camera loop for the demos.

    process_frame(frame_bgr, ts_ms, ts_s) -> frame to display, or None to
    quit. The frame handed in is already flipped per config; detection and
    drawing are up to the callback."""
    cam = config["camera"]
    cap = cv2.VideoCapture(cam.get("index", 0))
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {cam.get('index', 0)}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.get("height", 720))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab a frame.")
                break
            if cam.get("flip", True):
                frame = cv2.flip(frame, 1)
            ts_ms = int(time.perf_counter() * 1000)
            ts_s = time.perf_counter()
            out = process_frame(frame, ts_ms, ts_s)
            if out is None:
                break
            cv2.imshow(title, out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
