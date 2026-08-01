"""
GestureSense — head pose + head motion signals
==============================================
Where the numbers come from
--------------------------
MediaPipe's FaceLandmarker (Tasks API) can optionally return a *face
transformation matrix*: a 4x4 rigid transform describing how the face is
oriented in camera space. Normally you would need to solve a PnP problem
(project 2D landmarks and match a 3D face model) to recover pose — the
landmarker hands it over for free.

We decompose the top-left 3x3 rotation R into yaw / pitch / roll using the
standard yaw-pitch-roll extraction (angles in radians):

    yaw   = atan2( R[2,0], R[2,2])   rotation around the vertical axis
    pitch = atan2(-R[2,1], sqrt(R[2,2]^2 + R[0,2]^2))   around the horizontal
    roll  = atan2( R[1,0], R[0,0])   rotation around the facing axis

(This is the widely-used MediaPipe face-pose decomposition. It is exact for
pure rotations and approximately invertible for realistic combined head
angles — residual ~0.05-0.15 on matrix elements for |angles| <= 0.5 rad,
plenty for motion detection. The inverse convention is

    R ~= Ry(-yaw) @ Rx(-pitch) @ Rz(roll)

so a positive "yaw" means a rotation of -yaw about the vertical axis. Signs
are deliberately left in MediaPipe's raw convention: consistency between
frames is all the motion detector needs.)

`HeadMotionDetector` is the temporal layer, the facial twin of
`motion.MotionTracker`: it converts *sustained* angular motion in a short
sliding window into one-shot events:

    * nod   — pitch dominates
    * shake — yaw dominates
    * tilt  — roll dominates

A single direction change fires at most once (cooldown), so a continuous
turn does not spam events.
"""

import math
from collections import deque

import numpy as np

DEFAULT_WINDOW_S = 0.4
DEFAULT_NOD_RAD_PER_S = 0.6
DEFAULT_SHAKE_RAD_PER_S = 0.7
DEFAULT_TILT_RAD_PER_S = 0.6
DEFAULT_COOLDOWN_S = 0.8


def yaw_pitch_roll(matrix):
    """matrix: 4x4 (list-of-lists, tuple, or ndarray) from the landmarker.
    Returns (yaw, pitch, roll) in radians."""
    M = np.asarray(matrix, dtype=float).reshape(4, 4)
    R = M[:3, :3]
    yaw = math.atan2(R[2, 0], R[2, 2])
    pitch = math.atan2(-R[2, 1],
                       math.sqrt(R[2, 2] ** 2 + R[0, 2] ** 2))
    roll = math.atan2(R[1, 0], R[0, 0])
    return yaw, pitch, roll


class HeadMotionDetector:
    def __init__(self, window_s=DEFAULT_WINDOW_S,
                 nod_rad_per_s=DEFAULT_NOD_RAD_PER_S,
                 shake_rad_per_s=DEFAULT_SHAKE_RAD_PER_S,
                 tilt_rad_per_s=DEFAULT_TILT_RAD_PER_S,
                 cooldown_s=DEFAULT_COOLDOWN_S):
        self.window_s = window_s
        self.ths = {"nod": nod_rad_per_s,
                    "shake": shake_rad_per_s,
                    "tilt": tilt_rad_per_s}
        self.cooldown_s = cooldown_s
        self._hist = deque()          # (ts, yaw, pitch, roll)
        self._last_event = None
        self._last_ts = None

    @property
    def last_event(self):
        return self._last_event

    def update(self, ypr, ts):
        """ypr: (yaw, pitch, roll) tuple in radians, or None if no face.
        `ts` is monotonic seconds. Returns an event string or None."""
        if ypr is None:
            self._hist.clear()
            return None
        self._hist.append((ts,) + tuple(ypr))
        while self._hist and ts - self._hist[0][0] > self.window_s:
            self._hist.popleft()
        if len(self._hist) < 2:
            return None
        if self._last_ts is not None and ts - self._last_ts < self.cooldown_s:
            return None

        event = self._detect()
        if event is not None:
            self._last_event = event
            self._last_ts = ts
        return event

    def _detect(self):
        (t0, y0, p0, r0) = self._hist[0]
        (t1, y1, p1, r1) = self._hist[-1]
        dt = max(1e-6, t1 - t0)
        # net angular change over the window -> angular velocity per axis
        speeds = {
            "shake": abs(y1 - y0) / dt,   # yaw  -> side-to-side
            "nod":   abs(p1 - p0) / dt,   # pitch -> up/down
            "tilt":  abs(r1 - r0) / dt,   # roll  -> ear-to-shoulder
        }
        axis = max(speeds, key=speeds.get)
        return axis if speeds[axis] >= self.ths[axis] else None
