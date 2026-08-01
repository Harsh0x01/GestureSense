"""
GestureSense — dynamic gesture tracking (velocity / temporal)
=============================================================
Static gestures (fist, peace, pointing...) describe *poses*: what the hand
looks like right now. Dynamic gestures describe *motion across time* — a
single frame cannot tell a swipe from an open palm held still, so this module
keeps a short trajectory and decides from how the hand moved.

Design
------
`MotionTracker` watches ONE hand (the primary / first detected). Each frame
it stores (timestamp, wrist position, hand scale) in a sliding window and
computes velocity from the window's endpoints.

Speed is expressed in *hand sizes per second*:

    speed = wrist displacement / hand scale / dt

Normalizing by hand scale makes the thresholds scale-invariant: a fast swipe
from a hand close to the camera (huge on screen) and one far away (tiny) are
the same physical motion, and both should trip the same threshold.

Events are emitted ONCE per motion, not continuously:

    * swipe_left / swipe_right / swipe_up / swipe_down
      wrist velocity past SPEED_THRESHOLD (in hand sizes / second), with the
      dominant axis picked as the direction. Image y grows downward, so a
      hand moving up has negative vy -> "swipe_up".
    * push / pull
      detected from hand SCALE velocity instead of position: a hand growing
      fast is moving TOWARD the camera ("pull"), one shrinking fast is being
      pushed away ("push"). This sidesteps the noisy z coordinate entirely.

If the hand disappears (update(None)), the trajectory is cleared so a stale
direction can never fire a swipe after the hand is gone.
"""

import math
from collections import deque

WRIST = 0
MIDDLE_MCP = 9

# --- tunable defaults (all overridable via config / constructor) ----------
DEFAULT_HISTORY_S = 0.25            # sliding window length
DEFAULT_SPEED_HAND_SIZES_PER_S = 2.5   # position velocity to call a "swipe"
DEFAULT_SCALE_SPEED_PER_S = 1.5        # relative scale velocity for push/pull
DEFAULT_COOLDOWN_S = 0.4               # ignore new events for this long


class MotionTracker:
    def __init__(self, history_s=DEFAULT_HISTORY_S,
                 speed_hand_sizes_per_s=DEFAULT_SPEED_HAND_SIZES_PER_S,
                 scale_speed_per_s=DEFAULT_SCALE_SPEED_PER_S,
                 cooldown_s=DEFAULT_COOLDOWN_S):
        self.history_s = history_s
        self.speed_ths = speed_hand_sizes_per_s
        self.scale_ths = scale_speed_per_s
        self.cooldown_s = cooldown_s
        self._traj = deque()          # (ts, x, y, scale)
        self._last_event = None
        self._last_event_ts = None

    @property
    def last_event(self):
        """The most recent event emitted (for on-screen display)."""
        return self._last_event

    def update(self, hand, ts):
        """hand: 21-point landmark list (anything with .x/.y), or None when
        the hand is lost. `ts` is monotonic seconds (time.perf_counter()).

        Returns the event string emitted this frame, or None."""
        if hand is None:
            self._traj.clear()
            return None

        x, y = hand[WRIST].x, hand[WRIST].y
        scale = math.hypot(hand[MIDDLE_MCP].x - x, hand[MIDDLE_MCP].y - y)
        if scale <= 1e-6:
            return None
        self._traj.append((ts, x, y, scale))
        while self._traj and ts - self._traj[0][0] > self.history_s:
            self._traj.popleft()
        if len(self._traj) < 2:
            return None

        # cooldown: don't spam events while one is still ringing
        if self._last_event_ts is not None \
                and ts - self._last_event_ts < self.cooldown_s:
            return None

        event = self._detect(ts)
        if event is not None:
            self._last_event = event
            self._last_event_ts = ts
        return event

    def _detect(self, ts):
        (t0, x0, y0, s0) = self._traj[0]
        (t1, x1, y1, s1) = self._traj[-1]
        dt = max(1e-6, t1 - t0)
        avg_scale = sum(p[3] for p in self._traj) / len(self._traj)

        # --- position velocity (swipes) -----------------------------------
        vx = (x1 - x0) / avg_scale / dt
        vy = (y1 - y0) / avg_scale / dt
        speed = math.hypot(vx, vy)
        if speed >= self.speed_ths:
            if abs(vx) >= abs(vy):
                return "swipe_left" if vx < 0 else "swipe_right"
            return "swipe_up" if vy < 0 else "swipe_down"

        # --- scale velocity (push / pull) ---------------------------------
        rel_growth = (s1 - s0) / s0 / dt
        if rel_growth >= self.scale_ths:
            return "pull"
        if rel_growth <= -self.scale_ths:
            return "push"
        return None
