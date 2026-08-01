"""GestureSense — unit tests for motion.MotionTracker.

Builds synthetic hand landmarks with a moving wrist and checks that swipes /
push / pull are detected. No camera or MediaPipe needed.

Run:  python test_motion.py
"""

from gestures import classify_gesture
from motion import MotionTracker

from test_gestures import Pt, _build_hand


def _expect(actual, expected, label):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {label}: got {actual!r}, want {expected!r}")
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def _shift_hand(hand, dx, dy, scale=1.0):
    """Return a new hand with the wrist moved by (dx, dy) normalized units."""
    import copy
    out = copy.deepcopy(hand)
    for lm in out:
        lm.x = lm.x + dx
        lm.y = lm.y + dy
    return out


def _feed(tracker, hand, t0, n, dt, dx, dy):
    """Move the hand by (dx, dy) over n frames starting at t0."""
    for i in range(n):
        t = t0 + i * dt
        tracker.update(_shift_hand(hand, dx * i / (n - 1),
                                   dy * i / (n - 1)), t)


def main():
    hand = _build_hand(True, True, True, True, True)  # open_palm

    # A fast leftward movement over a short window = swipe_left.
    t = MotionTracker(history_s=0.5, speed_hand_sizes_per_s=2.0,
                      scale_speed_per_s=99.0)   # disable scale axis
    events = []
    for i in range(20):
        ev = t.update(_shift_hand(hand, -0.03 * i, 0.0), 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events[-1], "swipe_left", "leftward wrist -> swipe_left")

    # Fast downward movement = swipe_down (image y grows downward).
    t = MotionTracker(history_s=0.5, speed_hand_sizes_per_s=2.0,
                      scale_speed_per_s=99.0)
    events = []
    for i in range(20):
        ev = t.update(_shift_hand(hand, 0.0, 0.03 * i), 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events[-1], "swipe_down", "downward wrist -> swipe_down")

    # A slow drift must NOT trip the swipe threshold.
    t = MotionTracker(history_s=0.5, speed_hand_sizes_per_s=2.0,
                      scale_speed_per_s=99.0)
    events = []
    for i in range(20):
        ev = t.update(_shift_hand(hand, -0.0002 * i, 0.0), 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events, [], "slow drift is not a swipe")

    # Rapid hand-scale growth (hand gets bigger) = pull.
    t = MotionTracker(history_s=0.5, speed_hand_sizes_per_s=99.0,
                      scale_speed_per_s=0.5)
    events = []
    for i in range(20):
        s = 1.0 + 0.03 * i
        grew = [Pt(p.x * s, p.y * s, p.z) for p in hand]
        ev = t.update(grew, 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events[-1], "pull", "hand growing -> pull")

    # Hand gone -> memory reset, no events.
    t = MotionTracker(history_s=0.5, speed_hand_sizes_per_s=2.0,
                      scale_speed_per_s=99.0)
    for i in range(10):
        t.update(_shift_hand(hand, -0.03 * i, 0.0), 0.0 + 0.03 * i)
    _expect(t.update(None, 5.0), None, "None resets tracker")
    _expect(t.update(_shift_hand(hand, -0.01, 0.0), 5.03), None,
            "fresh trajectory needs 2 samples")

    # Motion tracker still classifies correctly alongside gestures.
    _expect(classify_gesture(hand), "open_palm", "gesture layer unaffected")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
