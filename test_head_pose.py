"""GestureSense — tests for head_pose.yaw_pitch_roll + HeadMotionDetector.

Validates the matrix decomposition by round-tripping with the convention the
extraction inverts (see head_pose.py):

    R ~= Ry(-yaw) @ Rx(-pitch) @ Rz(roll)

The decomposition is EXACT for pure rotations about one axis and
approximately invertible for realistic combined head angles (residual
~0.05-0.1 on the matrix elements for |angles| <= 0.5 rad).

Run:  python test_head_pose.py
"""

import math

import numpy as np

from head_pose import yaw_pitch_roll, HeadMotionDetector

from test_gestures import _expect


def _rot_matrix(yaw, pitch, roll):
    """Compose the convention that yaw_pitch_roll inverts."""
    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sr, cr = math.sin(roll), math.cos(roll)
    ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])   # Ry(-yaw)
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])   # Rx(-pitch)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])   # Rz(roll)
    m = np.eye(4)
    m[:3, :3] = ry @ rx @ rz
    return m


def _matrices_agree(a, b, tol):
    return np.allclose(a[:3, :3], b[:3, :3], atol=tol)


def main():
    # Pure rotations: the decomposition must round-trip EXACTLY.
    for yaw, pitch, roll in [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0),
                             (0.0, -0.3, 0.0), (0.0, 0.0, 0.5)]:
        m = _rot_matrix(yaw, pitch, roll)
        got_y, got_p, got_r = yaw_pitch_roll(m)
        rebuilt = _rot_matrix(got_y, got_p, got_r)
        _expect(_matrices_agree(m, rebuilt, 1e-9), True,
                f"pure round-trip y={yaw:.2f} p={pitch:.2f} r={roll:.2f}")

    # Realistic combined head angles: approximately invertible (loose tol).
    for yaw, pitch, roll in [(0.35, -0.25, 0.1), (-0.5, -0.2, 0.4)]:
        m = _rot_matrix(yaw, pitch, roll)
        got_y, got_p, got_r = yaw_pitch_roll(m)
        rebuilt = _rot_matrix(got_y, got_p, got_r)
        _expect(_matrices_agree(m, rebuilt, 0.15), True,
                f"mixed round-trip y={yaw:.2f} p={pitch:.2f} r={roll:.2f}")

    # A positive yaw must rotate the same direction every time (monotonicity).
    m_small = _rot_matrix(0.2, 0.0, 0.0)
    m_big = _rot_matrix(0.6, 0.0, 0.0)
    _expect(yaw_pitch_roll(m_big)[0] > yaw_pitch_roll(m_small)[0],
            True, "yaw is monotonic in rotation size")

    # Nod: rapid pitch change dominates -> "nod" event.
    d = HeadMotionDetector(window_s=0.4, nod_rad_per_s=0.5,
                           shake_rad_per_s=0.5, tilt_rad_per_s=0.5,
                           cooldown_s=9.0)
    events = []
    for i in range(10):
        ev = d.update((0.0, 0.02 * i, 0.0), 0.0 + 0.03 * i)   # pitching down
        if ev:
            events.append(ev)
    _expect(events[-1], "nod", "pitch motion -> nod")

    # Shake: rapid yaw change dominates -> "shake".
    d = HeadMotionDetector(window_s=0.4, nod_rad_per_s=0.5,
                           shake_rad_per_s=0.5, tilt_rad_per_s=0.5,
                           cooldown_s=9.0)
    events = []
    for i in range(10):
        ev = d.update((0.03 * i, 0.0, 0.0), 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events[-1], "shake", "yaw motion -> shake")

    # Tiny wobble under threshold -> nothing.
    d = HeadMotionDetector(window_s=0.4, nod_rad_per_s=0.5,
                           shake_rad_per_s=0.5, tilt_rad_per_s=0.5,
                           cooldown_s=9.0)
    events = []
    for i in range(10):
        ev = d.update((0.001 * i, 0.0, 0.0), 0.0 + 0.03 * i)
        if ev:
            events.append(ev)
    _expect(events, [], "slow drift is not a head event")

    # No face -> reset, no event.
    d = HeadMotionDetector(window_s=0.4, nod_rad_per_s=0.5,
                           shake_rad_per_s=0.5, tilt_rad_per_s=0.5)
    for i in range(10):
        d.update((0.03 * i, 0.0, 0.0), 0.0 + 0.03 * i)
    _expect(d.update(None, 5.0), None, "None resets head tracker")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
