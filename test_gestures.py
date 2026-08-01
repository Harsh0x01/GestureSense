"""
GestureSense — Stage 2 unit tests (no camera or MediaPipe needed).
Builds synthetic 21-point hands in normalized coordinates and checks
that classify_gesture() maps each pose to the expected label.

To run:  python test_gestures.py
"""

from gestures import classify_gesture, describe_finger_state


class Pt:
    """Minimal stand-in for a MediaPipe landmark (just x/y/z attributes)."""
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def _build_hand(index, middle, ring, pinky, thumb):
    """
    Upright synthetic hand, each finger True=extended / False=curled.
    Coordinates are in normalized space (0..1), which is what MediaPipe gives.

    Long fingers: MCP row at y=0.55. Extended = straight up (PIP angle 180).
                  Curled   = segments fold down toward the palm (PIP ~73 deg).
    Thumb:        Extended = tip pokes out to the side (distance ratio ~0.6).
                  Curled   = tip tucked into the palm (distance ratio ~0.34).
    """
    pts = [None] * 21
    pts[0] = Pt(0.50, 0.90)  # wrist

    base_x = {"index": 0.38, "middle": 0.47, "ring": 0.56, "pinky": 0.63}
    mcp_row = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for name, mcp in mcp_row.items():
        x = base_x[name]
        if {"index": index, "middle": middle, "ring": ring, "pinky": pinky}[name]:
            pts[mcp]     = Pt(x,         0.55)
            pts[mcp + 1] = Pt(x,         0.46)  # PIP straight above MCP
            pts[mcp + 2] = Pt(x,         0.37)
            pts[mcp + 3] = Pt(x,         0.28)  # tip
        else:
            pts[mcp]     = Pt(x - 0.01,  0.50)
            pts[mcp + 1] = Pt(x,         0.53)  # PIP slightly in
            pts[mcp + 2] = Pt(x - 0.10,  0.60)  # middle segment folds to palm
            pts[mcp + 3] = Pt(x - 0.13,  0.67)  # tip

    pts[1] = Pt(0.40, 0.62)  # thumb base
    if thumb:
        pts[2] = Pt(0.30, 0.54)
        pts[3] = Pt(0.22, 0.47)
        pts[4] = Pt(0.14, 0.40)  # thumb tip clearly out to the side
    else:
        pts[2] = Pt(0.42, 0.60)
        pts[3] = Pt(0.44, 0.63)
        pts[4] = Pt(0.43, 0.66)  # thumb tip tucked near the palm

    return pts


def _expect(actual, expected, label):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {label}: got {actual!r}, want {expected!r}")
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    cases = [
        # (index, middle, ring, pinky, thumb) -> gesture
        ((False, False, False, False, False), "fist"),
        ((False, False, False, False, True),  "thumbs_up"),
        ((True,  True,  True,  True,  True),  "open_palm"),
        ((True,  True,  True,  True,  False), "open_palm"),   # thumb irrelevant
        ((True,  True,  False, False, False), "peace"),
        ((True,  True,  False, False, True),  "peace"),       # thumb out is OK
        ((True,  False, False, False, False), "pointing"),    # just the index
        ((True,  False, False, False, True),  "pointing"),    # index + thumb
        ((True,  True,  True,  False, False), "unknown"),     # three fingers
    ]

    for i, (states, expected) in enumerate(cases):
        hand = _build_hand(*states)
        got = classify_gesture(hand)
        _expect(got, expected, f"case {i} {states}")

    # "ok": thumb + index tips meet (a circle), other three fingers up.
    ok_hand = _build_hand(True, True, True, True, True)
    ok_hand[5] = Pt(0.37, 0.50)
    ok_hand[6] = Pt(0.38, 0.53)
    ok_hand[7] = Pt(0.28, 0.60)
    ok_hand[8] = Pt(0.25, 0.67)          # index tip folded down
    ok_hand[2] = Pt(0.30, 0.54)
    ok_hand[3] = Pt(0.26, 0.60)
    ok_hand[4] = Pt(0.25, 0.65)          # thumb tip meets index tip
    _expect(classify_gesture(ok_hand), "ok", "ok sign detected")

    # and the same open hand with tips NOT touching must stay "open_palm".
    spread = _build_hand(True, True, True, True, True)
    _expect(classify_gesture(spread), "open_palm", "tips apart != ok")

    # Also show the raw per-finger states for one pose (debug aid).
    print("\nRaw finger states for peace sign:")
    print("  " + describe_finger_state(_build_hand(True, True, False, False, False)))

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
