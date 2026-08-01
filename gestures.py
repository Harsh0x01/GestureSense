"""
GestureSense — Stage 2: rule-based gesture classification
=========================================================
Pure, camera-independent logic. No OpenCV/MediaPipe imports here on purpose:
this module only consumes a list of 21 points (anything with `.x` / `.y`),
so it can be unit-tested without a webcam or GPU.

Input contract
--------------
    classify_gesture(landmarks)   where `landmarks` is an indexable sequence
    of 21 points (like MediaPipe's hand_landmarks.landmark).

Output
-----
    one of: "fist", "open_palm", "thumbs_up", "peace", "pointing", "ok",
    "unknown"

The geometry: what does "extended" mean?
----------------------------------------
A finger has three knuckles. Counting from the knuckle at the palm:

    MCP (metacarpophalangeal)   -> the big knuckle at the hand base
    PIP (proximal interph.)     -> the next knuckle up
    DIP (distal interph.)       -> the knuckle nearest the fingertip
    TIP

We ask one question per finger: **is the PIP joint bent?**

    * Straight finger -> the two segments (MCP->PIP and PIP->DIP) point in
      almost opposite directions, so the angle between them is ~180 degrees.
    * Curled finger   -> the segments fold toward the palm, so the angle at
      the PIP shrinks toward ~60-90 degrees.

Why an *angle* instead of comparing y-coordinates?
    A y-comparison ("tip is above the knuckle") only works when the hand is
    held roughly upright. The PIP angle is invariant to hand rotation, so a
    peace sign held sideways still classifies correctly. The angle is computed
    from the dot product of the two segments:

        cos(theta) = (u . v) / (|u| * |v|)      theta = angle at the PIP

The thumb is special
--------------------
The thumb's PIP joint sits at the base of the hand and bends differently, so
judging it by an angle is unreliable. Instead we use a *distance ratio*:
how far the thumb tip is from the index MCP, compared to the size of the
hand. An extended thumb pokes far from the hand; a curled thumb tucks in
toward the palm. Using a ratio (not raw distance) makes it scale-invariant
regardless of how near/far the hand is from the camera.

Finally, a small decision tree maps the five per-finger states to a gesture.
"""

import math

# --- Tunable constants ------------------------------------------------------
# A finger counts as "extended" when the angle at its PIP joint exceeds this.
# Straight fingers sit ~170-180; fully curled are ~60-110.
EXTENDED_ANGLE_DEG = 150.0

# Thumb is "extended" when (thumb tip -> index MCP) / (wrist -> middle MCP)
# exceeds this ratio. 0.5 works for a typical hand; adjust if your thumb is
# consistently misread.
THUMB_RATIO = 0.5

# name -> (MCP, PIP, DIP) landmark indices used to measure the bend at the PIP
FINGER_JOINTS = {
    "index":  (5, 6, 7),
    "middle": (9, 10, 11),
    "ring":   (13, 14, 15),
    "pinky":  (17, 18, 19),
}

THUMB_TIP = 4          # thumb tip
INDEX_MCP = 5          # index finger big knuckle (reference for the thumb)
INDEX_TIP = 8          # index fingertip (must meet the thumb for "ok")
WRIST = 0
MIDDLE_MCP = 9         # middle finger big knuckle (hand-size reference)

# "ok" sign: how close the thumb and index tips must be (as a fraction of
# hand size) for the circle to count. 0.35 = about a third of the palm.
OK_TIP_RATIO = 0.35


def _angle_degrees(a, b, c):
    """Angle at point b formed by segments b->a and b->c, in degrees.
    Uses the dot product:  u . v = |u||v| cos(theta)."""
    u = (a.x - b.x, a.y - b.y)
    v = (c.x - b.x, c.y - b.y)

    len_u = math.hypot(*u)
    len_v = math.hypot(*v)
    if len_u == 0 or len_v == 0:
        return 0.0  # degenerate: two points overlap, call it "fully bent"

    cos_theta = (u[0] * v[0] + u[1] * v[1]) / (len_u * len_v)
    cos_theta = max(-1.0, min(1.0, cos_theta))  # guard against float noise
    return math.degrees(math.acos(cos_theta))


def _distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _finger_state(landmarks, extended_angle_deg=EXTENDED_ANGLE_DEG,
                  thumb_ratio=THUMB_RATIO):
    """Return {finger_name: True if extended} for the 4 long fingers + thumb."""
    state = {}
    for name, (mcp, pip, dip) in FINGER_JOINTS.items():
        bend = _angle_degrees(landmarks[mcp], landmarks[pip], landmarks[dip])
        state[name] = bend > extended_angle_deg

    # Thumb: distance ratio, scale-invariant.
    hand_size = _distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
    thumb_spread = _distance(landmarks[THUMB_TIP], landmarks[INDEX_MCP])
    state["thumb"] = (thumb_spread / hand_size) > thumb_ratio if hand_size else False

    return state


def _tip_gap_ratio(landmarks):
    """Distance between thumb tip and index tip, as a fraction of hand size.
    Tiny for the "ok" circle, large for everything else. Scale-invariant."""
    hand_size = _distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
    if not hand_size:
        return 1.0
    return _distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / hand_size


def classify_gesture(landmarks, extended_angle_deg=EXTENDED_ANGLE_DEG,
                     thumb_ratio=THUMB_RATIO):
    """Classify the 21-point hand into a named gesture (or "unknown")."""
    s = _finger_state(landmarks, extended_angle_deg, thumb_ratio)
    fingers = (s["index"], s["middle"], s["ring"], s["pinky"])

    # "ok" is special: it never matches the finger-count rules below, so it is
    # checked first. The index is curled while the other three are extended,
    # and the thumb+index tips meet to close the circle.
    if (fingers == (False, True, True, True)
            and _tip_gap_ratio(landmarks) < OK_TIP_RATIO):
        return "ok"
    if all(fingers):
        return "open_palm"              # all four fingers up
    if not any(fingers):
        return "thumbs_up" if s["thumb"] else "fist"   # all four curled
    if fingers == (True, False, False, False):
        return "pointing"               # only the index is up
    if fingers == (True, True, False, False):
        return "peace"                  # only index + middle up
    return "unknown"                    # 3-finger or odd combos


def describe_finger_state(landmarks):
    """Human-readable per-finger booleans (handy for debugging/tuning)."""
    s = _finger_state(landmarks)
    return " ".join(f"{k}:{'T' if v else 'F'}" for k, v in s.items())
