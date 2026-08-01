"""
GestureSense — gaze direction from blendshapes
==============================================
The Tasks-API wheel exposes NO iris landmarks (the FaceLandmarker option
`refine_landmarks` is unavailable), so we cannot triangulate the exact line of
sight. Instead we estimate a coarse gaze direction from the ARKit
`eyeLook*` blendshapes MediaPipe already emits for free.

Blendshape semantics (all 0..1, measured relative to a neutral face):
    eyeLookUpLeft / eyeLookUpRight      eyes rolled up
    eyeLookDownLeft / eyeLookDownRight  eyes rolled down
    eyeLookInLeft / eyeLookInRight      eye rolled toward the nose
    eyeLookOutLeft / eyeLookOutRight    eye rolled toward the temple

Key trick: the scores are relative to a *resting* face that differs per
person, but when someone looks in a shared direction the two eyes move
SYMMETRICALLY about the nose:

    looking subject-left  -> left eye rolls out, right eye rolls in
    looking subject-right -> left eye rolls in, right eye rolls out

So we build one symmetric left/right score by pairing the out-eye of one side
with the in-eye of the other. Averaging the two eyes also cancels individual
eye bias. Vertical gaze is a plain average of the up/down pairs.

Returned label is relative to the *subject* (the person on screen):
    "left" / "right" / "up" / "down" / "center", or None if no data.
"""


def _avg(blendshapes, names):
    vals = [blendshapes.get(n, 0.0) for n in names]
    return sum(vals) / len(vals)


def gaze_metrics(blendshapes):
    """Return symmetric up/down/left/right gaze strengths (0..1 each)."""
    up = _avg(blendshapes, ("eyeLookUpLeft", "eyeLookUpRight"))
    down = _avg(blendshapes, ("eyeLookDownLeft", "eyeLookDownRight"))
    # subject-left = subject's left eye out + subject's right eye in
    left = _avg(blendshapes, ("eyeLookOutLeft", "eyeLookInRight"))
    right = _avg(blendshapes, ("eyeLookInLeft", "eyeLookOutRight"))
    return {"up": up, "down": down, "left": left, "right": right}


def gaze_direction(blendshapes, threshold=0.20):
    """blendshapes: {name: 0..1} dict. Returns a coarse gaze label or None."""
    if not blendshapes:
        return None
    m = gaze_metrics(blendshapes)
    h = m["right"] - m["left"]     # >0 -> subject looking to their right
    v = m["up"] - m["down"]        # >0 -> looking up
    if abs(h) > threshold and abs(h) >= abs(v):
        return "right" if h > 0 else "left"
    if abs(v) > threshold:
        return "up" if v > 0 else "down"
    return "center"
