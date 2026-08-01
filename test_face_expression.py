"""
GestureSense — Stage 3 unit tests (no camera or MediaPipe needed).
Builds synthetic blendshape score dicts and checks classify_expression().

Run:  python test_face_expression.py
"""

from face_expression import classify_expression, expression_metrics

# All 52 ARKit blendshape names (from FaceLandmarker).
_ALL = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]


def face(**overrides):
    """Neutral blendshape dict with chosen scores overridden."""
    d = {name: 0.0 for name in _ALL}
    d.update(overrides)
    return d


def _expect(actual, expected, label):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {label}: got {actual!r}, want {expected!r}")
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    cases = [
        # neutral baseline
        (face(), "neutral", "neutral face"),
        # happy: strong smile
        (face(mouthSmileLeft=0.7, mouthSmileRight=0.7), "happy", "big smile"),
        # happy wins even when laughing (mouth open + wide eyes)
        (face(mouthSmileLeft=0.8, mouthSmileRight=0.8, jawOpen=0.7,
              eyeWideLeft=0.5, eyeWideRight=0.5), "happy", "laughing"),
        # surprised: wide eyes + raised brows
        (face(eyeWideLeft=0.6, eyeWideRight=0.6, browInnerUp=0.5,
              browOuterUpLeft=0.5, browOuterUpRight=0.5, jawOpen=0.7),
         "surprised", "surprised"),
        # raised brows alone, narrow eyes -> NOT surprised
        (face(browInnerUp=0.6, browOuterUpLeft=0.6, browOuterUpRight=0.6),
         "neutral", "just raised brows"),
        # angry: lowered brows dominate
        (face(browDownLeft=0.7, browDownRight=0.7), "angry", "furrowed brows"),
        # sad: mouth corners down
        (face(mouthFrownLeft=0.6, mouthFrownRight=0.6, browInnerUp=0.4),
         "sad", "frowning"),
        # empty input -> None
        ({}, None, "no blendshapes"),
        (None, None, "None blendshapes"),
    ]

    for i, (bs, expected, label) in enumerate(cases):
        _expect(classify_expression(bs), expected, f"case {i}: {label}")

    # Show derived metrics for one case (debug aid).
    m = expression_metrics(face(mouthSmileLeft=0.7, mouthSmileRight=0.7))
    print(f"\nmetrics for smile: { {k: round(v, 2) for k, v in m.items()} }")
    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
