"""GestureSense — tests for gaze.gaze_direction + gaze_metrics.

Synthetic blendshape dicts only; no camera.

Run:  python test_gaze.py
"""

from gaze import gaze_direction, gaze_metrics

from test_gestures import _expect


def _bs(**kw):
    names = ["eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft",
             "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
             "eyeLookOutLeft", "eyeLookOutRight"]
    d = {n: 0.0 for n in names}
    d.update(kw)
    return d


def main():
    # Look up: both up-channels strong.
    up = _bs(eyeLookUpLeft=0.6, eyeLookUpRight=0.6)
    _expect(gaze_direction(up), "up", "both eyes up -> up")

    # Look down-left with horizontal dominant: left wins on h/v split.
    dl = _bs(eyeLookDownLeft=0.3, eyeLookDownRight=0.3,
             eyeLookOutLeft=0.7, eyeLookInRight=0.7)
    _expect(gaze_direction(dl), "left", "down-left (h dominant) -> left")
    # h=-0.7, v=-0.3 -> |h| >= |v| -> horizontal path -> "left"
    _expect(gaze_direction(dl, threshold=0.1), "left",
            "dominant horizontal axis -> left")

    # Purely vertical motion with no horizontal component -> down.
    _expect(gaze_direction(_bs(eyeLookDownLeft=0.7, eyeLookDownRight=0.7)),
            "down", "purely vertical motion -> down")

    # Subject looking right: left eye rolls in, right eye rolls out.
    rt = _bs(eyeLookInLeft=0.6, eyeLookOutRight=0.6)
    _expect(gaze_direction(rt), "right", "in+out pairing -> right")

    # Neutral face -> center.
    _expect(gaze_direction(_bs()), "center", "idle -> center")

    # Empty dict -> None.
    _expect(gaze_direction({}), None, "no blendshapes -> None")

    # Metrics decompose correctly.
    m = gaze_metrics(_bs(eyeLookUpLeft=0.4, eyeLookUpRight=0.2))
    _expect(abs(m["up"] - 0.3) < 1e-9, True, "up metric averages both eyes")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
