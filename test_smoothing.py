"""GestureSense — tests for the temporal label smoother.

Run:  python test_smoothing.py
"""

from smoothing import StableLabel


def _expect(actual, expected, label):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {label}: got {actual!r}, want {expected!r}")
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    s = StableLabel(window=5)

    # Single noisy frame must NOT flip the stable label.
    out = []
    for label in ["fist", "fist", "fist", "open_palm", "fist", "fist"]:
        out.append(s.update(label))
    _expect(out[-1], "fist", "one noisy frame ignored")

    # A sustained change wins within the window.
    s = StableLabel(window=5)
    out = [s.update(l) for l in ["fist"] * 4 + ["peace"] * 3]
    _expect(out[-1], "peace", "sustained change detected")

    # None (detection lost) resets memory and returns current stable label.
    s = StableLabel(window=5)
    for l in ["thumbs_up"] * 3:
        s.update(l)
    _expect(s.update(None), "thumbs_up", "None keeps current stable")
    # and after reset, a single peace does not win.
    _expect(s.update("peace"), "thumbs_up", "memory was reset by None")

    # Window of 1 = passthrough.
    s = StableLabel(window=1)
    _expect(s.update("a"), "a", "window=1 passes through")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
