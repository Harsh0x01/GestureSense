"""GestureSense — Stage 4 unit tests for the fusion layer.

Run:  python test_fusion.py
"""

from fusion import ComboMatcher, make_state, action_print


def _expect(actual, expected, label):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {label}: got {actual!r}, want {expected!r}")
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    fired = []
    m = ComboMatcher()
    m.add("thumbs_up_and_happy", "thumbs_up", "happy",
          lambda s: fired.append("thumbs_up_and_happy"))
    m.add("anything_happy", "*", "happy",
          lambda s: fired.append("anything_happy"))
    m.add("never_peace", "peace", "sad",
          lambda s: fired.append("never_peace"))

    s1 = make_state("thumbs_up", "happy", 1, True, True)
    fired.clear()
    names = m.check(s1)
    _expect(sorted(names), ["anything_happy", "thumbs_up_and_happy"],
            "thumbs_up+happy fires both rules")

    s2 = make_state("peace", "neutral", 2, True, True)
    fired.clear()
    names = m.check(s2)
    _expect(names, [], "peace+neutral fires nothing")

    s3 = make_state("fist", "happy", 3, True, True)
    fired.clear()
    names = m.check(s3)
    _expect(names, ["anything_happy"], "wildcard expression rule fires")

    # combo property + as_dict round-trip
    _expect(s1.combo, "thumbs_up+happy", "combo string")
    d = s1.as_dict()
    _expect(d["combo"], "thumbs_up+happy", "as_dict includes combo")
    _expect(isinstance(d["timestamp"], float) and d["timestamp"] > 0,
            True, "timestamp stamped")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
