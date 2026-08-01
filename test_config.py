"""GestureSense — tests for config loading and deep-merge behavior.

Run:  python test_config.py
"""

import os

from config import load_config, _deep_merge

from test_gestures import _expect


def main():
    # Deep merge: overrides replace leaf values, other leaves survive.
    merged = _deep_merge({"a": {"b": 1, "c": 2}, "d": [1]},
                         {"a": {"b": 9}, "e": "new"})
    _expect(merged["a"]["b"], 9, "override replaces leaf")
    _expect(merged["a"]["c"], 2, "unmentioned leaf survives")
    _expect(merged["e"], "new", "new key added")
    _expect(merged["d"], [1], "non-dict replaced wholesale")

    # The real config.yaml loads and has every expected section.
    cfg = load_config()
    _expect(sorted(cfg.keys()),
            sorted(["camera", "detectors", "processing", "smoothing",
                    "gestures", "expressions", "motion", "head", "gaze",
                    "events"]),
            "config has all sections")
    _expect(cfg["camera"]["index"], 0, "camera index default")
    _expect(cfg["motion"]["cooldown_s"] > 0, True, "motion cooldown present")
    _expect(isinstance(cfg["events"], list), True, "events is a list")

    # Missing file -> defaults (no crash, keys present).
    missing = load_config(os.path.join("no_such_dir", "nope.yaml"))
    _expect(missing["gaze"]["threshold"], 0.20, "defaults when file missing")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
