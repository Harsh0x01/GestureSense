"""
GestureSense — config loading
=============================
Loads config.yaml and deep-merges it over code defaults, so a config file
only needs to contain the values you actually want to change. Every module
reads its section through the single `load_config()` result (see pipeline.py,
which is the only place that consumes it directly).

If config.yaml is missing or a section is absent, the defaults below keep the
whole project working unchanged — config is an override layer, never a
hard dependency.
"""

import os

import yaml

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "config.yaml")

DEFAULTS = {
    "camera": {"index": 0, "width": 1280, "height": 720, "flip": True},
    "detectors": {"num_hands": 1, "num_faces": 1},
    "processing": {"process_width": 640},
    "smoothing": {"gesture_window": 5, "expression_window": 5},
    "gestures": {"extended_angle_deg": 150.0, "thumb_ratio": 0.5},
    "expressions": {"smile": 0.55, "surprised_wide_eyes": 0.40,
                    "surprised_brow_up": 0.35, "angry_brow_down": 0.45,
                    "sad_frown": 0.35},
    "motion": {"history_s": 0.25, "speed_hand_sizes_per_s": 2.5,
               "scale_speed_per_s": 1.5, "cooldown_s": 0.4},
    "head": {"window_s": 0.4, "nod_rad_per_s": 0.6,
             "shake_rad_per_s": 0.7, "tilt_rad_per_s": 0.6,
             "cooldown_s": 0.8},
    "gaze": {"threshold": 0.20},
    "events": [],
}


def _deep_merge(base, override):
    """Recursively merge `override` dict over `base` dict (base wins for
    missing keys, override wins for present ones). Lists replace wholesale."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=DEFAULT_PATH):
    """Return the merged config dict (DEFAULTS overridden by config.yaml)."""
    if not os.path.exists(path):
        return DEFAULTS
    with open(path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    return _deep_merge(DEFAULTS, user)
