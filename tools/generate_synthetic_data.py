"""
GestureSense - synthetic training-data generator
=================================================
Creates data/gesture_samples.csv from procedurally generated 21-point hand
landmark poses - NO webcam, NO personal data.

The base skeleton is a REAL MediaPipe detection (the right hand in
test_assets/hands.jpg, itself a synthetic stock photo) with realistic finger
and palm proportions. The generator re-poses that skeleton for each gesture:
fingers are straightened or folded at the PIP/DIP joints, the thumb is tucked,
poked out, or closed into the "ok" circle, then every sample is jittered,
rotated, scaled, translated and mirrored for variety. Because the base shape
is a genuine landmarker output, the feature vectors (gesture_ml.build_features)
land in the same region of space as live webcam hands, so the trained model
generalizes instead of memorizing an idealized drawing.

Every generated pose is verified against the rule-based classifier
(gestures.py) before it is written; labels and rules can never disagree.

Why this exists
---------------
stage5_ml_gestures.py needs models/gesture_rf.joblib, and that model needs a
labeled dataset. The fastest, privacy-safe way to ship one is to synthesize
the hands. Collect your own data with collect_data.py and retrain whenever you
want a model tuned to your exact hand.

Usage
-----
    python tools/generate_synthetic_data.py   # writes data/gesture_samples.csv
    python train_model.py                     # trains + saves the model
"""

import csv
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gestures import classify_gesture  # noqa: E402

CSV_PATH = os.path.join(ROOT, "data", "gesture_samples.csv")
HEADER = ["label"] + [f"{ax}{i}" for i in range(21) for ax in "xyz"]

SEED = 42
SAMPLES_PER_CLASS = 350

# --- base skeleton: real MediaPipe hand (test_assets/hands.jpg, right hand) -
# (x, y, z) normalized landmark coordinates, MediaPipe order (0=wrist).
BASE = [
    (0.4664, 0.4000, 0.0000),  # 0  wrist
    (0.5189, 0.4411, -0.0205),  # 1  thumb CMC
    (0.5820, 0.4617, -0.0218),  # 2  thumb MCP
    (0.6439, 0.4566, -0.0235),  # 3  thumb IP
    (0.6667, 0.4328, -0.0258),  # 4  thumb tip
    (0.6254, 0.4301, 0.0139),  # 5  index MCP
    (0.6751, 0.4283, 0.0023),  # 6  index PIP
    (0.7019, 0.4243, -0.0154),  # 7  index DIP
    (0.7249, 0.4201, -0.0298),  # 8  index tip
    (0.6213, 0.4039, 0.0120),  # 9  middle MCP
    (0.6727, 0.3984, 0.0008),  # 10 middle PIP
    (0.7059, 0.3945, -0.0218),  # 11 middle DIP
    (0.7321, 0.3898, -0.0400),  # 12 middle tip
    (0.6042, 0.3799, 0.0052),  # 13 ring MCP
    (0.6507, 0.3714, -0.0098),  # 14 ring PIP
    (0.6779, 0.3689, -0.0299),  # 15 ring DIP
    (0.6980, 0.3672, -0.0438),  # 16 ring tip
    (0.5779, 0.3554, -0.0040),  # 17 pinky MCP
    (0.6166, 0.3464, -0.0173),  # 18 pinky PIP
    (0.6417, 0.3444, -0.0284),  # 19 pinky DIP
    (0.6628, 0.3452, -0.0371),  # 20 pinky tip
]

WRIST = BASE[0][:2]
MCP_SLOT = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
LONG_FINGERS = {"index", "middle", "ring", "pinky"}

# Gesture -> (per-finger extended?, thumb mode). Thumb mode None = randomize.
GESTURES = {
    "fist":      ({"index": False, "middle": False, "ring": False, "pinky": False}, "curled"),
    "thumbs_up": ({"index": False, "middle": False, "ring": False, "pinky": False}, "extended"),
    "open_palm": ({"index": True, "middle": True, "ring": True, "pinky": True}, None),
    "peace":     ({"index": True, "middle": True, "ring": False, "pinky": False}, None),
    "pointing":  ({"index": True, "middle": False, "ring": False, "pinky": False}, None),
    "ok":        ({"index": False, "middle": True, "ring": True, "pinky": True}, "ok"),
}

# Finger-state combos that NO rule maps to a named gesture -> "unknown".
UNKNOWN_STATES = [
    {"index": True,  "middle": True,  "ring": True,  "pinky": False},  # 3 fingers
    {"index": True,  "middle": True,  "ring": False, "pinky": True},   # index+mid+pinky
    {"index": True,  "middle": False, "ring": True,  "pinky": True},   # index+ring+pinky
    {"index": True,  "middle": False, "ring": True,  "pinky": False},  # index+ring
    {"index": False, "middle": True,  "ring": True,  "pinky": True},   # (F,T,T,T): curled
    {"index": False, "middle": True,  "ring": False, "pinky": False},  # middle only
    {"index": True,  "middle": False, "ring": False, "pinky": True},   # index+pinky
    {"index": False, "middle": False, "ring": True,  "pinky": False},  # ring only
]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n) if n else (0.0, 0.0)


def _rot(x, y, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (x * c - y * s, x * s + y * c)


def _rotate_toward(v, target, deg):
    """Rotate unit vector v toward unit vector target by up to `deg` degrees."""
    cur = math.degrees(math.atan2(v[1], v[0]))
    tgt = math.degrees(math.atan2(target[1], target[0]))
    delta = (tgt - cur + 180.0) % 360.0 - 180.0   # signed shortest, degrees
    step = math.copysign(deg, delta) if abs(delta) > abs(deg) else delta
    return _rot(v[0], v[1], step)


def _hand_size():
    return _dist(BASE[0][:2], BASE[9][:2])


HAND_SIZE = _hand_size()


def _finger_params(name):
    """(mcp, d1, l1, l2, l3, fold_target) from the real skeleton."""
    j = MCP_SLOT[name]
    mcp = BASE[j][:2]
    pip, dip, tip = BASE[j + 1][:2], BASE[j + 2][:2], BASE[j + 3][:2]
    l1 = _dist(mcp, pip)
    l2 = _dist(pip, dip)
    l3 = _dist(dip, tip)
    d1 = _unit((pip[0] - mcp[0], pip[1] - mcp[1]))
    target = _unit((WRIST[0] - mcp[0], WRIST[1] - mcp[1]))
    return mcp, d1, l1, l2, l3, target


def _jitter(p, unit, rng):
    return (p[0] + rng.gauss(0, unit), p[1] + rng.gauss(0, unit))


def _long_finger(name, extended, unit, rng):
    """Re-pose one long finger from its real skeleton; return [mcp,pip,dip,tip]."""
    mcp, d1, l1, l2, l3, target = _finger_params(name)
    d1 = _rot(d1[0], d1[1], rng.uniform(-4, 4))           # spread variety
    pip = (mcp[0] + d1[0] * l1, mcp[1] + d1[1] * l1)
    if extended:
        bend = rng.uniform(3, 10)
        tip_bend = rng.uniform(6, 20)
    else:
        bend = rng.uniform(95, 135)
        tip_bend = rng.uniform(30, 55)
    d2 = _rotate_toward(d1, target, bend)
    dip = (pip[0] + d2[0] * l2, pip[1] + d2[1] * l2)
    d3 = _rotate_toward(d2, target, tip_bend)
    tip = (dip[0] + d3[0] * l3, dip[1] + d3[1] * l3)
    return [_jitter(p, unit, rng) for p in (mcp, pip, dip, tip)]


def _thumb(thumb_mode, index_tip, unit, rng):
    """Re-pose the thumb so its tip satisfies the rule thresholds. The three
    segments are scaled so the built tip lands on the chosen target, no matter
    how far the target is from the CMC."""
    cmc = BASE[1][:2]
    l1 = _dist(BASE[1][:2], BASE[2][:2])
    l2 = _dist(BASE[2][:2], BASE[3][:2])
    l3 = _dist(BASE[3][:2], BASE[4][:2])
    total = l1 + l2 + l3
    index_mcp = BASE[5][:2]

    if thumb_mode == "extended":
        # Point up-and-out (a real thumbs-up), well past the ratio threshold.
        # The angle/reach are varied per sample so the class spans the whole
        # range of real thumbs-up poses instead of one narrow template.
        real = _unit((BASE[4][0] - cmc[0], BASE[4][1] - cmc[1]))
        dir0 = _rotate_toward(real, (0.0, -1.0), rng.uniform(45, 115))
        reach = total * rng.uniform(1.2, 1.8)
        tip_t = (cmc[0] + dir0[0] * reach, cmc[1] + dir0[1] * reach)
        while _dist(tip_t, index_mcp) < 0.55 * HAND_SIZE:
            tip_t = (tip_t[0] + dir0[0] * 0.08 * HAND_SIZE,
                     tip_t[1] + dir0[1] * 0.08 * HAND_SIZE)
        target = _unit((tip_t[0] - cmc[0], tip_t[1] - cmc[1]))
        scale = _dist(cmc, tip_t) / total
    elif thumb_mode == "curled":
        tip_t = (index_mcp[0] + rng.uniform(0.05, 0.10) * HAND_SIZE,
                 index_mcp[1] + rng.uniform(0.12, 0.18) * HAND_SIZE)
        while _dist(tip_t, index_mcp) > 0.44 * HAND_SIZE:
            tip_t = ((tip_t[0] + index_mcp[0]) / 2, (tip_t[1] + index_mcp[1]) / 2)
    else:  # "ok": close the circle on the folded index tip
        tip_t = (index_tip[0] + rng.uniform(-1, 1) * 0.01,
                 index_tip[1] + rng.uniform(-1, 1) * 0.01)

    target = _unit((tip_t[0] - cmc[0], tip_t[1] - cmc[1]))
    reach = _dist(cmc, tip_t)
    scale = reach / total if total > 0 else 1.0
    pts = [cmc]
    pts.append((pts[0][0] + target[0] * l1 * scale, pts[0][1] + target[1] * l1 * scale))
    d2 = _rot(target[0], target[1], rng.uniform(-12, 12))
    pts.append((pts[1][0] + d2[0] * l2 * scale, pts[1][1] + d2[1] * l2 * scale))
    d3 = _rot(d2[0], d2[1], rng.uniform(-12, 12))
    pts.append((pts[2][0] + d3[0] * l3 * scale, pts[2][1] + d3[1] * l3 * scale))
    return [_jitter(p, unit, rng) for p in pts]


def _build_hand(states, thumb_mode, unit, rng):
    """Assemble the 21 points (wrist first, MediaPipe order)."""
    pts = [None] * 21
    pts[0] = _jitter(BASE[0][:2], unit, rng)
    index_tip = None
    for name in LONG_FINGERS:
        j = MCP_SLOT[name]
        is_ok_index = thumb_mode == "ok" and name == "index"
        extended = states[name] and not is_ok_index
        if is_ok_index:
            # fold hard into the circle; DIP relaxes slightly
            tmp = [_jitter(p, unit, rng) for p in _fold_index(rng)]
            pts[j:j + 4] = tmp
        else:
            pts[j:j + 4] = _long_finger(name, extended, unit, rng)
        if name == "index":
            index_tip = pts[j + 3]
    pts[1:5] = _thumb(thumb_mode, index_tip, unit, rng)
    return pts


def _fold_index(rng):
    """The 'ok' index: fully curled so its tip lands on the palm, reaching the
    thumb. Built from the real skeleton with a big PIP fold."""
    mcp, d1, l1, l2, l3, target = _finger_params("index")
    pip = (mcp[0] + d1[0] * l1, mcp[1] + d1[1] * l1)
    d2 = _rotate_toward(d1, target, rng.uniform(140, 160))
    dip = (pip[0] + d2[0] * l2, pip[1] + d2[1] * l2)
    d3 = _rotate_toward(d2, target, rng.uniform(20, 45))
    tip = (dip[0] + d3[0] * l3, dip[1] + d3[1] * l3)
    return [mcp, pip, dip, tip]


def _transform(pts, rng):
    """Mirror (p=0.5), rotate, scale and translate into normalized 0..1."""
    mirror = rng.random() < 0.5
    deg = rng.uniform(-180, 180)
    s = rng.uniform(0.8, 1.3)
    out = []
    for (x, y) in pts:
        if mirror:
            x = -x
        out.append(_rot(x, y, deg))
    out = [(x * s, y * s) for (x, y) in out]
    xs = [p[0] for p in out]
    ys = [p[1] for p in out]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    s2 = min(0.88 / w, 0.88 / h) if w > 1e-9 and h > 1e-9 else 1.0
    ox, oy = rng.uniform(0.05, 0.25), rng.uniform(0.05, 0.25)
    return [((x - min(xs)) * s2 + ox, (y - min(ys)) * s2 + oy) for (x, y) in out]


def _generate(label, rng, unit=0.006, max_attempts=25):
    """Build one rule-consistent sample for `label`.

    Poses are constructed from geometry, but jitter can nudge a thumb or a
    fingertip across a rule threshold (ratio 0.5, tip gap 0.35, PIP 150 deg).
    Rather than ship noisy labels we simply retry: every row in the CSV is
    verified against classify_gesture before it is written, so the dataset
    and the rules can never disagree.
    """
    class _Pt:
        __slots__ = ("x", "y", "z")

        def __init__(self, x, y):
            self.x, self.y, self.z = x, y, 0.0

    for _ in range(max_attempts):
        if label == "unknown":
            states = rng.choice(UNKNOWN_STATES)
            # (F,T,T,T) is one mis-tucked thumb away from "ok": keep it out.
            thumb = "extended" if not states["index"] \
                else rng.choice(("curled", "extended"))
        else:
            states, thumb = GESTURES[label]
            if thumb is None:
                thumb = rng.choice(("curled", "extended"))
        pts = _transform(_build_hand(states, thumb, unit, rng), rng)
        if classify_gesture([_Pt(x, y) for x, y in pts]) == label:
            return pts
    raise RuntimeError(
        f"could not generate a rule-consistent '{label}' sample "
        "(geometry thresholds are too tight for the chosen jitter)")


def _write_rows(rows):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        for label, pts in rows:
            coords = []
            for (x, y) in pts:
                coords += [round(x, 6), round(y, 6),
                           round(random.uniform(-0.02, 0.02), 6)]
            writer.writerow([label] + coords)


def _sanity_check(rows):
    """Feed every hand back through the rules; report label agreement."""
    class Pt:
        __slots__ = ("x", "y", "z")

        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    agree = {label: [0, 0] for label in
             sorted({label for label, _ in rows})}   # [match, total]
    for label, pts in rows:
        lms = [Pt(p[0], p[1], 0.0) for p in pts]
        agree[label][1] += 1
        agree[label][0] += int(classify_gesture(lms) == label)

    print("Rule-consistency of the generated dataset:")
    for label, (match, total) in agree.items():
        print(f"  {label:<12} {match:>4}/{total}  {match / total:6.1%}")
    overall = sum(m for m, _ in agree.values()) / sum(t for _, t in agree.values())
    print(f"  overall: {overall:.1%}")
    return overall


def main():
    random.seed(SEED)
    labels = list(GESTURES) + ["unknown"]
    rows = []
    for label in labels:
        for _ in range(SAMPLES_PER_CLASS):
            rows.append((label, _generate(label, random)))
    random.shuffle(rows)

    _write_rows(rows)
    print(f"Wrote {len(rows)} samples to {CSV_PATH}")

    overall = _sanity_check(rows)
    if overall < 0.9:
        raise SystemExit("Agreement below 90% - geometry or labels need fixing.")
    print("\nDataset ready. Train with:  python train_model.py")


if __name__ == "__main__":
    main()
