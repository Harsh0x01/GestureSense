"""
GestureSense — Stage 3: facial expression classification
========================================================
Pure, testable module: takes a dict of MediaPipe "blendshape" scores and
returns an expression label. No OpenCV/MediaPipe imports.

What are blendshapes?
---------------------
MediaPipe's FaceLandmarker runs a second tiny neural net on the detected
face that outputs 52 coefficients (the ARKit set): how much the mouth
smiles/frowns, how open the jaw is, how raised the brows are, etc. Each is a
score from 0.0 (absent) to 1.0 (max).

Design choice (heuristics vs. pretrained FER) — explained
----------------------------------------------------------
The two extremes were:

(a) Pure geometry on the 468 face landmarks
    e.g. Mouth Aspect Ratio (openness = lip gap / mouth width) for a smile,
    eyebrow-to-eye distance for surprise.
    Pros: zero extra models, fully explainable. Cons: surprisingly brittle —
    a *closed-lip* smile barely changes MAR, a frown changes the same
    distances as a smile, and every threshold needs hand-tuning per person.

(b) A pretrained FER model (e.g. MobileNetV2 fine-tuned on FER2013)
    Pros: end-to-end trained on real faces. Cons: needs another model file
    + framework (TF/Keras), is trained mostly on small/grayscale web images,
    and it classifies the *whole face* — hard to debug or trust locally.

Chosen: (c) the middle path — MediaPipe's blendshapes + simple rules.
    The blendshape head IS a small pretrained model (MediaPipe trained it on
    large facial-expression data), so we inherit its robustness for the hard
    parts (smile vs. frown, which pure geometry botches). We only write a
    few readable score thresholds, keeping it lightweight and local. This is
    the sweet spot for a research script.

    If you ever want to move to (b), the swap point is this function's
    signature: feed it FER2013 softmax scores instead of blendshapes.
"""

# --- Metric helpers ---------------------------------------------------------
# Each expression is a small set of blendshape scores averaged together.
_MEANS = {
    "smile":    ("mouthSmileLeft", "mouthSmileRight"),
    "frown":    ("mouthFrownLeft", "mouthFrownRight"),
    "brow_down": ("browDownLeft", "browDownRight"),
    "brow_up":   ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "wide_eyes": ("eyeWideLeft", "eyeWideRight"),
    "narrow":    ("eyeSquintLeft", "eyeSquintRight"),
}


def _mean(blendshapes, names):
    vals = [blendshapes.get(n, 0.0) for n in names]
    return sum(vals) / len(vals)


def expression_metrics(blendshapes):
    """Return the derived metrics, for on-screen debugging/tuning."""
    return {name: _mean(blendshapes, names) for name, names in _MEANS.items()}


def classify_expression(blendshapes, thresholds=None):
    """
    blendshapes: {name: 0..1} dict (as produced by FaceDetector).
    thresholds:  optional dict overriding the tuned values below
                 (the config layer supplies these). Defaults are the
                 values validated in the stage-3 tuning round.
    Returns one of "happy", "surprised", "sad", "angry", "neutral", or
    None if given nothing to look at.

    Rule order matters:
      1. happy     checked first  -> a laughing face (mouth open + smile)
                                      still counts as happy.
      2. surprised needs a clearly open mouth AND wide eyes.
      3. angry     is dominated by lowered, pulled-together brows.
      4. sad       shows as a frown (corners down); brow state can vary.
      5. else      neutral.
    """
    if not blendshapes:
        return None

    t = {
        "smile": 0.55, "surprised_wide_eyes": 0.40,
        "surprised_brow_up": 0.35, "angry_brow_down": 0.45, "sad_frown": 0.35,
    }
    if thresholds:
        t.update({k: v for k, v in thresholds.items() if v is not None})

    m = expression_metrics(blendshapes)

    if m["smile"] > t["smile"]:
        return "happy"
    if m["wide_eyes"] > t["surprised_wide_eyes"] \
            and m["brow_up"] > t["surprised_brow_up"]:
        return "surprised"
    if m["brow_down"] > t["angry_brow_down"]:
        return "angry"
    if m["frown"] > t["sad_frown"]:
        return "sad"
    return "neutral"
