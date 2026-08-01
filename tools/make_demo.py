"""
GestureSense - offline demo GIF generator
==========================================
Builds demo/demo.gif WITHOUT a webcam, camera, or any personal footage:

  * Scene 1: the real MediaPipe hand detections from test_assets/hands.jpg,
             labeled live by the stage-5 ensemble (rules + ML agree).
  * Scene 2: a sweep over all 7 gesture classes, each rendered from a real
             synthetic sample in data/gesture_samples.csv with the rule and
             ML predictions side by side.
  * Scene 3: the face-expression pipeline run on test_assets/lena.jpg.

The result is a looping GIF you can drop on GitHub or LinkedIn.

Usage
-----
    python tools/make_demo.py            # writes demo/demo.gif
    python tools/make_demo.py out.gif    # custom output path
"""

import csv
import math
import os
import sys

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from detectors import HandDetector, FaceDetector, HAND_CONNECTIONS  # noqa: E402
from gestures import classify_gesture  # noqa: E402
from gesture_ml import EnsembleGestureClassifier  # noqa: E402
from face_expression import classify_expression  # noqa: E402

MODEL_PATH = os.path.join(ROOT, "models", "gesture_rf.joblib")
CSV_PATH = os.path.join(ROOT, "data", "gesture_samples.csv")
OUT_PATH = os.path.join(ROOT, "demo", "demo.gif")

W, H = 640, 480
CANVAS = (W, H)
HEADER = "GestureSense  -  Stage 5: ML gestures"
FOOTER = "synthetic training data  -  no webcam"
GESTURE_ORDER = ["fist", "thumbs_up", "open_palm", "peace", "pointing", "ok", "unknown"]
HANDS_CONNECTIONS = HAND_CONNECTIONS  # (a, b) index pairs


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text(draw, xy, s, size=24, fill=(255, 255, 255), anchor="la"):
    draw.text(xy, s, font=_font(size), fill=fill)


class Pt:
    """Minimal landmark stand-in (x/y attributes, like MediaPipe)."""
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y


def _to_pts(row):
    """CSV row (label + x0..z20) -> list of Pt objects in normalized space."""
    pts = []
    for i in range(21):
        pts.append(Pt(float(row[f"x{i}"]), float(row[f"y{i}"])))
    return pts


def _draw_skeleton(pil, pts, color=(0, 255, 0), pad=40, dot=4):
    """Draw a 21-point landmark skeleton, scaled to fit the canvas with padding."""
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    span = max(hi_x - lo_x, hi_y - lo_y, 1e-6)
    scale = min((W - 2 * pad) / span, (H - 2 * pad) / span)
    px = []
    for p in pts:
        px.append((pad + (p.x - lo_x) * scale, pad + (p.y - lo_y) * scale))
    for (a, b) in HANDS_CONNECTIONS:
        pil.line([px[a], px[b]], fill=color, width=3)
    for (x, y) in px:
        pil.ellipse([x - dot, y - dot, x + dot, y + dot], fill=(255, 0, 0))


def _canvas_frames(fn, frames):
    """Run fn() to draw each frame; returns a list of RGB PIL images."""
    out = []
    for i in range(frames):
        img = Image.new("RGB", CANVAS, (10, 10, 12))
        draw = ImageDraw.Draw(img)
        fn(draw, img, i, frames)
        out.append(img)
    return out


# --- Scene 1: real hands -----------------------------------------------------
def scene_hands(ensemble, frames=4):
    hands = HandDetector(num_hands=2)
    try:
        img = cv2.imread(os.path.join(ROOT, "test_assets", "hands.jpg"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        detections = hands.detect(img, 0)

        for d in detections:
            px = [(int(p.x * w), int(p.y * h)) for p in d.landmarks]
            for (a, b) in HANDS_CONNECTIONS:
                cv2.line(img, px[a], px[b], (0, 255, 0), 3)
            for (x, y) in px:
                cv2.circle(img, (x, y), 5, (0, 0, 255), -1)

        labels = []
        for d in detections:
            name = ensemble.predict(d.landmarks)
            conf = max(ensemble.predict_proba(d.landmarks))
            labels.append(f"{name}  {conf:.0%}   rules: {classify_gesture(d.landmarks)}")

        # Annotate near the top of each detected hand box.
        for d, label in zip(detections, labels):
            xs = [p.x for p in d.landmarks]
            ys = [p.y for p in d.landmarks]
            tx, ty = int(min(xs) * w), max(20, int(min(ys) * h) - 14)
            cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2, cv2.LINE_AA)
    finally:
        hands.close()

    pil = Image.fromarray(img)
    out = []
    for i in range(frames):
        z = 1.0 + 0.10 * (frames - 1 - i)          # zoom out over the clip
        cw, ch = int(w / z), int(h / z)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        crop = pil.crop((x0, y0, x0 + cw, y0 + ch)).resize(CANVAS)
        d = ImageDraw.Draw(crop)
        _text(d, (12, 10), HEADER, 30, (255, 255, 255))
        _text(d, (12, H - 30), FOOTER, 20, (180, 180, 180))
        out.append(crop)
    return out


# --- Scene 2: gesture sweep from the synthetic dataset ------------------------
def scene_gestures(ensemble, frames_per=2):
    rows = list(csv.DictReader(open(CSV_PATH, newline="", encoding="utf-8")))
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    out = []
    for label in GESTURE_ORDER:
        pts = _to_pts(by_label[label][0])
        for i in range(frames_per):
            img = Image.new("RGB", CANVAS, (14, 14, 18))
            draw = ImageDraw.Draw(img)
            _draw_skeleton(draw, pts)
            _text(draw, (12, 10), HEADER, 30, (255, 255, 255))
            _text(draw, (12, H - 30), FOOTER, 20, (180, 180, 180))
            _text(draw, (W // 2, 90), f"class: {label}", 40, (255, 220, 60), "ma")
            name = ensemble.predict(pts)
            conf = max(ensemble.predict_proba(pts))
            _text(draw, (W // 2, 140), f"ml: {name}  {conf:.0%}", 26,
                  (0, 255, 0) if name == label else (255, 0, 0), "ma")
            _text(draw, (W // 2, 175), f"rules: {classify_gesture(pts)}", 22,
                  (255, 255, 255), "ma")
            out.append(img)
    return out


# --- Scene 3: face expression on lena.jpg ------------------------------------
def scene_face(frames=3):
    faces = FaceDetector(num_faces=1)
    try:
        img = cv2.imread(os.path.join(ROOT, "test_assets", "lena.jpg"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        detections = faces.detect(img, 0)
        if not detections:
            return []
        d = detections[0]
        h, w = img.shape[:2]
        n = len(d.landmarks)
        for i in range(0, n, 6):                     # sparse dots, cheap to draw
            p = d.landmarks[i]
            cv2.circle(img, (int(p.x * w), int(p.y * h)), 2, (0, 255, 0), -1)
        expr = classify_expression(d.blendshapes) or "none"
        cv2.putText(img, f"expression: {expr}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    finally:
        faces.close()

    pil = Image.fromarray(img)
    out = []
    for i in range(frames):
        z = 1.0 + 0.06 * i
        cw, ch = int(w / z), int(h / z)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        crop = pil.crop((x0, y0, x0 + cw, y0 + ch)).resize(CANVAS)
        d = ImageDraw.Draw(crop)
        _text(d, (12, 10), HEADER, 30, (255, 255, 255))
        _text(d, (12, H - 30), FOOTER, 20, (180, 180, 180))
        out.append(crop)
    return out


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"No model at {MODEL_PATH}. Run `python train_model.py` first.")
    ensemble = EnsembleGestureClassifier(MODEL_PATH)

    frames = scene_hands(ensemble)
    frames += scene_gestures(ensemble)
    frames += scene_face()

    if not frames:
        raise SystemExit("Nothing to render (no detections found).")

    out_path = sys.argv[1] if len(sys.argv) > 1 else OUT_PATH
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=450, loop=0, optimize=True)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Wrote {out_path} ({len(frames)} frames, {size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
