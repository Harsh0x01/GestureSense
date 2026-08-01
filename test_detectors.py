"""
GestureSense — detector layer tests (needs the .task models, no webcam).
Runs HandLandmarker / FaceLandmarker on local test images and checks the
expected shapes come back. A quick smoke test that the detection stack is
wired correctly after any environment change.

Run:  python test_detectors.py
"""

import os
import time

import cv2

from detectors import HandDetector, FaceDetector

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "test_assets")


def _expect(ok, label, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label} {detail}")
    if not ok:
        raise AssertionError(label)


def _load(name):
    img = cv2.imread(os.path.join(ASSETS, name))
    if img is None:
        raise FileNotFoundError(f"Missing test asset {ASSETS}/{name}")
    return img


def main():
    ts = int(time.perf_counter() * 1000)

    hands = HandDetector(num_hands=2)
    face = FaceDetector(num_faces=1)
    try:
        # --- a hand photo: expect 21-point hands --------------------------
        rgb = cv2.cvtColor(_load("hands.jpg"), cv2.COLOR_BGR2RGB)
        detections = hands.detect(rgb, ts)
        _expect(len(detections) >= 1, "hand photo yields >=1 hand",
                f"({len(detections)})")
        if detections:
            _expect(len(detections[0].landmarks) == 21,
                    "each hand has 21 landmarks",
                    f"got {len(detections[0].landmarks)}")
            _expect(detections[0].handedness in ("Left", "Right"),
                    "handedness label present", f"({detections[0].handedness})")

        # --- a face photo: expect 478 landmarks + 52 blendshapes ----------
        rgb = cv2.cvtColor(_load("lena.jpg"), cv2.COLOR_BGR2RGB)
        faces = face.detect(rgb, ts)
        _expect(len(faces) >= 1, "face photo yields >=1 face", f"({len(faces)})")
        if faces:
            _expect(len(faces[0].landmarks) == 478,
                    "face has 478 landmarks", f"got {len(faces[0].landmarks)}")
            _expect(len(faces[0].blendshapes) == 52,
                    "face has 52 blendshapes", f"got {len(faces[0].blendshapes)}")

        # --- a blank image: expect zero detections ------------------------
        blank = cv2.imread(os.path.join(ASSETS, "lena.jpg"))
        blank[:] = (0, 0, 0)
        rgb = cv2.cvtColor(blank, cv2.COLOR_BGR2RGB)
        _expect(hands.detect(rgb, ts + 1) == [],
                "blank image yields no hands")
        _expect(face.detect(rgb, ts + 2) == [],
                "blank image yields no faces")

        print("\nAll detector tests passed.")
    finally:
        hands.close()
        face.close()


if __name__ == "__main__":
    main()
