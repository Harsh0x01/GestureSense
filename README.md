# GestureSense

Real-time **hand gesture + facial expression recognition** from one webcam
feed, built for research and learning. Two MediaPipe models run on every
frame; the outputs are classified, smoothed, and fused into a single state
(e.g. `thumbs_up + happy`) that can trigger actions or be logged.

Built in stages on purpose — each is a working, runnable step so you can
learn the concepts before the next one.

```
stage1_hand_landmarks.py     Stage 1: webcam + hand landmarks, sanity check
stage2_gesture_classifier.py Stage 2: rule-based gestures  (fist/open_palm/
                             thumbs_up/peace/pointing/ok) overlaid live
stage3_face_expression.py    Stage 3: facial expressions via FaceMesh
                             blendshapes, alongside the hand pipeline
stage4_fusion.py             Stage 4: one fused state per frame + generic
                             combo triggers (e.g. thumbs_up+happy)
stage5_ml_gestures.py        Stage 5: gestures via a trained RandomForest
                             (rules + ML ensemble, calibrated option)
stage6_dynamic.py            Stage 6: dynamic gestures (swipe/push/pull),
                             head pose (nod/shake/tilt), gaze + events
run.py                       One menu to launch all of the above
```

Supporting modules (pure, unit-testable — no camera or MediaPipe needed):

```
detectors.py        MediaPipe Tasks API wrapper -> plain landmark lists
gestures.py         rule-based gesture classifier (angles, thumb ratio)
gesture_ml.py       feature engineering + ML / ensemble classifiers (drop-in)
face_expression.py  expression rules over MediaPipe's 52 blendshapes
motion.py           dynamic gesture tracker (swipe / push / pull)
head_pose.py        yaw/pitch/roll decomposition + nod/shake/tilt detector
gaze.py             gaze direction from eye blendshapes
fusion.py           CombinedState + generic combo trigger rule engine
events.py           EventBus + state tracker (enter/leave transitions)
actions.py          keyboard/button synthesizer (ctypes SendInput)
smoothing.py        StableLabel: temporal label de-flicker
pipeline.py         shared per-frame loop used by stages 4-6, recorder, replay
config.py/.yaml     all thresholds + event rules as data (deep-merged defaults)
collect_data.py     capture labeled hand landmarks to CSV
data_cleaner.py     GUI to review/delete bad samples before training
train_model.py      train/evaluate the RandomForest from that CSV
recorder.py         record (states + events + video); replay.py plays/checks
test_*.py           unit tests (python test_<name>.py)
```

## Setup

Python 3.10+ (tested on 3.13.5 / Windows).

```
pip install -r requirements.txt
```

- **Windows/Python 3.12+ note:** the `mediapipe` pip wheel ships *only* the
  modern Tasks API (`mediapipe.tasks`). The legacy `mp.solutions` module is
  **not** included, which is why everything routes through `detectors.py`.
  Do **not** install `opencv-python` alongside mediapipe's
  `opencv-contrib-python` — they corrupt each other's `cv2` directory.
- First run downloads nothing: the two model files are already in `models/`
  (`hand_landmarker.task`, `face_landmarker.task`).

## Quick start

```
python run.py          # numbered menu
```

or run any script directly. All webcam demos: press **q** or **ESC** to quit.

## The full workflow

1. **Stage 1** — prove the pipeline: `python stage1_hand_landmarks.py`
2. **Stage 2** — rule-based gestures: `python stage2_gesture_classifier.py`
   - Geometry: each finger's PIP-joint angle (rotation-invariant) +
     a thumb distance ratio; a decision tree maps states to gestures.
   - Tune `EXTENDED_ANGLE_DEG` / `THUMB_RATIO` in `gestures.py` if needed.
   - Gestures: `fist open_palm thumbs_up peace pointing ok unknown`.
3. **Stage 3** — expressions: `python stage3_face_expression.py`
   - Rules over MediaPipe's **blendshapes** (52 ARKit coefficients) —
     the chosen middle path between hand-written geometry (brittle) and a
     full FER model (heavy). Tune thresholds in `face_expression.py`;
     a live metric readout is shown at the bottom of the window.
4. **Stage 4** — fusion: `python stage4_fusion.py`
   - One `CombinedState` per frame, combos as data via `ComboMatcher`.
   - Combos trigger actions and are logged to `data/combos.jsonl`.
   - Add a trigger with one line, e.g.:
     `matcher.add("surprised_fist", "fist", "surprised", action_print)`
   - Builds on `pipeline.py`, the shared fused loop.
5. **Stage 5** — ML gestures:
   ```
   python collect_data.py      # hold 1-7 while posing to record samples
   python data_cleaner.py      # optional: review/delete bad samples
   python train_model.py       # trains + cross-validates + saves model
   python train_model.py --calibrate   # calibrated probabilities (optional)
   python stage5_ml_gestures.py
   ```
   - Features are **translation, scale, and rotation-invariant**: hands are
     re-centered on the wrist, scaled to a common size, then rotated so the
     wrist→middle-PIP axis points straight up before measuring. Same pose at
     any angle → same numbers → far fewer samples needed.
   - Rotation/mirror **data augmentation** and **stratified 5-fold CV** are on
     by default; `--no-augment` / `--no-rotation` disable them.
   - `--calibrate` wraps the forest in `CalibratedClassifierCV`, making the
     confidence threshold in `gesture_ml.py` meaningful.
   - The demo uses `EnsembleGestureClassifier` — the rules and the ML model
     vote (both agree → label; rules unsure but ML confident → trust ML;
     confident disagreement → "unknown").
6. **Stage 6** — dynamics, head pose, gaze, events: `python stage6_dynamic.py`
   - Dynamic gestures (swipe/push/pull) from velocity of the hand box.
   - Head pose (yaw/pitch/roll) + `nod`/`shake`/`tilt` from the face matrix.
   - Gaze direction from eye blendshapes.
   - Everything publishes **events** (`EventBus`, fnmatch patterns); rules
     live in `config.yaml`, actions fire via `actions.py` (SendInput).
   - Record a session (`recorder.py --seconds 10`) and replay or verify it
     (`replay.py --check`).

## Tests

```
python test_gestures.py
python test_face_expression.py
python test_fusion.py
python test_smoothing.py
python test_gesture_ml.py
python test_motion.py
python test_head_pose.py
python test_gaze.py
python test_events.py
python test_actions.py
python test_config.py
python test_pipeline.py
python test_replay.py
python test_detectors.py        # needs models/ only (no webcam)
```

## Performance tuning

Both models on one CPU is heavy. The stage demos already:
- detect on a downscaled frame (default 640 px wide),
- skip inference every Nth frame (`PROCESS_EVERY_N_FRAMES`),
- show a live FPS meter.

If FPS is low: raise `PROCESS_EVERY_N_FRAMES` to 2-3, or lower `PROCESS_W`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not open webcam index 0` | Another app holds the camera; change the index in the script or the `cv2.VideoCapture(0)` call. |
| `Missing model ...task` | Restore the files in `models/` (see Setup). |
| `module 'mediapipe' has no attribute 'solutions'` | Expected — this project uses the Tasks API; don't `pip install` an old mediapipe that provides it. |
| Gesture misreads | Collect more varied data, tune `gestures.py` thresholds, or retrain with more samples per class. |
| Expression misreads | Watch the metric readout at the bottom of Stage 3 and adjust the thresholds in `face_expression.py`. |
| Labels flicker | The demos already smooth labels; increase `SMOOTH_WINDOW` if needed. |
