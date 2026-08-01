"""
GestureSense - everything in one menu
=====================================
Launcher for every stage and tool. Run:

    python run.py

then pick a number. Each entry is imported lazily (MediaPipe's import is
slow), so you only pay startup cost for what you actually run.

Entries 1-6 are the stage demos (all need a webcam, press 'q' or ESC to quit).
Entries 7+ are tools (collection, training, recording, replay, cleaning).
"""

import importlib


MENU = [
    ("Stage 1  - hand landmark sanity check", "stage1_hand_landmarks"),
    ("Stage 2  - rule-based gestures", "stage2_gesture_classifier"),
    ("Stage 3  - facial expressions + hands", "stage3_face_expression"),
    ("Stage 4  - fusion (combined state + events + actions)",
     "stage4_fusion"),
    ("Stage 5  - ML gestures (needs trained model)", "stage5_ml_gestures"),
    ("Stage 6  - dynamic signals (swipes + head pose + gaze)",
     "stage6_dynamic"),
    ("Tool     - collect labeled hand data", "collect_data"),
    ("Tool     - train the gesture model", "train_model"),
    ("Tool     - clean collected samples", "data_cleaner"),
    ("Tool     - record an annotated session", "recorder"),
    ("Tool     - replay / verify a session", "replay"),
    ("Quit", None),
]


def main():
    while True:
        print("\n=== GestureSense ===\n")
        for i, (label, _mod) in enumerate(MENU, start=1):
            print(f"  {i}. {label}")
        choice = input("\nChoose a number: ").strip()

        if not choice.isdigit() or not 1 <= int(choice) <= len(MENU):
            print("  (invalid choice)")
            continue

        label, mod = MENU[int(choice) - 1]
        if mod is None:
            print("Bye.")
            return

        try:
            print(f"\n>>> {label}\n")
            importlib.import_module(mod).main()
        except SystemExit as e:
            print(f"\n({e})")   # e.g. stage5 with no trained model
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"\nERROR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
