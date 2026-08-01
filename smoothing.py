"""
GestureSense — temporal label smoothing
=======================================
`StableLabel` removes per-frame flicker. Raw classifiers fire on EVERY frame,
so a "thumbs_up" that wavers for one frame becomes "fist" then back — which
looks broken on screen and pollutes combo logs.

How it works
------------
Keep a sliding window of the last N raw labels. Return the *majority* label,
but only switch when the majority is a strict majority (> half the window);
otherwise keep the previous stable label. This gives you both:
  * noise rejection   — a single wrong frame can't flip the label
  * response speed    — a real, sustained gesture wins within ~N/2 frames

It is fully generic: wrap `classify_gesture`/`classify_expression` results
(any hashable label, including None) with it.
"""

from collections import Counter


class StableLabel:
    def __init__(self, window=5):
        """window: number of raw labels to look back over (odd numbers work
        best). A larger window = smoother but slower to react."""
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._history = []
        self._stable = None

    def update(self, label):
        """Feed one raw label, get the smoothed label back."""
        # A gap in detections (e.g. hand left the frame) resets memory so a
        # label never "sticks" after the hand is gone.
        if label is None:
            self._history.clear()
            return self._stable

        self._history.append(label)
        if len(self._history) > self.window:
            self._history.pop(0)

        winner, count = Counter(self._history).most_common(1)[0]
        if count * 2 > self.window:      # strict majority over the window
            self._stable = winner
        return self._stable

    @property
    def stable(self):
        """Last accepted label (without feeding a new one)."""
        return self._stable
