"""
GestureSense — Stage 4: fusion layer
====================================
Combines the hand-gesture and facial-expression detectors into ONE state
object per frame, and offers a generic way to react to combinations.

Design choices (explained)
--------------------------
1. One dataclass per frame: `CombinedState`
   The two detectors already run in the same loop; fusion is about producing
   a single, logged/matching-friendly record. Timestamp is Unix seconds, so
   it sorts trivially in a log file and plays well with `time.time()`.

2. Combos are DATA, not logic
   There is no `if gesture == "thumbs_up" and expression == "happy"` anywhere.
   Instead you declare `ComboRule`s:  {name, gesture, expression, action}.
   The `ComboMatcher` walks them generically. Adding a new trigger later is a
   one-line rule, and wildcards ("*" matches anything) keep rules expressive.
   This is the "don't hardcode combinations" requirement: rules can live in
   their own file, or even come from config.

3. Logging is just another rule
   `ComboMatcher` only calls actions; logging to JSONL is provided as a
   ready-made action so a future "record every combo" needs zero new code.
"""

import json
import time
from dataclasses import dataclass, field, asdict


@dataclass
class CombinedState:
    """The unified per-frame output of the whole pipeline."""
    gesture: str = "unknown"        # fist / open_palm / thumbs_up / peace ...
    expression: str = "neutral"     # happy / sad / angry / neutral / surprised
    timestamp: float = 0.0          # Unix seconds (time.time())
    frame: int = 0                  # frame counter
    hand_present: bool = False
    face_present: bool = False
    extras: dict = field(default_factory=dict)  # free slot for future signals

    # --- signals added in the "dynamic gestures + head pose" round ---------
    motion: str = ""                # swipe_left/right/up/down, push, pull
    head_pose: dict = field(default_factory=dict)  # {"yaw_rad", "pitch_rad", "roll_rad"}
    head_motion: str = ""           # nod / shake / tilt
    gaze: str = ""                  # left / right / up / down / center

    @property
    def combo(self):
        """Single composite key, e.g. 'thumbs_up+happy'."""
        return f"{self.gesture}+{self.expression}"

    def as_dict(self):
        d = asdict(self)
        d["combo"] = self.combo
        return d


@dataclass
class ComboRule:
    """One declarative trigger: when state matches, run `action(state)`."""
    name: str
    gesture: str        # "*" = any gesture
    expression: str     # "*" = any expression
    action: callable    # fn(CombinedState) -> None

    def matches(self, state: CombinedState) -> bool:
        g_ok = self.gesture == "*" or state.gesture == self.gesture
        e_ok = self.expression == "*" or state.expression == self.expression
        return g_ok and e_ok


class ComboMatcher:
    """Generic rule engine: one matcher, many rules."""

    def __init__(self, rules=None):
        self.rules = list(rules or [])

    def add(self, name, gesture, expression, action):
        self.rules.append(ComboRule(name, gesture, expression, action))

    def check(self, state: CombinedState):
        """Run every matching rule's action. Returns the names that fired."""
        fired = [r.name for r in self.rules if r.matches(state)]
        for r in self.rules:
            if r.matches(state):
                r.action(state)
        return fired


# --- ready-made actions -----------------------------------------------------
def action_print(state: CombinedState):
    print(f"[combo] {state.combo} at frame {state.frame}")


def action_log_jsonl(path):
    """Return an action that appends the state as one JSON line to `path`."""
    def _log(state: CombinedState):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(state.as_dict()) + "\n")
    return _log


def make_state(gesture, expression, frame, hand_present, face_present,
               **extras) -> CombinedState:
    """Convenience constructor that stamps the timestamp for you.

    The dynamic-signal kwargs (motion / head_pose / head_motion / gaze) are
    routed into their dedicated fields; anything else lands in `extras`."""
    signal_fields = ("motion", "head_pose", "head_motion", "gaze")
    kwargs = {k: extras.pop(k) for k in signal_fields if k in extras}
    return CombinedState(
        gesture=gesture,
        expression=expression or "neutral",
        timestamp=time.time(),
        frame=frame,
        hand_present=hand_present,
        face_present=face_present,
        extras=extras,
        **kwargs,
    )
