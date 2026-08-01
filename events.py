"""
GestureSense — event layer
==========================
Fusion produces a per-frame *state*; events are the temporal layer — things
that HAPPEN ONCE when a condition changes:

    * combo_enter:<gesture>+<expression>   a combination just became true
    * combo_leave:<gesture>+<expression>   ...and just stopped being true
    * motion:swipe_left / motion:pull ...  from motion.MotionTracker
    * nod / shake / tilt                   from head_pose.HeadMotionDetector

Design
------
`Event`   - one thing that happened (name + timestamp + optional payload).
`EventBus`- publish/subscribe with glob patterns (fnmatch), so stage scripts
            can declare "when combo_enter:peace+* -> press next-slide".
`StateTracker` - turns a stream of CombinedStates into enter/leave events.
            It is stateless per update; it remembers only the previous combo.

Actions live in actions.py (print / JSONL / real key presses) and subscribe
to the bus by pattern, so rules can be declared entirely in config.yaml.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatch


@dataclass
class Event:
    """One discrete thing that happened. `name` is the match key."""
    name: str
    ts: float = 0.0
    data: dict = field(default_factory=dict)

    def __repr__(self):
        extra = f" {self.data}" if self.data else ""
        return f"<Event {self.name} @{self.ts:.2f}{extra}>"


class EventBus:
    """Pattern-based pub/sub. Subscribe once, dispatch many."""

    def __init__(self):
        self._subs = []          # (pattern, callback)

    def subscribe(self, pattern, callback):
        """callback(event) is called for every event whose name matches the
        fnmatch pattern (e.g. "combo_enter:*", "motion:*", "*")."""
        self._subs.append((pattern, callback))

    def dispatch(self, event):
        """Call every matching subscriber. Returns the number fired."""
        fired = 0
        for pattern, cb in self._subs:
            if fnmatch(event.name, pattern):
                cb(event)
                fired += 1
        return fired


class StateTracker:
    """Converts a stream of CombinedStates into combo_enter/leave events."""

    def __init__(self):
        self._prev = None

    def update(self, state):
        """Feed one state. Returns the list of events emitted this call."""
        events = []
        combo = state.combo
        if combo != self._prev:
            if self._prev is not None:
                events.append(Event(f"combo_leave:{self._prev}",
                                    ts=state.timestamp))
            events.append(Event(f"combo_enter:{combo}",
                                ts=state.timestamp))
            self._prev = combo
        return events
