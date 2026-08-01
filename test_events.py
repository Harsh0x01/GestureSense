"""GestureSense — tests for the event layer (events.py).

Run:  python test_events.py
"""

from events import Event, EventBus, StateTracker
from fusion import make_state

from test_gestures import _expect


def main():
    # StateTracker emits enter/leave exactly once across transitions.
    t = StateTracker()
    evs = t.update(make_state("fist", "neutral", 1, True, True))
    _expect([e.name for e in evs], ["combo_enter:fist+neutral"],
            "first state -> combo_enter")

    evs = t.update(make_state("fist", "neutral", 2, True, True))
    _expect(evs, [], "same combo -> no event")

    evs = t.update(make_state("fist", "happy", 3, True, True))
    _expect([e.name for e in evs],
            ["combo_leave:fist+neutral", "combo_enter:fist+happy"],
            "change -> leave old + enter new")

    # EventBus: fnmatch patterns, wildcards, and missed events.
    bus = EventBus()
    hits = []
    bus.subscribe("combo_enter:peace+*", lambda e: hits.append(("peace", e)))
    bus.subscribe("motion:*", lambda e: hits.append(("motion", e)))
    bus.subscribe("*", lambda e: hits.append(("all", e)))

    bus.dispatch(Event("combo_enter:peace+neutral"))
    bus.dispatch(Event("motion:swipe_left"))
    bus.dispatch(Event("combo_enter:fist+happy"))   # matches only "all"
    _expect([h[0] for h in hits],
            ["peace", "all", "motion", "all", "all"],
            "pattern dispatch order")

    # Event carries a timestamp and payload.
    e = Event("nod", ts=12.5, data={"yaw": 0.3})
    _expect(e.name, "nod", "event name")
    _expect(e.ts, 12.5, "event ts")
    _expect(e.data["yaw"], 0.3, "event payload")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
