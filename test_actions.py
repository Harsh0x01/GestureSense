"""GestureSense — tests for actions.py (key synthesis + declarative factory).

The real key press is never triggered in tests: we monkeypatch _send_key with
a recorder and assert the right key codes would be sent.

Run:  python test_actions.py
"""

import actions

from test_gestures import _expect


def main():
    # Key codes registry sanity.
    _expect(actions._KEY_NAMES["arrow_right"], 0x27, "arrow_right VK")
    _expect(actions._KEY_NAMES["media_play_pause"], 0xB3, "media VK")

    # Unknown key name raises.
    try:
        actions.action_key("not_a_key")
        _expect(False, True, "unknown key should raise")
    except ValueError:
        _expect(True, True, "unknown key raises ValueError")

    # make_action builds print / log_jsonl / key actions.
    sent = []
    actions._send_key = lambda vk: sent.append(vk)   # patch for the test
    act = actions.make_action({"action": "key", "key": "arrow_right"})
    act(None)
    _expect(sent, [0x27], "key action sends the right VK code")

    # print action accepts a state-like object without error.
    class Fake:
        combo = "thumbs_up+happy"
        frame = 7
        def as_dict(self):
            return {"combo": self.combo, "frame": self.frame}
    captured = []
    import builtins
    _orig_print = builtins.print
    builtins.print = lambda *a, **k: captured.append(a)
    try:
        actions.make_action({"action": "print"})(Fake())
    finally:
        builtins.print = _orig_print
    _expect(bool(captured), True, "print action prints something")

    # log_jsonl action writes JSON that round-trips.
    import json, os, tempfile
    path = os.path.join(tempfile.gettempdir(), "gs_test_actions.jsonl")
    if os.path.exists(path):
        os.remove(path)
    act = actions.make_action({"action": "log_jsonl", "path": path})
    act(Fake())
    with open(path, encoding="utf-8") as fh:
        row = json.loads(fh.readline())
    _expect(row["combo"], "thumbs_up+happy", "jsonl row carries combo")

    # Unknown action kind raises.
    try:
        actions.make_action({"action": "boom"})
        _expect(False, True, "unknown action kind should raise")
    except ValueError:
        _expect(True, True, "unknown action kind raises ValueError")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
