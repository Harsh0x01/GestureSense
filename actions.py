"""
GestureSense — concrete actions triggered by rules / events
===========================================================
Where "thinking" meets "doing". Fusion/events decide WHAT happened; actions
decide what to DO about it. All of them accept a single argument (a
CombinedState or an Event) so they plug straight into an EventBus.

Provided actions
----------------
    action_print(state_or_event)      print one line
    action_log_jsonl(path)(obj)       append a JSON line to a file
    action_key(name)(obj)             press a real keyboard key

The media / arrow keys are synthesized on Windows with ctypes.SendInput —
the OS-level input API, ~20 lines, ZERO extra dependencies. A full key
press is two INPUT records (down + up); sending the down and up as one
array in a single SendInput call is the canonical way to do it.

On non-Windows this degrades gracefully to a warning + no-op, so the rest
of the pipeline keeps working on any OS.
"""

import json
import os

from fusion import action_print, action_log_jsonl


# --- keyboard synthesis (Windows) ------------------------------------------
# Virtual-key codes (https://learn.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes)
_KEY_NAMES = {
    "media_play_pause": 0xB3,
    "media_stop":       0xB2,
    "media_next":       0xB0,
    "media_prev":       0xB1,
    "arrow_left":       0x25,
    "arrow_up":         0x26,
    "arrow_right":      0x27,
    "arrow_down":       0x28,
    "space":            0x20,
    "enter":            0x0D,
    "escape":           0x1B,
}


def _send_key(vk):
    """Synthesize one full key press via SendInput. Returns True if sent."""
    if os.name != "nt":
        print(f"[actions] key {vk:#x} not sent (non-Windows platform)")
        return False
    import ctypes
    from ctypes import wintypes

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD),
                    ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT),
                    ("padding", ctypes.c_byte * 24)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    KEYEVENTF_KEYUP = 0x0002
    INPUT_KEYBOARD = 1

    records = (INPUT * 2)()
    for i, flags in enumerate((0, KEYEVENTF_KEYUP)):   # down then up
        records[i].type = INPUT_KEYBOARD
        records[i].ki.wVk = vk
        records[i].ki.wScan = 0
        records[i].ki.dwFlags = flags
        records[i].ki.time = 0
        records[i].ki.dwExtraInfo = None

    sent = ctypes.windll.user32.SendInput(
        2, records, ctypes.sizeof(INPUT))
    return bool(sent)


def action_key(name):
    """Return an action that presses the named key (media / arrow / space)."""
    vk = _KEY_NAMES.get(name)
    if vk is None:
        raise ValueError(
            f"Unknown key name {name!r}. Known: {sorted(_KEY_NAMES)}")

    def _act(_obj=None):
        _send_key(vk)

    return _act


# --- declarative factory -----------------------------------------------------
def make_action(spec):
    """Turn a config dict into a ready-to-subscribe action.

    spec examples:
        {"action": "print"}
        {"action": "log_jsonl", "path": "data/combos.jsonl"}
        {"action": "key", "key": "arrow_right"}
    """
    kind = spec.get("action")
    if kind == "print":
        return action_print
    if kind == "log_jsonl":
        path = spec.get("path", "data/combos.jsonl")
        return action_log_jsonl(path)
    if kind == "key":
        return action_key(spec["key"])
    raise ValueError(f"Unknown action kind {kind!r}")
