"""Persist one complete life as JSON using an OS-atomic file replacement.

No journal or per-step snapshots. VM bytes round-trip, and any failure before
replacement leaves the previous save intact. Snapshot consistency is the
caller's responsibility; the shell refuses incomplete heartbeats.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def _json_default(value):
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def _json_hook(value):
    # Retain compatibility with existing VM saves; do not consume ordinary
    # dictionaries merely because they also contain a __bytes__ field.
    if set(value) == {"__bytes__"} and isinstance(value["__bytes__"], str):
        return bytes.fromhex(value["__bytes__"])
    return value


def save_state(path, state: dict, *, overwrite=True) -> None:
    """Write atomically; overwrite=False creates an immutable comparison snapshot."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".save-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False, default=_json_default)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(tmp, path)
        else:
            # An atomic no-clobber install, also on Windows. Unlike an exists()
            # check followed by replace(), a prior snapshot cannot be overwritten.
            os.link(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_state(path) -> dict | None:
    """Missing file means no life saved; corrupt/unreadable files raise, never birth."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            state = json.load(handle, object_hook=_json_hook)
    except FileNotFoundError:
        return None
    if not isinstance(state, dict):
        raise ValueError("saved state must be a JSON object")
    return state
