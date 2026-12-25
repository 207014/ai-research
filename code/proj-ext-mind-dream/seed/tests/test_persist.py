"""Seed-law tests for minimal persistence (Phase3 shell component)."""
import json

import pytest

from seed.persist import load_state, save_state


def test_roundtrip(tmp_path):
    path = tmp_path / "life.json"
    state = {"step": 42, "nodes": [{"id": 0, "state": 0.5}], "rng": [1, 2, 3]}
    save_state(path, state)
    assert load_state(path) == state


def test_fresh_birth_no_save(tmp_path):
    assert load_state(tmp_path / "absent.json") is None


def test_overwrite_is_complete_snapshot(tmp_path):
    path = tmp_path / "life.json"
    save_state(path, {"step": 1})
    save_state(path, {"step": 2, "memory": {"x": 1}})
    loaded = load_state(path)
    assert loaded == {"step": 2, "memory": {"x": 1}}  # no stale merge


def test_no_temp_leftover(tmp_path):
    path = tmp_path / "life.json"
    save_state(path, {"step": 1})
    leftovers = list(tmp_path.glob(".save-*"))
    assert leftovers == []
    assert json.loads(path.read_text(encoding="utf-8")) == {"step": 1}


def test_vm_bytes_and_opaque_progress_roundtrip(tmp_path):
    path = tmp_path / "vm.json"
    state = {"core": {"frame": {"context": b"\x00\xff"}},
             "progress": {"buf": b"\xe4\xbd\xa0", "rng": [3, [1, 2], None],
                          "metadata": {"__bytes__": "not a bytes tag", "other": 1}}}
    save_state(path, state)
    assert load_state(path) == state


def test_failed_replace_keeps_previous_snapshot(tmp_path, monkeypatch):
    import seed.persist as persistence
    path = tmp_path / "life.json"
    save_state(path, {"step": 1})
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(persistence.os, "replace", fail)
    with pytest.raises(OSError):
        save_state(path, {"step": 2})
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".save-*"))


@pytest.mark.parametrize("bad", [object(), float("nan")])
def test_invalid_serialization_does_not_replace_save(tmp_path, bad):
    path = tmp_path / "life.json"
    save_state(path, {"step": 1})
    with pytest.raises((TypeError, ValueError)):
        save_state(path, {"step": 2, "bad": bad})
    assert load_state(path) == {"step": 1}
    assert not list(tmp_path.glob(".save-*"))


def test_immutable_snapshot_refuses_overwrite(tmp_path):
    path = tmp_path / "frozen.json"
    save_state(path, {"step": 1}, overwrite=False)
    with pytest.raises(FileExistsError):
        save_state(path, {"step": 2}, overwrite=False)
    assert load_state(path) == {"step": 1}
