"""Source sealing never claims checkpoint, GPU, or training admission."""
import json

import pytest

from brain3 import architecture_guard as guard


@pytest.fixture
def isolated_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "LOCK", tmp_path / "ARCHITECTURE_LOCK.json")
    monkeypatch.setattr(guard, "active_sources", lambda: {"brain3/core.py": "source"})
    monkeypatch.setattr(guard, "active_documents", lambda: {"docs/design.md": "document"})
    return guard.LOCK


def test_source_seal_and_check_are_explicitly_limited(isolated_lock, monkeypatch):
    def forbidden():
        raise AssertionError("source-only operation opened the checkpoint")

    monkeypatch.setattr(guard, "current_model", forbidden)
    for report in (guard.seal_sources(), guard.check_sources()):
        assert report["status"] == "ARCHITECTURE_SOURCES_SYNC_OK"
        assert report["scope"] == "sources_documents"
        assert report["checkpoint_verified"] is False
        assert report["hardware_verified"] is False
        assert report["training_admitted"] is False
    lock = json.loads(isolated_lock.read_text(encoding="utf-8"))
    assert lock["checkpoint_verified"] is False
    assert lock["scope"] == "sources_documents"


def test_source_lock_cannot_bypass_formal_model_check(isolated_lock, monkeypatch):
    guard.seal_sources()
    before = isolated_lock.read_bytes()

    def mismatch():
        raise RuntimeError("current checkpoint does not match plan")

    monkeypatch.setattr(guard, "current_model", mismatch)
    with pytest.raises(RuntimeError, match="checkpoint does not match"):
        guard.check()
    with pytest.raises(RuntimeError, match="checkpoint does not match"):
        guard.seal()
    assert isolated_lock.read_bytes() == before


def test_formal_seal_requires_model_but_still_does_not_claim_hardware(
        isolated_lock, monkeypatch):
    calls = []
    monkeypatch.setattr(guard, "current_model", lambda: calls.append("checked"))
    result = guard.seal()
    assert calls
    assert result["checkpoint_verified"] is True
    assert result["hardware_verified"] is False
    assert result["training_admitted"] is False
    assert json.loads(isolated_lock.read_text())["checkpoint_verified"] is True
    # Even a prior full seal does not upgrade a later source-only check.
    assert guard.check_sources()["checkpoint_verified"] is False


def test_source_contract_still_rejects_changes(isolated_lock, monkeypatch):
    guard.seal_sources()
    monkeypatch.setattr(guard, "active_sources", lambda: {"brain3/core.py": "changed"})
    with pytest.raises(RuntimeError, match="active source changed"):
        guard.check_sources()


def test_source_hash_is_lf_normalized(tmp_path):
    source = tmp_path / "source.py"
    source.write_bytes(b"first\r\nsecond\r\n")
    windows_hash = guard.sha(source)
    source.write_bytes(b"first\nsecond\n")
    assert guard.sha(source) == windows_hash
    source.write_bytes(b"first\nchanged\n")
    assert guard.sha(source) != windows_hash
