"""Source sealing is source-only; it never claims model/GPU/training state."""
import json

import pytest

from brain3 import architecture_guard as guard


@pytest.fixture
def isolated_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "LOCK", tmp_path / "ARCHITECTURE_LOCK.json")
    monkeypatch.setattr(guard, "active_sources", lambda: {"brain3/core.py": "source"})
    monkeypatch.setattr(guard, "active_documents", lambda: {"docs/design.md": "document"})
    return guard.LOCK


def test_source_seal_and_check_are_explicitly_limited(isolated_lock):
    for report in (guard.seal_sources(), guard.check_sources()):
        assert report["status"] == "ARCHITECTURE_SOURCES_SYNC_OK"
        assert report["scope"] == "sources_documents"
        assert report["checkpoint_verified"] is False
        assert report["hardware_verified"] is False
        assert report["training_admitted"] is False
    lock = json.loads(isolated_lock.read_text(encoding="utf-8"))
    assert lock["checkpoint_verified"] is False
    assert lock["scope"] == "sources_documents"


def test_seal_alias_is_source_only(isolated_lock):
    result = guard.seal()
    assert result["checkpoint_verified"] is False
    assert guard.check()["status"] == "ARCHITECTURE_SOURCES_SYNC_OK"


def test_source_contract_rejects_changes(isolated_lock, monkeypatch):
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
