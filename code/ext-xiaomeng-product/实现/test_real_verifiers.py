"""Tests for independent filesystem verification and path safety."""

from __future__ import annotations

import os

import pytest

from body_outcome import TerminalReason
from real_verifiers import RealDirSafety, RealFileVerifier


@pytest.fixture
def verifier() -> RealFileVerifier:
    return RealFileVerifier()


def test_verify_write_matching_content_is_verified(tmp_path, verifier):
    target = tmp_path / "result.txt"
    target.write_text("hello\n", encoding="utf-8", newline="")

    result = verifier.verify_write(str(target), "hello\n")

    assert result.status == "VERIFIED"
    assert result.reason == TerminalReason.VERIFIED_BY_STATE
    assert result.evidence_type == "state_probe"
    assert result.evidence_summary["content_match"] is True
    assert result.evidence_summary["expected_size"] == len("hello\n".encode("utf-8"))
    assert result.evidence_summary["actual_size"] == target.stat().st_size


def test_verify_write_detects_tampered_content(tmp_path, verifier):
    target = tmp_path / "result.txt"
    target.write_text("tampered", encoding="utf-8")

    result = verifier.verify_write(str(target), "expected")

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_VERIFICATION_MISMATCH
    assert result.evidence_summary["content_match"] is False
    assert result.evidence_summary["expected_size"] == result.evidence_summary["actual_size"]
    assert result.evidence_summary["actual_size"] == len("tampered".encode("utf-8"))


def test_verify_write_missing_file_is_failed(tmp_path, verifier):
    result = verifier.verify_write(str(tmp_path / "missing.txt"), "expected")

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_EXECUTOR_ERROR
    assert result.evidence_summary["file_not_found"] is True


def test_verify_write_without_expected_content_checks_readability(tmp_path, verifier):
    target = tmp_path / "binary.bin"
    target.write_bytes(b"\x00\xff")

    result = verifier.verify_write(str(target))

    assert result.status == "VERIFIED"
    assert result.evidence_summary["readable"] is True
    assert result.evidence_summary["actual_size"] == 2


def test_verify_read_existing_file_is_verified(tmp_path, verifier):
    target = tmp_path / "read.txt"
    target.write_text("read me", encoding="utf-8")

    result = verifier.verify_read(str(target))

    assert result.status == "VERIFIED"
    assert result.reason == TerminalReason.VERIFIED_BY_STATE
    assert result.evidence_summary["path"] == str(target)
    assert result.evidence_summary["action"] == "read"


def test_verify_read_missing_file_is_failed(tmp_path, verifier):
    result = verifier.verify_read(str(tmp_path / "missing.txt"))

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_EXECUTOR_ERROR
    assert result.evidence_summary["file_not_found"] is True


def test_verify_delete_after_deletion_is_verified(tmp_path, verifier):
    target = tmp_path / "delete.txt"
    target.write_text("remove", encoding="utf-8")
    target.unlink()

    result = verifier.verify_delete(str(target))

    assert result.status == "VERIFIED"
    assert result.reason == TerminalReason.VERIFIED_BY_STATE
    assert result.evidence_summary["exists"] is False


def test_verify_delete_existing_file_is_failed(tmp_path, verifier):
    target = tmp_path / "delete.txt"
    target.write_text("keep", encoding="utf-8")

    result = verifier.verify_delete(str(target))

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_VERIFICATION_MISMATCH
    assert result.evidence_summary["exists"] is True


def test_verify_list_existing_directory_is_verified(tmp_path, verifier):
    (tmp_path / "one.txt").write_text("1", encoding="utf-8")
    (tmp_path / "two").mkdir()

    result = verifier.verify_list(str(tmp_path))

    assert result.status == "VERIFIED"
    assert result.reason == TerminalReason.VERIFIED_BY_STATE
    assert result.evidence_summary["entry_count"] == 2
    assert result.evidence_summary["entries"] == ["one.txt", "two"]


def test_verify_list_missing_directory_is_failed(tmp_path, verifier):
    result = verifier.verify_list(str(tmp_path / "missing"))

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_EXECUTOR_ERROR
    assert result.evidence_summary["directory_exists"] is False


def test_real_dir_safety_allows_root_and_nested_paths(tmp_path):
    root = str(tmp_path)

    assert RealDirSafety.resolve_within("test.txt", root) == str(tmp_path / "test.txt")
    assert RealDirSafety.resolve_within("sub/child.txt", root) == str(
        tmp_path / "sub" / "child.txt"
    )
    assert RealDirSafety.resolve_within("", root) == str(tmp_path)


def test_real_dir_safety_rejects_directory_escape(tmp_path):
    root = str(tmp_path)

    assert RealDirSafety.resolve_within("../secret.txt", root) is None
    assert RealDirSafety.resolve_within("sub/../../evil", root) is None


def test_real_dir_safety_rejects_absolute_path_outside_root(tmp_path):
    root = str(tmp_path)
    outside = "C:/Windows/system32/evil.exe"

    assert RealDirSafety.resolve_within(outside, root) is None


def test_verification_result_fields_are_populated(tmp_path, verifier):
    target = tmp_path / "fields.txt"
    target.write_text("字段", encoding="utf-8")

    result = verifier.verify_write(str(target), "字段")

    assert result.verifier_id == "real_file_verifier_v1"
    assert result.verifier_version == "1.0.0"
    assert isinstance(result.verified_at_mono_ns, int)
    assert result.verified_at_mono_ns > 0
    assert 0 <= result.confidence <= 1
    assert result.evidence_type == "state_probe"
    assert result.evidence_refs == []
    assert result.evidence_summary["path"] == str(target)
    assert result.evidence_summary["action"] == "write"


def test_verify_write_catches_unreadable_os_error(tmp_path, verifier, monkeypatch):
    target = tmp_path / "read-error.txt"
    target.write_text("content", encoding="utf-8")
    original_open = type(target).open

    def fail_open(*args, **kwargs):
        raise OSError("probe failed")

    monkeypatch.setattr(type(target), "open", fail_open)
    result = verifier.verify_write(str(target), "content")
    monkeypatch.setattr(type(target), "open", original_open)

    assert result.status == "FAILED"
    assert result.reason == TerminalReason.FAILED_EXECUTOR_ERROR
    assert result.evidence_summary["error"] == "probe failed"
