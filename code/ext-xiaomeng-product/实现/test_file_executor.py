"""Tests for the guarded real filesystem executor."""

from __future__ import annotations

from pathlib import Path

import pytest

from file_executor import FileExecutor


@pytest.fixture
def executor(tmp_path) -> FileExecutor:
    return FileExecutor(workdir=str(tmp_path))


def test_execute_write_creates_file_and_returns_metadata(tmp_path, executor):
    receipt = executor.execute_write("nested/result.txt", "hello")
    target = tmp_path / "nested" / "result.txt"

    assert receipt.backend_type == "real"
    assert receipt.executor_version == "1.0.0"
    assert receipt.executor_status == "executed"
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == "hello"
    assert receipt.executor_data["absolute_path"] == str(target)
    assert receipt.executor_data["size_bytes"] == len(b"hello")
    assert receipt.sent_at_mono_ns <= receipt.executed_at_mono_ns


def test_execute_write_rejects_directory_traversal(tmp_path, executor):
    receipt = executor.execute_write("../outside.txt", "blocked")

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "path_escape_rejected"
    assert receipt.executor_data["path"] == "../outside.txt"
    assert not (tmp_path.parent / "outside.txt").exists()


def test_execute_write_rejects_absolute_path_outside_workdir(tmp_path, executor):
    receipt = executor.execute_write("C:/Windows/system32/evil.exe", "blocked")

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "path_escape_rejected"


def test_execute_read_existing_file_is_executed(tmp_path, executor):
    target = tmp_path / "read.txt"
    target.write_text("内容", encoding="utf-8")

    receipt = executor.execute_read("read.txt")

    assert receipt.executor_status == "executed"
    assert receipt.executor_data["absolute_path"] == str(target)
    assert receipt.executor_data["size_bytes"] == len("内容".encode("utf-8"))
    assert receipt.executor_data["content"] == "内容"


def test_execute_read_missing_file_is_error(executor):
    receipt = executor.execute_read("missing.txt")

    assert receipt.executor_status == "error"
    assert receipt.executor_message


def test_execute_read_rejects_directory_traversal(executor):
    receipt = executor.execute_read("sub/../../missing.txt")

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "path_escape_rejected"


def test_execute_delete_is_rejected_without_authorization(executor):
    executor.execute_write("protected.txt", "keep")

    receipt = executor.execute_delete("protected.txt", allow_delete=False)

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "delete_not_authorized"
    assert (executor.workdir / "protected.txt").exists()


def test_execute_delete_authorized_removes_file(tmp_path, executor):
    target = tmp_path / "remove.txt"
    target.write_text("remove", encoding="utf-8")

    receipt = executor.execute_delete("remove.txt", allow_delete=True)

    assert receipt.executor_status == "executed"
    assert receipt.executor_data["absolute_path"] == str(target)
    assert receipt.executor_data["deleted"] is True
    assert not target.exists()


def test_execute_delete_authorized_missing_file_is_success(executor):
    receipt = executor.execute_delete("already-gone.txt", allow_delete=True)

    assert receipt.executor_status == "executed"
    assert receipt.executor_message == "already_missing"
    assert receipt.executor_data["deleted"] is False


def test_execute_delete_rejects_escape_even_when_authorized(executor):
    receipt = executor.execute_delete("../outside.txt", allow_delete=True)

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "path_escape_rejected"


def test_execute_list_returns_entries_for_workdir(tmp_path, executor):
    (tmp_path / "first.txt").write_text("1", encoding="utf-8")
    (tmp_path / "second.txt").write_text("22", encoding="utf-8")

    receipt = executor.execute_list("")

    assert receipt.executor_status == "executed"
    assert receipt.executor_data["absolute_path"] == str(tmp_path)
    entries = receipt.executor_data["entries"]
    assert len(entries) == 2
    assert {entry["name"] for entry in entries} == {"first.txt", "second.txt"}
    assert all(entry["type"] == "file" for entry in entries)
    assert {entry["size_bytes"] for entry in entries} == {1, 2}


def test_execute_list_relative_path_means_workdir(tmp_path, executor):
    (tmp_path / "entry.txt").write_text("x", encoding="utf-8")

    receipt = executor.execute_list("ignored-relative-name")

    assert receipt.executor_status == "executed"
    assert receipt.executor_data["absolute_path"] == str(tmp_path)
    assert [item["name"] for item in receipt.executor_data["entries"]] == ["entry.txt"]


def test_execute_list_rejects_absolute_path_outside_workdir(tmp_path, executor):
    receipt = executor.execute_list("C:/Windows")

    assert receipt.executor_status == "rejected"
    assert receipt.executor_message == "path_escape_rejected"


def test_execute_list_reports_directory_entries(tmp_path, executor):
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "child.txt").write_text("child", encoding="utf-8")

    receipt = executor.execute_list(str(tmp_path))

    assert receipt.executor_status == "executed"
    assert receipt.executor_data["entries"] == [
        {"name": "folder", "type": "directory", "size_bytes": 0}
    ]


def test_execute_write_supports_chinese_filename_and_content(tmp_path, executor):
    filename = "中文文件.txt"
    content = "你好，世界"

    receipt = executor.execute_write(filename, content)

    assert receipt.executor_status == "executed"
    target = tmp_path / filename
    assert target.read_text(encoding="utf-8") == content
    assert receipt.executor_data["size_bytes"] == len(content.encode("utf-8"))


def test_executor_creates_missing_workdir(tmp_path):
    workdir = tmp_path / "created" / "workdir"

    executor = FileExecutor(str(workdir))

    assert workdir.is_dir()
    assert executor.execute_list("").executor_status == "executed"
