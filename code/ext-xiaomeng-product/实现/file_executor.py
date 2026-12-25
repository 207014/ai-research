"""Real filesystem executor with work-directory containment checks."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from body_outcome import ExecutionReceipt
from real_verifiers import RealDirSafety


class FileExecutor:
    """Execute file operations beneath a configured work directory."""

    executor_version = "1.0.0"

    def __init__(self, workdir: str = "C:/AI/xiaomeng成品/实现/task_workdir"):
        self.workdir = Path(workdir).resolve(strict=False)
        self.workdir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _receipt(
        *,
        sent_at: int,
        executed_at: int,
        status: str,
        message: str = "",
        data: dict[str, Any] | None = None,
    ) -> ExecutionReceipt:
        return ExecutionReceipt(
            backend_type="real",
            sent_at_mono_ns=sent_at,
            executed_at_mono_ns=executed_at,
            executor_version=FileExecutor.executor_version,
            executor_status=status,
            executor_message=message,
            executor_data=data or {},
        )

    def _resolve(self, path: str) -> str | None:
        return RealDirSafety.resolve_within(os.fspath(path), str(self.workdir))

    def execute_write(self, path: str, content: str = "") -> ExecutionReceipt:
        sent_at = time.monotonic_ns()
        try:
            original_path = os.fspath(path)
            absolute_path = self._resolve(original_path)
            if absolute_path is None:
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="rejected",
                    message="path_escape_rejected",
                    data={"path": original_path, "original_path": original_path},
                )
            file_path = Path(absolute_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8", newline="")
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="executed",
                data={
                    "absolute_path": absolute_path,
                    "size_bytes": file_path.stat().st_size,
                },
            )
        except (OSError, UnicodeError, TypeError, ValueError) as exc:
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="error",
                message=str(exc),
            )

    def execute_read(self, path: str) -> ExecutionReceipt:
        sent_at = time.monotonic_ns()
        try:
            original_path = os.fspath(path)
            absolute_path = self._resolve(original_path)
            if absolute_path is None:
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="rejected",
                    message="path_escape_rejected",
                    data={"path": original_path, "original_path": original_path},
                )
            file_path = Path(absolute_path)
            with file_path.open("r", encoding="utf-8", newline="") as file_handle:
                content = file_handle.read()
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="executed",
                data={
                    "absolute_path": absolute_path,
                    "size_bytes": file_path.stat().st_size,
                    "content": content,
                },
            )
        except (OSError, UnicodeError, TypeError, ValueError) as exc:
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="error",
                message=str(exc),
            )

    def execute_delete(
        self, path: str, allow_delete: bool = False
    ) -> ExecutionReceipt:
        sent_at = time.monotonic_ns()
        try:
            original_path = os.fspath(path)
            if not allow_delete:
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="rejected",
                    message="delete_not_authorized",
                    data={"path": original_path, "original_path": original_path},
                )
            absolute_path = self._resolve(original_path)
            if absolute_path is None:
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="rejected",
                    message="path_escape_rejected",
                    data={"path": original_path, "original_path": original_path},
                )
            file_path = Path(absolute_path)
            if not os.path.lexists(absolute_path):
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="executed",
                    message="already_missing",
                    data={"absolute_path": absolute_path, "deleted": False},
                )
            file_path.unlink()
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="executed",
                data={"absolute_path": absolute_path, "deleted": True},
            )
        except FileNotFoundError:
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="executed",
                message="already_missing",
                data={"deleted": False},
            )
        except (OSError, TypeError, ValueError) as exc:
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="error",
                message=str(exc),
            )

    def execute_list(self, path: str = "") -> ExecutionReceipt:
        sent_at = time.monotonic_ns()
        try:
            original_path = os.fspath(path)
            # Listing a relative or empty path means listing the workdir itself.
            if not original_path or not Path(original_path).is_absolute():
                list_path = str(self.workdir)
            else:
                list_path = original_path
            absolute_path = self._resolve(list_path)
            if absolute_path is None:
                return self._receipt(
                    sent_at=sent_at,
                    executed_at=time.monotonic_ns(),
                    status="rejected",
                    message="path_escape_rejected",
                    data={"path": original_path, "original_path": original_path},
                )
            entries: list[dict[str, Any]] = []
            with os.scandir(absolute_path) as directory_entries:
                for entry in directory_entries:
                    if entry.is_dir(follow_symlinks=False):
                        entry_type = "directory"
                    elif entry.is_file(follow_symlinks=False):
                        entry_type = "file"
                    else:
                        entry_type = "other"
                    entries.append(
                        {
                            "name": entry.name,
                            "type": entry_type,
                            "size_bytes": entry.stat(follow_symlinks=False).st_size,
                        }
                    )
            entries.sort(key=lambda item: item["name"])
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="executed",
                data={"absolute_path": absolute_path, "entries": entries},
            )
        except (OSError, TypeError, ValueError) as exc:
            return self._receipt(
                sent_at=sent_at,
                executed_at=time.monotonic_ns(),
                status="error",
                message=str(exc),
            )
