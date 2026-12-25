"""Durable evidence retention wiring for the two production entrypoints (T17).

The subject's adaptive core keeps a **bounded in-memory working set**
(``max_history``) plus a **durable, hash-chained, fsync'd archive** of every
record that leaves that working set.  ``AdaptiveCore`` already implements the
retention law (T3); this module is the wiring that makes it real for the two
runtime entrypoints, and nothing else:

* the archive always lives under the run's own data root
  (``<data_root>/neural_archive/adaptive_core.archive.jsonl``), never in the
  user's home directory or a temp directory;
* ``max_history`` stays bounded -- the memory working set is a real budget and
  is never enlarged to hide a capacity wall;
* a core that cannot open or extend its archive **refuses the write** and the
  runtime fails closed with a dedicated, diagnosable error.  No evidence is
  ever dropped silently, and the runtime never "degrades" into running without
  retention: with a full working set that would turn every later observation
  into a refusal anyway, only silently.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from xiaomeng.learning.adaptive_core import (
    AdaptiveArchiveError,
    AdaptiveCore,
    default_archive_path,
)

#: Depth cap for walking an exception's cause/context chain.
_MAX_CAUSE_DEPTH = 32


class SubjectRetentionError(RuntimeError):
    """The subject cannot run with durable evidence retention: fail closed."""


@dataclass(frozen=True)
class SubjectRetention:
    """Resolved retention state of one subject core (diagnostic snapshot)."""

    data_root: str
    path: str
    max_history: Optional[int]
    attached: bool
    records: int
    head_sha256: Optional[str]
    working_set: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_root": self.data_root,
            "path": self.path,
            "max_history": self.max_history,
            "attached": self.attached,
            "records": self.records,
            "head_sha256": self.head_sha256,
            "working_set": dict(self.working_set),
        }


def subject_archive_path(data_root: os.PathLike[str] | str) -> Path:
    """Canonical archive path for one data root (absolute, data-root owned).

    The path is resolved so that the same data root reached through a relative
    argument, a different working directory, or a symlink yields one identical
    archive path; a checkpoint then always names the archive it really owns.
    """
    try:
        root = Path(data_root).resolve()
    except OSError as exc:
        raise SubjectRetentionError(
            f"cannot resolve the subject data root {data_root!r}: {exc}") from exc
    return default_archive_path(root)


def _same_path(left: os.PathLike[str] | str,
               right: os.PathLike[str] | str) -> bool:
    return (os.path.normcase(os.path.abspath(os.fspath(left)))
            == os.path.normcase(os.path.abspath(os.fspath(right))))


def ensure_subject_retention(core: AdaptiveCore,
                             data_root: os.PathLike[str] | str) -> SubjectRetention:
    """Attach the data-root archive to ``core``; fail closed if impossible.

    * a core without a declared archive gets this run's archive attached
      (opening and verifying its chain before the subject starts);
    * a core whose checkpoint already declares exactly this archive is kept
      as is (``SubjectStateStore.load`` verified it on the way in);
    * a core whose checkpoint declares a **different** archive is refused:
      attaching a second archive would split one subject's evidence across two
      chains, which the retention law forbids.
    """
    if not isinstance(core, AdaptiveCore):
        raise SubjectRetentionError("subject retention requires an AdaptiveCore")
    path = subject_archive_path(data_root)
    declared = core.archive_path
    attached = False
    if declared is None:
        try:
            core.attach_archive(path)
        except AdaptiveArchiveError as exc:
            raise SubjectRetentionError(
                f"cannot attach the subject evidence archive {path}: {exc}") from exc
        attached = True
    elif not _same_path(declared, path):
        raise SubjectRetentionError(
            "subject checkpoint declares a different evidence archive "
            f"({declared}) than this data root owns ({path}); refusing to split "
            "one subject's evidence across two archives")
    else:
        status = core.archive_status()
        if not status["archive_open"]:
            # Not opened yet, so nothing has verified the chain in this
            # process: verify now instead of discovering a broken archive in
            # the middle of a run.
            try:
                core.verify_archive()
            except AdaptiveArchiveError as exc:
                raise SubjectRetentionError(
                    f"cannot verify the subject evidence archive {path}: "
                    f"{exc}") from exc
    status = core.archive_status()
    return SubjectRetention(
        data_root=str(Path(data_root)),
        path=str(status["archive_path"]),
        max_history=status["max_history"],
        attached=attached,
        records=int(status["archived_records"]),
        head_sha256=status["archived_head_sha256"],
        working_set={name: int(count)
                     for name, count in status["working_set"].items()},
    )


def archive_failure(error: BaseException | None) -> Optional[AdaptiveArchiveError]:
    """Return the durable-archive failure in an exception chain, if any.

    Runtime loops wrap core failures in generic errors; this recovers the
    original archive failure so the runtime can report it as what it is
    instead of a nameless "transition processing failed".
    """
    seen: set[int] = set()
    current = error
    for _ in range(_MAX_CAUSE_DEPTH):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        if isinstance(current, AdaptiveArchiveError):
            return current
        current = current.__cause__ if current.__cause__ is not None \
            else current.__context__
    return None


def retention_failure_message(error: AdaptiveArchiveError, *,
                              path: Optional[str] = None,
                              event_id: Optional[str] = None,
                              event_error: Optional[str] = None) -> str:
    """One explicit, operator-readable line for a durable-archive failure."""
    parts = [
        "durable evidence archive failed; the subject refuses to continue "
        "without retention (no evidence was dropped)",
        f"archive={path or 'unresolved'}",
        f"cause={type(error).__name__}: {error}",
    ]
    if event_id is not None:
        parts.append(f"audit_event={event_id}")
    if event_error is not None:
        parts.append(f"audit_event_failed={event_error}")
    return "; ".join(parts)


__all__ = [
    "SubjectRetention",
    "SubjectRetentionError",
    "archive_failure",
    "ensure_subject_retention",
    "retention_failure_message",
    "subject_archive_path",
]
