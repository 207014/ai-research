"""Shared training-source identity and text-world cursor checks."""

import hashlib
from pathlib import Path


def file_identity(path, *, data=None):
    path = Path(path).resolve()
    if data is not None:
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data)}
    sha, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
            size += len(chunk)
    return {"path": str(path), "sha256": sha.hexdigest(), "bytes": size}


def seen_prefix(progress, organ):
    # Lifetime bytes_read includes old-world bytes. Queued bytes are not observed.
    # execute returns the next observation, including the current unread byte.
    return max(0, min(progress["read_offset"],
                      progress["read_offset"] - organ.unread_count + int(organ.unread_count > 0)))


def validate_cursor(shell, progress, train):
    offset = progress["read_offset"]
    if (type(offset) is not int or not 0 <= offset <= len(train)
            or progress["fed"] != offset or progress["consumed"] != shell.organ.bytes_read
            or shell.step != progress["start"]["step"] + progress["processed"]):
        raise ValueError("saved life cursor and organ counters disagree")
    retained = min(offset, len(shell.organ.queue))
    if retained and bytes(shell.organ.queue[-retained:]) != train[offset - retained:offset]:
        raise ValueError("saved life queue disagrees with recorded training source")
