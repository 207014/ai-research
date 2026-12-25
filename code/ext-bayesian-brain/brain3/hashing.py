"""Single implementation of streaming file SHA-256 for the one Brain3 project.

Chunk size does not change the digest; twelve call sites previously carried
their own copy of this loop with different chunk sizes (1 MiB .. 16 MiB).
Keep the one implementation here and let callers alias it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["sha256_file"]


def sha256_file(path: Path | str) -> str:
    """SHA-256 over the exact bytes of ``path``, streamed."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()