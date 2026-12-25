"""OpenCL build helpers for live visual organs."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence


def cache_lock_present() -> bool:
    """Detect a PyOpenCL compiler-cache lock without touching frame data."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return False
    cache_root = Path(local_app_data) / "pyopencl" / "pyopencl" / "Cache"
    try:
        return any(cache_root.glob("pyopencl-compiler-cache-*/lock"))
    except OSError:
        return False


def build_opencl_program(program: Any, *, devices: Sequence[Any] | None = None) -> Any:
    """Build a real program while bypassing a broken or stale compiler cache."""
    # PyOpenCL 2026.1 reads this key directly during cache recovery. Supplying
    # its documented default prevents a missing variable from becoming a
    # KeyError and lets us retry with an uncached build.
    os.environ.setdefault("PYOPENCL_CACHE_FAILURE_FATAL", "")
    kwargs = {} if devices is None else {"devices": devices}
    if cache_lock_present():
        try:
            return program.build(cache_dir=False, **kwargs)
        except TypeError:
            return program.build(**kwargs)
    try:
        return program.build(**kwargs)
    except Exception as exc:
        message = str(exc).lower()
        cache_failure = isinstance(exc, (KeyError, PermissionError)) or "cache" in message or "lock" in message
        if not cache_failure:
            raise
        try:
            return program.build(cache_dir=False, **kwargs)
        except TypeError:
            return program.build(**kwargs)


__all__ = ["build_opencl_program", "cache_lock_present"]
