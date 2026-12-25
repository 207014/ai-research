"""Per-monitor DPI awareness for truthful physical-pixel desktop I/O."""
from __future__ import annotations

import os


def enable_per_monitor_dpi_awareness() -> None:
    """Enable physical-pixel Win32 coordinates before a capture stream starts."""
    if os.name != "nt":
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        set_context = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if set_context is not None:
            set_context.argtypes = [ctypes.c_void_p]
            set_context.restype = ctypes.c_bool
            if set_context(ctypes.c_void_p(-4)):
                return
        shcore = ctypes.windll.shcore
        set_awareness = getattr(shcore, "SetProcessDpiAwareness", None)
        if set_awareness is not None:
            set_awareness.argtypes = [ctypes.c_int]
            set_awareness.restype = ctypes.c_int
            set_awareness(2)
    except (AttributeError, OSError, TypeError, ValueError):
        # An already initialized process or an older Windows build can reject
        # this call; the capture path still verifies actual pixel dimensions.
        return


__all__ = ["enable_per_monitor_dpi_awareness"]
