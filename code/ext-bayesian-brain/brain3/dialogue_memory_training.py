"""The recalled-memory view shared by the runtime and evaluation.

The training loop itself lives in `brain3.continuous.Brain3Runtime`
(observe -> recall -> think/speak -> writeback); this module only builds the
bounded view the runtime recalls through, so there is one definition of the
recall width.
"""
from __future__ import annotations

from dataclasses import replace

from .persistent_memory import MemoryView, PersistentMemoryStore, scaled_view

# Focused recall width: a wide bank mixes other rows' facts and the answer
# drifts to another true fact; top-3 keeps the recalled set sharp.
RECALL_CANDIDATES = 3


def dialogue_memory_view(store: PersistentMemoryStore, partition: str,
                         *, candidates: int | None = None,
                         as_of_version: int | None = None) -> MemoryView:
    """Scaled dialogue view, optionally pinned to a committed past version."""
    view = scaled_view(store, partitions=(partition,), observed_through=10 ** 9,
                       as_of_version=as_of_version)
    return replace(view, max_candidates=int(candidates or RECALL_CANDIDATES))
