"""Dormant bounded working-memory view over the unique latest persistent memory.

This object is not a second memory store and does not create branches. It only
keeps a small source-backed recalled working set while the authoritative durable
memory remains one monotonically advancing latest version.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .block_lm import Brain3BlockLM
from .learning_stages import LearningStage, require
from .memory_interface import ActiveMemoryBank, contextual_candidate_bank
from .persistent_memory import MemoryCandidate, PersistentMemoryStore


@dataclass(frozen=True)
class RepresentationIdentity:
    model_fingerprint: str
    tokenizer_sha256: str
    dim: int

    def __post_init__(self) -> None:
        if not self.model_fingerprint or len(self.tokenizer_sha256) != 64 or self.dim <= 0:
            raise ValueError("invalid active-memory representation identity")


class ActiveMemoryView:
    """Small recalled working set over one monotonically advancing memory history.

    Since durable memory has no branches, a newer accepted version can retain the
    current recalled sources. A version decrease is not a normal runtime event and
    invalidates the working set. Representation/task changes also invalidate it.
    Latent K/V are rebuilt from source candidates with the current F when needed.
    """

    def __init__(self, *, max_records: int = 16, max_tokens: int = 4096) -> None:
        if max_records <= 0 or max_tokens <= 0:
            raise ValueError("active memory budgets must be positive")
        self.max_records = int(max_records)
        self.max_tokens = int(max_tokens)
        self.memory_version: int | None = None
        self.representation: RepresentationIdentity | None = None
        self.task_scope: str | None = None
        self._items: list[MemoryCandidate] = []

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(item.evidence_id for item in self._items)

    @property
    def token_count(self) -> int:
        return sum(len(item.token_ids) for item in self._items)

    def clear(self) -> None:
        self._items.clear()

    def synchronize(
        self,
        store: PersistentMemoryStore,
        *,
        memory_version: int,
        representation: RepresentationIdentity,
        task_scope: str | None = None,
    ) -> None:
        """Retain recall only across valid monotonic latest-version advancement."""
        if memory_version != store.latest_version:
            raise RuntimeError("ActiveMemoryView may bind only the unique latest memory version")
        version_compatible = (
            self.memory_version is None
            or store.is_linear_extension(self.memory_version, memory_version)
        )
        representation_compatible = (
            self.representation is None or self.representation == representation
        )
        task_compatible = (
            self.task_scope is None or task_scope is None or self.task_scope == task_scope
        )
        if not (version_compatible and representation_compatible and task_compatible):
            self.clear()
        self.memory_version = memory_version
        self.representation = representation
        self.task_scope = task_scope

    def remember(
        self,
        candidates: Sequence[MemoryCandidate],
        *,
        stage: LearningStage | str,
    ) -> None:
        require(stage, "persistent_memory_read")
        merged: list[MemoryCandidate] = []
        seen: set[str] = set()
        for item in tuple(candidates) + tuple(self._items):
            if item.evidence_id in seen:
                continue
            seen.add(item.evidence_id)
            merged.append(item)

        kept: list[MemoryCandidate] = []
        tokens = 0
        for item in merged:
            n = len(item.token_ids)
            if len(kept) >= self.max_records or tokens + n > self.max_tokens:
                continue
            kept.append(item)
            tokens += n
        self._items = kept

    def build_bank(
        self,
        core: Brain3BlockLM,
        *,
        stage: LearningStage | str,
    ) -> ActiveMemoryBank | None:
        require(stage, "persistent_memory_read")
        return contextual_candidate_bank(core, self._items, stage=stage)

    def snapshot(self) -> dict:
        return {
            "memory_version": self.memory_version,
            "representation": None if self.representation is None else {
                "model_fingerprint": self.representation.model_fingerprint,
                "tokenizer_sha256": self.representation.tokenizer_sha256,
                "dim": self.representation.dim,
            },
            "task_scope": self.task_scope,
            "evidence_ids": list(self.evidence_ids),
            "max_records": self.max_records,
            "max_tokens": self.max_tokens,
        }


__all__ = ["RepresentationIdentity", "ActiveMemoryView"]
