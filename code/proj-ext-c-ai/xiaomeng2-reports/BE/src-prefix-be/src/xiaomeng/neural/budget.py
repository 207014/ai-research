"""Unified storage-budget governance for the subject's durable stores.

Count ceilings are abolished (unbounded-growth principle): the single hard
constraint is a configurable total storage budget.  When space runs out,
renewable derived bytes are evicted by evidence value; ledger facts, trust
anchors, unique counterexamples, safety constraints and both checkpoint
generations are never silently evicted.  Metering is deterministic on-disk
byte accounting -- no sampling, no wall clock.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

SCHEMA = "storage-budget-v1"

# Buckets are the first-level directories under data_root whose bytes are
# accounted as renewable derived stores.  Anything not listed here is still
# metered under "other" but is never an eviction candidate by default.
EVICTABLE_STORES = ("episodes", "learning_evidence", "artifacts", "neural_archive")

# Paths that must never be evicted, matched against path parts/name:
# P1 ledger facts and unsettled WAL, trust anchors, both checkpoint
# generations, any explicit safety constraint marker, and the subject's
# durable evidence archives (``*.archive.jsonl``).  An archive holds evidence
# that already left the bounded in-memory working set, so evicting it would
# silently destroy the very records the retention law promises to keep.
_PROTECTED_NAMES = frozenset({
    "ledger.wal", "ledger.trust-anchor", "checkpoint.json",
    "active.json", "best-verified.json", "graph.genesis.json",
})
_PROTECTED_SUFFIXES = (".wal", ".lock", ".trust-anchor", ".archive.jsonl")


class BudgetExhausted(RuntimeError):
    """Raised when no evictable bytes remain; never drop data silently."""


# Evidence-value model (M-G0 advisory P2 closure): value = verification
# weight x logical-tick decay x uniqueness.  Unreadable bytes and records
# that self-identify as unique counterexamples / safety constraints are
# valued highest (evicted last, never first).
_VERIFICATION_WEIGHTS = {"VERIFIED": 1.0}
_DEFAULT_VERIFICATION_WEIGHT = 0.5
_PRESERVE_VALUE = 1e18


def evidence_value_fn(now_tick: int, *, decay: float = 0.99) -> Callable[[Path], float]:
    """Build a real evidence-value function over durable record files.

    Reads each candidate file's JSON body for ``verification_status`` /
    ``time_index`` (or ``logical_tick``) and a ``unique_counterexample`` or
    ``safety_constraint`` marker.  Deterministic; no wall clock.
    """
    if not isinstance(now_tick, int) or now_tick < 0:
        raise ValueError("now_tick must be a non-negative integer")
    if not 0.0 < decay <= 1.0:
        raise ValueError("decay must be within (0, 1]")

    def value(path: Path) -> float:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _PRESERVE_VALUE  # never evict what we cannot inspect first
        if not isinstance(payload, dict):
            return _PRESERVE_VALUE
        if payload.get("unique_counterexample") or payload.get("safety_constraint"):
            return _PRESERVE_VALUE
        weight = _VERIFICATION_WEIGHTS.get(
            str(payload.get("verification_status", "")), _DEFAULT_VERIFICATION_WEIGHT)
        tick = payload.get("time_index", payload.get("logical_tick"))
        if isinstance(tick, int) and 0 <= tick <= now_tick:
            return weight * (decay ** (now_tick - tick))
        return weight

    return value


@dataclass(frozen=True)
class StorageBudget:
    """Frozen value object: the single hard constraint."""

    total_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.total_bytes, int) or self.total_bytes <= 0:
            raise ValueError("total_bytes must be a positive integer")


@dataclass(frozen=True)
class EvictionCandidate:
    store: str
    path: str
    value_score: float
    bytes: int
    # Stat fingerprint captured when the candidate was selected.  ``_evict_one``
    # re-stats and refuses to delete when it differs, so a file replaced between
    # selection and deletion is never destroyed under the old candidate's claim.
    fingerprint: tuple[int, int, int, int] | None = None


def _is_protected(path: Path) -> bool:
    if path.name in _PROTECTED_NAMES:
        return True
    return any(path.name.endswith(suffix) for suffix in _PROTECTED_SUFFIXES)


def _normalise_protected_paths(
    data_root: Path, paths: Iterable[Path | str],
) -> frozenset[str]:
    """Normalise a referenced-path set to data-root-relative posix strings.

    A path outside the data root can never be an eviction candidate; it is
    still recorded under its resolved string so a forged relative candidate
    cannot accidentally match it.  Unresolvable entries are kept verbatim
    (conservative: an unreadable reference must never be dropped from the
    protection set).
    """
    out: set[str] = set()
    root = data_root.resolve()
    for item in paths:
        try:
            path = Path(str(item))
            if not path.is_absolute():
                path = data_root / path
            rel = path.resolve().relative_to(root)
        except (OSError, ValueError):
            out.add(os.path.normpath(str(item)))
            continue
        out.add(rel.as_posix())
    return frozenset(out)


class StorageMeter:
    """Deterministic byte metering + fail-closed budget enforcement.

    Eviction is conservative: a path is never a candidate when it is matched
    by the name/suffix protection list, when it is in the caller's explicit
    ``protected_paths`` (the files referenced by events, checkpoints, rollback
    snapshots or archives), or when its first-level store is declared
    authoritative through ``protected_stores``.  When the caller cannot
    enumerate its references (``references_complete=False``) nothing is ever
    deleted and an over-budget write is refused.  When the safely evictable
    bytes are insufficient the write is refused *before* deleting anything, so
    a doomed write never destroys evidence.
    """

    def __init__(self, budget: StorageBudget, data_root: Path | str,
                 *, value_fn: Callable[[Path], float] | None = None,
                 audit_path: Path | str | None = None,
                 protected_paths: Iterable[Path | str] | None = None,
                 protected_stores: Iterable[str] = (),
                 references_complete: bool = True) -> None:
        if not isinstance(budget, StorageBudget):
            raise TypeError("budget must be a StorageBudget")
        if type(references_complete) is not bool:
            raise TypeError("references_complete must be a bool")
        self._budget = budget
        self._root = Path(data_root)
        # Callers inject the evidence-value model; the default refuses to
        # guess (all equal) so eviction order is then filename order, which is
        # at least deterministic.
        self._value_fn = value_fn or (lambda path: 0.0)
        self._audit_path = (
            Path(audit_path) if audit_path is not None
            else self._root / "neural" / "budget_audit.jsonl"
        )
        self._protected_stores = frozenset(str(store) for store in protected_stores)
        self._protected_paths = _normalise_protected_paths(
            self._root, protected_paths or ())
        self._references_complete = references_complete

    @property
    def budget(self) -> StorageBudget:
        return self._budget

    def _store_of(self, rel: str) -> str:
        head, sep, _tail = rel.partition("/")
        return head if sep else "other"

    def _protected(self, path: Path, rel: str) -> bool:
        """Conservative protection: name/suffix, explicit reference or store."""
        if _is_protected(path):
            return True
        if rel in self._protected_paths:
            return True
        return self._store_of(rel) in self._protected_stores

    def usage(self) -> Mapping[str, int]:
        """All on-disk bytes under data_root, grouped by first-level directory.

        Every real byte is counted, including this meter's own audit journal:
        excluding it would make real disk usage invisible to the budget.
        """
        totals: dict[str, int] = {}
        if not self._root.exists():
            return totals
        for dirpath, _dirnames, filenames in os.walk(self._root):
            for name in filenames:
                path = Path(dirpath) / name
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                rel = path.relative_to(self._root)
                store = rel.parts[0] if len(rel.parts) > 1 else "other"
                totals[store] = totals.get(store, 0) + size
        return totals

    def headroom(self) -> int:
        return self._budget.total_bytes - sum(self.usage().values())

    def evict_candidates(self, planned_bytes: int) -> tuple[EvictionCandidate, ...]:
        """Evictable files, lowest evidence value first (deterministic ties).

        Referenced / authoritative files are excluded here and re-checked at
        deletion time.  ``planned_bytes`` is accepted for API compatibility;
        the candidate set is the complete safely-evictable set.
        """
        if not isinstance(planned_bytes, int) or planned_bytes < 0:
            raise ValueError("planned_bytes must be a non-negative integer")
        candidates: list[EvictionCandidate] = []
        if not self._root.exists():
            return ()
        for dirpath, _dirnames, filenames in os.walk(self._root):
            for name in filenames:
                path = Path(dirpath) / name
                rel = path.relative_to(self._root).as_posix()
                store = self._store_of(rel)
                if store not in EVICTABLE_STORES or self._protected(path, rel):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                candidates.append(EvictionCandidate(
                    store=store, path=rel,
                    value_score=float(self._value_fn(path)), bytes=stat.st_size,
                    fingerprint=(stat.st_dev, stat.st_ino, stat.st_size,
                                 stat.st_mtime_ns)))
        candidates.sort(key=lambda c: (c.value_score, c.path))
        return tuple(candidates)

    def check(self, planned_bytes: int) -> None:
        """Pre-write gate: evict safely renewable bytes or fail closed."""
        if not isinstance(planned_bytes, int) or planned_bytes < 0:
            raise ValueError("planned_bytes must be a non-negative integer")
        # Fast-fail (M-G0 advisory P2): a write that can never fit must be
        # refused before evicting anything -- evicting renewable bytes for a
        # hopeless write destroys evidence for nothing.
        if planned_bytes > self._budget.total_bytes:
            raise BudgetExhausted(
                f"planned write {planned_bytes} bytes exceeds the total "
                f"storage budget {self._budget.total_bytes}; refusing to evict")
        if self.headroom() >= planned_bytes:
            return
        # Unknown / incomplete references must never be guessed away: refuse
        # the over-budget write without deleting anything.
        if not self._references_complete:
            raise BudgetExhausted(
                "references are not fully enumerated; refusing to evict any "
                "file because an unknown evidence reference may still need it")
        needed = planned_bytes - self.headroom()
        candidates = self.evict_candidates(planned_bytes)
        available = sum(candidate.bytes for candidate in candidates)
        # Conservative fail-closed: if the safely evictable bytes cannot cover
        # the shortfall, refuse BEFORE deleting anything.  A doomed write must
        # never destroy evidence, and residual capacity is never overstated.
        if available < needed:
            raise BudgetExhausted(
                f"storage budget exhausted: need {planned_bytes} bytes with "
                f"{self.headroom()} headroom; only {available} safely evictable "
                f"bytes are available; refusing to delete referenced evidence")
        freed = 0
        for candidate in candidates:
            if freed >= needed:
                break
            freed += self._evict_one(candidate)
        if self.headroom() < planned_bytes:
            raise BudgetExhausted(
                f"storage budget exhausted: need {planned_bytes} bytes, "
                f"headroom {self.headroom()} after evicting {freed}; "
                f"no further safely evictable bytes remain")

    def _evict_one(self, candidate: EvictionCandidate) -> int:
        """Write-ahead audit, then delete one renewable file.

        Immediately before the unlink the path is re-validated against the
        static protection set (name/suffix, explicit references, protected
        stores) and against the stat fingerprint captured at candidate
        selection.  A path that disappeared, or whose ``(st_dev, st_ino,
        st_size, st_mtime_ns)`` changed, is left alone and reports 0 bytes
        freed: the meter never destroys content that differs from the file it
        selected.  Returns the bytes actually freed.
        """
        target = self._root / candidate.path
        if self._protected(target, candidate.path):
            raise BudgetExhausted(
                f"refusing to evict protected path: {candidate.path}")
        try:
            stat = target.stat()
        except OSError:
            return 0
        if candidate.fingerprint is not None and (
                stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        ) != candidate.fingerprint:
            # The file was replaced or rewritten after selection; deleting it
            # now could destroy content the candidate never described.
            return 0
        size = stat.st_size
        record = {"action": "evict", "store": candidate.store,
                  "path": candidate.path, "bytes": size,
                  "value_score": candidate.value_score}
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self._audit_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            target.unlink()
        except FileNotFoundError:
            return 0
        except OSError:
            raise
        return size


def load_default_budget(config_path: Path | str | None = None) -> StorageBudget:
    """Load the budget from configs/storage_budget.json (single source)."""
    path = (
        Path(config_path) if config_path is not None
        else Path(__file__).resolve().parents[3] / "configs" / "storage_budget.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported storage budget schema: {payload.get('schema')}")
    return StorageBudget(total_bytes=int(payload["total_bytes"]))


__all__ = [
    "BudgetExhausted",
    "EVICTABLE_STORES",
    "EvictionCandidate",
    "SCHEMA",
    "StorageBudget",
    "StorageMeter",
    "evidence_value_fn",
    "load_default_budget",
]
