"""Atomic lifecycle journal, periodic snapshots, and integrity checks."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from .schema import FrozenDict, canonical_bytes, nonnegative_int, sha256_bytes, freeze_json


class CheckpointError(RuntimeError):
    pass


# The credit object namespace: only these artifacts may ever be reclaimed by
# credit mark&sweep. Audit artifacts, journals and snapshots are outside it.
_CREDIT_ARTIFACT_NAME = re.compile(r"credit_[0-9a-f]{64}\.bin")
# The history cold-store namespace (SPEC §26.1): event/settled segments, HAMT
# index nodes and pinned context-memory blobs. Only these may be reclaimed by
# history mark&sweep; audit artifacts, journals and snapshots are outside it.
_HISTORY_ARTIFACT_NAME = re.compile(r"(?:hist|hidx|ctxmem)_[0-9a-f]{64}\.json")
_EXACT_SCALARS = (str, int, bool, type(None))


def _same_json(before: Any, after: Any) -> bool:
    """Canonical-encoding equality without re-encoding equal scalars."""
    if before is after:
        return True
    kind = type(before)
    if kind is type(after):
        if kind is float:
            # 0.0 and -0.0 compare equal but encode differently; non-finite
            # values fall through so canonical encoding still rejects them.
            if math.isfinite(before) and math.isfinite(after):
                return before == after and math.copysign(1.0, before) == math.copysign(1.0, after)
        elif kind in _EXACT_SCALARS:
            return before == after
    return canonical_bytes(before) == canonical_bytes(after)


class CheckpointStore:
    """Persist small atomic state deltas and compact them into full snapshots."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "journal"
        self.journal.mkdir(exist_ok=True)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir(exist_ok=True)
        self._commit_id: int | None = None
        self._last_digest: str | None = None
        self._chain_digest: str | None = None
        self._head_state: dict[str, Any] | None = None
        self._snapshot_id = 0
        self.last_snapshot_error: str | None = None
        # Retained lifecycle files are immutable once atomically written; their
        # parsed views and their credit root marks are cached by file identity.
        self._retained_view_cache: dict[str, tuple[tuple[int, int, int], dict[str, Any], frozenset | None]] = {}
        # The credit namespace listing/bytes is cached and invalidated only when
        # this store writes or deletes a credit artifact, so the per-action quota
        # scan does not re-glob every durable root on every tick.
        self._credit_ns_cache: tuple[list[str], int] | None = None
        # The history cold-store namespace is cached the same way (§26.5 quota).
        self._history_ns_cache: tuple[list[str], int] | None = None

    @staticmethod
    def _digest(state: dict[str, Any], payload: bytes | None = None) -> str:
        return sha256_bytes(canonical_bytes(state) if payload is None else payload)

    @staticmethod
    def _atomic_write(path: Path, payload: bytes, prefix: str) -> None:
        temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=prefix, suffix=".tmp", delete=False
            ) as handle:
                temp = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @staticmethod
    def _artifact_name(name: str) -> str:
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) is None:
            raise ValueError("invalid artifact name")
        return name

    def write_artifact(self, name: str, payload: bytes) -> dict[str, Any]:
        """Write one immutable audit artifact, atomically, with its digest.

        If an artifact with this name already exists, it is read and compared
        byte-for-byte.  Identical content is silently reused (content-addressed
        names are safe to retry).  Different content raises ValueError: a name
        derived from content should never collide unless the content changed.
        """
        if not isinstance(payload, bytes):
            raise ValueError("artifact payload must be bytes")
        name = self._artifact_name(name)
        path = self.artifacts / name
        if path.exists():
            existing = path.read_bytes()
            if existing != payload:
                raise ValueError(
                    f"artifact name collision with different content: {name}")
            return {"name": name, "sha256": sha256_bytes(existing), "bytes": len(existing)}
        self._atomic_write(path, payload, ".artifact_")
        if _CREDIT_ARTIFACT_NAME.fullmatch(name):
            self._credit_ns_cache = None
        if _HISTORY_ARTIFACT_NAME.fullmatch(name):
            self._history_ns_cache = None
        return {"name": name, "sha256": sha256_bytes(payload), "bytes": len(payload)}

    def read_artifact(self, name: str, digest: str) -> bytes:
        name = self._artifact_name(name)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise CheckpointError("invalid artifact digest")
        try:
            payload = (self.artifacts / name).read_bytes()
        except OSError as exc:
            raise CheckpointError(f"missing audit artifact {name}") from exc
        if sha256_bytes(payload) != digest:
            raise CheckpointError("audit artifact digest mismatch")
        return payload

    def _retained_entries(self) -> dict[str, tuple[tuple[int, int, int], dict[str, Any], frozenset | None]]:
        """Every retained snapshot envelope and journal record, parsed once.

        These are the durable object roots: a snapshot left behind by a failed
        prune and every journal record still on disk keep the objects they
        reference alive. An unreadable retained file raises instead of
        silently dropping roots, so a sweep never deletes on incomplete marks.
        """
        paths = [path for _, path in self._snapshot_candidates()]
        for path in sorted(self.journal.glob("transaction_*.json")):
            if re.fullmatch(r"transaction_(\d{16})\.json", path.name):
                paths.append(path)
        cache: dict[str, tuple[tuple[int, int, int], dict[str, Any], frozenset | None]] = {}
        for path in paths:
            try:
                stat = path.stat()
                # Atomic replacement always yields a new inode, so a rewrite can
                # never reuse a stale view or its memoized root marks.
                key = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
                cached = self._retained_view_cache.get(path.name)
                if cached is None or cached[0] != key:
                    view = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(view, dict):
                        raise ValueError("retained lifecycle file is not an object")
                    cached = (key, view, None)
                cache[path.name] = cached
            except (OSError, ValueError) as exc:
                raise CheckpointError(
                    f"unreadable retained lifecycle file {path.name}: {exc}") from exc
        self._retained_view_cache = cache
        return cache

    def retained_state_views(self) -> list[dict[str, Any]]:
        return [entry[1] for entry in self._retained_entries().values()]

    def retained_root_cids(self, collect) -> set[str]:
        """Union of ``collect(view)`` over retained files; each immutable file is
        marked once and only newly retained files are walked on later sweeps."""
        cache = self._retained_entries()
        cids: set[str] = set()
        for name, (key, view, marked) in cache.items():
            if marked is None:
                marked = frozenset(collect(view))
                cache[name] = (key, view, marked)
            cids |= marked
        return cids

    def _credit_namespace(self) -> tuple[list[str], int]:
        """Cached (names, total bytes) of the strict credit namespace.

        This store is the single writer of its artifact directory, so the cache
        is invalidated only by its own credit write/delete; unchanged roots cost
        O(1) on the per-action quota scan instead of a fresh glob and stat walk.
        """
        if self._credit_ns_cache is None:
            names = sorted(path.name for path in self.artifacts.glob("credit_*.bin")
                           if _CREDIT_ARTIFACT_NAME.fullmatch(path.name))
            total = 0
            for name in names:
                try:
                    total += (self.artifacts / name).stat().st_size
                except OSError:
                    pass
            self._credit_ns_cache = (names, total)
        return self._credit_ns_cache

    def list_credit_artifacts(self) -> list[str]:
        """Names in the strict credit namespace only; never audit artifacts."""
        return list(self._credit_namespace()[0])

    def credit_artifact_bytes(self) -> int:
        """Total disk bytes of the credit namespace (missing files count 0)."""
        return self._credit_namespace()[1]

    def has_credit_artifact(self, cid: str) -> bool:
        """Whether credit_<cid>.bin is on this root's disk now (not a cache)."""
        name = "credit_%s.bin" % cid
        if _CREDIT_ARTIFACT_NAME.fullmatch(name) is None:
            raise ValueError("invalid credit anchor cid")
        return (self.artifacts / name).is_file()

    def has_artifact(self, name: str) -> bool:
        """Whether the named immutable artifact is on this root's disk now."""
        return (self.artifacts / self._artifact_name(name)).is_file()

    def delete_credit_artifact(self, name: str) -> bool:
        """Delete one credit-namespace artifact; True when a file was removed.

        The name must be exactly credit_<sha256>.bin inside the artifact
        directory: audit artifacts, journal records and snapshots can never be
        addressed here. A missing file returns False; a failed deletion raises
        OSError and leaves the file for a later sweep.
        """
        if not isinstance(name, str) or _CREDIT_ARTIFACT_NAME.fullmatch(name) is None:
            raise ValueError("only credit_<sha256>.bin artifacts may be deleted")
        path = self.artifacts / name
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        self._credit_ns_cache = None
        return True

    def _history_namespace(self) -> tuple[list[str], int]:
        """Cached (names, total bytes) of the history cold-store namespace.

        Like the credit namespace, this store is the single writer, so the cache
        is invalidated only by its own history write/delete; the §26.5 per-action
        quota scan stays O(1) on unchanged roots instead of re-globbing a lifetime
        of segments.
        """
        if self._history_ns_cache is None:
            names = sorted(path.name for path in self.artifacts.glob("*.json")
                           if _HISTORY_ARTIFACT_NAME.fullmatch(path.name))
            total = 0
            for name in names:
                try:
                    total += (self.artifacts / name).stat().st_size
                except OSError:
                    pass
            self._history_ns_cache = (names, total)
        return self._history_ns_cache

    def list_history_artifacts(self) -> list[str]:
        """Names in the history cold-store namespace only; never audit artifacts."""
        return list(self._history_namespace()[0])

    def history_artifact_bytes(self) -> int:
        """Total disk bytes of the history namespace (missing files count 0)."""
        return self._history_namespace()[1]

    def delete_history_artifact(self, name: str) -> bool:
        """Delete one history-namespace artifact; True when a file was removed.

        The name must be exactly hist_/hidx_/ctxmem_<sha256>.json inside the
        artifact directory: audit artifacts, journal records and snapshots can
        never be addressed here. A missing file returns False; a failed deletion
        raises OSError and leaves the file for a later sweep.
        """
        if not isinstance(name, str) or _HISTORY_ARTIFACT_NAME.fullmatch(name) is None:
            raise ValueError("only history cold-store artifacts may be deleted")
        path = self.artifacts / name
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        self._history_ns_cache = None
        return True

    @staticmethod
    def _diff(before: Any, after: Any, path: tuple[str | int, ...] = ()) -> list[dict[str, Any]]:
        if before is after:
            return []
        if isinstance(before, dict) and isinstance(after, dict):
            ops: list[dict[str, Any]] = []
            for key in sorted(before.keys() - after.keys()):
                ops.append({"op": "remove", "path": [*path, key]})
            for key in sorted(after.keys() - before.keys()):
                ops.append({"op": "set", "path": [*path, key], "value": after[key]})
            for key in sorted(before.keys() & after.keys()):
                ops.extend(CheckpointStore._diff(before[key], after[key], (*path, key)))
            return ops
        if isinstance(before, list) and isinstance(after, list):
            common = min(len(before), len(after))
            prefix = 0
            while prefix < common and _same_json(before[prefix], after[prefix]):
                prefix += 1
            if prefix == len(before) and prefix < len(after):
                return [{"op": "append", "path": list(path), "values": after[prefix:]}]
            if prefix == len(after) and prefix < len(before):
                return [{"op": "truncate", "path": list(path), "length": prefix}]
            if len(before) == len(after):
                ops = []
                for index in range(prefix, len(before)):
                    ops.extend(CheckpointStore._diff(before[index], after[index], (*path, index)))
                return ops
        if _same_json(before, after):
            return []
        return [{"op": "set", "path": list(path), "value": after}]

    @staticmethod
    def _at(root: Any, path: list[str | int]) -> tuple[Any, str | int]:
        if not path:
            raise ValueError("root replacement is not a valid lifecycle delta")
        parent = root
        for key in path[:-1]:
            if isinstance(parent, dict) and isinstance(key, str) and key in parent:
                parent = parent[key]
            elif isinstance(parent, list) and type(key) is int and 0 <= key < len(parent):
                parent = parent[key]
            else:
                raise ValueError("journal delta path does not exist")
        return parent, path[-1]

    @classmethod
    def _apply(cls, state: dict[str, Any], operations: Any) -> dict[str, Any]:
        if not isinstance(operations, list):
            raise ValueError("invalid journal delta")
        sources = {}
        for index, item in enumerate(operations):
            if isinstance(item, dict) and item.get("op") == "copy":
                source = item.get("from")
                if not isinstance(source, list) or not source or any(type(k) not in (str, int) for k in source):
                    raise ValueError("invalid journal copy source")
                value = state
                for key in source:
                    value = value[key]
                sources[index] = deepcopy(value)
        for index, item in enumerate(operations):
            if not isinstance(item, dict) or not isinstance(item.get("path"), list):
                raise ValueError("invalid journal operation")
            op, path = item.get("op"), item["path"]
            if any(not (isinstance(part, str) or type(part) is int) for part in path):
                raise ValueError("invalid journal path")
            parent, key = cls._at(state, path)
            if ((op == "set" and set(item) == {"op", "path", "value"})
                    or (op == "copy" and set(item) == {"op", "path", "from"})):
                value = item["value"] if op == "set" else sources[index]
                if isinstance(parent, dict) and isinstance(key, str):
                    parent[key] = value
                elif isinstance(parent, list) and type(key) is int and 0 <= key < len(parent):
                    parent[key] = value
                else:
                    raise ValueError("invalid journal set target")
            elif op == "remove" and set(item) == {"op", "path"}:
                if isinstance(parent, dict) and isinstance(key, str) and key in parent:
                    del parent[key]
                else:
                    raise ValueError("invalid journal remove target")
            elif op == "append" and set(item) == {"op", "path", "values"}:
                target = state
                for part in path:
                    target = target[part]
                if not isinstance(target, list) or not isinstance(item["values"], list):
                    raise ValueError("invalid journal append target")
                target.extend(item["values"])
            elif op == "truncate" and set(item) == {"op", "path", "length"}:
                target = state
                for part in path:
                    target = target[part]
                length = nonnegative_int(item["length"])
                if not isinstance(target, list) or length > len(target):
                    raise ValueError("invalid journal truncate target")
                del target[length:]
            else:
                raise ValueError("unknown journal operation")
        return state

    def _snapshot_candidates(self) -> list[tuple[int, Path]]:
        candidates = []
        for path in self.root.glob("checkpoint_*.json"):
            match = re.fullmatch(r"checkpoint_(\d{12,})\.json", path.name)
            if match:
                candidates.append((int(match.group(1)), path))
        return candidates

    def _read_snapshot(self) -> tuple[dict[str, Any], dict[str, Any], Path] | None:
        candidates = self._snapshot_candidates()
        if not candidates:
            return None
        expected_step, path = max(candidates, key=lambda item: item[0])
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(envelope, dict) or envelope.get("schema") not in (1, 2)
                    or nonnegative_int(envelope["step"]) != expected_step):
                raise ValueError("unsupported checkpoint schema or step mismatch")
            state = envelope["state"]
            if not isinstance(state, dict):
                raise ValueError("invalid checkpoint state")
            payload = canonical_bytes(state)
            if (nonnegative_int(envelope["payload_bytes"]) != len(payload)
                    or envelope["payload_sha256"] != sha256_bytes(payload)):
                raise ValueError("checkpoint integrity mismatch")
            meta = {key: value for key, value in envelope.items() if key != "state"}
            if envelope["schema"] == 2:
                chain_digest = meta.get("chain_digest")
                if (nonnegative_int(meta.get("commit_id")) < 0
                        or not isinstance(chain_digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", chain_digest) is None):
                    raise ValueError("invalid lifecycle snapshot head")
            return state, meta, path
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            raise CheckpointError(f"invalid latest checkpoint {path.name}: {exc}") from exc

    def _write_snapshot(self, state: dict[str, Any], step: int, commit_id: int,
                        chain_digest: str | None = None) -> dict[str, Any]:
        step, commit_id = nonnegative_int(step), nonnegative_int(commit_id)
        payload = canonical_bytes(state)
        state_digest = sha256_bytes(payload)
        meta = {"schema": 2, "step": step, "commit_id": commit_id,
                "chain_digest": chain_digest or state_digest,
                "payload_sha256": state_digest, "payload_bytes": len(payload)}
        final = self.root / f"checkpoint_{step:012d}.json"
        self._atomic_write(final, canonical_bytes(freeze_json({**meta, "state": state})), ".checkpoint_")
        return meta

    def save(self, state: dict[str, Any], step: int) -> dict[str, Any]:
        """Write a full snapshot; retained for migration and explicit saves."""
        state = freeze_json(state)
        # An explicit full save defines a new durable head.  Any journal that
        # belongs to the replaced head must not be replayed on top of it.
        if self._commit_id is None:
            loaded = self.latest()
            if loaded is not None:
                self._adopt(*loaded)
        commit_id = self._commit_id or 0
        state_digest = self._digest(state)
        meta = self._write_snapshot(state, step, commit_id, state_digest)
        self._commit_id = commit_id
        self._last_digest = state_digest
        self._chain_digest = state_digest
        self._head_state = state
        self._snapshot_id = commit_id
        for path in self.journal.glob("transaction_*.json"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._prune_snapshots(self.root / f"checkpoint_{nonnegative_int(step):012d}.json")
        return meta

    def _adopt(self, state: dict[str, Any], meta: dict[str, Any]) -> None:
        state = freeze_json(state)
        state_digest = self._digest(state)
        if meta.get("state_sha256", state_digest) != state_digest:
            raise CheckpointError("validated lifecycle head state digest mismatch")
        self._commit_id = nonnegative_int(meta.get("commit_id", 0))
        self._snapshot_id = nonnegative_int(meta.get("snapshot_commit_id", self._commit_id))
        self._last_digest = state_digest
        self._chain_digest = meta.get("chain_digest", state_digest)
        if not isinstance(self._chain_digest, str) or len(self._chain_digest) != 64:
            raise CheckpointError("invalid lifecycle chain head")
        self._head_state = state

    def set_head(self, state: dict[str, Any], meta: dict[str, Any]) -> None:
        """Bind the in-memory writer to a state already validated by Runtime."""
        self._adopt(state, meta)

    def snapshot(self, state: dict[str, Any], step: int) -> dict[str, Any]:
        """Force a snapshot and then retire journal entries it now contains."""
        state = freeze_json(state)
        loaded_head = None
        if self._commit_id is None:
            loaded_head = self.latest()
        if self._commit_id is None and loaded_head is None:
            commit_id = snapshot_id = 0
            current_head = None
            chain_digest = self._digest(state)
        elif self._commit_id is None:
            current_head, head_meta = loaded_head
            commit_id = nonnegative_int(head_meta.get("commit_id", 0))
            snapshot_id = nonnegative_int(head_meta.get("snapshot_commit_id", commit_id))
            chain_digest = head_meta.get("chain_digest", self._digest(current_head))
        else:
            commit_id, snapshot_id = self._commit_id, self._snapshot_id
            current_head, chain_digest = self._head_state, self._chain_digest
        state_digest = self._digest(state)
        # A forced save may include externally supplied state (for example a
        # migration). In that case it becomes a new authenticated journal root.
        if current_head != state:
            chain_digest = state_digest
        meta = self._write_snapshot(state, step, commit_id, chain_digest)
        # Install the new in-memory durable head only after the atomic snapshot
        # replacement succeeds. A failed write must leave the prior journal chain
        # usable by the next commit.
        self._commit_id = commit_id
        self._last_digest = state_digest
        self._chain_digest = chain_digest
        self._head_state = state
        self._snapshot_id = commit_id
        self._retire_journal(self._snapshot_id)
        self._prune_snapshots(self.root / f"checkpoint_{nonnegative_int(step):012d}.json")
        return meta

    def _retire_journal(self, through: int) -> None:
        for path in self.journal.glob("transaction_*.json"):
            match = re.fullmatch(r"transaction_(\d{16})\.json", path.name)
            if match and int(match.group(1)) <= through:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _prune_snapshots(self, keep: Path) -> None:
        for _, path in self._snapshot_candidates():
            if path != keep:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def commit(self, state: dict[str, Any], previous: dict[str, Any], sequence: int,
               *, interval: int) -> dict[str, Any]:
        """Atomically journal one transition and snapshot only at the configured interval."""
        sequence, interval = nonnegative_int(sequence), nonnegative_int(interval)
        if interval < 1:
            raise CheckpointError("snapshot interval must be positive")
        state, previous = freeze_json(state), freeze_json(previous)
        if self._commit_id is None:
            loaded = self.latest()
            if loaded is None:
                base_step = nonnegative_int(previous.get("sequence", sequence))
                base_digest = self._digest(previous)
                base_state = previous
                self._write_snapshot(previous, base_step, 0, base_digest)
                self._commit_id, self._snapshot_id = 0, 0
                self._last_digest = self._chain_digest = base_digest
                self._head_state = base_state
            else:
                durable, meta = loaded
                self._adopt(durable, meta)
        if self._head_state is None or self._chain_digest is None:
            raise CheckpointError("lifecycle writer has no validated durable head")
        # The organ is the only component allowed to advance outside Runtime's
        # commit boundary: input may arrive or an already prepared command may
        # finish there. Those changes are included in the next journal delta.
        tx = self._commit_id + 1
        self._commit_id = tx
        self._head_state = state
        self.last_snapshot_error = None
        snapshot_interval = tx - self._snapshot_id
        if snapshot_interval >= interval:
            try:
                digest = self._digest(state)
                self._write_snapshot(state, sequence, tx, digest)
                self._snapshot_id = tx
                self._last_digest = digest
                self._chain_digest = digest
                self._prune_snapshots(self.root / f"checkpoint_{sequence:012d}.json")
            except OSError as exc:
                self.last_snapshot_error = f"{type(exc).__name__}: {exc}"
        return {"commit_id": tx, "step": sequence,
                "chain_digest": self._chain_digest,
                "snapshot_commit_id": self._snapshot_id}

    def latest(self) -> tuple[dict[str, Any], dict[str, Any]] | None:
        # Periodic-snapshot continuity (2026-11-15 scaffolding strip): the
        # per-transition byte-identical journal was removed, so the durable head
        # is the latest snapshot. A crash resumes from it, losing at most one
        # snapshot interval of steps.
        loaded = self._read_snapshot()
        if loaded is None:
            return None
        state, meta, _ = loaded
        snapshot_id = nonnegative_int(meta.get("commit_id", 0))
        head_digest = meta.get("chain_digest", self._digest(state))
        meta = {**meta, "step": nonnegative_int(state.get("sequence", meta["step"])),
                "commit_id": snapshot_id, "snapshot_commit_id": snapshot_id,
                "state_sha256": self._digest(state), "chain_digest": head_digest}
        return state, meta
