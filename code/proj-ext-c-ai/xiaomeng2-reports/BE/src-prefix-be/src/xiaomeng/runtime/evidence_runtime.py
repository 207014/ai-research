"""Per-session durable DN evidence runtime factory."""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from xiaomeng.core.p1_ledger import PredictionLifecycleLedger
from xiaomeng.events.store import EventStore
from xiaomeng.memory.governance import GovernedMemoryStore
from xiaomeng.runtime.configuration import RuntimeConfig

# The environment label the desktop runtime recorded before environment
# identity was derived from observable target facts.  It is never guessed at
# write time; it is only consulted to keep an existing data root recoverable.
LEGACY_ENVIRONMENT_ID = "desktop"
_LEGACY_ALIAS_SCHEMA = "xiaomeng-environment-alias-v1"


def _environment_root(
    config: RuntimeConfig,
    environment_id: str,
    session_id: str,
    legacy_environment_id: str | None,
    *,
    alias_legacy_root: bool = True,
    record_alias: bool = False,
) -> tuple[Path, Path]:
    """Resolve the evidence root for one environment without guessing.

    The environment identity *is* part of the durable path, so a data root
    written before the identity was derived would otherwise silently start a
    second, empty evidence account beside the real one.  The resolution is
    explicit and fail-closed:

    * an existing root for the requested environment always wins;
    * when the caller states that the requested environment *is* the one the
      legacy label named (``alias_legacy_root``), a recorded alias naming the
      legacy root is followed and the alias is written when the caller may
      create durable state (``record_alias``);
    * otherwise the legacy root is left untouched and a separate account is
      created, so a genuinely different environment is never handed the old
      environment's facts;
    * nothing is moved and nothing is read across two roots, so a live
      ledger's own lock files are never disturbed.

    Returns ``(root, aliased_from)`` where ``aliased_from`` is the legacy root
    the account was filed under, or the root itself when no alias applies.
    """
    root = config.data_root / environment_id / session_id / "evidence"
    if root.exists():
        return root, root
    if legacy_environment_id is None or legacy_environment_id == environment_id:
        return root, root
    legacy_root = config.data_root / legacy_environment_id / session_id / "evidence"
    if not legacy_root.is_dir():
        return root, root
    if not alias_legacy_root:
        return root, root
    alias_path = root.parent / "environment-alias.json"
    record = {
        "schema": _LEGACY_ALIAS_SCHEMA,
        "environment_id": environment_id,
        "aliased_to": str(legacy_root),
        "legacy_environment_id": legacy_environment_id,
        "recorded_at_ns": time.time_ns(),
        "note": ("this environment's evidence account was written under the "
                 "legacy label before the identity was derived from the "
                 "observable target; the account is reused, not forked"),
    }
    if alias_path.is_file():
        try:
            alias = json.loads(alias_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            alias = None
        if isinstance(alias, Mapping) and (
            alias.get("environment_id") == environment_id
            and str(alias.get("aliased_to", "")) == str(legacy_root)
        ):
            return legacy_root, legacy_root
        # An alias record that names another account is authoritative: do not
        # silently attach this environment to an unrelated legacy root.
        return root, root
    if record_alias:
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary = root.parent / f".environment-alias.{uuid.uuid4().hex}.tmp"
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8")
        os.replace(temporary, alias_path)
    return legacy_root, legacy_root


@dataclass
class EvidenceRuntime:
    ledger: PredictionLifecycleLedger
    governed_memory: GovernedMemoryStore
    event_store: EventStore
    root: Path
    recovered_prediction_ids: tuple[str, ...] = ()
    environment_id: str = LEGACY_ENVIRONMENT_ID
    aliased_from: str | None = None

    @property
    def checkpoint_path(self) -> Path:
        return self.root / "checkpoint.json"

    @classmethod
    def create(cls, config: RuntimeConfig, *, environment_id: str = LEGACY_ENVIRONMENT_ID, session_id: str = "session", legacy_environment_id: str | None = None, alias_legacy_root: bool = True) -> "EvidenceRuntime":
        root, aliased_from = _environment_root(
            config, environment_id, session_id, legacy_environment_id,
            alias_legacy_root=alias_legacy_root, record_alias=True)
        root.mkdir(parents=True, exist_ok=True)
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=16, generation_id=config.generation,
            environment_id=environment_id, ledger_id=f"xiaomeng:{environment_id}:{session_id}",
            durable_wal_path=root / "ledger.wal", durable_wal_lock_path=root / "ledger.lock",
            durable_trust_anchor_path=root / "ledger.trust-anchor",
        )
        governed = GovernedMemoryStore(
            ledger_id=ledger.ledger_id, max_events=2048, max_records=512,
            store_id=f"xiaomeng-memory:{environment_id}:{session_id}", permission_scope="desktop-local",
        )
        # A fresh account is anchored immediately, exactly as ``open`` does for
        # a new session.  Without the anchor a process that ended before its
        # first checkpoint would leave a non-empty WAL with no checkpoint, and
        # the strict recovery path refuses to attach a new ledger to it.
        ledger.save_checkpoint(root / "checkpoint.json")
        return cls(ledger, governed, EventStore(root / "events.jsonl"), root,
                   environment_id=environment_id,
                   aliased_from=aliased_from if aliased_from != root else None)

    @classmethod
    def open(cls, config: RuntimeConfig, *, environment_id: str = LEGACY_ENVIRONMENT_ID, session_id: str = "session", legacy_environment_id: str | None = None, alias_legacy_root: bool = True) -> "EvidenceRuntime":
        """Open the durable runtime, recovering one continuous ledger identity.

        A fresh session starts a new ledger on an empty WAL and immediately
        anchors a checkpoint. A returning session reloads the strictly
        validated checkpoint and replays the durable WAL tail through the
        single commit path, so a coordinator that is closed (or a process
        that crashed) resumes the same causal account instead of forking a
        new one. Entries left PENDING by an interrupted session are settled
        INCONCLUSIVE by the checkpoint load itself and reported through
        ``recovered_prediction_ids`` for audit persistence.

        ``environment_id`` is the derived identity of the bound target.  When
        it is passed, ``legacy_environment_id`` may name the label this data
        root used before environment identity was derived (``"desktop"``).
        ``alias_legacy_root`` states whether the requested environment really
        is the one that label named: only then is the existing legacy account
        reused through a recorded alias.  A genuinely different environment
        gets its own account and the legacy facts stay where they are, so no
        environment is ever handed another environment's evidence.  Nothing is
        moved or copied, so a live ledger's own lock files are never disturbed,
        and the ledger keeps its immutable identity -- the alias never rewrites
        a recorded fact and never creates a second subject.
        """
        root, aliased_from = _environment_root(
            config, environment_id, session_id, legacy_environment_id,
            alias_legacy_root=alias_legacy_root, record_alias=True)
        root.mkdir(parents=True, exist_ok=True)
        checkpoint_path = root / "checkpoint.json"
        recovered: tuple[str, ...] = ()
        if checkpoint_path.exists():
            # Read only the checkpoint's pre-load entry claims to identify the
            # predictions this open must report as recovered; the load itself
            # recomputes pending state after replaying the durable WAL tail.
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            recovered = tuple(
                str(entry["prediction_id"])
                for entry in payload.get("entries", ())
                if entry.get("lifecycle_state") == "PENDING"
            )
            ledger = PredictionLifecycleLedger.load_checkpoint(
                checkpoint_path,
                durable_wal_path=root / "ledger.wal",
                durable_wal_lock_path=root / "ledger.lock",
                durable_trust_anchor_path=root / "ledger.trust-anchor",
            )
        else:
            ledger = PredictionLifecycleLedger(
                state_dim=1, n_actions=16, generation_id=config.generation,
                environment_id=environment_id, ledger_id=f"xiaomeng:{environment_id}:{session_id}",
                durable_wal_path=root / "ledger.wal", durable_wal_lock_path=root / "ledger.lock",
                durable_trust_anchor_path=root / "ledger.trust-anchor",
            )
            ledger.save_checkpoint(checkpoint_path)
        governed = GovernedMemoryStore(
            ledger_id=ledger.ledger_id, max_events=2048, max_records=512,
            store_id=f"xiaomeng-memory:{environment_id}:{session_id}", permission_scope="desktop-local",
        )
        return cls(ledger, governed, EventStore(root / "events.jsonl"), root,
                   recovered_prediction_ids=recovered,
                   environment_id=environment_id,
                   aliased_from=aliased_from if aliased_from != root else None)

    def save_checkpoint(self) -> Path:
        """Advance the durable checkpoint and trust anchor to the ledger head."""
        self.ledger.save_checkpoint(self.checkpoint_path)
        return self.checkpoint_path

    def close(self) -> None:
        """Checkpoint and release the WAL/anchor path locks for the next session."""
        self.save_checkpoint()
        self.ledger.close()
