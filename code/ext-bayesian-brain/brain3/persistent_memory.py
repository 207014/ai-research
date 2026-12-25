"""Persistent causal memory for Brain3 with one authoritative latest state.

There are NO memory branches and no selectable alternate futures.

The permanent rule is:

    committed latest state + at most one invisible staging transaction

A staging transaction is not a branch. It is an uncommitted workspace used while
training/probing. Official runtime reads only the unique committed latest state.
If a probe succeeds, the staging transaction is atomically committed as
`latest_version + 1`. If it fails, staging is discarded and the committed latest
state never changes.

This module also separates three facts that must never be conflated:

1. INGESTED: source bytes physically exist in the evidence catalog.
2. OBSERVED: F actually saw the source and it has been staged/committed after the
   causal prediction boundary.
3. READABLE NOW: the current MemoryView permits the current prediction to read it.

Pre-ingesting a corpus therefore does not make it readable and cannot by itself
leak a future target. Durable semantic truth is source text/tokens/provenance/time
plus revision history. Latent vectors remain rebuildable caches because F may
continue training or widening.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .learning_stages import LearningStage, require


SCHEMA = "brain3-persistent-memory/v5"
DEFAULT_CANDIDATES = 64
DEFAULT_ACTIVE_TOKENS = 4096
DEFAULT_PROBE_TOKEN_TYPES = 24
DEFAULT_POSTINGS_PER_TOKEN = 512
DEFAULT_SQLITE_VM_STEPS = 250_000
# 对话记忆召回实测（2026-10-22）：23 个探针 token × 高频词可命中几乎全部证据
# （503 条事实时 probed 行数 12k），按 DEFAULT 的 25 万 VM 步会超预算。给小库
# 也留 100 万步余量；大库仍按 12·N 增长（E1：100 万条用 1200 万步）。
MIN_SCALE_VM_STEPS = 1_000_000
# 2026-10-22 E1：检索规模实测（历史研究记录，原始报告可能已归档）。
# 默认三个旋钮是为小库（≤10 万条）调的；库变大时必须按规模放大，否则
# 20 万条起就会 30/30 查询超 SQLite VM 预算、50 万条时候选被截断（召回 66.7%）。
SCALE_VM_STEPS_PER_EVIDENCE = 12
MAX_VM_STEPS = 50_000_000
MAX_POSTINGS_PER_TOKEN = 16_384
MAX_CANDIDATES = 1_024


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _content_sha(text: str, token_ids: Sequence[int], tokenizer_sha256: str) -> str:
    h = hashlib.sha256()
    h.update(tokenizer_sha256.encode("ascii"))
    h.update(b"\0")
    h.update(text.encode("utf-8"))
    h.update(b"\0")
    h.update(_canonical_json([int(x) for x in token_ids]).encode("utf-8"))
    return h.hexdigest()


class RetrievalBudgetExceeded(RuntimeError):
    """Search work exhausted a hard budget. This is not equivalent to no-match."""


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    source_type: str
    text: str
    token_ids: tuple[int, ...]
    tokenizer_sha256: str
    partition: str
    document_id: str | None = None
    document_start: int | None = None
    document_end: int | None = None
    source_event_time: int | None = None
    valid_at: int | None = None
    source_ref: str | None = None
    source_event_id: str | None = None
    source_text_sha256: str | None = None
    source_start: int | None = None
    source_end: int | None = None
    focus_start: int | None = None
    focus_end: int | None = None
    entity: str | None = None
    attribute: str | None = None
    value: str | None = None
    supersedes: tuple[str, ...] = ()
    annotation_source: str | None = None
    annotation_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # JSON corpus serialization turns tuples into arrays. Canonicalize the
        # two new sequence fields here so the existing EvidenceRecord loader
        # remains lossless without silently inferring missing annotations.
        for name in ("supersedes", "annotation_token_ids"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))
        if not self.evidence_id or not self.source_type or not self.text:
            raise ValueError("evidence identity/source/text must be nonempty")
        if len(self.token_ids) < 2 or any(type(x) is not int or x < 0 for x in self.token_ids):
            raise ValueError("evidence requires at least two nonnegative BPE token ids")
        if len(self.tokenizer_sha256) != 64:
            raise ValueError("tokenizer_sha256 must be a full SHA-256")
        if not self.partition:
            raise ValueError("partition must be explicit")
        if (self.document_start is None) != (self.document_end is None):
            raise ValueError("document_start/document_end must both be present or absent")
        if self.document_start is not None:
            if self.document_start < 0 or self.document_end <= self.document_start:
                raise ValueError("invalid half-open document span")
        for name, value in (("source_event_time", self.source_event_time),
                            ("valid_at", self.valid_at)):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        _validate_source_metadata(self)


SOURCE_METADATA_FIELDS = (
    "source_event_id", "source_text_sha256", "source_start", "source_end",
    "focus_start", "focus_end", "entity", "attribute", "value", "supersedes",
    "annotation_source", "annotation_token_ids",
)


def _source_metadata(record: Any) -> dict[str, Any]:
    return {name: getattr(record, name) for name in SOURCE_METADATA_FIELDS}


def _validate_source_metadata(record: Any) -> None:
    """A literal source span and optional declared facts, never inferred truth.

    Character offsets are half-open Unicode code-point offsets. Source spans
    locate ``text`` in the original event; focus spans locate a literal within
    that text. Missing metadata is unknown, including for legacy corpus rows.
    """
    source = (record.source_event_id, record.source_text_sha256,
              record.source_start, record.source_end)
    if any(value is not None for value in source):
        if not all(value is not None for value in source):
            raise ValueError("source event identity/hash/span must be supplied together")
        if not isinstance(record.source_event_id, str) or not record.source_event_id.strip():
            raise ValueError("source_event_id must be nonempty")
        digest = record.source_text_sha256
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("source_text_sha256 must be a lowercase SHA-256")
        if (type(record.source_start) is not int or type(record.source_end) is not int
                or record.source_start < 0
                or record.source_end - record.source_start != len(record.text)):
            raise ValueError("source span must exactly cover evidence text")
    if (record.focus_start is None) != (record.focus_end is None):
        raise ValueError("focus span endpoints must be supplied together")
    if record.focus_start is not None:
        if (record.source_event_id is None
                or type(record.focus_start) is not int or type(record.focus_end) is not int
                or not 0 <= record.focus_start < record.focus_end <= len(record.text)):
            raise ValueError("focus span must lie inside source evidence text")
    if (not isinstance(record.supersedes, tuple)
            or any(not isinstance(item, str) or not item for item in record.supersedes)
            or len(set(record.supersedes)) != len(record.supersedes)
            or record.evidence_id in record.supersedes):
        raise ValueError("supersedes must contain unique prior evidence identities")
    if (not isinstance(record.annotation_token_ids, tuple)
            or any(type(item) is not int or item < 0 for item in record.annotation_token_ids)):
        raise ValueError("annotation_token_ids must be nonnegative token ids")
    declared = (record.entity, record.attribute, record.value, record.annotation_source)
    if any(item is not None for item in declared) or record.supersedes or record.annotation_token_ids:
        if not all(isinstance(item, str) and item.strip() for item in declared):
            raise ValueError("declared facts need entity/attribute/value/annotation_source")
        if record.focus_start is None or not record.annotation_token_ids:
            raise ValueError("declared facts need a literal value span and encoded annotation")
        if record.text[record.focus_start:record.focus_end] != record.value:
            raise ValueError("declared value must equal its literal source span")


def _decode_source_metadata(value: str) -> dict[str, Any]:
    result = json.loads(value)
    result["supersedes"] = tuple(result.get("supersedes", ()))
    result["annotation_token_ids"] = tuple(result.get("annotation_token_ids", ()))
    return result


@dataclass(frozen=True)
class ObservedEvidence:
    evidence_id: str
    observed_at: int
    training_cursor: int | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id:
            raise ValueError("observed evidence needs an id")
        if type(self.observed_at) is not int or self.observed_at < 0:
            raise ValueError("observed_at must be nonnegative")
        if self.training_cursor is not None and (
                type(self.training_cursor) is not int or self.training_cursor < 0):
            raise ValueError("training_cursor must be nonnegative")


@dataclass(frozen=True)
class MemoryView:
    """Causal view over a committed memory version, optionally plus one staging tx.

    Normal runtime reads use the unique latest committed version. Replay may
    pin an earlier committed version so later observations cannot leak into an
    earlier point on the same continuous timeline. `transaction_id`, when
    present, exposes only that open staging workspace to its owning trainer.
    """

    latest_version: int
    observed_through: int
    partitions: tuple[str, ...]
    training_cursor: int | None = None
    current_document_id: str | None = None
    current_document_position: int | None = None
    transaction_id: str | None = None
    historical_read: bool = False
    max_candidates: int = DEFAULT_CANDIDATES
    max_active_tokens: int = DEFAULT_ACTIVE_TOKENS
    max_probe_token_types: int = DEFAULT_PROBE_TOKEN_TYPES
    max_postings_per_token: int = DEFAULT_POSTINGS_PER_TOKEN
    max_sqlite_vm_steps: int = DEFAULT_SQLITE_VM_STEPS

    def __post_init__(self) -> None:
        if type(self.latest_version) is not int or self.latest_version < 0:
            raise ValueError("latest_version must be a nonnegative integer")
        if type(self.observed_through) is not int or self.observed_through < 0:
            raise ValueError("observed_through must be nonnegative")
        if not self.partitions or any(not p for p in self.partitions):
            raise ValueError("at least one explicit visible partition is required")
        if self.training_cursor is not None and self.training_cursor < 0:
            raise ValueError("training_cursor must be nonnegative")
        if (self.current_document_id is None) != (self.current_document_position is None):
            raise ValueError("current document id/position must be supplied together")
        if self.current_document_position is not None and self.current_document_position < 0:
            raise ValueError("current_document_position must be nonnegative")
        if type(self.historical_read) is not bool:
            raise ValueError("historical_read must be boolean")
        budgets = (
            self.max_candidates, self.max_active_tokens, self.max_probe_token_types,
            self.max_postings_per_token, self.max_sqlite_vm_steps,
        )
        if any(type(x) is not int or x <= 0 for x in budgets):
            raise ValueError("all retrieval budgets must be positive integers")


def _next_power_of_two(value: int) -> int:
    power = 1
    while power < value:
        power *= 2
    return power


def scaled_retrieval_budgets(evidence_count: int) -> dict[str, int]:
    """Retrieval budgets for a store of ``evidence_count`` visible records.

    Measured on 2026-10-22 (E1 microbenchmark): 400–100k records are served by
    the defaults; 200k needs a larger SQLite VM budget; 500k–1M also need larger
    posting/candidate caps to keep recall@64 at 100%.  These formulas reproduce
    the configuration that measured 100% recall at 1M records.
    """
    count = max(1, int(evidence_count))
    vm_steps = min(MAX_VM_STEPS, max(MIN_SCALE_VM_STEPS,
                                    SCALE_VM_STEPS_PER_EVIDENCE * count))
    postings = min(MAX_POSTINGS_PER_TOKEN,
                   max(DEFAULT_POSTINGS_PER_TOKEN, _next_power_of_two(count // 128)))
    candidates = min(MAX_CANDIDATES,
                     max(DEFAULT_CANDIDATES, _next_power_of_two(count // 2048)))
    return {"max_sqlite_vm_steps": vm_steps,
            "max_postings_per_token": postings,
            "max_candidates": candidates}


def scaled_view(store: "PersistentMemoryStore", *, partitions: Sequence[str],
                observed_through: int,
                training_cursor: int | None = None,
                transaction_id: str | None = None,
                current_document_id: str | None = None,
                current_document_position: int | None = None,
                as_of_version: int | None = None) -> MemoryView:
    """A MemoryView whose retrieval budgets scale with the store's evidence count.

    The defaults in this module are tuned for small stores; E1 (2026-10-22) showed
    200k records fail the default SQLite VM budget and 500k lose recall unless the
    posting/candidate caps grow too.  Callers that read a grown store must use this
    helper instead of constructing MemoryView with the defaults.
    """
    partitions = tuple(partitions)
    if as_of_version is None:
        selected_version = store.latest_version
    else:
        if (type(as_of_version) is not int or as_of_version < 0
                or as_of_version > store.latest_version):
            raise ValueError("as_of_version is outside committed history")
        selected_version = int(as_of_version)
    if transaction_id is not None and selected_version != store.latest_version:
        raise ValueError("historical memory views cannot include a staging transaction")
    count = store.visible_evidence_count(
        partitions=partitions, observed_through=int(observed_through),
        latest_version=selected_version)
    budgets = scaled_retrieval_budgets(count)
    return MemoryView(
        latest_version=selected_version,
        observed_through=int(observed_through),
        partitions=partitions,
        training_cursor=training_cursor,
        current_document_id=current_document_id,
        current_document_position=current_document_position,
        transaction_id=transaction_id,
        historical_read=selected_version < store.latest_version,
        **budgets)


@dataclass(frozen=True)
class MemoryCandidate:
    evidence_id: str
    observed_at: int
    committed_training_cursor: int | None
    source_type: str
    text: str
    token_ids: tuple[int, ...]
    partition: str
    document_id: str | None
    document_start: int | None
    document_end: int | None
    source_event_time: int | None
    valid_at: int | None
    source_ref: str | None
    matched_token_types: int
    capped_frequency_score: int
    source_event_id: str | None = None
    source_text_sha256: str | None = None
    source_start: int | None = None
    source_end: int | None = None
    focus_start: int | None = None
    focus_end: int | None = None
    entity: str | None = None
    attribute: str | None = None
    value: str | None = None
    supersedes: tuple[str, ...] = ()
    annotation_source: str | None = None
    annotation_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _validate_source_metadata(self)


@dataclass(frozen=True)
class KnowledgeNodeRecord:
    node_id: str
    status: str
    payload: dict[str, Any]
    support_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class KnowledgeEdgeRecord:
    edge_id: str
    source_node_id: str
    target_node_id: str
    relation: dict[str, Any]
    strength: float
    status: str
    support_evidence_ids: tuple[str, ...]
    valid_from: int | None = None
    valid_to: int | None = None
    revision_of: str | None = None


class PersistentMemoryStore:
    """One committed latest memory plus one non-readable staging workspace."""

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.connection = sqlite3.connect(str(self.path), timeout=30.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA temp_store=MEMORY")
        try:
            if create:
                self._create_schema()
            self._check_schema()
        except Exception:
            self.connection.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "PersistentMemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS store_state(
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    latest_version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS versions(
                    version INTEGER PRIMARY KEY,
                    previous_version INTEGER,
                    transaction_id TEXT UNIQUE,
                    kind TEXT NOT NULL,
                    training_cursor INTEGER,
                    event_clock INTEGER,
                    created_at TEXT NOT NULL,
                    note TEXT
                );

                CREATE TABLE IF NOT EXISTS transactions(
                    transaction_id TEXT PRIMARY KEY,
                    base_version INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('open','committed','aborted')),
                    committed_version INTEGER,
                    stage TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    closed_at TEXT,
                    note TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_open_transaction
                    ON transactions(status) WHERE status='open';

                CREATE TABLE IF NOT EXISTS evidence_objects(
                    evidence_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_ids_json TEXT NOT NULL,
                    tokenizer_sha256 TEXT NOT NULL,
                    partition_name TEXT NOT NULL,
                    document_id TEXT,
                    document_start INTEGER,
                    document_end INTEGER,
                    source_event_time INTEGER,
                    valid_at INTEGER,
                    source_ref TEXT,
                    source_metadata_json TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS evidence_partition_doc_idx
                    ON evidence_objects(partition_name,document_id,document_start,document_end);

                CREATE TABLE IF NOT EXISTS observed_evidence(
                    version INTEGER NOT NULL REFERENCES versions(version),
                    evidence_id TEXT NOT NULL REFERENCES evidence_objects(evidence_id),
                    observed_at INTEGER NOT NULL,
                    training_cursor INTEGER,
                    PRIMARY KEY(version,evidence_id)
                );
                CREATE INDEX IF NOT EXISTS observed_evidence_id_idx
                    ON observed_evidence(evidence_id);
                CREATE INDEX IF NOT EXISTS observed_evidence_time_idx
                    ON observed_evidence(observed_at,training_cursor,version);

                CREATE TABLE IF NOT EXISTS visible_token_postings(
                    posting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL REFERENCES versions(version),
                    evidence_id TEXT NOT NULL REFERENCES evidence_objects(evidence_id),
                    token_id INTEGER NOT NULL,
                    frequency INTEGER NOT NULL,
                    observed_at INTEGER NOT NULL,
                    training_cursor INTEGER,
                    partition_name TEXT NOT NULL,
                    document_id TEXT,
                    document_start INTEGER,
                    document_end INTEGER,
                    UNIQUE(version,evidence_id,token_id)
                );
                CREATE INDEX IF NOT EXISTS postings_lookup_idx
                    ON visible_token_postings(
                        token_id,partition_name,observed_at,posting_id DESC
                    );

                CREATE TABLE IF NOT EXISTS staged_observed_evidence(
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    evidence_id TEXT NOT NULL REFERENCES evidence_objects(evidence_id),
                    observed_at INTEGER NOT NULL,
                    training_cursor INTEGER,
                    PRIMARY KEY(transaction_id,evidence_id)
                );
                CREATE TABLE IF NOT EXISTS staged_token_postings(
                    stage_posting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    evidence_id TEXT NOT NULL REFERENCES evidence_objects(evidence_id),
                    token_id INTEGER NOT NULL,
                    frequency INTEGER NOT NULL,
                    observed_at INTEGER NOT NULL,
                    training_cursor INTEGER,
                    partition_name TEXT NOT NULL,
                    document_id TEXT,
                    document_start INTEGER,
                    document_end INTEGER,
                    UNIQUE(transaction_id,evidence_id,token_id)
                );
                CREATE INDEX IF NOT EXISTS staged_postings_lookup_idx
                    ON staged_token_postings(
                        transaction_id,token_id,partition_name,observed_at,stage_posting_id DESC
                    );

                CREATE TABLE IF NOT EXISTS knowledge_nodes(
                    version INTEGER NOT NULL REFERENCES versions(version),
                    node_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    PRIMARY KEY(version,node_id)
                );
                CREATE TABLE IF NOT EXISTS knowledge_edges(
                    version INTEGER NOT NULL REFERENCES versions(version),
                    edge_id TEXT NOT NULL,
                    source_node_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    relation_json TEXT NOT NULL,
                    strength REAL NOT NULL,
                    status TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    valid_from INTEGER,
                    valid_to INTEGER,
                    revision_of TEXT,
                    PRIMARY KEY(version,edge_id)
                );
                CREATE TABLE IF NOT EXISTS structure_events(
                    version INTEGER NOT NULL REFERENCES versions(version),
                    event_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    after_json TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    PRIMARY KEY(version,event_id)
                );

                CREATE TABLE IF NOT EXISTS staged_knowledge_nodes(
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    node_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    PRIMARY KEY(transaction_id,node_id)
                );
                CREATE TABLE IF NOT EXISTS staged_knowledge_edges(
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    edge_id TEXT NOT NULL,
                    source_node_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    relation_json TEXT NOT NULL,
                    strength REAL NOT NULL,
                    status TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    valid_from INTEGER,
                    valid_to INTEGER,
                    revision_of TEXT,
                    PRIMARY KEY(transaction_id,edge_id)
                );
                CREATE TABLE IF NOT EXISTS staged_structure_events(
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    event_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    after_json TEXT NOT NULL,
                    support_json TEXT NOT NULL,
                    PRIMARY KEY(transaction_id,event_id)
                );
                """
            )
            existing = dict(self.connection.execute("SELECT key,value FROM meta"))
            if not existing:
                self.connection.executemany(
                    "INSERT INTO meta(key,value) VALUES(?,?)",
                    (
                        ("schema", SCHEMA),
                        ("store_uuid", uuid.uuid4().hex),
                        ("created_at", _now()),
                    ),
                )
            state = self.connection.execute(
                "SELECT latest_version FROM store_state WHERE singleton=1"
            ).fetchone()
            if state is None:
                self.connection.execute(
                    "INSERT INTO store_state(singleton,latest_version,updated_at) VALUES(1,0,?)",
                    (_now(),),
                )

    def _check_schema(self) -> None:
        try:
            meta = dict(self.connection.execute("SELECT key,value FROM meta"))
            row = self.connection.execute(
                "SELECT latest_version FROM store_state WHERE singleton=1"
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise ValueError("not a Brain3 persistent-memory database") from exc
        if meta.get("schema") != SCHEMA or not meta.get("store_uuid") or row is None:
            raise ValueError(
                "persistent-memory schema mismatch: v5 requires immutable source "
                "spans and explicit annotations; old stores are not auto-migrated. "
                "Keep the old store intact and explicitly rebuild from source evidence.")
        self.store_uuid = meta["store_uuid"]

    @property
    def latest_version(self) -> int:
        row = self.connection.execute(
            "SELECT latest_version FROM store_state WHERE singleton=1"
        ).fetchone()
        return int(row[0])

    @property
    def latest_observed_at(self) -> int:
        """Committed observation clock; a fresh runtime continues at +1.

        This is store state, not process-local event numbering. Staging remains
        invisible and a single open transaction already serializes writers.
        """
        row = self.connection.execute(
            "SELECT MAX(observed_at) FROM observed_evidence").fetchone()
        return -1 if row[0] is None else int(row[0])

    def _transaction(self, transaction_id: str) -> sqlite3.Row:
        row = self.connection.execute(
            "SELECT * FROM transactions WHERE transaction_id=?", (transaction_id,)
        ).fetchone()
        if row is None:
            raise ValueError("unknown memory transaction")
        return row

    def _require_open_transaction(self, transaction_id: str) -> sqlite3.Row:
        row = self._transaction(transaction_id)
        if row["status"] != "open":
            raise ValueError("memory transaction is not open")
        if int(row["base_version"]) != self.latest_version:
            raise RuntimeError("staging transaction is stale relative to unique latest memory")
        return row

    def begin_transaction(
        self,
        *,
        stage: LearningStage | str,
        note: str | None = None,
    ) -> str:
        """Open the only staging workspace, based on the unique latest version."""
        value = LearningStage(stage)
        if value is LearningStage.FOUNDATION_PRETRAINING:
            raise RuntimeError("foundation may ingest evidence but may not open model memory")
        existing = self.connection.execute(
            "SELECT transaction_id FROM transactions WHERE status='open'"
        ).fetchone()
        if existing is not None:
            raise RuntimeError(
                "an open memory transaction already exists; resolve it before continuing")
        transaction_id = uuid.uuid4().hex
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO transactions(
                    transaction_id,base_version,status,stage,created_at,note
                ) VALUES(?,?,'open',?,?,?)
                """,
                (transaction_id, self.latest_version, value.value, _now(), note),
            )
        return transaction_id

    def abort_transaction(self, transaction_id: str) -> None:
        """Discard speculative memory. Committed latest remains untouched."""
        self._require_open_transaction(transaction_id)
        with self.connection:
            for table in (
                "staged_token_postings", "staged_observed_evidence",
                "staged_knowledge_edges", "staged_knowledge_nodes",
                "staged_structure_events",
            ):
                self.connection.execute(
                    f"DELETE FROM {table} WHERE transaction_id=?", (transaction_id,)
                )
            self.connection.execute(
                "UPDATE transactions SET status='aborted',closed_at=? WHERE transaction_id=?",
                (_now(), transaction_id),
            )

    def ingest_evidence(
        self,
        records: Iterable[EvidenceRecord],
        *,
        stage: LearningStage | str,
    ) -> int:
        """Store immutable source material without making any of it readable."""
        require(stage, "offline_evidence_ingest")
        inserted = 0
        with self.connection:
            for record in records:
                content_sha = _content_sha(
                    record.text, record.token_ids, record.tokenizer_sha256)
                existing = self.connection.execute(
                    "SELECT * FROM evidence_objects WHERE evidence_id=?",
                    (record.evidence_id,),
                ).fetchone()
                expected = (
                    record.source_type, record.text,
                    _canonical_json(list(record.token_ids)), record.tokenizer_sha256,
                    record.partition, record.document_id, record.document_start,
                    record.document_end, record.source_event_time, record.valid_at,
                    record.source_ref, _canonical_json(_source_metadata(record)), content_sha,
                )
                if existing is not None:
                    actual = tuple(existing[k] for k in (
                        "source_type", "text", "token_ids_json", "tokenizer_sha256",
                        "partition_name", "document_id", "document_start", "document_end",
                        "source_event_time", "valid_at", "source_ref",
                        "source_metadata_json", "content_sha256",
                    ))
                    if actual != expected:
                        raise ValueError(
                            "evidence_id reused for different immutable source content")
                    continue
                # Explicit supersession is a source declaration. It never
                # removes the earlier evidence or chooses an answer. Requiring
                # an already catalogued predecessor prevents dangling/cyclic
                # revision chains; causal observation is checked at staging.
                for previous_id in record.supersedes:
                    previous = self.connection.execute(
                        "SELECT partition_name,tokenizer_sha256,source_metadata_json "
                        "FROM evidence_objects WHERE evidence_id=?", (previous_id,)
                    ).fetchone()
                    if previous is None:
                        raise ValueError("supersedes must refer to previously ingested evidence")
                    metadata = _decode_source_metadata(previous["source_metadata_json"])
                    if (previous["partition_name"] != record.partition
                            or previous["tokenizer_sha256"] != record.tokenizer_sha256
                            or metadata.get("entity") != record.entity
                            or metadata.get("attribute") != record.attribute):
                        raise ValueError("supersedes must preserve partition/tokenizer/entity/attribute")
                self.connection.execute(
                    """
                    INSERT INTO evidence_objects(
                        evidence_id,source_type,text,token_ids_json,tokenizer_sha256,
                        partition_name,document_id,document_start,document_end,
                        source_event_time,valid_at,source_ref,source_metadata_json,content_sha256
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (record.evidence_id, *expected),
                )
                inserted += 1
        return inserted

    def _known_ids(
        self,
        evidence_ids: Sequence[str],
        *,
        transaction_id: str | None = None,
    ) -> set[str]:
        ids = tuple(dict.fromkeys(str(x) for x in evidence_ids if str(x)))
        if not ids:
            return set()
        marks = ",".join("?" for _ in ids)
        rows = self.connection.execute(
            f"SELECT DISTINCT evidence_id FROM observed_evidence WHERE evidence_id IN ({marks})",
            ids,
        ).fetchall()
        known = {str(row[0]) for row in rows}
        if transaction_id is not None:
            self._require_open_transaction(transaction_id)
            rows = self.connection.execute(
                f"""
                SELECT DISTINCT evidence_id FROM staged_observed_evidence
                WHERE transaction_id=? AND evidence_id IN ({marks})
                """,
                (transaction_id, *ids),
            ).fetchall()
            known.update(str(row[0]) for row in rows)
        return known

    def stage_observed(
        self,
        transaction_id: str,
        observations: Sequence[ObservedEvidence],
        *,
        stage: LearningStage | str,
        teacher_forced: bool,
    ) -> int:
        """Stage already-observed material. It is not official latest yet."""
        tx = self._require_open_transaction(transaction_id)
        if LearningStage(stage).value != tx["stage"]:
            raise ValueError("memory transaction stage mismatch")
        if teacher_forced:
            require(stage, "teacher_forced_memory_commit")
        else:
            require(stage, "autonomous_write_skip")
        observations = tuple(observations)
        duplicates = self._known_ids(
            [x.evidence_id for x in observations], transaction_id=transaction_id)
        fresh = tuple(x for x in observations if x.evidence_id not in duplicates)
        if not fresh:
            return 0
        ids = tuple(x.evidence_id for x in fresh)
        marks = ",".join("?" for _ in ids)
        rows = self.connection.execute(
            f"SELECT * FROM evidence_objects WHERE evidence_id IN ({marks})", ids
        ).fetchall()
        by_id = {str(row["evidence_id"]): row for row in rows}
        missing = [x for x in ids if x not in by_id]
        if missing:
            raise ValueError("cannot stage evidence that was not ingested: " + repr(missing[:8]))

        with self.connection:
            for obs in fresh:
                row = by_id[obs.evidence_id]
                metadata = _decode_source_metadata(row["source_metadata_json"])
                for previous_id in metadata.get("supersedes", ()):
                    previous = self.connection.execute(
                        "SELECT observed_at FROM observed_evidence WHERE evidence_id=? "
                        "UNION ALL SELECT observed_at FROM staged_observed_evidence "
                        "WHERE transaction_id=? AND evidence_id=?",
                        (previous_id, transaction_id, previous_id),
                    ).fetchall()
                    if not any(int(item[0]) <= obs.observed_at for item in previous):
                        raise ValueError("supersedes predecessor must already be causally observed")
                self.connection.execute(
                    """
                    INSERT INTO staged_observed_evidence(
                        transaction_id,evidence_id,observed_at,training_cursor
                    ) VALUES(?,?,?,?)
                    """,
                    (transaction_id, obs.evidence_id, obs.observed_at, obs.training_cursor),
                )
                token_ids = tuple(int(x) for x in json.loads(row["token_ids_json"]))
                counts: dict[int, int] = {}
                for token in token_ids:
                    counts[token] = counts.get(token, 0) + 1
                self.connection.executemany(
                    """
                    INSERT INTO staged_token_postings(
                        transaction_id,evidence_id,token_id,frequency,observed_at,
                        training_cursor,partition_name,document_id,document_start,document_end
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)
                    """,
                    ((
                        transaction_id, obs.evidence_id, token, freq, obs.observed_at,
                        obs.training_cursor, row["partition_name"], row["document_id"],
                        row["document_start"], row["document_end"],
                    ) for token, freq in counts.items()),
                )
        return len(fresh)

    def _support_visible(
        self,
        support_ids: Sequence[str],
        *,
        transaction_id: str,
    ) -> bool:
        support = set(str(x) for x in support_ids if str(x))
        if not support:
            return False
        return self._known_ids(tuple(support), transaction_id=transaction_id) == support

    def stage_structure(
        self,
        transaction_id: str,
        *,
        stage: LearningStage | str,
        action: str,
        nodes: Iterable[KnowledgeNodeRecord] = (),
        edges: Iterable[KnowledgeEdgeRecord] = (),
        support_evidence_ids: Iterable[str] = (),
    ) -> None:
        """Stage evidence-grounded structure; never expose an alternate graph branch."""
        tx = self._require_open_transaction(transaction_id)
        if LearningStage(stage).value != tx["stage"]:
            raise ValueError("memory transaction stage mismatch")
        require(stage, "knowledge_node_edge_learning")
        if action in {"split", "merge", "rewire"}:
            require(stage, "graph_split_merge_rewire")
        if not action:
            raise ValueError("structure action must be nonempty")
        nodes = tuple(nodes)
        edges = tuple(edges)
        if not nodes and not edges:
            raise ValueError("structure transaction must contain a node or edge")
        support = tuple(dict.fromkeys(
            str(x) for x in (
                *tuple(support_evidence_ids),
                *(eid for node in nodes for eid in node.support_evidence_ids),
                *(eid for edge in edges for eid in edge.support_evidence_ids),
            ) if str(x)
        ))
        if not self._support_visible(support, transaction_id=transaction_id):
            raise ValueError(
                "knowledge structure may reference only committed/staged observed evidence")
        event_id = uuid.uuid4().hex
        with self.connection:
            for node in nodes:
                self.connection.execute(
                    """
                    INSERT INTO staged_knowledge_nodes(
                        transaction_id,node_id,status,payload_json,support_json
                    ) VALUES(?,?,?,?,?)
                    """,
                    (transaction_id, node.node_id, node.status,
                     _canonical_json(node.payload),
                     _canonical_json(list(node.support_evidence_ids))),
                )
            for edge in edges:
                self.connection.execute(
                    """
                    INSERT INTO staged_knowledge_edges(
                        transaction_id,edge_id,source_node_id,target_node_id,relation_json,
                        strength,status,support_json,valid_from,valid_to,revision_of
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (transaction_id, edge.edge_id, edge.source_node_id, edge.target_node_id,
                     _canonical_json(edge.relation), float(edge.strength), edge.status,
                     _canonical_json(list(edge.support_evidence_ids)), edge.valid_from,
                     edge.valid_to, edge.revision_of),
                )
            self.connection.execute(
                """
                INSERT INTO staged_structure_events(
                    transaction_id,event_id,action,after_json,support_json
                ) VALUES(?,?,?,?,?)
                """,
                (transaction_id, event_id, action,
                 _canonical_json({"nodes": [n.node_id for n in nodes],
                                  "edges": [e.edge_id for e in edges]}),
                 _canonical_json(list(support))),
            )

    def commit_transaction(
        self,
        transaction_id: str,
        *,
        training_cursor: int | None = None,
        event_clock: int | None = None,
        kind: str = "accepted_training_update",
        note: str | None = None,
    ) -> int:
        """Atomically turn staging into the new and only committed latest version."""
        tx = self._require_open_transaction(transaction_id)
        base = int(tx["base_version"])
        if base != self.latest_version:
            raise RuntimeError("latest memory changed while staging; refuse non-linear commit")
        version = base + 1
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO versions(
                    version,previous_version,transaction_id,kind,training_cursor,
                    event_clock,created_at,note
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                (version, base if base > 0 else None, transaction_id, kind,
                 training_cursor, event_clock, _now(), note),
            )
            self.connection.execute(
                """
                INSERT INTO observed_evidence(version,evidence_id,observed_at,training_cursor)
                SELECT ?,evidence_id,observed_at,training_cursor
                FROM staged_observed_evidence WHERE transaction_id=?
                """,
                (version, transaction_id),
            )
            self.connection.execute(
                """
                INSERT INTO visible_token_postings(
                    version,evidence_id,token_id,frequency,observed_at,training_cursor,
                    partition_name,document_id,document_start,document_end
                )
                SELECT ?,evidence_id,token_id,frequency,observed_at,training_cursor,
                       partition_name,document_id,document_start,document_end
                FROM staged_token_postings WHERE transaction_id=?
                """,
                (version, transaction_id),
            )
            self.connection.execute(
                """
                INSERT INTO knowledge_nodes(version,node_id,status,payload_json,support_json)
                SELECT ?,node_id,status,payload_json,support_json
                FROM staged_knowledge_nodes WHERE transaction_id=?
                """,
                (version, transaction_id),
            )
            self.connection.execute(
                """
                INSERT INTO knowledge_edges(
                    version,edge_id,source_node_id,target_node_id,relation_json,strength,
                    status,support_json,valid_from,valid_to,revision_of
                )
                SELECT ?,edge_id,source_node_id,target_node_id,relation_json,strength,
                       status,support_json,valid_from,valid_to,revision_of
                FROM staged_knowledge_edges WHERE transaction_id=?
                """,
                (version, transaction_id),
            )
            self.connection.execute(
                """
                INSERT INTO structure_events(version,event_id,action,after_json,support_json)
                SELECT ?,event_id,action,after_json,support_json
                FROM staged_structure_events WHERE transaction_id=?
                """,
                (version, transaction_id),
            )
            for table in (
                "staged_token_postings", "staged_observed_evidence",
                "staged_knowledge_edges", "staged_knowledge_nodes",
                "staged_structure_events",
            ):
                self.connection.execute(
                    f"DELETE FROM {table} WHERE transaction_id=?", (transaction_id,)
                )
            self.connection.execute(
                """
                UPDATE transactions
                SET status='committed',committed_version=?,closed_at=?
                WHERE transaction_id=?
                """,
                (version, _now(), transaction_id),
            )
            self.connection.execute(
                "UPDATE store_state SET latest_version=?,updated_at=? WHERE singleton=1",
                (version, _now()),
            )
        return version

    def pending_checkpoint_reference(self, transaction_id: str) -> dict[str, Any]:
        """Reference the exact next linear version before checkpoint publication.

        A trainer can write its candidate checkpoint with this receipt, atomically
        replace the unique working checkpoint, then finalize the transaction. If a
        crash occurs between those two operations, `reconcile_checkpoint_reference`
        deterministically finishes the one accepted staging transaction. There is
        still no branch and no alternate official future.
        """
        tx = self._require_open_transaction(transaction_id)
        return {
            "schema": SCHEMA,
            "store_uuid": self.store_uuid,
            "latest_version": int(tx["base_version"]) + 1,
            "transaction_id": transaction_id,
        }

    def checkpoint_reference(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "store_uuid": self.store_uuid,
            "latest_version": self.latest_version,
            "transaction_id": None,
        }

    def reconcile_checkpoint_reference(self, reference: dict[str, Any]) -> int:
        """Match a checkpoint to the unique latest memory, finishing one accepted tx.

        This is crash recovery, not historical version selection. A checkpoint may
        match the current latest exactly, or may name the single open transaction
        whose next version it already committed to disk. Any other mismatch fails.
        """
        if (reference.get("schema") != SCHEMA
                or reference.get("store_uuid") != self.store_uuid):
            raise ValueError("checkpoint refers to a different persistent-memory store")
        expected = int(reference.get("latest_version", -1))
        transaction_id = reference.get("transaction_id")
        current = self.latest_version
        if expected == current:
            if transaction_id:
                tx = self._transaction(str(transaction_id))
                if tx["status"] == "committed" and int(tx["committed_version"]) == expected:
                    return expected
                if tx["status"] == "open":
                    raise RuntimeError(
                        "checkpoint expects current version but named transaction is still open")
            return expected
        if transaction_id and expected == current + 1:
            tx = self._require_open_transaction(str(transaction_id))
            if int(tx["base_version"]) != current:
                raise RuntimeError("checkpoint transaction does not extend unique latest memory")
            committed = self.commit_transaction(str(transaction_id), kind="checkpoint_recovery")
            if committed != expected:
                raise RuntimeError("memory recovery committed an unexpected version")
            return committed
        raise RuntimeError(
            f"checkpoint memory version {expected} does not match unique latest {current}")

    def discard_unreferenced_open_transaction(self, referenced_transaction_id: str | None) -> None:
        """Remove crash leftovers that the unique latest checkpoint does not own."""
        row = self.connection.execute(
            "SELECT transaction_id FROM transactions WHERE status='open'"
        ).fetchone()
        if row is None:
            return
        tx_id = str(row[0])
        if referenced_transaction_id == tx_id:
            return
        self.abort_transaction(tx_id)

    def is_linear_extension(self, older_version: int, newer_version: int) -> bool:
        """Accepted history is a single line, so monotonic version order is enough."""
        return 0 <= older_version <= newer_version <= self.latest_version

    def visible_evidence_count(self, *, partitions: Sequence[str],
                               observed_through: int,
                               latest_version: int | None = None) -> int:
        """Number of distinct evidence records readable in this view.

        Used only to pick retrieval budgets (never to filter results); one
        indexed COUNT, cheap even at 100 万条.
        """
        if not partitions:
            raise ValueError("at least one partition is required")
        selected_version = self.latest_version if latest_version is None else latest_version
        if (type(selected_version) is not int or selected_version < 0
                or selected_version > self.latest_version):
            raise ValueError("latest_version is outside committed history")
        marks = ",".join("?" for _ in partitions)
        row = self.connection.execute(
            "SELECT COUNT(DISTINCT evidence_id) FROM visible_token_postings "
            f"WHERE partition_name IN ({marks}) AND version<=? AND observed_at<=?",
            (*partitions, int(selected_version), int(observed_through))).fetchone()
        return int(row[0])

    @staticmethod
    def _probe_tokens(query_token_ids: Sequence[int], limit: int) -> tuple[int, ...]:
        seen: set[int] = set()
        chosen: list[int] = []
        for raw in reversed(query_token_ids):
            token = int(raw)
            if token < 0 or token in seen:
                continue
            seen.add(token)
            chosen.append(token)
            if len(chosen) >= limit:
                break
        return tuple(chosen)

    def _validate_view(self, view: MemoryView) -> sqlite3.Row | None:
        if (view.latest_version > self.latest_version
                or (view.latest_version != self.latest_version
                    and (not view.historical_read or view.transaction_id is not None))):
            raise RuntimeError(
                "MemoryView must refer to the unique latest version unless it is an explicit historical read")
        if view.transaction_id is None:
            return None
        tx = self._require_open_transaction(view.transaction_id)
        if int(tx["base_version"]) != view.latest_version:
            raise RuntimeError("staging transaction does not extend current latest memory")
        return tx

    def candidates(
        self,
        view: MemoryView,
        query_token_ids: Sequence[int],
        *,
        stage: LearningStage | str,
    ) -> tuple[MemoryCandidate, ...]:
        """Bounded recall from unique latest plus, only in training, one staging tx."""
        require(stage, "persistent_memory_read")
        self._validate_view(view)
        probe_tokens = self._probe_tokens(query_token_ids, view.max_probe_token_types)
        if not probe_tokens:
            return ()

        part_marks = ",".join("?" for _ in view.partitions)
        cursor_clause = (
            "" if view.training_cursor is None
            else " AND (p.training_cursor IS NULL OR p.training_cursor<=?)"
        )
        doc_clause = (
            "" if view.current_document_id is None else
            " AND (p.document_id IS NULL OR p.document_id<>? OR "
            "(p.document_end IS NOT NULL AND p.document_end<=?))"
        )

        arms: list[str] = []
        params: list[Any] = []
        for token in probe_tokens:
            # Query each token arm directly against the indexed posting table.
            # The old shape first materialised *all* postings in a CTE and then
            # scanned that materialised copy once per probe token, preventing
            # postings_lookup_idx from doing useful work on realistic stores.
            # Keep committed/staged semantics identical, but push token and
            # visibility predicates into each source before UNION ALL.
            committed = (
                "SELECT p.token_id,p.evidence_id,p.frequency,p.observed_at,p.training_cursor "
                "FROM visible_token_postings p "
                f"WHERE p.token_id=? AND p.partition_name IN ({part_marks}) "
                "AND p.version<=? AND p.observed_at<=?" + cursor_clause + doc_clause
            )
            staged = ""
            if view.transaction_id is not None:
                staged = (
                    " UNION ALL SELECT p.token_id,p.evidence_id,p.frequency,p.observed_at,p.training_cursor "
                    "FROM staged_token_postings p WHERE p.transaction_id=? AND p.token_id=? "
                    f"AND p.partition_name IN ({part_marks}) AND p.observed_at<=?" +
                    cursor_clause + doc_clause
                )
            arm = (
                "SELECT * FROM (" + committed + staged +
                " ORDER BY observed_at DESC,evidence_id ASC LIMIT ?)"
            )
            arms.append(arm)
            params.append(token)
            params.extend(view.partitions)
            params.append(view.latest_version)
            params.append(view.observed_through)
            if view.training_cursor is not None:
                params.append(view.training_cursor)
            if view.current_document_id is not None:
                params.extend((view.current_document_id, view.current_document_position))
            if view.transaction_id is not None:
                params.append(view.transaction_id)
                params.append(token)
                params.extend(view.partitions)
                params.append(view.observed_through)
                if view.training_cursor is not None:
                    params.append(view.training_cursor)
                if view.current_document_id is not None:
                    params.extend((view.current_document_id, view.current_document_position))
            params.append(view.max_postings_per_token)

        sql = f"""
            WITH probed(token_id,evidence_id,frequency,observed_at,training_cursor) AS (
                {' UNION ALL '.join(arms)}
            )
            SELECT o.*,MAX(p.observed_at) AS observed_at,
                   MAX(p.training_cursor) AS committed_training_cursor,
                   COUNT(DISTINCT p.token_id) AS matched_token_types,
                   SUM(MIN(p.frequency,3)) AS capped_frequency_score
            FROM probed p JOIN evidence_objects o ON o.evidence_id=p.evidence_id
            GROUP BY o.evidence_id
            ORDER BY matched_token_types DESC,capped_frequency_score DESC,
                     observed_at DESC,o.evidence_id ASC
            LIMIT ?
        """
        params.append(view.max_candidates)
        return self._read_candidates(sql, params, view)

    def _read_candidates(
        self, sql: str, params: Sequence[Any], view: MemoryView,
    ) -> tuple[MemoryCandidate, ...]:
        """Execute either retrieval route under the same work/token limits."""
        remaining = [view.max_sqlite_vm_steps]
        quantum = min(1000, max(1, view.max_sqlite_vm_steps // 20))

        def progress() -> int:
            remaining[0] -= quantum
            return int(remaining[0] <= 0)

        self.connection.set_progress_handler(progress, quantum)
        try:
            rows = self.connection.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                raise RetrievalBudgetExceeded(
                    "mechanical retrieval exhausted SQLite VM-step budget") from exc
            raise
        finally:
            self.connection.set_progress_handler(None, 0)

        result: list[MemoryCandidate] = []
        used_tokens = 0
        for row in rows:
            tokens = tuple(int(x) for x in json.loads(row["token_ids_json"]))
            metadata = _decode_source_metadata(row["source_metadata_json"])
            active_tokens = len(tokens) + len(metadata["annotation_token_ids"])
            if used_tokens + active_tokens > view.max_active_tokens:
                continue
            used_tokens += active_tokens
            result.append(MemoryCandidate(
                evidence_id=row["evidence_id"],
                observed_at=int(row["observed_at"]),
                committed_training_cursor=(None if row["committed_training_cursor"] is None
                                           else int(row["committed_training_cursor"])),
                source_type=row["source_type"], text=row["text"], token_ids=tokens,
                partition=row["partition_name"], document_id=row["document_id"],
                document_start=row["document_start"], document_end=row["document_end"],
                source_event_time=row["source_event_time"], valid_at=row["valid_at"],
                source_ref=row["source_ref"],
                matched_token_types=int(row["matched_token_types"]),
                capped_frequency_score=int(row["capped_frequency_score"]),
                **metadata,
            ))
        return tuple(result)

    def recent_candidates(
        self,
        view: MemoryView,
        *,
        stage: LearningStage | str,
        limit: int = 6,
        exclude_source_event_ids: Sequence[str] = (),
    ) -> tuple[MemoryCandidate, ...]:
        """Bounded recent evidence under the same causal view as lexical recall.

        This only exposes candidate evidence.  The current F still decides
        what it means and whether it answers the current question.
        """
        require(stage, "persistent_memory_read")
        self._validate_view(view)
        if type(limit) is not int or limit <= 0:
            raise ValueError("recent candidate limit must be a positive integer")
        excluded = tuple(dict.fromkeys(exclude_source_event_ids))
        if any(not isinstance(item, str) or not item for item in excluded):
            raise ValueError("excluded source event identities must be nonempty strings")
        part_marks = ",".join("?" for _ in view.partitions)
        cursor_clause = (
            "" if view.training_cursor is None
            else " AND (p.training_cursor IS NULL OR p.training_cursor<=?)"
        )
        doc_clause = (
            "" if view.current_document_id is None else
            " AND (o.document_id IS NULL OR o.document_id<>? OR "
            "(o.document_end IS NOT NULL AND o.document_end<=?))"
        )
        visibility = (
            f"o.partition_name IN ({part_marks}) AND p.observed_at<=?" +
            cursor_clause + doc_clause
        )
        visibility_params: list[Any] = [
            *view.partitions, view.observed_through,
        ]
        if view.training_cursor is not None:
            visibility_params.append(view.training_cursor)
        if view.current_document_id is not None:
            visibility_params.extend(
                (view.current_document_id, view.current_document_position))
        if excluded:
            exclusion_marks = ",".join("?" for _ in excluded)
            visibility += (
                " AND (json_extract(o.source_metadata_json,'$.source_event_id') IS NULL OR "
                "json_extract(o.source_metadata_json,'$.source_event_id') NOT IN (" +
                exclusion_marks + "))")
            visibility_params.extend(excluded)
        # Read observation rows rather than one row per token posting.  The
        # same observation commit creates both; this avoids multiplying recent
        # retrieval work by the number of distinct tokens in each evidence.
        arms = [
            "SELECT p.evidence_id,p.observed_at,p.training_cursor "
            "FROM observed_evidence p "
            "JOIN evidence_objects o ON o.evidence_id=p.evidence_id "
            "WHERE p.version<=? AND " + visibility
        ]
        params: list[Any] = [view.latest_version, *visibility_params]
        if view.transaction_id is not None:
            arms.append(
                "SELECT p.evidence_id,p.observed_at,p.training_cursor "
                "FROM staged_observed_evidence p "
                "JOIN evidence_objects o ON o.evidence_id=p.evidence_id "
                "WHERE p.transaction_id=? AND " + visibility
            )
            params.extend((view.transaction_id, *visibility_params))
        sql = f"""
            WITH visible AS (
                {' UNION ALL '.join(arms)}
            ),
            recent AS (
                SELECT evidence_id, MAX(observed_at) AS observed_at,
                       MAX(training_cursor) AS committed_training_cursor
                FROM visible
                GROUP BY evidence_id
                ORDER BY observed_at DESC, evidence_id ASC
                LIMIT ?
            )
            SELECT o.*, r.observed_at AS observed_at,
                   r.committed_training_cursor AS committed_training_cursor,
                   0 AS matched_token_types,
                   0 AS capped_frequency_score
            FROM recent r JOIN evidence_objects o ON o.evidence_id=r.evidence_id
            ORDER BY r.observed_at DESC, o.evidence_id ASC
        """
        params.append(min(limit, view.max_candidates))
        return self._read_candidates(sql, params, view)


__all__ = [
    "SCHEMA", "RetrievalBudgetExceeded", "EvidenceRecord", "ObservedEvidence",
    "MemoryView", "MemoryCandidate", "KnowledgeNodeRecord", "KnowledgeEdgeRecord",
    "PersistentMemoryStore",
]
