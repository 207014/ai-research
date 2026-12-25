"""Deterministic Evidence corpus pipeline for Brain3 Memory Pretraining.

The output is not a language-model block corpus.  It preserves document
identity, token spans, provenance and immutable source hashes so that the
persistent-memory store can distinguish INGESTED from OBSERVED from READABLE.
Development/confirmation documents are permanently split at document level and
are never ingested into the production store by the default ingest path.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from .learning_stages import LearningStage
from .persistent_memory import EvidenceRecord, PersistentMemoryStore


SOURCE_SCHEMA = "brain3-memory-source-manifest/v1"
CORPUS_SCHEMA = "brain3-memory-evidence-corpus/v1"
SPLITS = ("train", "development", "confirmation")


from .hashing import sha256_file


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _corpus_identity_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    payload = dict(manifest)
    payload.pop("corpus_id", None)
    # Filename/path is operational metadata.  The tokenizer SHA/vocab are the
    # semantic identity, so moving/renaming the same tokenizer cannot fork a
    # corpus identity.
    payload.pop("tokenizer", None)
    return payload


def _digest(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _record_text(row: Any, field: str | None) -> str:
    if field:
        if not isinstance(row, dict) or field not in row:
            raise ValueError(f"configured text field is absent: {field}")
        value = row[field]
    elif isinstance(row, str):
        value = row
    elif isinstance(row, dict):
        for key in ("text", "content", "body", "document", "input"):
            if isinstance(row.get(key), str) and row[key].strip():
                value = row[key]
                break
        else:
            raise ValueError("source row has no unambiguous text field")
    else:
        raise ValueError("source row must be text or object")
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("empty source document")
    return text


def _iter_rows(path: Path) -> Iterator[Any]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"bad JSON at {path}:{number}") from exc
        return
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            yield from data
            return
        if isinstance(data, dict):
            for key in ("records", "documents", "data", "items"):
                if isinstance(data.get(key), list):
                    yield from data[key]
                    return
        raise ValueError(f"JSON source must be an array or contain records/documents/data/items: {path}")
    if suffix in (".txt", ".md"):
        yield path.read_text(encoding="utf-8")
        return
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError("Parquet memory sources require pyarrow") from exc
        table = pq.read_table(path)
        yield from table.to_pylist()
        return
    raise ValueError(f"unsupported memory source type: {path.suffix}")


def _safe_source(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"memory source escapes source_root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _optional_nonnegative_int(row: Any, field: str | None) -> int | None:
    if not field:
        return None
    if not isinstance(row, dict) or field not in row or row[field] is None:
        return None
    value = row[field]
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer when present")
    return value


def _split_for(document_fingerprint: str, development_percent: int, confirmation_percent: int) -> str:
    bucket = int(document_fingerprint[:8], 16) % 100
    if bucket < development_percent:
        return "development"
    if bucket < development_percent + confirmation_percent:
        return "confirmation"
    return "train"


def preflight_sources(source_manifest: str | Path, source_root: str | Path) -> dict[str, Any]:
    manifest_path = Path(source_manifest).resolve()
    root = Path(source_root).resolve()
    manifest = _load_json(manifest_path)
    if manifest.get("schema") != SOURCE_SCHEMA:
        raise ValueError("memory source manifest schema mismatch")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("memory source manifest requires nonempty sources")
    inventory = []
    total_rows = 0
    for spec in sources:
        if not isinstance(spec, dict) or not spec.get("path"):
            raise ValueError("each memory source requires a path")
        path = _safe_source(root, str(spec["path"]))
        rows = 0
        for row in _iter_rows(path):
            _record_text(row, spec.get("text_field"))
            _optional_nonnegative_int(row, spec.get("source_event_time_field"))
            _optional_nonnegative_int(row, spec.get("valid_at_field"))
            rows += 1
        if rows == 0:
            raise ValueError(f"memory source contains no records: {path}")
        total_rows += rows
        inventory.append({
            "path": str(spec["path"]),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": rows,
            "source_type": str(spec.get("source_type") or "document"),
        })
    return {
        "schema": SOURCE_SCHEMA,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_root": str(root),
        "sources": inventory,
        "rows": total_rows,
    }


def _iter_documents(manifest: dict[str, Any], root: Path) -> Iterator[dict[str, Any]]:
    seen_content: set[str] = set()
    for spec in manifest["sources"]:
        path = _safe_source(root, str(spec["path"]))
        rel = str(spec["path"]).replace("\\", "/")
        for index, row in enumerate(_iter_rows(path)):
            text = _record_text(row, spec.get("text_field"))
            content_fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if content_fingerprint in seen_content:
                continue
            seen_content.add(content_fingerprint)
            raw_id = None
            if spec.get("id_field") and isinstance(row, dict):
                raw_id = row.get(spec["id_field"])
            source_ref = None
            if spec.get("source_ref_field") and isinstance(row, dict):
                source_ref = row.get(spec["source_ref_field"])
            if not source_ref:
                source_ref = f"{rel}#{raw_id if raw_id is not None else index}"
            yield {
                "text": text,
                "document_fingerprint": content_fingerprint,
                "document_id": _digest("brain3-memory-document", content_fingerprint)[:32],
                "source_type": str(spec.get("source_type") or "document"),
                "source_ref": str(source_ref),
                "source_event_time": _optional_nonnegative_int(row, spec.get("source_event_time_field")),
                "valid_at": _optional_nonnegative_int(row, spec.get("valid_at_field")),
            }


def build_memory_corpus(
    source_manifest: str | Path,
    source_root: str | Path,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    *,
    span_tokens: int = 256,
    development_percent: int = 5,
    confirmation_percent: int = 5,
) -> dict[str, Any]:
    if span_tokens < 2:
        raise ValueError("span_tokens must be at least 2")
    if not (0 <= development_percent <= 40 and 0 <= confirmation_percent <= 40
            and development_percent + confirmation_percent < 100):
        raise ValueError("invalid memory corpus split percentages")
    root = Path(source_root).resolve()
    manifest_path = Path(source_manifest).resolve()
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"memory corpus output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    preflight = preflight_sources(manifest_path, root)
    manifest = _load_json(manifest_path)

    from tokenizers import Tokenizer
    tokenizer_path = Path(tokenizer_path).resolve()
    tokenizer_sha = sha256_file(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(tokenizer.get_vocab_size())

    streams = {name: (output / f"{name}_evidence.jsonl").open("w", encoding="utf-8") for name in SPLITS}
    counts = {name: 0 for name in SPLITS}
    documents = {name: set() for name in SPLITS}
    duplicate_documents = int(preflight["rows"])
    try:
        unique_documents = 0
        for document in _iter_documents(manifest, root):
            unique_documents += 1
            split = _split_for(
                document["document_fingerprint"], development_percent, confirmation_percent)
            documents[split].add(document["document_id"])
            ids = list(tokenizer.encode(document["text"]).ids)
            if len(ids) < 2:
                continue
            for start in range(0, len(ids), span_tokens):
                stop = min(len(ids), start + span_tokens)
                if stop - start < 2:
                    break
                span = tuple(int(x) for x in ids[start:stop])
                if max(span) >= vocab_size:
                    raise RuntimeError("tokenizer emitted an id outside its vocabulary")
                text = tokenizer.decode(list(span), skip_special_tokens=False)
                evidence_id = _digest(
                    "brain3-memory-evidence", tokenizer_sha, document["document_id"],
                    str(start), str(stop), hashlib.sha256(_canonical(span)).hexdigest(),
                )
                record = EvidenceRecord(
                    evidence_id=evidence_id,
                    source_type=document["source_type"],
                    text=text,
                    token_ids=span,
                    tokenizer_sha256=tokenizer_sha,
                    partition=split,
                    document_id=document["document_id"],
                    document_start=start,
                    document_end=stop,
                    source_event_time=document["source_event_time"],
                    valid_at=document["valid_at"],
                    source_ref=document["source_ref"],
                )
                row = asdict(record)
                row["token_ids"] = list(record.token_ids)
                streams[split].write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                counts[split] += 1
        duplicate_documents -= unique_documents
    finally:
        for stream in streams.values():
            stream.close()

    files = {
        split: {
            "path": f"{split}_evidence.jsonl",
            "sha256": sha256_file(output / f"{split}_evidence.jsonl"),
            "records": counts[split],
            "documents": len(documents[split]),
        }
        for split in SPLITS
    }
    corpus = {
        "schema": CORPUS_SCHEMA,
        "source_manifest_sha256": preflight["source_manifest_sha256"],
        "source_inventory": preflight["sources"],
        # Advisory only.  Corpus identity is content-based and must survive a
        # move between the Windows workspace and the cloud training box.
        "tokenizer": tokenizer_path.name,
        "tokenizer_sha256": tokenizer_sha,
        "vocab_size": vocab_size,
        "span_tokens": span_tokens,
        "split_percent": {"development": development_percent, "confirmation": confirmation_percent},
        "duplicate_documents_skipped": duplicate_documents,
        "files": files,
    }
    corpus["corpus_id"] = hashlib.sha256(_canonical(_corpus_identity_payload(corpus))).hexdigest()
    (output / "manifest.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_memory_corpus(output, tokenizer_path=tokenizer_path)
    return corpus


def _record_from_json(row: dict[str, Any]) -> EvidenceRecord:
    data = dict(row)
    data["token_ids"] = tuple(int(x) for x in data["token_ids"])
    return EvidenceRecord(**data)


def iter_evidence(corpus_dir: str | Path, split: str) -> Iterator[EvidenceRecord]:
    if split not in SPLITS:
        raise ValueError(f"unknown memory corpus split: {split}")
    path = Path(corpus_dir) / f"{split}_evidence.jsonl"
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield _record_from_json(json.loads(line))
            except Exception as exc:
                raise ValueError(f"invalid evidence row {path}:{number}") from exc


def verify_memory_corpus(
    corpus_dir: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(corpus_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = _load_json(manifest_path)
    if manifest.get("schema") != CORPUS_SCHEMA:
        raise ValueError("memory corpus manifest schema mismatch")
    if tokenizer_path is not None:
        tokenizer_file = Path(tokenizer_path).resolve()
    else:
        tokenizer_file = (root / str(manifest["tokenizer"])).resolve()
        if not tokenizer_file.is_file():
            raise FileNotFoundError(
                f"memory corpus tokenizer is not beside the corpus; pass tokenizer_path explicitly: {tokenizer_file}")
    if sha256_file(tokenizer_file) != manifest["tokenizer_sha256"]:
        raise RuntimeError("memory corpus tokenizer changed")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    if int(tokenizer.get_vocab_size()) != int(manifest["vocab_size"]):
        raise RuntimeError("memory corpus vocabulary size changed")

    seen_evidence: set[str] = set()
    split_documents: dict[str, set[str]] = {name: set() for name in SPLITS}
    totals = {}
    for split in SPLITS:
        info = manifest["files"][split]
        path = root / info["path"]
        if sha256_file(path) != info["sha256"]:
            raise RuntimeError(f"memory corpus split changed: {split}")
        count = 0
        for record in iter_evidence(root, split):
            if record.partition != split:
                raise RuntimeError("evidence partition disagrees with split file")
            if record.tokenizer_sha256 != manifest["tokenizer_sha256"]:
                raise RuntimeError("evidence tokenizer identity mismatch")
            if record.evidence_id in seen_evidence:
                raise RuntimeError("duplicate evidence id across memory corpus")
            seen_evidence.add(record.evidence_id)
            if record.document_id is None:
                raise RuntimeError("memory corpus evidence must retain document identity")
            split_documents[split].add(record.document_id)
            if max(record.token_ids) >= int(manifest["vocab_size"]):
                raise RuntimeError("evidence token id exceeds vocabulary")
            if tokenizer.decode(list(record.token_ids), skip_special_tokens=False) != record.text:
                raise RuntimeError("evidence text/token durable representation disagrees")
            count += 1
        if count != int(info["records"]):
            raise RuntimeError(f"memory corpus record count changed: {split}")
        totals[split] = count
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            if split_documents[left] & split_documents[right]:
                raise RuntimeError(f"document leakage across memory splits: {left}/{right}")
    expected_corpus_id = manifest.get("corpus_id")
    if hashlib.sha256(_canonical(_corpus_identity_payload(manifest))).hexdigest() != expected_corpus_id:
        raise RuntimeError("memory corpus identity changed")
    return {
        "schema": CORPUS_SCHEMA,
        "corpus_id": expected_corpus_id,
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "vocab_size": int(manifest["vocab_size"]),
        "records": totals,
        "documents": {key: len(value) for key, value in split_documents.items()},
        "verified": True,
    }


def ingest_training_evidence(
    corpus_dir: str | Path,
    store_path: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
    create_store: bool = False,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Pre-ingest TRAIN source bytes only.  Nothing becomes observed/readable."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    verification = verify_memory_corpus(corpus_dir, tokenizer_path=tokenizer_path)
    inserted = 0
    with PersistentMemoryStore(store_path, create=create_store) as store:
        before = store.latest_version
        batch: list[EvidenceRecord] = []
        for record in iter_evidence(corpus_dir, "train"):
            batch.append(record)
            if len(batch) >= batch_size:
                inserted += store.ingest_evidence(batch, stage=LearningStage.FOUNDATION_PRETRAINING)
                batch.clear()
        if batch:
            inserted += store.ingest_evidence(batch, stage=LearningStage.FOUNDATION_PRETRAINING)
        if store.latest_version != before:
            raise RuntimeError("pre-ingest must never advance readable memory")
        reference = store.checkpoint_reference()
        catalog_size = int(store.connection.execute("SELECT COUNT(*) FROM evidence_objects").fetchone()[0])
    return {
        "corpus_id": verification["corpus_id"],
        "inserted": inserted,
        "catalog_size": catalog_size,
        "memory": reference,
        "readable_version_unchanged": True,
        "ingested_split": "train",
    }


__all__ = [
    "SOURCE_SCHEMA", "CORPUS_SCHEMA", "SPLITS", "preflight_sources",
    "build_memory_corpus", "verify_memory_corpus", "iter_evidence",
    "ingest_training_evidence", "sha256_file",
]
