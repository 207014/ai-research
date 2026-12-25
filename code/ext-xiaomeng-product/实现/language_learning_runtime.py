"""Conservative text-organ runtime and explicit training entry point.

The language-learning profile owns only the existing text subject and reading
runtime. Imports of organs happen lazily after the isolation flag is handled;
training likewise runs only for an explicit local file. No dialogue, retrieval,
template, media, scanning, or network module is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from runtime_profile import isolation_report


DEFAULT_SAFE_CHUNK_SIZE = 16


class BidirectionalLoopContract:
    """Compatibility placeholder retained for callers of the original gate."""

    def step(self, incoming_text: Optional[str] = None) -> Dict[str, Any]:
        return {"status": "placeholder", "input": incoming_text,
                "output": None, "learned": False}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--verify-isolation", action="store_true")
    parser.add_argument("--state")
    parser.add_argument("--reading-state")
    parser.add_argument("--read-file")
    parser.add_argument("--max-characters", type=int, default=None)
    parser.add_argument("--chunk-size", type=_positive_int, default=DEFAULT_SAFE_CHUNK_SIZE)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--observation-output")
    parser.add_argument("--evaluate-manifest")
    parser.add_argument("--evaluate-output")
    parser.add_argument("--lm-checkpoint")
    parser.add_argument("--train-file")
    parser.add_argument("--train-manifest")
    parser.add_argument("--train-output-dir")
    parser.add_argument("--train-init-checkpoint")
    parser.add_argument("--train-epochs", type=_positive_int, default=1)
    parser.add_argument("--train-batch-size", type=_positive_int, default=8)
    parser.add_argument("--train-device", default=None)
    return parser.parse_known_args(list(argv))[0]


def _atomic_json(path: str | os.PathLike[str], payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _save_pair(subject: Any, reader: Any, state_path: Optional[str], reading_path: Optional[str]) -> None:
    if state_path:
        subject.save(state_path)
    if reading_path:
        checkpoint = reader.checkpoint()
        unsigned = {"schema": reader.SCHEMA, "checkpoint": checkpoint}
        unsigned["sha256"] = hashlib.sha256(
            json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        _atomic_json(reading_path, unsigned)


def _restore_or_build(args: argparse.Namespace) -> tuple[Any, Any]:
    from subject_organ_adapters import build_language_subject
    from subject_reading_runtime import SubjectReadingRuntime

    paths = {}
    if args.state and Path(args.state).is_file():
        paths["subject"] = args.state
    if args.lm_checkpoint:
        paths["lm"] = args.lm_checkpoint
    subject = build_language_subject(checkpoint_paths=paths, include_growth_organs=True)
    reader = SubjectReadingRuntime(subject, chunk_size=args.chunk_size)
    if args.reading_state and Path(args.reading_state).is_file():
        reader = SubjectReadingRuntime.restore(
            args.reading_state, subject, chunk_size=args.chunk_size
        )
    return subject, reader


def _open_reader(reader: Any, path: str) -> tuple[Any, int]:
    """Open one explicit file and establish the exact persisted cursor."""
    from text_sense import read_document
    document = read_document(path, source="book", role="input")
    reader._validate_document_against_checkpoint(document)
    start = reader._initial_cursor(document)
    reader._document = document
    reader._cursor = document.cursor_at(start)
    reader._set_checkpoint_state(document)
    return document, start


def _read_selected(args: argparse.Namespace, subject: Any, reader: Any) -> dict[str, Any]:
    if args.max_characters is not None and (args.max_characters < 0):
        raise ValueError("--max-characters must be non-negative")
    try:
        document, start = _open_reader(reader, args.read_file)
    except Exception as exc:
        document = reader.document
        return {"status": "INCONCLUSIVE", "error": f"{type(exc).__name__}: {exc}",
                "subject_id": subject.subject_id, "subject_revision": subject.revision,
                "cursor": reader.cursor.to_dict() if reader.cursor else None,
                "document_id": document.document_id if document else None,
                "content_sha256": document.content_sha256 if document else None,
                "events_committed": 0, "event_ids": []}
    limit = len(document.text) if args.max_characters is None else min(
        len(document.text), start + args.max_characters)
    committed = []
    for item in document.iter_events(reader.cursor, chunk_size=reader.chunk_size):
        events = item if isinstance(item, tuple) else (item,)
        events = tuple(event for event in events if event.sequence < limit)
        if not events:
            break
        try:
            receipt = reader._commit_text_events(
                document,
                events,
                batched=reader.chunk_size is not None and reader.chunk_size > 1,
            )
        except Exception as exc:
            return {"status": "INCONCLUSIVE", "error": f"{type(exc).__name__}: {exc}",
                    "subject_id": subject.subject_id, "subject_revision": subject.revision,
                    "cursor": reader.cursor.to_dict()}
        committed.extend(event.to_dict() for event in receipt.events)
        # Persist only after the whole chunk commits, so restart resumes at
        # the exact next TextSense sequence and never replays a partial chunk.
        _save_pair(subject, reader, args.state, args.reading_state)
    complete = reader.cursor.next_sequence >= len(document.text)
    return {"status": "COMPLETED" if complete else "PAUSED",
            "subject_id": subject.subject_id, "subject_revision": subject.revision,
            "document_id": document.document_id, "content_sha256": document.content_sha256,
            "cursor": reader.cursor.to_dict(), "events_committed": len(committed),
            "event_ids": [e["event_id"] for e in committed]}


def _interactive(args: argparse.Namespace, subject: Any, reader: Any) -> int:
    # Each line is one user event and expression request in one subject
    # transaction. IntegratedSubject performs the self readback atomically.
    from language_evaluation_harness import LanguageObservationReport, LanguageObservationRunner

    report = None
    if args.observation_output and Path(args.observation_output).is_file():
        report = LanguageObservationReport.load(args.observation_output)
    observer = LanguageObservationRunner(subject, report=report)
    if args.read_file:
        read_result = _read_selected(args, subject, reader)
        print(json.dumps({"kind": "reading", **read_result}, ensure_ascii=False, sort_keys=True), flush=True)
        if read_result.get("status") == "INCONCLUSIVE":
            return 1
    for line in __import__("sys").stdin:
        text = line.rstrip("\r\n")
        if not text:
            continue
        observation = observer.observe(text)
        receipt = observer.last_receipt
        result = {
            "kind": "observation", **observation.to_dict(),
            "status": receipt.status if receipt is not None else "INCONCLUSIVE",
            "events": [event.to_dict() for event in receipt.events] if receipt is not None else [],
            "expression": receipt.expression.to_dict() if receipt is not None and receipt.expression else None,
            "error": receipt.error if receipt is not None else observation.reason,
        }
        if args.state:
            subject.save(args.state)
        if reader.document is not None:
            reader._set_checkpoint_state(reader.document)
            if args.reading_state:
                _save_pair(subject, reader, None, args.reading_state)
        if args.observation_output:
            observer.report.save(args.observation_output)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


def _require_training_isolation(stage: str) -> None:
    report = isolation_report()
    if not report["isolation_ok"]:
        loaded = ", ".join(report["loaded_disabled_modules"])
        raise RuntimeError(f"disabled modules loaded {stage} training: {loaded}")


def _evaluate_selected(args: argparse.Namespace) -> dict[str, Any]:
    from language_evaluation_harness import LanguageEvalManifest, LanguageEvaluationRunner

    if not args.evaluate_manifest:
        raise SystemExit("--evaluate-manifest is required")
    if not args.evaluate_output:
        raise SystemExit("--evaluate-output is required with --evaluate-manifest")
    manifest = LanguageEvalManifest.load(args.evaluate_manifest)
    subject, _reader = _restore_or_build(args)
    checkpoint = args.lm_checkpoint
    artifact_sha256 = None
    model_identity = None
    checkpoint_sha256 = None
    cortex = subject.organs.get("language_cortex")
    if cortex is not None:
        model_identity = getattr(getattr(cortex, "_model", None), "model_identity", None)
        checkpoint_sha256 = getattr(cortex, "checkpoint_sha256", None)
        model = getattr(getattr(cortex, "_model", None), "model", None)
        saved_path = getattr(model, "saved_path", None)
        if saved_path and Path(saved_path).is_file():
            artifact_sha256 = hashlib.sha256(Path(saved_path).read_bytes()).hexdigest()
    if checkpoint and Path(checkpoint).is_file():
        checkpoint_sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if artifact_sha256 is None and checkpoint_sha256 is not None:
        artifact_sha256 = checkpoint_sha256
    runner = LanguageEvaluationRunner(
        manifest, subject=subject, model_identity=model_identity,
        checkpoint_sha256=checkpoint_sha256, artifact_sha256=artifact_sha256,
    )
    report = runner.run(config={"manifest_path": str(Path(args.evaluate_manifest).resolve()),
                                "subject_id": subject.subject_id,
                                "chunk_size": args.chunk_size})
    report.save(args.evaluate_output)
    return report.to_dict()


def _train_selected(args: argparse.Namespace) -> dict[str, Any]:
    """Train only the explicitly selected local file or manifest."""
    if args.train_manifest:
        if not args.train_output_dir:
            raise SystemExit("--train-output-dir is required with --train-manifest")
        if not args.train_init_checkpoint:
            raise SystemExit("--train-init-checkpoint is required with --train-manifest")
        _require_training_isolation("before")
        from subject_organ_adapters import train_language_manifest_checkpoint
        try:
            result = train_language_manifest_checkpoint(
                args.train_manifest, args.train_output_dir,
                args.train_init_checkpoint, args.train_epochs,
                args.train_batch_size, args.train_device,
            )
        finally:
            _require_training_isolation("after")
        if not isinstance(result, dict) or result.get("status") != "TRAINED_CANDIDATE":
            raise RuntimeError("manifest training adapter did not return a trained candidate")
        if result.get("fresh_candidate") is not False \
                or result.get("requires_human_semantic_review") is not True \
                or result.get("semantic_understanding") is not False \
                or result.get("subject_learned") is not False \
                or result.get("deployment_eligible") is not False:
            raise RuntimeError("manifest training adapter returned an incomplete candidate result")
        output = dict(result)
        output["disclaimer"] = (
            "Candidate checkpoint only; structural gates do not establish semantic understanding. "
            "Human semantic review is required."
        )
        return output

    if not args.train_output_dir:
        raise SystemExit("--train-output-dir is required with --train-file")
    _require_training_isolation("before")
    from subject_organ_adapters import train_language_checkpoint

    _require_training_isolation("before")
    try:
        result = train_language_checkpoint(
            args.train_file,
            args.train_output_dir,
            max_epochs=args.train_epochs,
            batch_size=args.train_batch_size,
            device=args.train_device,
            init_checkpoint=args.train_init_checkpoint,
        )
    finally:
        _require_training_isolation("after")
    if not isinstance(result, dict) or result.get("status") != "TRAINED_CANDIDATE":
        raise RuntimeError("training adapter did not return a trained candidate")
    if not isinstance(result.get("content_sha256"), str) \
            or not isinstance(result.get("segments"), int) \
            or not isinstance(result.get("model"), dict) \
            or not isinstance(result.get("model_identity"), str) \
            or result.get("semantic_understanding") is not False \
            or result.get("subject_learned") is not False \
            or result.get("fresh_candidate") is not (args.train_init_checkpoint is None) \
            or (args.train_init_checkpoint is None
                and result.get("init_checkpoint") is not None) \
            or (args.train_init_checkpoint is not None
                and result.get("init_checkpoint") != str(
                    Path(args.train_init_checkpoint).resolve())) \
            or (args.train_init_checkpoint is not None
                and not isinstance(result.get("init_checkpoint_sha256"), str)):
        raise RuntimeError("training adapter returned an incomplete candidate result")
    output = dict(result)
    output.update({
        "status": "TRAINED_CANDIDATE",
        "document_hash": result["content_sha256"],
        "semantic_understanding": False,
        "subject_learned": False,
        "disclaimer": (
            "Candidate checkpoint only; this is not semantic understanding and "
            "does not mean the subject has learned."
        ),
    })
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv or ())
    if args.verify_isolation:
        report = isolation_report()
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report["isolation_ok"] else 1
    if args.max_characters is not None and args.max_characters < 0:
        raise SystemExit("--max-characters must be non-negative")
    if args.evaluate_manifest:
        result = _evaluate_selected(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    if args.train_manifest or args.train_file:
        if args.train_manifest and args.train_file:
            raise SystemExit("--train-manifest and --train-file are mutually exclusive")
        result = _train_selected(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    if not args.read_file and not args.interactive:
        BidirectionalLoopContract()
        return 0
    subject, reader = _restore_or_build(args)
    if args.interactive:
        return _interactive(args, subject, reader)
    result = _read_selected(args, subject, reader)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["status"] in {"COMPLETED", "PAUSED"} else 1
