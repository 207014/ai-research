"""Collect one human teaching experience for Brain3.

The default entry point is a pure collector: it runs question -> attempt ->
teacher feedback -> corrected target through the same :class:`Brain3Runtime`,
writes one existing dialogue JSONL row and a full live-state snapshot, then
atomically records one commit manifest. An uncommitted pair is rejected on the
next run. It creates no second evidence store, model, router, or answer path.

With ``--update`` the same entry runs exactly one teacher-forced
backward/clip/step, updates only the opened dynamic coordinates of the one F,
and atomically replaces ``checkpoints/brain3.pt``. The live snapshot is written
after that step and the online receipt records the Adam boundary, so the next
correction restores the same optimizer instead of starting from zero momentum.
This is local parameter learning, not the formal unified course and not proof
of capability.

The generated row is compatible with ``brain3.dialogue_training``:
``train_target`` is false for the model's attempt and true only for the
teacher-corrected target. The row and snapshot are local material and are
intentionally ignored by Git under ``observations/``. In the live trainer, an
explicit correction is also committed to the one bound persistent-memory
store; ordinary speaking keeps the store unchanged and only advances the
continuous ThoughtState.

For a live local conversation, keep one :class:`OnlineDialogueTrainer` open
and call ``dialogue_turn`` for every user message. A call without
``teacher_target`` is ordinary speaking and does not update parameters; the
same token path keeps one short live autograd span so the next correction can
credit that question and attempt. When a human explicitly supplies the
corrected target on the next message, the same runtime observes that
correction, performs one update through the connected question→attempt→feedback
→target span, and commits the same row/checkpoint boundary. This is a
conversation event with supervision, not a second training mode or a text-based
correction router. A snapshot can restore values and chronology, but it cannot
restore an autograd graph; a re-opened process therefore refuses a correction
that would otherwise lose its direct credit path.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "brain3-local-teaching/v1"
RECEIPT_SCHEMA = "brain3-local-teaching-manifest/v1"
DEFAULT_OUTPUT = Path("observations/local_teaching/teaching_rows.jsonl")
DEFAULT_SNAPSHOT = Path("observations/local_teaching/live_runtime.pt")
DEFAULT_CHECKPOINT = Path("checkpoints/brain3.pt")
DEFAULT_MEMORY_STORE = Path("memory/brain3_memory.sqlite")
DEFAULT_MEMORY_PARTITION = "live"

# Local online learning follows Brain3's own continuous dynamics.  The first
# implementation deliberately opens the liquid/dynamic coordinates and the
# shared stop/readout gates while leaving the enormous inherited lexical body
# parked.  These are parameters of the same F, not an adapter or a second
# answer model.  The optimizer still owns the complete parameter list so the
# checkpoint keeps one canonical parameter identity and can later resume with
# more coordinates opened by the normal course contract.
ONLINE_DYNAMIC_PARAMETER_PREFIXES = (
    "liquid.",
    "homeostasis_gain",
    "recall_gate",
    "address_logit_scale",
    "cognitive_stop_head.",
    "self_correction.",
    "lm_head.bias",
)


def _nonempty(value: object, name: str) -> str:
    text = str(value)
    if not text.strip():
        raise ValueError(f"{name} must be nonempty")
    return text


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _validate_fact_annotations(content: str,
                               annotations: object) -> list[dict[str, Any]] | None:
    """Validate the small source-span contract before touching the runtime."""
    if annotations is None:
        return None
    if not isinstance(annotations, (list, tuple)):
        raise ValueError("fact_annotations must be a JSON array")
    allowed = {
        "entity", "attribute", "value", "source_start", "source_end",
        "supersedes", "annotation_source",
    }
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for item in annotations:
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError("fact annotation has unknown fields")
        for name in ("entity", "attribute", "value", "annotation_source"):
            if not isinstance(item.get(name), str) or not item[name].strip():
                raise ValueError(f"fact annotation requires {name}")
        start, end = item.get("source_start"), item.get("source_end")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(content)
                or content[start:end] != item["value"]):
            raise ValueError("fact annotation value must match its source span")
        if (start, end) in seen:
            raise ValueError("one source span cannot have competing annotations")
        seen.add((start, end))
        supersedes = item.get("supersedes", ())
        if (not isinstance(supersedes, (list, tuple))
                or any(not isinstance(value, str) or not value for value in supersedes)
                or len(set(supersedes)) != len(supersedes)):
            raise ValueError("supersedes must be unique evidence identities")
        result.append({
            "entity": item["entity"],
            "attribute": item["attribute"],
            "value": item["value"],
            "source_start": start,
            "source_end": end,
            "supersedes": list(supersedes),
            "annotation_source": item["annotation_source"],
        })
    return result


def _ids(experience_id: str) -> dict[str, str]:
    prefix = f"teach_{experience_id}"
    return {
        "question": f"{prefix}:question",
        "attempt": f"{prefix}:attempt",
        "feedback": f"{prefix}:feedback",
        "target": f"{prefix}:target",
    }


def build_teaching_row(*, experience_id: str, user_id: str,
                       session_id: str, observed_time: str,
                       question: str, attempt: str, feedback: str,
                       target: str, event_ids: dict[str, str],
                       fact_annotations: list[dict[str, Any]] | None,
                       teaching: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical dialogue row without model/runtime side effects."""
    events: list[dict[str, Any]] = [
        {"event_id": event_ids["question"], "session_id": session_id,
         "observed_time": observed_time, "role": "user", "content": question,
         "source": "question",
         "train_target": False},
        {"event_id": event_ids["attempt"], "session_id": session_id,
         "observed_time": observed_time, "role": "assistant", "content": attempt,
         "source": "endogenous",
         "train_target": False},
        {"event_id": event_ids["feedback"], "session_id": session_id,
         "observed_time": observed_time, "role": "user", "content": feedback,
         "source": "teacher_feedback",
         "train_target": False},
        {"event_id": event_ids["target"], "session_id": session_id,
         "observed_time": observed_time, "role": "assistant", "content": target,
         "source": "teacher",
         "train_target": True},
    ]
    if fact_annotations:
        events[2]["fact_annotations"] = fact_annotations
    return {
        "schema": SCHEMA,
        "sample_id": experience_id,
        "user_id": user_id,
        "sessions": [{"session_id": session_id, "started_at": observed_time}],
        "events": events,
        "teaching": teaching,
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _manifest_path(output: Path) -> Path:
    """Return the one commit manifest for this JSONL/snapshot pair."""
    return output.with_name(output.name + ".manifest.json")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _row_bytes(row: dict[str, Any]) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


from brain3.hashing import sha256_file as _sha256_file


def _snapshot_memory(path: Path) -> dict[str, Any]:
    """Read only the memory binding metadata from one live snapshot."""
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"cannot read local teaching runtime snapshot: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("memory"), dict):
        raise RuntimeError(f"local teaching runtime snapshot has no memory section: {path}")
    return dict(payload["memory"])


def _memory_manifest_fields(snapshot: Path) -> dict[str, Any]:
    """Return the durable memory identity carried by a runtime snapshot."""
    memory = _snapshot_memory(snapshot)
    return {
        "memory_store_uuid": memory.get("store_uuid"),
        "memory_latest_version": memory.get("latest_version"),
        "memory_partition": memory.get("partition"),
    }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically publish one local teaching commit manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    payload = (json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with temp.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _row_summary(path: Path) -> tuple[int, str | None, str | None]:
    """Return row count, final sample ID, and exact final line hash."""
    if not path.is_file():
        return 0, None, None
    count = 0
    sample_id = None
    line_hash = None
    try:
        with path.open("rb") as stream:
            for raw in stream:
                if not raw.strip():
                    raise RuntimeError(f"teaching JSONL contains a blank line: {path}")
                try:
                    value = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"teaching JSONL contains an invalid row: {path}") from exc
                if not isinstance(value, dict) or not isinstance(value.get("sample_id"), str):
                    raise RuntimeError(f"teaching JSONL row has no sample_id: {path}")
                count += 1
                sample_id = value["sample_id"]
                line_hash = _sha256_bytes(raw)
    except OSError as exc:
        raise RuntimeError(f"cannot inspect teaching JSONL: {path}") from exc
    return count, sample_id, line_hash


def _read_pending_marker(pending: Path) -> dict[str, Any] | None:
    """Read and validate the one pending marker without changing any state."""
    if not Path(pending).is_file():
        return None
    try:
        value = json.loads(Path(pending).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"a previous online update pending marker is unreadable: {pending}; "
            "refusing to continue"
        ) from exc
    if not isinstance(value, dict) or value.get("schema") != "brain3-online-update-pending/v1":
        raise RuntimeError(
            f"a previous online update pending marker is invalid: {pending}; "
            "refusing to continue"
        )
    experience_id = value.get("experience_id")
    before_sha = value.get("checkpoint_sha256_before")
    if (not isinstance(experience_id, str) or not experience_id.strip()
            or not isinstance(before_sha, str) or len(before_sha) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in before_sha)):
        raise RuntimeError(
            f"a previous online update pending marker has no valid lesson/checkpoint "
            f"identity: {pending}"
        )
    for name in ("checkpoint", "snapshot", "output"):
        if not isinstance(value.get(name), str) or not value[name].strip():
            raise RuntimeError(
                f"a previous online update pending marker has no {name} path: {pending}"
            )
    for name in ("memory_store_uuid_before", "memory_version_before"):
        if name not in value:
            raise RuntimeError(
                f"a previous online update pending marker has no {name}: {pending}"
            )
    uuid_value = value.get("memory_store_uuid_before")
    version_value = value.get("memory_version_before")
    if uuid_value is not None and (not isinstance(uuid_value, str) or not uuid_value.strip()):
        raise RuntimeError("online update pending marker has an invalid Memory UUID")
    if version_value is not None and (type(version_value) is not int or version_value < 0):
        raise RuntimeError("online update pending marker has an invalid Memory version")
    if (uuid_value is None) != (version_value is None):
        raise RuntimeError("online update pending marker has incomplete Memory identity")
    return value


def _lesson_input_digest(lesson_inputs: dict[str, Any]) -> str:
    encoded = json.dumps(lesson_inputs, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(encoded)


def _pending_memory_recovery(
    pending: Path,
    checkpoint: Path,
    memory_store: Any,
    *,
    lesson_inputs: dict[str, Any],
    partition: str,
) -> dict[str, Any] | None:
    """Prove the one linear Memory advance named by a pending lesson.

    Memory is the existing source of truth. This reads its committed version
    and evidence tables; it does not create a second journal or alter the
    store. A legal recovery is exactly one version after the pending marker's
    before-version and contains that lesson's feedback event.
    """
    marker = _read_pending_marker(pending)
    if marker is None or memory_store is None:
        return None
    expected_uuid = marker.get("memory_store_uuid_before")
    before_version = marker.get("memory_version_before")
    if expected_uuid is None:
        return None
    if expected_uuid != str(memory_store.store_uuid):
        raise RuntimeError("pending lesson belongs to a different persistent-memory store")
    if type(before_version) is not int:
        raise RuntimeError("pending lesson has no valid before Memory version")
    recorded_inputs = marker.get("lesson_inputs")
    recorded_digest = marker.get("lesson_inputs_sha256")
    if recorded_inputs is not None:
        if (not isinstance(recorded_inputs, dict)
                or recorded_digest != _lesson_input_digest(recorded_inputs)
                or recorded_digest != _lesson_input_digest(lesson_inputs)):
            raise RuntimeError("pending lesson inputs changed; refusing to replay another lesson")
    current_version = int(memory_store.latest_version)
    if current_version not in (before_version, before_version + 1):
        raise RuntimeError(
            "pending lesson Memory advanced by more than one version; refusing to guess"
        )
    checkpoint_path = Path(str(marker["checkpoint"])).resolve()
    if checkpoint_path != Path(checkpoint).resolve():
        raise RuntimeError("pending lesson belongs to a different canonical checkpoint")
    if _sha256_file(checkpoint_path) != str(marker["checkpoint_sha256_before"]):
        raise RuntimeError("pending lesson checkpoint changed before recovery")
    snapshot_memory = _snapshot_memory(Path(str(marker["snapshot"])))
    if (snapshot_memory.get("store_uuid") != expected_uuid
            or snapshot_memory.get("latest_version") != before_version
            or snapshot_memory.get("partition") != partition):
        raise RuntimeError("pending lesson snapshot does not match its before Memory identity")
    if current_version == before_version:
        return {
            "experience_id": str(marker["experience_id"]),
            "feedback_event_id": str(
                marker.get("feedback_event_id")
                or f"teach_{marker['experience_id']}:feedback"),
            "from_version": before_version,
            "to_version": current_version,
            "memory_advanced": False,
        }
    after_version = marker.get("memory_version_after")
    if after_version is not None and (
            type(after_version) is not int or after_version != current_version):
        raise RuntimeError("pending lesson Memory after-version does not match the store")
    version_row = memory_store.connection.execute(
        "SELECT previous_version,transaction_id FROM versions WHERE version=?",
        (current_version,),
    ).fetchone()
    previous_version = (None if version_row is None
                        else version_row["previous_version"])
    previous_version = 0 if previous_version is None else int(previous_version)
    if (version_row is None
            or previous_version != before_version
            or not version_row["transaction_id"]):
        raise RuntimeError("pending lesson Memory version is not the next linear commit")
    feedback_event_id = str(
        marker.get("feedback_event_id")
        or f"teach_{marker['experience_id']}:feedback"
    )
    evidence = memory_store.connection.execute(
        """
        SELECT e.text,e.partition_name,e.source_metadata_json
        FROM evidence_objects AS e
        JOIN observed_evidence AS o ON o.evidence_id=e.evidence_id
        WHERE o.version=?
          AND json_extract(e.source_metadata_json,'$.source_event_id')=?
        ORDER BY e.evidence_id
        """,
        (current_version, feedback_event_id),
    ).fetchall()
    expected_source_hash = _sha256_bytes(
        str(lesson_inputs["feedback"]).encode("utf-8"))
    if (not evidence or any(
            row["partition_name"] != partition
            or json.loads(row["source_metadata_json"]).get("source_event_id")
            != feedback_event_id
            or json.loads(row["source_metadata_json"]).get("source_text_sha256")
            != expected_source_hash
            for row in evidence)):
        raise RuntimeError(
            "pending lesson Memory advanced, but its feedback evidence does not match"
        )
    return {
        "experience_id": str(marker["experience_id"]),
        "feedback_event_id": feedback_event_id,
        "from_version": before_version,
        "to_version": current_version,
        "memory_transaction_id": str(version_row["transaction_id"]),
        "memory_advanced": True,
    }


def _prepare_pending_recovery(
    pending: Path,
    checkpoint: Path,
    snapshot: Path,
    output: Path,
    memory_store: Any,
    *,
    lesson_inputs: dict[str, Any],
    partition: str,
    checkpoint_memory: dict[str, Any],
) -> dict[str, Any] | None:
    """Bind a retry to the exact interrupted lesson and its old snapshot."""
    marker = _read_pending_marker(pending)
    if marker is None:
        return None
    expected_paths = {
        "checkpoint": Path(checkpoint).resolve(),
        "snapshot": Path(snapshot).resolve(),
        "output": Path(output).resolve(),
    }
    for name, expected in expected_paths.items():
        if Path(str(marker[name])).resolve() != expected:
            raise RuntimeError(f"pending lesson {name} path is not canonical")
    if _sha256_file(checkpoint) != marker["checkpoint_sha256_before"]:
        raise RuntimeError("pending lesson checkpoint changed; refusing replay")
    expected_uuid = marker.get("memory_store_uuid_before")
    expected_version = marker.get("memory_version_before")
    if (expected_uuid != str(memory_store.store_uuid)
            or type(expected_version) is not int
            or checkpoint_memory.get("store_uuid") != expected_uuid
            or checkpoint_memory.get("latest_version") != expected_version):
        raise RuntimeError("pending lesson does not match the checkpoint Memory identity")

    _ensure_previous_transaction_settled(
        output, snapshot, checkpoint=checkpoint, memory_store=None)
    manifest = json.loads(_manifest_path(output).read_text(encoding="utf-8"))
    if (manifest.get("memory_store_uuid") != expected_uuid
            or manifest.get("memory_latest_version") != expected_version):
        raise RuntimeError("previous teaching manifest is not the pending lesson base")

    memory_state = _pending_memory_recovery(
        pending, checkpoint, memory_store,
        lesson_inputs=lesson_inputs, partition=partition)
    if memory_state is None:
        raise RuntimeError("pending lesson Memory state could not be established")
    if marker.get("feedback_event_id") not in (
            None, f"teach_{marker['experience_id']}:feedback"):
        raise RuntimeError("pending lesson feedback event identity is inconsistent")
    event_ids = _ids(str(marker["experience_id"]))
    marker_inputs = marker.get("lesson_inputs")
    if marker_inputs is None:
        # The interrupted v1 marker predates lesson payloads. Its committed
        # feedback hash above anchors the supplied recovery; persist the full
        # input now so any later interruption replays this same lesson.
        marker["lesson_inputs"] = lesson_inputs
        marker["lesson_inputs_sha256"] = _lesson_input_digest(lesson_inputs)
    marker["feedback_event_id"] = event_ids["feedback"]
    marker.setdefault("event_ids", event_ids)
    marker["memory_partition_before"] = partition
    marker["recovery_state"] = memory_state
    marker["memory_advanced"] = bool(memory_state.get("memory_advanced"))
    marker["memory_version_after"] = int(memory_state["to_version"])
    _write_json_atomic(pending, marker)
    return marker


def _ensure_previous_transaction_settled(output: Path, snapshot: Path,
                                         *, checkpoint: Path | None = None,
                                         memory_store: Any = None) -> None:
    """Fail closed when JSONL and its matching runtime snapshot diverge.

    The manifest is written only after both files are durable.  If the process
    dies after appending a row or replacing the snapshot, the old manifest no
    longer matches and the next invocation refuses to continue.  An existing
    JSONL without a manifest is legacy material whose completeness cannot be
    inferred, so it is rejected rather than silently called committed.
    """
    manifest_path = _manifest_path(output)
    row_count, last_id, last_hash = _row_summary(output)
    if not manifest_path.exists():
        if row_count:
            raise RuntimeError(
                f"teaching JSONL has rows but no commit manifest: {output}; "
                "legacy/incomplete material has no proven matching runtime snapshot "
                "and must be initialized before continuing")
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"local teaching commit manifest is unreadable: {manifest_path}; refusing to continue") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != RECEIPT_SCHEMA:
        raise RuntimeError(
            f"local teaching commit manifest is invalid: {manifest_path}; refusing to continue")
    expected = (manifest.get("row_count"), manifest.get("last_experience_id"),
                manifest.get("last_row_sha256"), manifest.get("snapshot_path"),
                manifest.get("snapshot_sha256"))
    if (type(expected[0]) is not int or expected[0] < 1
            or not isinstance(expected[1], str)
            or not isinstance(expected[2], str) or len(expected[2]) != 64
            or not isinstance(expected[3], str) or not expected[3]
            or not isinstance(expected[4], str) or len(expected[4]) != 64):
        raise RuntimeError(
            f"local teaching commit manifest is incomplete: {manifest_path}; refusing to continue")
    expected_snapshot = Path(expected[3])
    if expected_snapshot.resolve() != snapshot.resolve():
        raise RuntimeError(
            "local teaching commit uses a different runtime snapshot path; "
            f"expected {expected_snapshot}, got {snapshot}; refusing to continue")
    snapshot = expected_snapshot
    if (row_count, last_id, last_hash) != expected[:3]:
        detail = ("teaching row exists but matching runtime snapshot may be missing"
                  if row_count > expected[0] else
                  "teaching JSONL no longer matches its committed row count")
        raise RuntimeError(
            f"local teaching commit is incomplete: {detail}; repair {output} and {snapshot} "
            "before continuing")
    if not snapshot.is_file() or _sha256_file(snapshot) != expected[4]:
        raise RuntimeError(
            f"local teaching commit is incomplete: teaching row is present but matching "
            f"runtime snapshot is missing or changed: {snapshot}; repair before continuing")

    if checkpoint is not None and manifest.get("checkpoint_sha256") is not None:
        expected_checkpoint = Path(str(manifest.get("checkpoint_path") or ""))
        if expected_checkpoint.resolve() != Path(checkpoint).resolve():
            raise RuntimeError("local teaching commit belongs to a different checkpoint")
        if (not expected_checkpoint.is_file()
                or _sha256_file(expected_checkpoint) != manifest.get("checkpoint_sha256")):
            raise RuntimeError("local teaching commit checkpoint identity is stale")

    # Older local-teaching manifests predate the persistent-memory binding and
    # deliberately have no memory fields. They are migrated once by
    # OnlineDialogueTrainer.from_root. Once a manifest carries the fields,
    # they are part of the same commit boundary as the row and snapshot.
    if memory_store is not None and manifest.get("memory_store_uuid") is not None:
        if manifest.get("memory_store_uuid") != str(memory_store.store_uuid):
            raise RuntimeError(
                "local teaching commit belongs to a different persistent-memory store")
        version = manifest.get("memory_latest_version")
        if type(version) is not int:
            raise RuntimeError(
                "local teaching commit memory version is invalid")
        if version != int(memory_store.latest_version):
            raise RuntimeError(
                "local teaching commit memory version differs from the bound store")


def _settle_online_pending(pending: Path, checkpoint: Path,
                           *, snapshot: Path | None = None,
                           output: Path | None = None,
                           memory_store: Any = None) -> None:
    """Settle one marker only for a provable failed or complete transaction."""
    if not pending.exists():
        return
    try:
        previous = _read_pending_marker(pending)
        if previous is None:
            return
        if previous.get("schema") != "brain3-online-update-pending/v1":
            raise ValueError("pending marker schema is invalid")
        experience_id = previous.get("experience_id")
        before_sha = str(previous.get("checkpoint_sha256_before") or "")
        marker_checkpoint = Path(str(previous.get("checkpoint") or "")).resolve()
        marker_snapshot = Path(str(previous.get("snapshot") or "")).resolve()
        marker_output = Path(str(previous.get("output") or "")).resolve()
        memory_uuid_present = "memory_store_uuid_before" in previous
        memory_version_present = "memory_version_before" in previous
        expected_uuid = previous.get("memory_store_uuid_before")
        expected_version = previous.get("memory_version_before")
        if (not isinstance(experience_id, str) or not experience_id.strip()
                or len(before_sha) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in before_sha)
                or not memory_uuid_present or not memory_version_present
                or (expected_uuid is not None and
                    (not isinstance(expected_uuid, str) or not expected_uuid.strip()))
                or (expected_version is not None and
                    (type(expected_version) is not int or expected_version < 0))
                or ((expected_uuid is None) != (expected_version is None))
                or not checkpoint.is_file()
                or marker_checkpoint != Path(checkpoint).resolve()
                or (snapshot is not None and marker_snapshot != Path(snapshot).resolve())
                or (output is not None and marker_output != Path(output).resolve())):
            raise ValueError("pending marker has no checkpoint identity")
        current_checkpoint_sha = _sha256_file(checkpoint)
        checkpoint_unchanged = current_checkpoint_sha == before_sha
        if not checkpoint_unchanged:
            # The update may already be fully committed and the process may
            # have died in the final ``pending.unlink``.  Treat that one
            # precise state as an idempotent completion: every durable piece
            # must point at this marker's experience and the current
            # checkpoint.  A partial or mismatched state still fails closed.
            committed = False
            if snapshot is not None and output is not None:
                manifest_path = _manifest_path(Path(output))
                try:
                    manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8"))
                    if (not isinstance(manifest, dict)
                            or manifest.get("schema") != RECEIPT_SCHEMA):
                        raise ValueError("committed teaching manifest is invalid")
                    row_count, last_id, last_hash = _row_summary(Path(output))
                    manifest_checkpoint = Path(
                        str(manifest.get("checkpoint_path") or "")).resolve()
                    manifest_output = Path(
                        str(manifest.get("output_path") or "")).resolve()
                    manifest_snapshot = Path(
                        str(manifest.get("snapshot_path") or "")).resolve()
                    manifest_memory_uuid = manifest.get("memory_store_uuid")
                    manifest_memory_version = manifest.get("memory_latest_version")
                    memory_matches = (
                        (expected_uuid is None
                         and manifest_memory_uuid is None
                         and manifest_memory_version is None)
                        or (
                            expected_uuid is not None
                            and manifest_memory_uuid == expected_uuid
                            and type(manifest_memory_version) is int
                            and manifest_memory_version >= expected_version
                        )
                    )
                    store_matches = expected_uuid is None and expected_version is None
                    if memory_store is not None and expected_uuid is not None:
                        store_matches = (
                            manifest_memory_uuid == str(memory_store.store_uuid)
                            and type(manifest_memory_version) is int
                            and int(manifest_memory_version)
                            == int(memory_store.latest_version)
                        )
                    committed = (
                        manifest_checkpoint == marker_checkpoint
                        and manifest_output == marker_output
                        and manifest_snapshot == marker_snapshot
                        and manifest.get("checkpoint_sha256")
                        == current_checkpoint_sha
                        and manifest.get("last_experience_id") == experience_id
                        and (row_count, last_id, last_hash)
                        == (manifest.get("row_count"),
                            manifest.get("last_experience_id"),
                            manifest.get("last_row_sha256"))
                        and Path(snapshot).is_file()
                        and _sha256_file(Path(snapshot))
                        == manifest.get("snapshot_sha256")
                        and memory_matches
                        and store_matches
                    )
                except (OSError, UnicodeDecodeError, json.JSONDecodeError,
                        RuntimeError, ValueError):
                    committed = False
            if committed:
                pending.unlink(missing_ok=True)
                return
            raise ValueError("checkpoint advanced after an incomplete online update")
        if expected_uuid is not None or expected_version is not None:
            if memory_store is None:
                raise ValueError("pending update requires its persistent-memory store")
            if expected_uuid != str(memory_store.store_uuid):
                raise ValueError("persistent-memory store changed during an incomplete update")
            if type(expected_version) is not int:
                raise ValueError("pending marker has an invalid memory version")
            if int(memory_store.latest_version) != expected_version:
                raise ValueError(
                    "persistent memory advanced after an incomplete online update")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "a previous online update may have advanced checkpoints/brain3.pt "
            "without committing its snapshot; refusing to continue silently") from exc
    # The checkpoint bytes are unchanged: the earlier attempt failed before
    # the atomic replacement, so this marker is safe to clear.
    pending.unlink(missing_ok=True)


def _save_runtime_snapshot(runtime: Any, snapshot: Path) -> None:
    """Atomically publish a live-state snapshot without reusing the target path."""
    snapshot = Path(snapshot)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    temp = snapshot.with_name(snapshot.name + f".{uuid4().hex}.tmp")
    try:
        runtime.save(temp)
        os.replace(temp, snapshot)
    finally:
        if temp.exists():
            temp.unlink()


def _refresh_snapshot_manifest(output: Path, snapshot: Path) -> None:
    """Move a committed manifest's live snapshot pointer after an ordinary turn."""
    row_count, last_id, last_hash = _row_summary(output)
    if row_count == 0:
        return
    manifest_path = _manifest_path(output)
    if not manifest_path.is_file():
        raise RuntimeError(
            f"teaching JSONL has rows but no commit manifest: {output}; refusing to continue")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"local teaching commit manifest is unreadable: {manifest_path}; refusing to continue") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != RECEIPT_SCHEMA:
        raise RuntimeError(
            f"local teaching commit manifest is invalid: {manifest_path}; refusing to continue")
    if (manifest.get("row_count"), manifest.get("last_experience_id"),
            manifest.get("last_row_sha256")) != (row_count, last_id, last_hash):
        raise RuntimeError(
            f"local teaching commit is incomplete: {output} changed without its manifest")
    expected_snapshot = Path(str(manifest.get("snapshot_path") or ""))
    if expected_snapshot.resolve() != Path(snapshot).resolve():
        raise RuntimeError(
            "local teaching commit uses a different runtime snapshot path; "
            f"expected {expected_snapshot}, got {snapshot}; refusing to continue")
    manifest["snapshot_sha256"] = _sha256_file(Path(snapshot))
    checkpoint = Path(str(manifest.get("checkpoint_path") or ""))
    if checkpoint.is_file():
        current_checkpoint_sha = _sha256_file(checkpoint)
        prior_checkpoint_sha = manifest.get("checkpoint_sha256")
        if (isinstance(prior_checkpoint_sha, str)
                and prior_checkpoint_sha != current_checkpoint_sha):
            raise RuntimeError(
                "checkpoint changed while refreshing the live teaching snapshot")
        manifest["checkpoint_sha256"] = current_checkpoint_sha
    manifest.update(_memory_manifest_fields(Path(snapshot)))
    _write_manifest(manifest_path, manifest)


def _serialise_terms(terms: object) -> object:
    """Turn runtime loss terms into a small JSON receipt without tensors."""
    if not isinstance(terms, dict):
        return None
    result: dict[str, Any] = {}
    for name, value in terms.items():
        if not isinstance(value, dict):
            continue
        item: dict[str, Any] = {}
        for key, raw in value.items():
            if hasattr(raw, "detach"):
                raw = float(raw.detach().cpu())
            elif isinstance(raw, (int, float)):
                raw = float(raw) if isinstance(raw, float) else int(raw)
            item[str(key)] = raw
        result[str(name)] = item
    return result


def _parameter_digest(parameters: list[tuple[str, Any]]) -> str:
    """Hash the opened coordinates without making a second model copy."""
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode("utf-8"))
        value = parameter.detach().cpu().contiguous()
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _checkpoint_sha256(path: Path) -> str:
    from brain3.checkpoint import checkpoint_sha256
    return checkpoint_sha256(path)


class _TeachingLease:
    """Fail-closed single writer lease for one canonical checkpoint lineage."""

    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = Path(checkpoint).resolve()
        self.path = self.checkpoint.with_name(self.checkpoint.name + ".teach.lock")
        self._held = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump({"schema": "brain3-teaching-lease/v1",
                           "checkpoint": str(self.checkpoint),
                           "pid": os.getpid(), "at": time.time()}, stream,
                          ensure_ascii=False, separators=(",", ":"))
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise RuntimeError(
                f"another local teaching writer owns {self.checkpoint}; refusing to continue") from exc
        self._held = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._held:
            self.path.unlink(missing_ok=True)
            self._held = False
        return False


def _canonical_teach_paths(root: Path, checkpoint: Path, snapshot: Path,
                           output: Path, memory: Path | None = None) -> None:
    """Online Teach has one public root and cannot fork its persistence paths."""
    root = Path(root).resolve()
    expected = {
        "checkpoint": (root / DEFAULT_CHECKPOINT).resolve(),
        "snapshot": (root / DEFAULT_SNAPSHOT).resolve(),
        "output": (root / DEFAULT_OUTPUT).resolve(),
    }
    actual = {"checkpoint": Path(checkpoint).resolve(),
              "snapshot": Path(snapshot).resolve(),
              "output": Path(output).resolve()}
    for name in expected:
        if actual[name] != expected[name]:
            raise ValueError(
                f"online Teach requires the canonical {name} path {expected[name]}; "
                f"got {actual[name]}")
    if memory is not None:
        expected_memory = (root / DEFAULT_MEMORY_STORE).resolve()
        if Path(memory).resolve() != expected_memory:
            raise ValueError(
                f"online Teach requires the canonical memory path {expected_memory}; "
                f"got {Path(memory).resolve()}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _single_writer_collect(function):
    """Hold the lease across one complete online lesson commit."""
    def wrapped(*args, **kwargs):
        trainer = kwargs.get("trainer")
        online_update = bool(kwargs.get("online_update")) or trainer is not None
        lock_needed = not bool(kwargs.get("dry_run"))
        if not lock_needed:
            return function(*args, **kwargs)
        root = Path(kwargs.get("root", ROOT)).resolve()
        checkpoint = Path(getattr(trainer, "checkpoint_path",
                                  root / DEFAULT_CHECKPOINT)).resolve()
        snapshot = Path(kwargs.get("snapshot_path") or
                        getattr(trainer, "snapshot_path",
                                root / DEFAULT_SNAPSHOT)).resolve()
        output = Path(kwargs.get("output_path") or
                      getattr(trainer, "output_path",
                              root / DEFAULT_OUTPUT)).resolve()
        memory = kwargs.get("memory_store_path")
        # A directly injected tiny trainer is intentionally allowed to use its
        # temporary root. The public --update path and from_root remain
        # canonical-only; this keeps contract tests isolated from the active
        # checkpoint without introducing a second production entry point.
        if online_update and (trainer is None or kwargs.get("root") is not None):
            _canonical_teach_paths(root, checkpoint, snapshot, output,
                                   Path(memory).resolve() if memory else None)
        with _TeachingLease(checkpoint):
            return function(*args, **kwargs)
    wrapped.__name__ = getattr(function, "__name__", "collect_experience")
    wrapped.__doc__ = getattr(function, "__doc__")
    return wrapped


def _single_writer_dialogue(function):
    """Lease the canonical checkpoint for every live dialogue write."""
    def wrapped(self, *args, **kwargs):
        with _TeachingLease(self.checkpoint_path):
            return function(self, *args, **kwargs)
    wrapped.__name__ = getattr(function, "__name__", "dialogue_turn")
    wrapped.__doc__ = getattr(function, "__doc__")
    return wrapped


class OnlineDialogueTrainer:
    """The hidden optimizer owner for ordinary continuous conversation.

    The runtime remains the one F and the one ThoughtState.  This object only
    supplies the missing persistence boundary around a teacher correction:
    merge the runtime's differentiable terms, run one backward/clip/step, and
    atomically write the same checkpoint that the formal trainer uses.  It does
    not generate an alternate answer, maintain a second memory store, or keep
    a second active model.
    """

    def __init__(self, *, runtime: Any, checkpoint_path: Path,
                 tokenizer_path: Path, snapshot_path: Path,
                 output_path: Path | None = None,
                 learning_rate: float = 2.0e-6,
                 clip_norm: float = 1.0,
                 device: str | None = None) -> None:
        from brain3.checkpoint import build_ckpt, save_ckpt
        from brain3.optim import DMLFriendlyAdamW

        self.runtime = runtime
        # The runtime owns the one persistent-memory binding. Keeping the
        # reference here only prevents an accidental close/replacement while
        # the trainer is alive; it is never a second memory path.
        self._memory_store = getattr(runtime, "store", None)
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.snapshot_path = Path(snapshot_path).resolve()
        self.output_path = (Path(output_path).resolve() if output_path is not None
                            else self.checkpoint_path.parent / "teaching_rows.jsonl")
        self.learning_rate = float(learning_rate)
        self.clip_norm = float(clip_norm)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.clip_norm) or self.clip_norm <= 0:
            raise ValueError("clip_norm must be finite and positive")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(self.tokenizer_path)
        self._checkpoint_sha_before = _checkpoint_sha256(self.checkpoint_path)
        runtime_identity = getattr(self.runtime, "checkpoint_sha256", None)
        if runtime_identity is not None and str(runtime_identity) != self._checkpoint_sha_before:
            raise ValueError(
                "runtime and online trainer refer to different checkpoint identities")
        self.runtime.checkpoint_sha256 = self._checkpoint_sha_before

        # Read the checkpoint once.  The mmap-backed object is released below
        # before the atomic writer replaces the active file on Windows.
        checkpoint = __import__("torch").load(
            self.checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        try:
            self._extra = copy.deepcopy(checkpoint.get("extra") or {})
            self._epoch = int(checkpoint.get("epoch", 0))
            self._shard = int(checkpoint.get("shard", 0))
            self._block_offset = int(checkpoint.get("block_offset", 0))
            self.global_step = int(checkpoint.get("global_step", 0))
            self.seen_tokens = int(checkpoint.get("seen_tokens", 0))
            self._config = copy.deepcopy(checkpoint["config"])
            self._training_state = copy.deepcopy(checkpoint.get("training_state"))
            online_receipt = dict(self._extra.get("online_learning") or {})
            self._online_receipt = online_receipt
            self._online_start_update = int(
                online_receipt.get("optimizer_start_update", self.global_step))
            inherited = None
            if isinstance(self._training_state, dict):
                inherited = self._training_state.get("inherited_weight_digest")
                if "optimizer_state_parameter_names" in self._training_state:
                    raise ValueError(
                        "local teaching only supports legacy/dialogue checkpoints; "
                        "a current unified-course checkpoint must be trained through "
                        "train_current.ps1")
            self._inherited_digest = inherited
        finally:
            # The object is intentionally kept until the optimizer has been
            # constructed: an earlier online checkpoint carries the Adam
            # moments for the opened coordinates and must restore them by the
            # canonical parameter names.
            pass

        torch = __import__("torch")
        if device is None or str(device).lower() == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            else:
                try:
                    import torch_directml
                    device = (torch_directml.device(0)
                              if torch_directml.device_count() > 0 else "cpu")
                except Exception:
                    device = "cpu"
        self.device = device
        self.runtime.to(self.device)
        self.runtime.train()

        # One optimizer, one parameter identity.  Frozen inherited coordinates
        # remain in the parameter group but have no gradient; this lets the
        # normal checkpoint loader preserve a single name/order contract while
        # keeping local memory bounded.
        self.opened_parameters: list[tuple[str, Any]] = []
        for name, parameter in self.runtime.core.named_parameters():
            opened = any(name == prefix or name.startswith(prefix)
                         for prefix in ONLINE_DYNAMIC_PARAMETER_PREFIXES)
            parameter.requires_grad_(opened)
            if opened:
                self.opened_parameters.append((name, parameter))
        if not self.opened_parameters:
            raise RuntimeError("online learning opened no Brain3 dynamic parameters")
        state_offload = (1 if str(self.device).startswith("privateuseone") else 0)
        self.optimizer = DMLFriendlyAdamW(
            self.runtime.core.parameters(), lr=self.learning_rate,
            weight_decay=0.01,
            state_offload_min_numel=state_offload,
            offload_chunk_numel=1024 * 1024)
        self._optimizer_restored = False
        if self._online_receipt.get("schema") == "brain3-online-learning/v1":
            from brain3.checkpoint import restore_optimizer_state

            restored = restore_optimizer_state(
                self.optimizer, self.runtime.core, checkpoint)
            self._optimizer_restored = bool(restored.get("restored"))
            # CPU fp32 load_state_dict can retain mmap-backed tensors. Clone the
            # small opened-coordinate moments so a later atomic checkpoint
            # replacement is not blocked by the old 18GB mapping on Windows.
            torch_module = __import__("torch")
            for moments in self.optimizer.state.values():
                for key, value in list(moments.items()):
                    if torch_module.is_tensor(value):
                        moments[key] = value.clone()
            self._validate_online_optimizer_state()
        if not isinstance(self._inherited_digest, str) or len(self._inherited_digest) != 64:
            from brain3.checkpoint import model_weights_digest

            self._inherited_digest = model_weights_digest(self.runtime.core)
        del checkpoint
        gc.collect()
        self._save_ckpt = save_ckpt
        self._build_ckpt = build_ckpt
        self.last_update: dict[str, Any] | None = None
        self.last_dialogue_row: dict[str, Any] | None = None
        # A normal live turn keeps one short autograd span open so the next
        # explicit correction can credit the question and the attempted
        # answer.  A snapshot stores values, not an autograd graph, so a
        # trainer opened from disk starts with no pending credit span.
        self._credit_span_open = False
        # Token IDs counted at Brain3Runtime._advance_tokens during the live
        # question→attempt span. This is process-local for the same reason as
        # its autograd graph: a snapshot cannot restore either one.
        self._credit_span_f_tokens = 0
        # Once an optimizer step has changed the in-memory body but its
        # canonical checkpoint cannot be committed, this trainer instance is
        # unusable. A later call must reload from the durable lineage instead
        # of clearing a marker and silently carrying the failed step forward.
        self._poisoned = False
        self._poison_reason = ""
        self._pending_recovery: dict[str, Any] | None = None

    def _validate_online_optimizer_state(self) -> None:
        """Require complete Adam state for every opened dynamic coordinate."""
        missing = []
        for name, parameter in self.opened_parameters:
            state = self.optimizer.state.get(parameter)
            if not isinstance(state, dict):
                missing.append(f"{name}:state")
                continue
            for key in ("step", "exp_avg", "exp_avg_sq"):
                value = state.get(key)
                if value is None:
                    missing.append(f"{name}:{key}")
                elif key == "step" and (
                        (hasattr(value, "item") and int(value.item()) < 0)
                        or (not hasattr(value, "item") and (
                            type(value) is not int or value < 0))):
                    missing.append(f"{name}:step:value")
                elif key != "step" and (not hasattr(value, "shape")
                                           or tuple(value.shape) != tuple(parameter.shape)):
                    missing.append(f"{name}:{key}:shape")
        if missing:
            raise RuntimeError(
                "online checkpoint Adam state is incomplete or mismatched: "
                + ", ".join(missing[:8]))

    def _materialize_opened_optimizer_state(self) -> None:
        """Persist zero-age Adam state even for an opened coordinate with no grad."""
        torch_module = __import__("torch")
        for _name, parameter in self.opened_parameters:
            state = self.optimizer.state.setdefault(parameter, {})
            state.setdefault("step", 0)
            state.setdefault("exp_avg", torch_module.zeros_like(
                parameter, device=self.optimizer.state_device(parameter)
                if hasattr(self.optimizer, "state_device") else parameter.device))
            state.setdefault("exp_avg_sq", torch_module.zeros_like(
                parameter, device=self.optimizer.state_device(parameter)
                if hasattr(self.optimizer, "state_device") else parameter.device))

    @classmethod
    def from_root(cls, root: Path, *, checkpoint_path: Path | None = None,
                  snapshot_path: Path | None = None,
                  output_path: Path | None = None,
                  memory_store_path: Path | None = None,
                  memory_partition: str = DEFAULT_MEMORY_PARTITION,
                  lesson_inputs: dict[str, Any] | None = None,
                  learning_rate: float = 2.0e-6,
                  clip_norm: float = 1.0,
                  device: str | None = None) -> "OnlineDialogueTrainer":
        """Open the one live dialogue loop and restore its state if present."""
        from brain3.continuous import Brain3Runtime
        from brain3.persistent_memory import PersistentMemoryStore

        root = Path(root).resolve()
        checkpoint = Path(checkpoint_path or root / DEFAULT_CHECKPOINT)
        snapshot = Path(snapshot_path or root / DEFAULT_SNAPSHOT)
        output = Path(output_path or root / DEFAULT_OUTPUT)
        memory_path = Path(memory_store_path or root / DEFAULT_MEMORY_STORE)
        _canonical_teach_paths(root, checkpoint, snapshot, output, memory_path)
        runtime = Brain3Runtime.from_current(root, record_awareness=False)
        trainer = cls(runtime=runtime, checkpoint_path=checkpoint,
                      tokenizer_path=root / "tools" / "tokenizer_128k.json",
                      snapshot_path=snapshot, output_path=output,
                      learning_rate=learning_rate, clip_norm=clip_norm,
                      device=device)
        if not memory_path.is_file():
            raise FileNotFoundError(
                f"the one persistent-memory store is missing: {memory_path}; "
                "restore the store or pass --memory-store explicitly")
        store = PersistentMemoryStore(memory_path, create=False)
        reference = dict(trainer._extra.get("persistent_memory") or {})
        if reference.get("store_uuid") != store.store_uuid:
            store.close()
            raise ValueError(
                "checkpoint persistent-memory UUID does not match the bound store")
        if type(reference.get("latest_version")) is not int:
            store.close()
            raise ValueError("checkpoint persistent-memory version is invalid")
        pending = trainer._pending_path
        marker = _read_pending_marker(pending)
        recovery = None
        if marker is not None:
            checkpoint_sha = _sha256_file(checkpoint)
            if checkpoint_sha != marker["checkpoint_sha256_before"]:
                _ensure_previous_transaction_settled(
                    output, snapshot, checkpoint=checkpoint, memory_store=store)
                _settle_online_pending(
                    pending, checkpoint, snapshot=snapshot, output=output,
                    memory_store=store)
                store.close()
                raise RuntimeError(
                    "the pending lesson is already committed; refusing to teach it twice")
            if lesson_inputs is None:
                store.close()
                raise RuntimeError(
                    "the pending lesson must be resumed with its original input")
            recovery = _prepare_pending_recovery(
                pending, checkpoint, snapshot, output, store,
                lesson_inputs=lesson_inputs, partition=memory_partition,
                checkpoint_memory=reference)
            if recovery is None:
                store.close()
                raise RuntimeError("pending lesson recovery could not be established")
        elif int(reference["latest_version"]) != int(store.latest_version):
            store.close()
            raise ValueError(
                "checkpoint persistent-memory version differs from the bound store")
        trainer._memory_store = store
        if recovery is None:
            _ensure_previous_transaction_settled(
                output, snapshot, checkpoint=checkpoint, memory_store=store)
            _settle_online_pending(
                pending, checkpoint, snapshot=snapshot, output=output,
                memory_store=store)
        trainer._pending_recovery = recovery

        # A pre-Memory local snapshot can still be recovered exactly once: the
        # values and event timeline are restored first, then this same runtime
        # binds the one store and republishes the snapshot/manifest with its
        # UUID and version. A snapshot that already carries a binding must bind
        # before restore so the runtime can validate the identity atomically.
        if snapshot.is_file():
            snapshot_memory = _snapshot_memory(snapshot)
            snapshot_bound = any(
                snapshot_memory.get(name) is not None
                for name in ("store_path", "store_uuid", "latest_version"))
            if snapshot_bound:
                runtime.bind_memory(store, partition=memory_partition)
                runtime.restore(
                    snapshot,
                    allow_memory_advance=bool(
                        recovery and recovery.get("memory_advanced")))
                if recovery and recovery.get("memory_advanced"):
                    from brain3.dialogue_memory_training import dialogue_memory_view

                    runtime.view = dialogue_memory_view(
                        store, memory_partition,
                        as_of_version=int(recovery["memory_version_before"]))
            else:
                runtime.restore(snapshot)
                runtime.bind_memory(store, partition=memory_partition)
                trainer._save_live_snapshot()
        else:
            runtime.bind_memory(store, partition=memory_partition)
        trainer._ensure_dialogue_ready()
        trainer._credit_span_open = False
        return trainer

    @property
    def _pending_path(self) -> Path:
        return Path(str(self.snapshot_path) + ".online_pending")

    def _ensure_dialogue_ready(self) -> None:
        """Refuse to use a live body while an earlier update is unresolved."""
        if self._poisoned:
            raise RuntimeError(
                "this local teaching trainer is poisoned after a failed checkpoint "
                "commit; reload it from the canonical checkpoint before continuing")
        if self._pending_recovery is None:
            _ensure_previous_transaction_settled(
                self.output_path, self.snapshot_path, checkpoint=self.checkpoint_path,
                memory_store=self.runtime.store)
            _settle_online_pending(
                self._pending_path, self.checkpoint_path, snapshot=self.snapshot_path,
                output=self.output_path, memory_store=self.runtime.store)

    def _save_live_snapshot(self) -> None:
        _save_runtime_snapshot(self.runtime, self.snapshot_path)
        _refresh_snapshot_manifest(self.output_path, self.snapshot_path)

    def _last_completed_turn(self) -> dict[str, str] | None:
        """Return the immediately preceding user→assistant pair on this timeline."""
        log = list(getattr(self.runtime, "_observation_log", ()))
        if len(log) < 2:
            return None
        question, attempt = log[-2], log[-1]
        if (question.get("source") != "user_assertion"
                or attempt.get("source") != "endogenous"):
            return None
        question_text = str(question.get("text") or "")
        attempt_text = str(attempt.get("text") or "")
        question_id = str(question.get("event_id") or "")
        attempt_id = str(attempt.get("event_id") or "")
        if not question_id or not attempt_id or not question_text.strip():
            return None
        session = str(getattr(self.runtime, "_last_session", "live") or "live")
        return {
            "question": question_text,
            "attempt": attempt_text,
            "question_event_id": question_id,
            "attempt_event_id": attempt_id,
            "session_id": session,
        }

    @_single_writer_dialogue
    def dialogue_turn(self, user_text: str, *, session_id: str = "live",
                      observed_time: str = "", temperature: float = 0.0,
                      generator: Any = None, max_new_tokens: int | None = None,
                      teacher_target: str | None = None,
                      fact_annotations: object = None) -> Any:
        """Run ordinary conversation and learn from an explicit later correction.

        A normal call is exactly ``Brain3Runtime.say_turn`` and performs no
        optimizer step.  When the human supplies ``teacher_target`` on the
        following correction message, that correction is observed on the same
        timeline, the same F produces the teacher-forced target, and this one
        optimizer owner performs exactly one update.  No text classifier tries
        to guess whether a message is a correction.
        """
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be nonempty")
        if teacher_target is not None and (
                not isinstance(teacher_target, str) or not teacher_target.strip()):
            raise ValueError("teacher_target must be nonempty when supplied")
        self._ensure_dialogue_ready()
        if teacher_target is None:
            # A correction is only allowed to credit the immediately previous
            # live turn. Starting another ordinary turn closes the old graph
            # before the new question enters the same F.
            self.runtime.detach_timeline()
            from brain3.reasoning_training import _count_runtime_f_tokens

            with _count_runtime_f_tokens(self.runtime) as token_counter:
                result = self.runtime.say_turn(
                    user_text, session_id=session_id, observed_time=observed_time,
                    temperature=temperature, generator=generator,
                    max_new_tokens=max_new_tokens, retain_credit=True,
                    remember_fact=False)
            self._credit_span_f_tokens = int(token_counter["tokens"])
            self._credit_span_open = True
            self._save_live_snapshot()
            return result

        import torch

        previous = self._last_completed_turn()
        if previous is None:
            raise RuntimeError(
                "a correction must immediately follow a completed user→assistant turn "
                "on the same continuous dialogue")
        if not self._credit_span_open or self.runtime.thought is None or not any(
                isinstance(value, torch.Tensor) and value.requires_grad
                and value.grad_fn is not None
                for value in (
                    self.runtime.thought.state,
                    self.runtime.thought.content,
                    self.runtime.thought.query,
                    self.runtime.thought.history_mean)):
            raise RuntimeError(
                "direct correction credit is unavailable after a snapshot/restart; "
                "keep the same live dialogue process for an immediate correction")
        if session_id != previous["session_id"]:
            raise ValueError(
                "a correction must use the session of the completed user→assistant turn")
        experience_id = uuid4().hex
        event_ids = {
            "question": previous["question_event_id"],
            "attempt": previous["attempt_event_id"],
            "feedback": f"chat_{experience_id}:feedback",
            "target": f"chat_{experience_id}:target",
        }
        annotations = _validate_fact_annotations(user_text, fact_annotations)
        before_sha = getattr(self.runtime, "checkpoint_sha256", None)
        if not isinstance(before_sha, str) or len(before_sha) != 64:
            before_sha = _sha256_file(self.checkpoint_path)
        memory_store = self.runtime.store
        memory_uuid_before = (None if memory_store is None
                              else str(memory_store.store_uuid))
        memory_version_before = (None if memory_store is None
                                  else int(memory_store.latest_version))
        self._pending_before_sha = before_sha
        _write_json_atomic(self._pending_path, {
            "schema": "brain3-online-update-pending/v1",
            "experience_id": experience_id,
            "checkpoint": str(self.checkpoint_path.resolve()),
            "checkpoint_sha256_before": before_sha,
            "snapshot": str(self.snapshot_path.resolve()),
            "output": str(self.output_path.resolve()),
            "memory_store_uuid_before": memory_uuid_before,
            "memory_version_before": memory_version_before,
            "at": time.time(),
        })
        # The correction is a normal user event.  It is the explicit target
        # metadata, rather than a heuristic sentence router, that authorises a
        # parameter update.
        from brain3.reasoning_training import _count_runtime_f_tokens

        with _count_runtime_f_tokens(self.runtime) as token_counter:
            with torch.enable_grad():
                self.runtime.observe_event(
                    "user", user_text, session_id=session_id,
                    observed_time=observed_time, event_id=event_ids["feedback"],
                    fact_annotations=annotations, remember_fact=True)
                result = self.runtime.learn_response(
                    teacher_target, session_id=session_id, observed_time=observed_time,
                    event_id=event_ids["target"])
        loss = None if result.loss is None else float(result.loss.detach().cpu())
        if loss is not None and not math.isfinite(loss):
            raise RuntimeError("teaching loss is non-finite")
        update = self.update_from_result(
            result,
            f_token_count=(self._credit_span_f_tokens
                           + int(token_counter["tokens"])),
            loss_value=loss)
        self.runtime.detach_timeline()
        self._credit_span_open = False
        self._credit_span_f_tokens = 0
        teaching = {
            "schema": "brain3-continuous-dialogue/v1",
            "conversation_path": "ordinary_dialogue_correction",
            "credit_assignment": {
                "mode": "connected_live_span",
                "start_event_id": previous["question_event_id"],
                "attempt_event_id": previous["attempt_event_id"],
                "feedback_event_id": event_ids["feedback"],
                "target_event_id": event_ids["target"],
                "event_count": 4,
            },
            "runtime_event_count": int(self.runtime.event_tick),
            "loss": loss,
            "target_terms": _serialise_terms(result.terms),
            "memory_store_uuid": (None if self.runtime.store is None
                                   else str(self.runtime.store.store_uuid)),
            "memory_version": (None if self.runtime.store is None
                                else int(self.runtime.store.latest_version)),
            "recalled_evidence_ids": list(result.recalled or ()),
            "parameter_update": True,
            "checkpoint_written": True,
            "online_update": update,
        }
        row = build_teaching_row(
            experience_id=experience_id,
            user_id=str(getattr(self.runtime, "user_id", "live")),
            session_id=session_id,
            observed_time=observed_time,
            question=previous["question"], attempt=previous["attempt"],
            feedback=user_text, target=teacher_target,
            event_ids=event_ids, fact_annotations=annotations,
            teaching=teaching)
        _append_jsonl(self.output_path, row)
        # The new row is not committed until its matching snapshot and the
        # replacement manifest are both durable. Do not refresh the old
        # manifest here: its row count still describes the previous commit.
        _save_runtime_snapshot(self.runtime, self.snapshot_path)
        row_count, last_id, last_hash = _row_summary(self.output_path)
        expected_hash = _sha256_bytes(_row_bytes(row))
        if (row_count < 1 or last_id != experience_id or last_hash != expected_hash):
            raise RuntimeError(
                "continuous dialogue row append did not produce the expected final row; "
                "refusing to commit")
        _write_manifest(_manifest_path(self.output_path), {
            "schema": RECEIPT_SCHEMA,
            "checkpoint_path": str(self.checkpoint_path.resolve()),
            "checkpoint_sha256": _checkpoint_sha256(self.checkpoint_path),
            "output_path": str(self.output_path.resolve()),
            "snapshot_path": str(self.snapshot_path.resolve()),
            "row_count": row_count,
            "last_experience_id": last_id,
            "last_row_sha256": last_hash,
            "snapshot_sha256": _sha256_file(self.snapshot_path),
            **_memory_manifest_fields(self.snapshot_path),
        })
        self._pending_path.unlink(missing_ok=True)
        self.last_dialogue_row = row
        return result

    def update_from_result(self, result: Any, *, f_token_count: int,
                           loss_value: float | None) -> dict[str, Any]:
        """Apply exactly one correction update and persist the new live F."""
        from brain3.checkpoint import build_training_state, model_weights_digest
        from brain3.reasoning_training import _clip_and_step, _merge_objective_terms

        if type(f_token_count) is not int or f_token_count <= 0:
            raise ValueError("an online lesson must count its actual F token IDs")
        objective = _merge_objective_terms(result.terms)
        if objective is None or not objective.requires_grad:
            raise RuntimeError("teacher correction produced no differentiable objective")
        objective_value = float(objective.detach().cpu())
        if not math.isfinite(objective_value):
            raise RuntimeError("teacher correction objective is non-finite")
        self.optimizer.zero_grad(set_to_none=True)
        objective.backward()
        before = _parameter_digest(self.opened_parameters)
        update = _clip_and_step(self.runtime.core, self.optimizer,
                                clip_norm=self.clip_norm)
        if not update.get("applied"):
            raise RuntimeError(f"teacher correction update was not applied: {update}")
        after = _parameter_digest(self.opened_parameters)
        if before == after:
            raise RuntimeError("optimizer step completed but opened F parameters did not change")
        self._materialize_opened_optimizer_state()
        self.global_step += 1
        self.seen_tokens += f_token_count

        extra = copy.deepcopy(self._extra)
        online = dict(extra.get("online_learning") or {})
        online.update({
            "schema": "brain3-online-learning/v1",
            "updates": int(self.global_step),
            "last_objective": objective_value,
            "last_dialogue_loss": loss_value,
            "token_count": f_token_count,
            "token_count_basis": "runtime_advance_tokens",
            "device": str(self.device),
            "optimizer": "DMLFriendlyAdamW",
            "recovery_mode": "fresh_optimizer_dynamic_coordinates",
            "optimizer_start_update": int(self._online_start_update),
            "opened_parameter_prefixes": list(ONLINE_DYNAMIC_PARAMETER_PREFIXES),
            "opened_parameter_count": len(self.opened_parameters),
            "opened_parameter_digest_before": before,
            "opened_parameter_digest_after": after,
        })
        extra["online_learning"] = online
        memory_store = getattr(self.runtime, "store", None)
        previous = self._training_state if isinstance(self._training_state, dict) else {}
        previous_memory = previous.get("memory") or {}
        if memory_store is not None:
            from brain3.persistent_memory import SCHEMA as MEMORY_SCHEMA

            memory_identity = str(memory_store.store_uuid)
            memory_version = int(memory_store.latest_version)
            extra["persistent_memory"] = {
                "schema": MEMORY_SCHEMA,
                "store_uuid": memory_identity,
                "latest_version": memory_version,
                "transaction_id": None,
            }
            online.update({
                "memory_store_uuid": memory_identity,
                "memory_version": memory_version,
            })
            extra["online_learning"] = online
        else:
            memory_identity = previous_memory.get("identity")
            memory_version = previous_memory.get("version")
        inherited_digest = self._inherited_digest
        if not isinstance(inherited_digest, str) or len(inherited_digest) != 64:
            inherited_digest = model_weights_digest(self.runtime.core)
            self._inherited_digest = inherited_digest
        # Keep every field that describes where this lineage came from
        # (course cursors, row order, credit boundary, memory identity, RNG).
        # The online receipt separately records the dynamic-coordinate Adam
        # moments, so the formal course will not misinterpret them as an exact
        # resume of its own optimizer.
        training_state = build_training_state(
            model=self.runtime.core,
            global_update=self.global_step,
            tokenizer_tokens=self.seen_tokens,
            memory_cursor=int(previous.get("memory_cursor", 0)),
            data_cursor=int(previous.get("data_cursor", 0)),
            row_order=previous.get("row_order"),
            credit_spans=previous.get("credit_spans"),
            live_state=None,
            memory_identity=memory_identity,
            memory_version=memory_version,
            recovery_mode="fresh_optimizer",
            inherited_weight_digest=inherited_digest,
            optimizer_start_update=self._online_start_update)
        if isinstance(previous.get("rng"), dict):
            training_state["rng"] = copy.deepcopy(previous["rng"])
        if isinstance(previous.get("resume_boundary"), dict):
            training_state["resume_boundary"] = copy.deepcopy(previous["resume_boundary"])
        self._training_state = training_state
        try:
            state = self._build_ckpt(
                self.runtime.core, self.optimizer, config=self._config,
                global_step=self.global_step, seen_tokens=self.seen_tokens,
                epoch=self._epoch, shard=self._shard,
                block_offset=self._block_offset,
                tokenizer_path=str(self.tokenizer_path), extra=extra,
                copy_tensors=False, training_state=training_state)
            # The same atomic checkpoint writer used by the formal course. The
            # temporary file is verified before replacing the one active version.
            started = time.perf_counter()
            expected_sha = getattr(self, "_pending_before_sha", None)
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                expected_sha = self._checkpoint_sha_before
            self._save_ckpt(state, str(self.checkpoint_path), stream_tensors=True,
                            expected_sha256=expected_sha)
        except Exception as exc:
            self._poisoned = True
            self._poison_reason = str(exc)
            raise RuntimeError(
                "online checkpoint commit failed; this trainer is poisoned and "
                "must be reloaded from the canonical checkpoint") from exc
        checkpoint_sha = _checkpoint_sha256(self.checkpoint_path)
        self.runtime.checkpoint_sha256 = checkpoint_sha
        self._checkpoint_sha_before = checkpoint_sha
        update = {
            **update,
            "global_step": int(self.global_step),
            "seen_tokens": int(self.seen_tokens),
            "token_count": f_token_count,
            "token_count_basis": "runtime_advance_tokens",
            "objective": objective_value,
            "parameter_digest_before": before,
            "parameter_digest_after": after,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "snapshot_path": str(self.snapshot_path),
            "save_seconds": time.perf_counter() - started,
        }
        self._extra = extra
        self.last_update = update
        return update


@_single_writer_collect
def collect_experience(*, question: str, attempt: str | None, feedback: str,
                       target: str, root: Path = ROOT,
                       user_id: str = "local_teacher",
                       session_id: str = "local_teaching",
                       observed_time: str = "",
                       fact_annotations: object = None,
                       output_path: Path | None = None,
                       snapshot_path: Path | None = None,
                       runtime: Any = None,
                       trainer: Any = None,
                       online_update: bool = False,
                       memory_store_path: Path | None = None,
                       device: str | None = None,
                       learning_rate: float = 2.0e-6,
                       clip_norm: float = 1.0,
                       dry_run: bool = False) -> dict[str, Any]:
    """Collect one lesson and return the exact row that was (or would be) saved.

    ``runtime`` and ``trainer`` are injectable for tiny tests. The normal CLI
    loads the current Brain3 runtime only when ``dry_run`` is false.  With
    ``online_update=True`` the same runtime performs exactly one teacher-forced
    backward/clip/step and atomically replaces the single active checkpoint;
    without it this remains a pure experience collector.
    """
    if dry_run and (trainer is not None or online_update):
        raise ValueError("dry run cannot execute or claim an online update")
    question = _nonempty(question, "question")
    feedback = _nonempty(feedback, "feedback")
    if attempt is not None:
        attempt = _text(attempt, "attempt")
    provided_attempt = attempt
    target = _nonempty(target, "target")
    user_id = _nonempty(user_id, "user_id")
    session_id = _nonempty(session_id, "session_id")
    observed_time = _text(observed_time, "observed_time")
    annotations = _validate_fact_annotations(feedback, fact_annotations)
    # An injected tiny trainer owns its temporary persistence lineage. When
    # callers omit these optional paths, use that trainer's targets so the
    # lease and the commit protect the same files the body writes.
    output = Path(output_path) if output_path is not None else Path(
        getattr(trainer, "output_path", Path(root) / DEFAULT_OUTPUT))
    snapshot = Path(snapshot_path) if snapshot_path is not None else Path(
        getattr(trainer, "snapshot_path", Path(root) / DEFAULT_SNAPSHOT))
    pending = Path(str(snapshot) + ".online_pending")
    lesson_inputs = {
        "question": question,
        "feedback": feedback,
        "target": target,
        "provided_attempt": provided_attempt,
        "user_id": user_id,
        "session_id": session_id,
        "observed_time": observed_time,
        "fact_annotations": annotations,
    }
    pending_preview = (_read_pending_marker(pending)
                       if pending.is_file() and (online_update or trainer is not None)
                       else None)
    experience_id = (str(pending_preview["experience_id"])
                     if pending_preview is not None else uuid4().hex)
    event_ids = _ids(experience_id)
    if pending_preview is not None:
        saved_ids = pending_preview.get("event_ids")
        if saved_ids is not None:
            if not isinstance(saved_ids, dict) or any(
                    saved_ids.get(name) != event_ids[name]
                    for name in ("question", "feedback", "target")):
                raise RuntimeError("pending lesson event identities do not match its experience")
            if isinstance(saved_ids.get("attempt"), str):
                event_ids["attempt"] = saved_ids["attempt"]
    base_teaching: dict[str, Any] = {
        "schema": SCHEMA,
        "experience_id": experience_id,
        "question_event_id": event_ids["question"],
        "attempt_event_id": event_ids["attempt"],
        "feedback_event_id": event_ids["feedback"],
        "target_event_id": event_ids["target"],
        "parameter_update": False,
        "checkpoint_written": False,
    }

    if dry_run:
        if attempt is None:
            attempt = ""
        row = build_teaching_row(
            experience_id=experience_id, user_id=user_id,
            session_id=session_id, observed_time=observed_time,
            question=question, attempt=attempt, feedback=feedback, target=target,
            event_ids=event_ids, fact_annotations=annotations,
            teaching={**base_teaching, "dry_run": True,
                      "output_path": str(output),
                      "runtime_snapshot_path": str(snapshot)},
        )
        return row

    from brain3.continuous import Brain3Runtime
    if trainer is not None and runtime is None:
        runtime = trainer.runtime
    if runtime is None and online_update:
        # from_root owns the canonical recovery order: open and validate the
        # one PersistentMemory before inspecting a pending marker that may be
        # bound to its UUID/version. A pre-bind settle would reject a valid
        # marker or clear one without checking the store identity.
        trainer = OnlineDialogueTrainer.from_root(
            Path(root), checkpoint_path=Path(root) / DEFAULT_CHECKPOINT,
            snapshot_path=snapshot, output_path=output,
            memory_store_path=memory_store_path,
            lesson_inputs=lesson_inputs,
            learning_rate=learning_rate, clip_norm=clip_norm, device=device)
        runtime = trainer.runtime
    elif runtime is None:
        runtime = Brain3Runtime.from_current(Path(root), record_awareness=False)
    if trainer is not None and getattr(trainer, "runtime", None) is not runtime:
        raise ValueError("online trainer must own the same runtime as the lesson")
    if trainer is not None and getattr(trainer, "_poisoned", False):
        raise RuntimeError(
            "this local teaching trainer is poisoned after a failed checkpoint "
            "commit; reload it from the canonical checkpoint before continuing")
    if trainer is None and online_update:
        checkpoint = Path(root) / DEFAULT_CHECKPOINT
        tokenizer = Path(root) / "tools" / "tokenizer_128k.json"
        trainer = OnlineDialogueTrainer(
            runtime=runtime, checkpoint_path=checkpoint,
            tokenizer_path=tokenizer, snapshot_path=snapshot,
            learning_rate=learning_rate, clip_norm=clip_norm, device=device)
    # Validate the committed row/snapshot pair after the runtime/trainer has
    # been constructed. In the canonical --update path from_root already does
    # the same checks with the bound Memory store; repeating them is idempotent
    # and also covers injected tiny trainers and pure collection.
    bound_store = getattr(getattr(trainer, "runtime", None), "store", None)
    checkpoint_path = Path(getattr(trainer, "checkpoint_path",
                                    Path(root) / DEFAULT_CHECKPOINT))
    pending_recovery = getattr(trainer, "_pending_recovery", None)
    if pending_recovery is None:
        _ensure_previous_transaction_settled(output, snapshot, checkpoint=checkpoint_path,
                                             memory_store=bound_store)
        _settle_online_pending(pending, checkpoint_path, snapshot=snapshot,
                               output=output, memory_store=bound_store)
    pending.parent.mkdir(parents=True, exist_ok=True)
    # Device placement must happen before restoring a snapshot: nn.Module.to()
    # does not move the ordinary ThoughtState tensors. The trainer owns that
    # placement; restore now creates them directly on the core device.
    if snapshot is not None and snapshot.is_file() and runtime.thought is None:
        runtime.restore(
            snapshot,
            allow_memory_advance=bool(
                pending_recovery and pending_recovery.get("memory_advanced")))
    if trainer is not None:
        online_update = True

    # Observations are experiences, not the supervised target.  A pure
    # collector keeps their activations out of the teacher loss.  An explicit
    # online update keeps this one lesson's graph connected from question to
    # target, so the same F receives direct credit for the original answer
    # path before the optimizer step.
    import torch
    attempt_origin = "provided_transcript" if attempt is not None else "brain3_generated"
    if pending_recovery is not None:
        saved_attempt = pending_recovery.get("attempt")
        if provided_attempt is None and isinstance(saved_attempt, str):
            attempt = saved_attempt
            saved_ids = pending_recovery.get("event_ids") or {}
            if isinstance(saved_ids.get("attempt"), str):
                event_ids["attempt"] = saved_ids["attempt"]
            original_origin = str(
                pending_recovery.get("attempt_origin") or "brain3_generated")
            # The field describes where the attempt came from, not how many
            # times the same pending lesson was recovered.  Flatten legacy
            # retry suffixes so a resumed lesson keeps one stable origin.
            if original_origin.startswith("provided_transcript"):
                attempt_origin = "provided_transcript"
            elif original_origin.startswith("brain3_generated"):
                attempt_origin = "brain3_generated"
            else:
                attempt_origin = "brain3_generated"
        elif attempt is None:
            attempt_origin = "brain3_regenerated_after_interruption"
        else:
            attempt_origin = "provided_transcript"

    retain_credit = trainer is not None
    if retain_credit:
        before_sha = getattr(runtime, "checkpoint_sha256", None)
        if not isinstance(before_sha, str) or len(before_sha) != 64:
            before_sha = _sha256_file(checkpoint_path)
        memory_store = runtime.store
        trainer._pending_before_sha = before_sha
        if pending_recovery is None:
            pending_payload = {
                "schema": "brain3-online-update-pending/v1",
                "experience_id": experience_id,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256_before": before_sha,
                "snapshot": str(snapshot.resolve()),
                "output": str(output.resolve()),
                "memory_store_uuid_before": (
                    None if memory_store is None else str(memory_store.store_uuid)),
                "memory_version_before": (
                    None if memory_store is None else int(memory_store.latest_version)),
                "memory_partition_before": getattr(runtime, "partition", None),
                "lesson_inputs": lesson_inputs,
                "lesson_inputs_sha256": _lesson_input_digest(lesson_inputs),
                "event_ids": dict(event_ids),
                "feedback_event_id": event_ids["feedback"],
                "attempt": attempt,
                "attempt_origin": attempt_origin if attempt is not None else None,
                "at": time.time(),
            }
            _write_json_atomic(pending, pending_payload)
        else:
            pending_payload = dict(pending_recovery)
            pending_payload["event_ids"] = dict(event_ids)
            pending_payload["attempt"] = attempt
            pending_payload["attempt_origin"] = attempt_origin
            _write_json_atomic(pending, pending_payload)
    if retain_credit:
        # The lesson starts a fresh bounded credit span while preserving the
        # live values and history already carried by the runtime.
        runtime.detach_timeline()
    if trainer is not None:
        from brain3.reasoning_training import _count_runtime_f_tokens

        token_counter_context = _count_runtime_f_tokens(runtime)
    else:
        token_counter_context = nullcontext({"tokens": 0})
    grad_context = torch.enable_grad() if retain_credit else torch.no_grad()
    with token_counter_context as token_counter:
        with grad_context:
            runtime.observe_event(
                "user", question, session_id=session_id,
                observed_time=observed_time, event_id=event_ids["question"],
                remember_fact=False)
            if attempt is None:
                # Speak from the just-observed live state through the one public
                # token path. A supplied attempt is observed through that same F.
                generated_text = ""
                generated_event_id = None
                for _ in range(48):
                    step = runtime.say_next(
                        session_id=session_id, observed_time=observed_time,
                        retain_credit=retain_credit)
                    if step.stopped:
                        generated_event_id = step.event_id
                        break
                    generated_event_id = step.event_id
                    generated_text = step.text
                attempt = generated_text
                runtime.finish_speech()
                if not generated_event_id:
                    raise RuntimeError("Brain3 did not produce an assistant event identity")
                event_ids["attempt"] = generated_event_id
            else:
                runtime.observe_assistant(
                    attempt, session_id=session_id, observed_time=observed_time,
                    event_id=event_ids["attempt"])
            if retain_credit:
                pending_payload = _read_pending_marker(pending)
                if pending_payload is None:
                    raise RuntimeError("online lesson lost its pending marker")
                pending_payload["attempt"] = attempt
                pending_payload["attempt_origin"] = attempt_origin
                pending_payload["event_ids"] = dict(event_ids)
                pending_payload["phase"] = "attempt_observed"
                _write_json_atomic(pending, pending_payload)
            memory_already_committed = bool(
                pending_recovery and pending_recovery.get("memory_advanced"))
            runtime.observe_event(
                "user", feedback, session_id=session_id,
                observed_time=observed_time, event_id=event_ids["feedback"],
                fact_annotations=annotations,
                remember_fact=retain_credit and not memory_already_committed)
            if memory_already_committed and runtime.store is not None:
                runtime._refresh_memory_after_observation()
            if retain_credit:
                memory_store = runtime.store
                pending_payload = _read_pending_marker(pending)
                if pending_payload is None:
                    raise RuntimeError("online lesson lost its pending marker")
                pending_payload["phase"] = "feedback_observed"
                pending_payload["memory_version_after"] = (
                    None if memory_store is None else int(memory_store.latest_version))
                _write_json_atomic(pending, pending_payload)
        result = runtime.learn_response(
            target, session_id=session_id, observed_time=observed_time,
            event_id=event_ids["target"])
        loss = None if result.loss is None else float(result.loss.detach().cpu())
        if loss is not None and not math.isfinite(loss):
            raise RuntimeError("teaching loss is non-finite")
        update_receipt: dict[str, Any] | None = None
        if trainer is not None:
            update_receipt = trainer.update_from_result(
                result, f_token_count=int(token_counter["tokens"]),
                loss_value=loss)
    # Detach the live graph after the one allowed update so a long interactive
    # collection cannot retain every teacher activation.
    runtime.detach_timeline()
    teaching = {
        **base_teaching,
        "dry_run": False,
        "attempt_event_id": event_ids["attempt"],
        "attempt_origin": attempt_origin,
        "runtime_event_count": int(runtime.event_tick),
        "memory_store_uuid": (None if runtime.store is None
                               else str(runtime.store.store_uuid)),
        "memory_version": (None if runtime.store is None
                            else int(runtime.store.latest_version)),
        "recalled_evidence_ids": list(result.recalled or ()),
        "credit_assignment": {
            "mode": ("connected_lesson_span" if update_receipt is not None
                      else "collector_only"),
            "start_event_id": event_ids["question"],
            "attempt_event_id": event_ids["attempt"],
            "feedback_event_id": event_ids["feedback"],
            "target_event_id": event_ids["target"],
            "event_count": 4,
        },
        "loss": loss,
        "target_terms": _serialise_terms(result.terms),
        "parameter_update": bool(update_receipt is not None),
        "checkpoint_written": bool(update_receipt is not None),
        "online_update": update_receipt,
    }
    row = build_teaching_row(
        experience_id=experience_id, user_id=user_id,
        session_id=session_id, observed_time=observed_time,
        question=question, attempt=attempt, feedback=feedback, target=target,
        event_ids=event_ids, fact_annotations=annotations, teaching=teaching,
    )
    _append_jsonl(output, row)
    # The manifest is deliberately last: row append and snapshot replace must
    # both finish before this commit marker can claim completeness.
    _save_runtime_snapshot(runtime, snapshot)
    row_count, last_id, last_hash = _row_summary(output)
    expected_hash = _sha256_bytes(_row_bytes(row))
    if (row_count < 1 or last_id != experience_id or last_hash != expected_hash):
        raise RuntimeError(
            "teaching JSONL append did not produce the expected final row; refusing to commit")
    _write_manifest(_manifest_path(output), {
        "schema": RECEIPT_SCHEMA,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _checkpoint_sha256(checkpoint_path),
        "output_path": str(output.resolve()),
        "snapshot_path": str(snapshot.resolve()),
        "row_count": row_count,
        "last_experience_id": last_id,
        "last_row_sha256": last_hash,
        "snapshot_sha256": _sha256_file(snapshot),
        **_memory_manifest_fields(snapshot),
    })
    pending.unlink(missing_ok=True)
    return row


def _json_argument(value: str | None) -> object:
    if value is None:
        return None
    if not value.lstrip().startswith("["):
        candidate = Path(value)
        if candidate.is_file():
            value = candidate.read_text(encoding="utf-8-sig")
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("--fact-annotations must be JSON or a JSON file") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--question", required=True)
    parser.add_argument("--attempt", default=None,
                        help="optional previously captured attempt; omit to generate from Brain3")
    parser.add_argument("--feedback", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--user-id", default="local_teacher")
    parser.add_argument("--session-id", default="local_teaching")
    parser.add_argument("--observed-time", default="")
    parser.add_argument("--fact-annotations", default=None,
                        help="JSON array or path to a JSON array")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--runtime-snapshot", type=Path, default=None,
                        help="full live-state snapshot; grows with the continuous timeline")
    parser.add_argument("--memory-store", type=Path, default=None,
                        help="the one persistent-memory SQLite store; defaults to memory/brain3_memory.sqlite")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print the row without loading Brain3 or writing files")
    parser.add_argument("--update", action="store_true",
                        help="after the teacher target, run one real update and replace checkpoints/brain3.pt")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or a torch_directml device string")
    parser.add_argument("--learning-rate", type=float, default=2.0e-6)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        row = collect_experience(
            question=args.question, attempt=args.attempt,
            feedback=args.feedback, target=args.target, root=args.root,
            user_id=args.user_id, session_id=args.session_id,
            observed_time=args.observed_time,
            fact_annotations=_json_argument(args.fact_annotations),
            output_path=args.output,
            snapshot_path=args.runtime_snapshot,
            memory_store_path=args.memory_store,
            online_update=bool(args.update),
            device=args.device,
            learning_rate=float(args.learning_rate),
            clip_norm=float(args.clip_norm),
            dry_run=bool(args.dry_run))
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(row, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
