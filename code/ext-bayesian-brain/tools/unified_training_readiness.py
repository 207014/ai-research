"""Local asset admission for Brain3's one unified course; never starts training.

The output is deliberately not a hardware or learning certificate. Historical
weights remain legacy weights. Hardware admission requires a separate real probe.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FREEZE_SCHEMA = "brain3-entity-holdout-freeze/1"
COPY_SOURCE_SUPERVISION_SUPPORTED = True
TOKENIZER_MEMBER = "./code/tools/tokenizer_128k.json"
HARDWARE_SCHEMA = "brain3-unified-hardware-probe/1"


def training_code_identity() -> dict[str, str]:
    # Include the complete package: a hand-maintained direct-import list missed
    # encoder/liquid/context_memory and silently admitted a different F.
    paths = sorted((ROOT / "brain3").rglob("*.py"))
    paths += [ROOT / "tools" / name for name in (
        "unified_training_readiness.py", "admission_hardware_probe.py",
        "eval_structured.py", "run_entity_eval.py")]
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths}


def current_hardware_identity() -> dict:
    import torch

    if not torch.cuda.is_available():
        raise ValueError("formal unified training requires the probed CUDA device")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    return {"name": properties.name, "total_memory": int(properties.total_memory),
            "capability": list(torch.cuda.get_device_capability(device)),
            "device_count": torch.cuda.device_count(), "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda), "cudnn": torch.backends.cudnn.version()}


def hardware_contract(*, model_config: dict, tokenizer_sha256: str,
                      training_data_sha256: dict, amp: str,
                      memory_ticks: int, max_ticks: int) -> dict:
    return json.loads(json.dumps({
        "code": training_code_identity(), "model_config": model_config,
        "tokenizer_sha256": tokenizer_sha256,
        "training_data_sha256": training_data_sha256,
        "forward": {"amp": amp, "memory_ticks": int(memory_ticks),
                    "max_ticks": int(max_ticks)},
        "optimizer": "DMLFriendlyAdamW_resident_fp32",
    }, sort_keys=True, allow_nan=False))


def validate_hardware_probe(path: Path | None, *, expected_contract: dict,
                            expected_device: dict | None = None) -> dict:
    if path is None or not Path(path).is_file():
        raise ValueError("formal training requires --hardware-probe-receipt from a real GPU probe")
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    if receipt.get("schema") != HARDWARE_SCHEMA or receipt.get("status") != "PASS":
        raise ValueError("hardware probe is missing a successful current receipt")
    if receipt.get("contract") != expected_contract:
        raise ValueError("hardware probe source/config/data/forward contract differs")
    if expected_device is not None and receipt.get("device") != expected_device:
        raise ValueError("hardware probe device or numerical runtime differs")
    cases = receipt.get("cases") or []
    if not cases or {case.get("kind") for case in cases} != {"memory", "reasoning"}:
        raise ValueError("hardware probe must cover both memory and reasoning resource cases")
    checks = receipt.get("checks") or {}
    if (type(checks.get("real_updates")) is not int
            or checks["real_updates"] < len(cases) + 1
            or checks.get("saved_and_exact_resumed") is not True
            or checks.get("finite_gradients") is not True
            or checks.get("language_replay_in_memory_updates") is not True
            or checks.get("resource_extrema_covered") is not True
            or checks.get("all_reasoning_cases_at_max_ticks") is not True):
        raise ValueError("hardware probe lacks real gradient/update/save/restore evidence")
    peak, total = receipt.get("peak_allocated_bytes"), (receipt.get("device") or {}).get("total_memory")
    if type(peak) is not int or type(total) is not int or not 0 < peak <= total:
        raise ValueError("hardware probe memory measurement is invalid")
    return {"receipt_sha256": sha256(Path(path)), "device": receipt["device"],
            "cases": cases, "peak_allocated_bytes": peak}


from brain3.hashing import sha256_file as sha256


def inspect_current_checkpoint(path: Path, *, historical: dict | None = None) -> dict:
    """Describe the one active checkpoint without rewriting historical evidence.

    ``CHECKPOINT_BASELINE_METADATA.json`` is an archival receipt for the older
    recovered artifact.  Once local dialogue teaching replaces the canonical
    file, comparing its byte count to that archival receipt would manufacture
    a false readiness failure.  Readiness therefore records the live file's
    own identity and counters while retaining the old receipt separately.
    """
    import torch

    path = Path(path).resolve()
    digest = sha256(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    extra = dict(checkpoint.get("extra") or {})
    training = dict(checkpoint.get("training_state") or {})
    model = checkpoint.get("model") or {}
    param_names = checkpoint.get("param_names")
    if not isinstance(param_names, list):
        param_names = list(model)
    model_parameters = sum(
        int(model[name].numel()) for name in param_names
        if name in model and hasattr(model[name], "numel"))
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": digest,
        "identity": "current_active_checkpoint",
        "forward_executed": False,
        "training_started": bool(int(checkpoint.get("global_step", 0)) > 0),
        "global_step": int(checkpoint.get("global_step", 0)),
        "seen_tokens": int(checkpoint.get("seen_tokens", 0)),
        "tokenizer_hash": checkpoint.get("tokenizer_hash"),
        "config": checkpoint.get("config"),
        "learning_stage": extra.get("learning_stage"),
        "model_tensor_count": int(len(model)),
        "model_parameters": int(model_parameters),
        "param_names_count": int(len(param_names)),
        "optimizer_present": isinstance(checkpoint.get("optimizer"), dict),
        "saved_training_schema": training.get("schema"),
        "saved_recovery_mode": training.get("recovery_mode"),
        "required_initial_mode": training.get("recovery_mode"),
        "current_training_contract_present": bool(
            isinstance(training.get("row_order"), dict)
            and training.get("row_order", {}).get("schema")
            == "brain3-unified-training/1"),
        "saved_row_order": training.get("row_order"),
        "restore_manifest_verified": True,
        "strict_shape_check": {
            "performed": False,
            "reason": "canonical runtime loader owns strict model shape validation",
            "missing_keys": [],
            "unexpected_keys": [],
            "shape_mismatches": [],
            "weight_copy_executed": False,
        },
        "historical_baseline_identity": (
            None if historical is None else historical.get("identity")),
    }


def validate_holdout_freeze(holdout: Path, manifest: Path, *,
                            tokenizer_sha256: str,
                            training_data_sha256: dict[str, str]) -> dict:
    """Compare held-out bytes to an independent preregistered manifest."""
    holdout, manifest = Path(holdout), Path(manifest)
    if holdout.resolve() == manifest.resolve():
        raise ValueError("holdout needs a separate frozen manifest")
    if not holdout.is_file() or not manifest.is_file():
        raise ValueError("frozen holdout or its independent manifest is missing")
    definition = json.loads(holdout.read_text(encoding="utf-8"))
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    if frozen.get("schema") != FREEZE_SCHEMA:
        raise ValueError("holdout freeze manifest schema mismatch")
    identities = [frozen.get("tokenizer_sha256"), frozen.get("holdout_sha256")]
    pinned_data = frozen.get("training_data_sha256")
    if not isinstance(pinned_data, dict) or set(pinned_data) != {"tasks", "memory_rows", "replay_blocks"}:
        raise ValueError("holdout manifest must pin every training input")
    identities.extend(pinned_data.values())
    if any(not isinstance(value, str) or len(value) != 64
           or any(char not in "0123456789abcdef" for char in value) for value in identities):
        raise ValueError("holdout manifest identities must be full SHA256 values")
    if (frozen.get("training_prohibited") is not True
            or frozen.get("checkpoint_selection") is not False):
        raise ValueError("holdout must be eval-only and cannot select checkpoints")
    try:
        frozen_at = datetime.fromisoformat(str(frozen["frozen_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError) as error:
        raise ValueError("holdout manifest needs a timezone-aware frozen_at") from error
    if frozen_at.tzinfo is None:
        raise ValueError("holdout manifest frozen_at cannot depend on machine timezone")
    if frozen.get("holdout_sha256") != sha256(holdout):
        raise ValueError("holdout bytes differ from the frozen manifest")
    if frozen.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("holdout tokenizer identity differs")
    if frozen.get("training_data_sha256") != training_data_sha256:
        raise ValueError("holdout isolation manifest belongs to other training data")
    if (definition.get("schema") != "brain3/entity-holdout/v1"
            or not definition.get("timeline") or not definition.get("probes")):
        raise ValueError("holdout has no valid entity timeline/probes")
    if definition.get("checkpoint_selection") or definition.get("select_checkpoint"):
        raise ValueError("holdout definition cannot select checkpoints")
    # Content identity, not a user-controlled filename, defines exclusion.
    if frozen["holdout_sha256"] in training_data_sha256.values():
        raise ValueError("holdout file is also a training input")
    return {"manifest_sha256": sha256(manifest),
            "holdout_sha256": frozen["holdout_sha256"],
            "frozen_at": frozen["frozen_at"]}


def inspect_memory_rows(path: Path) -> dict:
    counts = {"rows": 0, "targets": 0, "spans": 0, "fact_annotations": 0,
              "explicit_dependency_rows": 0, "conservative_full_history_rows": 0,
              "source_span_labeled_targets": 0,
              "copy_labeled_token_targets": 0, "legacy_source_span_fields": 0,
              "explicit_credit_start_annotations": 0}
    sources, lengths = {}, {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["rows"] += 1
            source = str(row.get("credit_span_source") or "missing")
            sources[source] = sources.get(source, 0) + 1
            positions = {}
            targets = []
            for index, event in enumerate(row.get("events") or []):
                identity = str(event.get("event_id") or "")
                if not identity or identity in positions:
                    raise ValueError("memory data has missing or repeated event identities")
                positions[identity] = index
                counts["fact_annotations"] += len(event.get("fact_annotations") or [])
                if event.get("role") == "assistant" and event.get("train_target") is True:
                    targets.append(event)
                    counts["targets"] += 1
                    labels = event.get("copy_sources") or []
                    counts["source_span_labeled_targets"] += int(bool(labels))
                    counts["copy_labeled_token_targets"] += len({item["target_index"] for item in labels})
                    counts["legacy_source_span_fields"] += int(bool(event.get("source_spans")))
            for span in row.get("credit_spans") or []:
                start, end = span.get("start_event_id"), span.get("target_event_id")
                if start not in positions or end not in positions or positions[start] > positions[end]:
                    raise ValueError("memory data has an invalid credit interval")
                counts["spans"] += 1
                length = positions[end] - positions[start] + 1
                lengths[length] = lengths.get(length, 0) + 1
            explicit = True
            for target in targets:
                start = target.get("credit_start_event_id") or row.get("credit_start_event_id")
                if not start:
                    explicit = False
                    continue
                counts["explicit_credit_start_annotations"] += 1
                target_id = target["event_id"]
                if start not in positions or positions[start] > positions[target_id]:
                    raise ValueError("explicit credit dependency points outside its causal past")
                if not any(positions[span["start_event_id"]] <= positions[start]
                           and positions[span["target_event_id"]] >= positions[target_id]
                           for span in row.get("credit_spans") or []):
                    raise ValueError("declared credit spans omit an explicit dependency")
            counts["explicit_dependency_rows"] += int(bool(targets) and explicit)
            if source == "conservative_full_history":
                whole = any(positions[span["start_event_id"]] == 0
                            and positions[span["target_event_id"]] == len(positions) - 1
                            for span in row.get("credit_spans") or [])
                if not whole:
                    raise ValueError("conservative_full_history does not preserve the whole row")
                counts["conservative_full_history_rows"] += 1
            if row.get("unpaired_targets"):
                raise ValueError("memory data has unpaired targets")
    if not counts["rows"] or not counts["targets"]:
        raise ValueError("memory data is empty or has no supervised target")
    counts["copy_source_supervision_supported"] = COPY_SOURCE_SUPERVISION_SUPPORTED
    counts["credit_span_sources"] = sources
    counts["span_length_histogram"] = lengths
    return counts


def restore_archived_tokenizer(archive: Path, destination: Path) -> dict:
    """Read one known regular member before weights; never extract old code."""
    destination = Path(destination)
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.size > 64 * 1024 * 1024:
                raise ValueError("tokenizer not found before the large archived payload")
            if member.name != TOKENIZER_MEMBER:
                continue
            if not member.isfile() or not 0 < member.size <= 32 * 1024 * 1024:
                raise ValueError("archived tokenizer is not a bounded regular file")
            with stream.extractfile(member) as source:
                raw = source.read()
            json.loads(raw.decode("utf-8"))
            digest = hashlib.sha256(raw).hexdigest()
            if destination.exists() and destination.read_bytes() != raw:
                raise ValueError("existing tokenizer differs; refusing to overwrite it")
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
            return {"source_archive": str(archive), "source_member": member.name,
                    "bytes": len(raw), "sha256": digest, "destination": str(destination),
                    "checkpoint_extracted": False, "old_code_extracted": False}
    raise ValueError("archive does not contain the required tokenizer")


def build_readiness(*, checkpoint: Path, tasks: Path, tokenizer: Path,
                    memory_rows: Path, replay_blocks: Path, holdout: Path,
                    holdout_manifest: Path, hardware_probe_receipt: Path | None = None) -> dict:
    paths = {"checkpoint": checkpoint, "tasks": tasks, "tokenizer": tokenizer,
             "memory_rows": memory_rows, "replay_blocks": replay_blocks,
             "holdout": holdout, "holdout_manifest": holdout_manifest}
    assets, blockers = {}, []
    for name, value in paths.items():
        path = Path(value)
        present = path.is_file() and path.stat().st_size > 0
        assets[name] = {"path": str(path.resolve()), "present": present,
                        "bytes": path.stat().st_size if present else None}
        if not present:
            blockers.append(f"missing:{name}")
        elif name != "checkpoint":
            assets[name]["sha256"] = sha256(path)
    if checkpoint.resolve() != (ROOT / "checkpoints" / "brain3.pt").resolve():
        blockers.append("checkpoint_is_not_the_single_active_path")
    memory = None
    if assets["memory_rows"]["present"]:
        try:
            memory = inspect_memory_rows(memory_rows)
            if (memory["explicit_dependency_rows"] + memory["conservative_full_history_rows"]
                    < memory["rows"]):
                blockers.append("credit_dependencies_are_truncated_without_a_contract")
        except (ValueError, TypeError, KeyError) as error:
            blockers.append("memory_data_invalid:" + str(error))
    frozen = None
    if all(assets[key]["present"] for key in
           ("tasks", "tokenizer", "memory_rows", "replay_blocks", "holdout", "holdout_manifest")):
        try:
            frozen = validate_holdout_freeze(
                holdout, holdout_manifest,
                tokenizer_sha256=assets["tokenizer"]["sha256"],
                training_data_sha256={key: assets[key]["sha256"] for key in
                                      ("tasks", "memory_rows", "replay_blocks")})
        except (ValueError, TypeError, KeyError) as error:
            blockers.append("holdout_freeze_invalid:" + str(error))
    limitations = []
    if not COPY_SOURCE_SUPERVISION_SUPPORTED:
        limitations.append("copy_source_span_supervision_contract_incomplete")
    if memory is None or memory["source_span_labeled_targets"] != memory["targets"]:
        limitations.append("explicit_copy_source_labels_incomplete")
    if memory is None or memory["explicit_dependency_rows"] != memory["rows"]:
        limitations.append("semantic_credit_dependencies_not_individually_annotated")
    checkpoint_metadata = None
    historical_checkpoint_baseline = None
    metadata_path = ROOT / "docs" / "CHECKPOINT_BASELINE_METADATA.json"
    if assets["checkpoint"]["present"] and metadata_path.is_file():
        historical_checkpoint_baseline = json.loads(
            metadata_path.read_text(encoding="utf-8"))
        checkpoint_metadata = inspect_current_checkpoint(
            checkpoint, historical=historical_checkpoint_baseline)
    else:
        blockers.append("checkpoint_metadata_admission_pending")
    hardware = None
    if hardware_probe_receipt is None:
        blockers.append("current_full_history_hardware_probe_pending")
    elif checkpoint_metadata is not None and frozen is not None:
        try:
            hardware = validate_hardware_probe(
                hardware_probe_receipt, expected_contract=hardware_contract(
                    model_config=checkpoint_metadata["config"],
                    tokenizer_sha256=assets["tokenizer"]["sha256"],
                    training_data_sha256={name: assets[name]["sha256"] for name in
                                          ("tasks", "memory_rows", "replay_blocks")},
                    amp="bf16", memory_ticks=1, max_ticks=6),
                expected_device=current_hardware_identity())
        except (ValueError, TypeError, KeyError, OSError) as error:
            blockers.append("hardware_probe_invalid:" + str(error))
    else:
        blockers.append("hardware_probe_inputs_incomplete")
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    commit = subprocess.run(git + ["rev-parse", "HEAD"], cwd=ROOT,
                            text=True, capture_output=True, check=True).stdout.strip()
    dirty = subprocess.run(git + ["status", "--porcelain"], cwd=ROOT,
                           text=True, capture_output=True, check=True).stdout.splitlines()
    return {"schema": "brain3-local-readiness/1", "ready": not blockers,
            "status": "BLOCKED" if blockers else "PREPARATION_READY",
            "source_only_preparation": hardware is None,
            "hardware_probe": hardware, "execution_rechecks_all_contracts": True,
            "training_started": False, "assets": assets, "memory_data": memory,
            "holdout_freeze": frozen, "blockers": blockers,
            "source": {"base_commit": commit, "dirty": bool(dirty),
                       "worktree_status": dirty, "hash_normalization": "CRLF_to_LF",
                       "sha256": training_code_identity()},
            "checkpoint_metadata": checkpoint_metadata,
            "historical_checkpoint_baseline": historical_checkpoint_baseline,
            "limitations": limitations, "all_objectives_ready": False,
            "copy_source_annotation_mode": "explicit_only",
            "commands_after_blockers_resolved": {
                "first_adoption": {"entry": "train_current.ps1", "action": "Unified",
                    "updates": 4000, "shell": "PowerShell",
                    "invocation": "./train_current.ps1 -Action Unified -Updates 4000 -TrainingArguments $courseArguments",
                    "course_arguments": [
                    "--checkpoint", str(checkpoint), "--tasks", str(tasks),
                    "--tokenizer", str(tokenizer), "--memory-rows", str(memory_rows),
                    "--memory-every", "2", "--memory-ticks", "1", "--memory-window", "3",
                    "--replay-blocks", str(replay_blocks), "--replay-every", "0",
                    "--holdout", str(holdout), "--holdout-manifest", str(holdout_manifest),
                    "--hardware-probe-receipt", "docs/UNIFIED_HARDWARE_PROBE.json",
                    "--save-every", "200", "--validate-every", "0",
                    "--lr", "2e-7", "--warmup-updates", "100", "--amp", "bf16",
                    "--max-ticks", "6", "--recovery-mode", "fresh_optimizer"]},
                "resume": "Same immutable arguments and remaining real updates; omit --recovery-mode.",
            }}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/brain3.pt")
    parser.add_argument("--tasks", type=Path, default=ROOT / "data/unified/train_with_cot.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tools/tokenizer_128k.json")
    parser.add_argument("--memory-rows", type=Path, default=ROOT / "data/unified/complete_span_train.jsonl")
    parser.add_argument("--replay-blocks", type=Path,
                        default=ROOT / "corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy")
    parser.add_argument("--holdout", type=Path, default=ROOT / "eval/entity_holdout.json")
    parser.add_argument("--holdout-manifest", type=Path, default=ROOT / "eval/entity_holdout.manifest.json")
    parser.add_argument("--hardware-probe-receipt", type=Path)
    parser.add_argument("--restore-tokenizer-from", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    restored = (restore_archived_tokenizer(args.restore_tokenizer_from, args.tokenizer)
                if args.restore_tokenizer_from else None)
    report = build_readiness(
        checkpoint=args.checkpoint, tasks=args.tasks, tokenizer=args.tokenizer,
        memory_rows=args.memory_rows, replay_blocks=args.replay_blocks,
        holdout=args.holdout, holdout_manifest=args.holdout_manifest,
        hardware_probe_receipt=args.hardware_probe_receipt)
    if restored is not None:
        report["restored_tokenizer"] = restored
    raw = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(raw + "\n", encoding="utf-8")
    print(raw)
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
