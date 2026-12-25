"""Run the one-field dynamics on a larger held-out Chinese dialogue stream.

This is an evaluation stream for the same ``InverseEntropyField``.  It does
not add a second model or a runtime training stage: online adaptation and
frozen replay are measurement conditions on the same fixed-step kernel.  Each
byte enters the field's continuous input-context state before the fast input
state, so the current stream and its recent causal history use the same path.
The loss is measured before the sample's delayed feedback can affect its
output.
"""

from __future__ import annotations

import csv
import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from inverse_entropy_field import FieldConfig, InverseEntropyField


DEFAULT_CORPUS_DIR = Path(r"D:\语言能力语料")


@dataclass(frozen=True)
class CorpusConfig:
    corpus_dir: str = str(DEFAULT_CORPUS_DIR)
    source_files: tuple[str, ...] = (
        "小梦中文语言能力高质量语料.jsonl",
        "小梦中文语言能力超长主语料.jsonl",
        "小梦中文自然对话SFT.jsonl",
        "小梦中文自然对话SFT_主语料.jsonl",
        "小梦中文自然对话SFT_独立手写_A.jsonl",
        "小梦中文自然对话SFT_独立手写_B.jsonl",
        "小梦中文自然对话SFT_独立手写_C_1000批.jsonl",
        "小梦中文自然对话SFT_超长事件_连续手写_C.jsonl",
    )
    max_positions_per_response: int = 64
    max_train_samples: int = 200_000
    max_validation_samples: int = 50_000
    context_chars: int = 32
    input_dim: int = 64
    state_dim: int = 32
    vocab_size: int = 256
    validation_modulus: int = 5
    validation_remainder: int = 0
    seeds: tuple[int, ...] = (0, 1)
    record_every: int = 10_000
    output_dir: str = "artifacts/corpus"


@dataclass(frozen=True)
class CorpusSample:
    ordinal: int
    source_id: str
    context: bytes
    target: int


@dataclass(frozen=True)
class DialogueStream:
    tokens: bytes
    assistant_targets: np.ndarray
    validation_targets: np.ndarray
    # Optional provenance labels aligned with the byte stream. Older tiny
    # fixtures may omit them; those bytes are reported as ``other``.
    domain_targets: np.ndarray | None = None


DOMAIN_NAMES = (
    "other",
    "user_assertion",
    "user_question",
    "user_feedback",
    "assistant",
    "external_record",
)
DOMAIN_TO_INDEX = {name: index for index, name in enumerate(DOMAIN_NAMES)}


def _event_domain_index(event: dict[str, object]) -> int:
    """Use declared role/source only for audit metrics; never infer targets."""
    role = str(event.get("role", "")).strip().lower()
    source = str(event.get("source", "")).strip().lower()
    if role == "assistant":
        return DOMAIN_TO_INDEX["assistant"]
    if source == "question" or role == "question":
        return DOMAIN_TO_INDEX["user_question"]
    if source == "user_feedback" or bool(event.get("is_feedback", False)):
        return DOMAIN_TO_INDEX["user_feedback"]
    if role == "user" or source == "user_assertion":
        return DOMAIN_TO_INDEX["user_assertion"]
    if source == "external_record" or role in ("tool", "system"):
        return DOMAIN_TO_INDEX["external_record"]
    return DOMAIN_TO_INDEX["other"]


@dataclass(frozen=True)
class CorpusAudit:
    files: int
    records: int
    malformed_records: int
    train_records: int
    validation_records: int
    train_candidates: int
    validation_candidates: int
    shared_user_contexts: int
    train_records_in_shared_contexts: int
    validation_records_in_shared_contexts: int


def _record_id(record: dict[str, object]) -> str:
    events = record.get("events", [])
    turns = [
        (event.get("role", ""), event.get("content", ""))
        for event in events
        if isinstance(event, dict)
    ] if isinstance(events, list) else []
    payload = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16, person=b"InvEntRecord").hexdigest()


def _user_context_id(record: dict[str, object]) -> str:
    events = record.get("events", [])
    users = [
        re.sub(r"\s+", " ", str(event.get("content", "")).strip())
        for event in events
        if isinstance(event, dict) and event.get("role") == "user"
    ] if isinstance(events, list) else []
    if not users:
        return ""
    payload = json.dumps(users, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16, person=b"InvEntUserCtx").hexdigest()


def _is_validation(record_id: str, config: CorpusConfig) -> bool:
    digest = hashlib.blake2b(record_id.encode("utf-8"), digest_size=8, person=b"InvEntSplit").digest()
    value = int.from_bytes(digest, "little", signed=False)
    return value % config.validation_modulus == config.validation_remainder


def _load_records(
    paths: tuple[Path, ...],
) -> tuple[list[tuple[Path, int, str, dict[str, object]]], int]:
    records: list[tuple[Path, int, str, dict[str, object]]] = []
    malformed = 0
    seen: set[str] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if isinstance(record, dict):
                    record_id = _record_id(record)
                    if record_id not in seen:
                        records.append((path, line_number, record_id, record))
                        seen.add(record_id)
    return records, malformed


def _iter_candidates(
    records: list[tuple[Path, int, str, dict[str, object]]],
    config: CorpusConfig,
    split: str,
) -> Iterator[CorpusSample]:
    ordinal = 0
    for path, line_number, record_id, record in records:
        record_split = "validation" if _is_validation(record_id, config) else "train"
        if record_split != split:
            continue
        events = record.get("events", [])
        if not isinstance(events, list):
            continue
        last_user = ""
        for event_index, event in enumerate(events):
            if not isinstance(event, dict):
                continue
            role = str(event.get("role", ""))
            content = str(event.get("content", ""))
            if role == "user":
                last_user = content
                continue
            if role != "assistant" or not bool(event.get("train_target", False)):
                continue
            response = content.encode("utf-8")
            source_id = f"{record_id}:{event_index}:{event.get('event_id', event_index)}"
            position_limit = min(config.max_positions_per_response, len(response))
            for position in range(position_limit):
                prefix = response[max(0, position - config.context_chars * 4) : position]
                user_context = last_user[-config.context_chars :].encode("utf-8")
                context = b"USER:" + user_context + b"\nASSISTANT:" + prefix
                yield CorpusSample(
                    ordinal, f"{source_id}:{position}", context, response[position]
                )
                ordinal += 1


def _reservoir(
    candidates: Iterator[CorpusSample], limit: int, seed: int
) -> tuple[list[CorpusSample], int]:
    generator = random.Random(seed)
    selected: list[CorpusSample] = []
    candidate_count = 0
    for index, sample in enumerate(candidates):
        candidate_count = index + 1
        if len(selected) < limit:
            selected.append(sample)
            continue
        replacement = generator.randrange(index + 1)
        if replacement < limit:
            selected[replacement] = sample
    selected.sort(key=lambda sample: sample.ordinal)
    return selected, candidate_count


def _load_samples(config: CorpusConfig) -> tuple[list[CorpusSample], list[CorpusSample], CorpusAudit]:
    paths = tuple(Path(config.corpus_dir) / name for name in config.source_files)
    records, malformed = _load_records(paths)
    train_records = sum(not _is_validation(record_id, config) for _, _, record_id, _ in records)
    validation_records = len(records) - train_records
    user_context_records: list[dict[str, int]] = [{}, {}]
    for _, _, record_id, record in records:
        context_id = _user_context_id(record)
        if context_id:
            split = int(_is_validation(record_id, config))
            counts = user_context_records[split]
            counts[context_id] = counts.get(context_id, 0) + 1
    shared_contexts = set(user_context_records[0]) & set(user_context_records[1])
    train_candidates, train_candidate_count = _reservoir(
        _iter_candidates(records, config, "train"), config.max_train_samples, seed=17
    )
    validation_candidates, validation_candidate_count = _reservoir(
        _iter_candidates(records, config, "validation"), config.max_validation_samples, seed=29
    )
    audit = CorpusAudit(
        files=len(paths),
        records=len(records),
        malformed_records=malformed,
        train_records=train_records,
        validation_records=validation_records,
        train_candidates=train_candidate_count,
        validation_candidates=validation_candidate_count,
        shared_user_contexts=len(shared_contexts),
        train_records_in_shared_contexts=sum(
            user_context_records[0][context_id] for context_id in shared_contexts
        ),
        validation_records_in_shared_contexts=sum(
            user_context_records[1][context_id] for context_id in shared_contexts
        ),
    )
    return train_candidates, validation_candidates, audit


def _load_corpus_records(
    config: CorpusConfig,
) -> tuple[
    list[tuple[Path, int, str, dict[str, object]]],
    list[tuple[Path, int, str, dict[str, object]]],
    CorpusAudit,
]:
    paths = tuple(Path(config.corpus_dir) / name for name in config.source_files)
    records, malformed = _load_records(paths)
    records.sort(key=lambda row: row[2])
    train_records = [row for row in records if not _is_validation(row[2], config)]
    validation_records = [row for row in records if _is_validation(row[2], config)]

    user_context_records: list[dict[str, int]] = [{}, {}]
    for _, _, record_id, record in records:
        context_id = _user_context_id(record)
        if context_id:
            split = int(_is_validation(record_id, config))
            counts = user_context_records[split]
            counts[context_id] = counts.get(context_id, 0) + 1
    shared_contexts = set(user_context_records[0]) & set(user_context_records[1])

    train_candidate_count = sum(1 for _ in _iter_candidates(records, config, "train"))
    validation_candidate_count = sum(1 for _ in _iter_candidates(records, config, "validation"))
    audit = CorpusAudit(
        files=len(paths),
        records=len(records),
        malformed_records=malformed,
        train_records=len(train_records),
        validation_records=len(validation_records),
        train_candidates=train_candidate_count,
        validation_candidates=validation_candidate_count,
        shared_user_contexts=len(shared_contexts),
        train_records_in_shared_contexts=sum(
            user_context_records[0][context_id] for context_id in shared_contexts
        ),
        validation_records_in_shared_contexts=sum(
            user_context_records[1][context_id] for context_id in shared_contexts
        ),
    )
    return train_records, validation_records, audit


def _dialogue_stream(
    records: list[tuple[Path, int, str, dict[str, object]]],
    is_validation: bool = False,
) -> DialogueStream:
    tokens = bytearray()
    assistant_targets = bytearray()
    validation_targets = bytearray()
    domain_targets = bytearray()
    record_marker = b"\x00<|record|>\x00"
    event_marker_end = b">\x00"

    for _, _, _, record in records:
        tokens.extend(record_marker)
        assistant_targets.extend(b"\x00" * len(record_marker))
        validation_targets.extend(bytes((int(is_validation),)) * len(record_marker))
        domain_targets.extend(b"\x00" * len(record_marker))
        events = record.get("events", [])
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            role = str(event.get("role", "unknown")).strip().lower()
            marker = f"<|{role}|".encode("utf-8") + event_marker_end
            tokens.extend(marker)
            assistant_targets.extend(b"\x00" * len(marker))
            validation_targets.extend(bytes((int(is_validation),)) * len(marker))
            domain_targets.extend(b"\x00" * len(marker))
            content = str(event.get("content", "")).encode("utf-8")
            tokens.extend(content)
            is_target = role == "assistant" and bool(event.get("train_target", False))
            domain_index = _event_domain_index(event)
            assistant_targets.extend(bytes((int(is_target),)) * len(content))
            validation_targets.extend(bytes((int(is_validation),)) * len(content))
            domain_targets.extend(bytes((domain_index,)) * len(content))
            tokens.append(0)
            assistant_targets.append(0)
            validation_targets.append(int(is_validation))
            domain_targets.append(0)

    return DialogueStream(
        tokens=bytes(tokens),
        assistant_targets=np.frombuffer(bytes(assistant_targets), dtype=np.uint8).astype(bool),
        validation_targets=np.frombuffer(bytes(validation_targets), dtype=np.uint8).astype(bool),
        domain_targets=np.frombuffer(bytes(domain_targets), dtype=np.uint8).copy(),
    )


def _combine_dialogue_streams(train: DialogueStream, validation: DialogueStream) -> DialogueStream:
    train_domains = (train.domain_targets if train.domain_targets is not None
                     else np.zeros(len(train.tokens), dtype=np.uint8))
    validation_domains = (validation.domain_targets if validation.domain_targets is not None
                          else np.zeros(len(validation.tokens), dtype=np.uint8))
    return DialogueStream(
        tokens=train.tokens + validation.tokens,
        assistant_targets=np.concatenate((train.assistant_targets, validation.assistant_targets)),
        validation_targets=np.concatenate(
            (train.validation_targets, validation.validation_targets)
        ),
        domain_targets=np.concatenate((train_domains, validation_domains)),
    )


def _stream_marginal(
    stream: DialogueStream,
    vocab_size: int,
    assistant_only: bool,
) -> np.ndarray:
    targets = np.frombuffer(stream.tokens, dtype=np.uint8)[1:].astype(np.int64)
    if assistant_only:
        targets = targets[stream.assistant_targets[1:] & ~stream.validation_targets[1:]]
    return _marginal_byte_distribution(targets, vocab_size, smoothing=1.0)


def _stream_suffix_references(
    train: DialogueStream,
    validation: DialogueStream,
    vocab_size: int,
    widths: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[str, dict[str, float]]:
    train_bytes = np.frombuffer(train.tokens, dtype=np.uint8)
    validation_bytes = np.frombuffer(validation.tokens, dtype=np.uint8)
    train_target_mask = train.assistant_targets[1:] & ~train.validation_targets[1:]
    target_counts = np.bincount(
        train_bytes[1:][train_target_mask], minlength=vocab_size
    ).astype(np.float64)
    marginal = (target_counts + 1.0) / float(np.sum(target_counts) + vocab_size)
    result: dict[str, dict[str, float]] = {}

    for width in widths:
        counts: dict[tuple[bytes, int], int] = {}
        totals: dict[bytes, int] = {}
        majority: dict[bytes, tuple[int, int]] = {}
        for target_index in range(1, len(train_bytes)):
            if not train.assistant_targets[target_index] or train.validation_targets[target_index]:
                continue
            key = train.tokens[max(0, target_index - width) : target_index]
            target = int(train_bytes[target_index])
            pair = (key, target)
            count = counts.get(pair, 0) + 1
            counts[pair] = count
            totals[key] = totals.get(key, 0) + 1
            previous = majority.get(key)
            if previous is None or count > previous[1] or (count == previous[1] and target < previous[0]):
                majority[key] = (target, count)

        loss = 0.0
        top1 = 0
        count = 0
        covered = 0
        for target_index in range(1, len(validation_bytes)):
            if (
                not validation.assistant_targets[target_index]
                or not validation.validation_targets[target_index]
            ):
                continue
            key = validation.tokens[max(0, target_index - width) : target_index]
            context_total = totals.get(key, 0)
            if context_total == 0:
                probabilities = marginal
                target = int(validation_bytes[target_index])
                loss -= float(np.log(max(float(probabilities[target]), 1.0e-12)))
                top1 += int(int(np.argmax(probabilities)) == target)
            else:
                covered += 1
                target = int(validation_bytes[target_index])
                target_count = counts.get((key, target), 0)
                loss -= float(
                    np.log((target_count + 1.0) / (context_total + vocab_size))
                )
                top1 += int(majority[key][0] == target)
            count += 1
        result[str(width)] = {
            "assistant_validation_cross_entropy": loss / max(count, 1),
            "assistant_validation_top1": top1 / max(count, 1),
            "assistant_validation_context_coverage": covered / max(count, 1),
            "unique_training_contexts": float(len(totals)),
            "assistant_validation_targets": float(count),
        }
    return result


def _encode_samples(
    samples: list[CorpusSample],
    config: CorpusConfig,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.empty((len(samples), config.input_dim), dtype=np.float32)
    targets = np.empty(len(samples), dtype=np.int32)
    for index, sample in enumerate(samples):
        features[index] = fixed_byte_ngram_features(sample.context, config.input_dim)
        targets[index] = sample.target
    return features, targets


def fixed_byte_ngram_features(text: bytes, dimension: int) -> np.ndarray:
    """Fixed signed byte-ngram hashing with relative positions."""
    features = np.zeros(dimension, dtype=np.float64)
    for width in (1, 2, 3, 4):
        for start in range(max(len(text) - width + 1, 0)):
            relative_position = len(text) - start - width
            gram = (
                bytes((width,))
                + relative_position.to_bytes(4, "little")
                + text[start : start + width]
            )
            digest = hashlib.blake2b(gram, digest_size=8, person=b"InvEntByte").digest()
            value = int.from_bytes(digest, "little", signed=False)
            index = value % dimension
            sign = 1.0 - 2.0 * float((value >> 63) & 1)
            features[index] += sign / width
    norm = float(np.linalg.norm(features))
    return features / np.sqrt(norm * norm + 1.0e-24)


def _cross_entropy(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(-np.sum(target * np.log(np.maximum(prediction, 1.0e-12))))


def _marginal_byte_distribution(
    target_indices: np.ndarray, vocab_size: int, smoothing: float = 1.0
) -> np.ndarray:
    """Return a non-parametric byte-frequency predictor for evidence audits."""
    counts = np.bincount(target_indices, minlength=vocab_size).astype(np.float64)
    probabilities = counts + smoothing
    return probabilities / float(np.sum(probabilities))


def _index_cross_entropy(target_indices: np.ndarray, probabilities: np.ndarray) -> float:
    return float(-np.log(np.maximum(probabilities[target_indices], 1.0e-12)).mean())


def _run_stream(
    field: InverseEntropyField,
    features: np.ndarray,
    target_indices: np.ndarray,
    marginal_probabilities: np.ndarray,
    record_every: int,
    record_path: Path | None,
) -> dict[str, float]:
    losses: list[float] = []
    top1: list[float] = []
    output_entropies: list[float] = []
    target_probabilities: list[float] = []
    rows: list[dict[str, float]] = []
    target = np.zeros(field.vocab_size, dtype=np.float64)
    for index, feature in enumerate(features):
        target_index = int(target_indices[index])
        target.fill(0.0)
        target[target_index] = 1.0
        field.step(feature, target)
        prediction = field.last_action.copy()
        loss = _cross_entropy(target, prediction)
        losses.append(loss)
        top1_match = float(int(np.argmax(prediction)) == target_index)
        top1.append(top1_match)
        output_entropy = float(-np.sum(prediction * np.log(np.maximum(prediction, 1.0e-12))))
        output_entropies.append(output_entropy)
        target_probabilities.append(float(prediction[target_index]))
        if record_path is not None and index % record_every == 0:
            field_metrics = field.metrics()
            rows.append(
                {
                    "index": float(index),
                    "loss": loss,
                    "exact_byte_top1": top1[-1],
                    "output_entropy": output_entropy,
                    "target_probability": target_probabilities[-1],
                    "effective_dimension": field_metrics["effective_dimension"],
                    "centered_state_energy": field_metrics["centered_state_energy"],
                    "q_norm": field_metrics["q_norm"],
                    "g_norm": field_metrics["g_norm"],
                    "soft_topology_mean": field_metrics["soft_topology_mean"],
                    "r_norm": field_metrics["r_norm"],
                }
            )
    if record_path is not None:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    early_end = max(len(losses) // 10, 1)
    late_start = len(losses) - early_end
    final_metrics = field.metrics()
    return {
        "samples": float(len(features)),
        "cross_entropy_first10": float(np.mean(losses[:early_end])),
        "cross_entropy_last10": float(np.mean(losses[late_start:])),
        "exact_byte_top1_first10": float(np.mean(top1[:early_end])),
        "exact_byte_top1_last10": float(np.mean(top1[late_start:])),
        "output_entropy_first10": float(np.mean(output_entropies[:early_end])),
        "output_entropy_last10": float(np.mean(output_entropies[late_start:])),
        "target_probability_first10": float(np.mean(target_probabilities[:early_end])),
        "target_probability_last10": float(np.mean(target_probabilities[late_start:])),
        "uniform_baseline_cross_entropy": float(np.log(field.vocab_size)),
        "train_marginal_baseline_cross_entropy": _index_cross_entropy(
            target_indices, marginal_probabilities
        ),
        "train_marginal_baseline_top1": float(
            np.mean(target_indices == int(np.argmax(marginal_probabilities)))
        ),
        "target_byte_count": float(len(target_indices)),
        "effective_dimension_last": float(final_metrics["effective_dimension"]),
        "centered_state_energy_last": float(final_metrics["centered_state_energy"]),
        "q_norm_last": float(final_metrics["q_norm"]),
        "g_norm_last": float(final_metrics["g_norm"]),
        "soft_topology_mean_last": float(final_metrics["soft_topology_mean"]),
        "r_norm_last": float(final_metrics["r_norm"]),
    }


def run_seed(
    seed: int,
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    marginal_probabilities: np.ndarray,
    config: CorpusConfig,
    output_dir: Path,
) -> dict[str, object]:
    field_config = FieldConfig(
        vocab_size=config.vocab_size,
        input_dim=config.input_dim,
        state_dim=config.state_dim,
        time_scales=(1.0, 16.0, 128.0),
        delay_steps=4,
        target_effective_dimension=12.0,
        open_forcing_gain=0.24,
        structural_gain=0.45,
    )
    field = InverseEntropyField(field_config, seed=seed)
    train_metrics = _run_stream(
        field,
        train_features,
        train_targets,
        marginal_probabilities,
        config.record_every,
        output_dir / f"trace_seed_{seed}_train.csv",
    )
    validation_metrics = _run_stream(
        field,
        validation_features,
        validation_targets,
        marginal_probabilities,
        config.record_every,
        output_dir / f"trace_seed_{seed}_validation.csv",
    )
    return {
        "seed": seed,
        "field": field.config_dict(),
        "train": train_metrics,
        "validation_online_prequential": validation_metrics,
    }


def _sampled_context_reference_main() -> None:
    config = CorpusConfig()
    train_samples, validation_samples, audit = _load_samples(config)
    train_features, train_targets = _encode_samples(train_samples, config)
    validation_features, validation_targets = _encode_samples(validation_samples, config)
    marginal_probabilities = _marginal_byte_distribution(
        train_targets, config.vocab_size, smoothing=1.0
    )
    print(
        json.dumps(
            {
                "audit": asdict(audit),
                "selected": {"train": len(train_samples), "validation": len(validation_samples)},
                "encoding": "UTF-8 bytes; all 256 output classes are representable",
            },
            ensure_ascii=True,
        ),
        flush=True,
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [
        run_seed(
            seed,
            train_features,
            train_targets,
            validation_features,
            validation_targets,
            marginal_probabilities,
            config,
            output_dir,
        )
        for seed in config.seeds
    ]
    for result in results:
        print(
            json.dumps(
                {
                    "seed": result["seed"],
                    "train": result["train"],
                    "validation_online_prequential": result["validation_online_prequential"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
    payload = {
        "config": asdict(config),
        "audit": asdict(audit),
        "sample_counts": {
            "train": len(train_samples),
            "validation": len(validation_samples),
        },
        "output_alphabet": {"encoding": "UTF-8 bytes", "size": config.vocab_size, "oov_rate": 0.0},
        "baselines": {
            "uniform_cross_entropy": float(np.log(config.vocab_size)),
            "train_marginal_byte_distribution": {
                "smoothing": 1.0,
                "cross_entropy_on_train": _index_cross_entropy(
                    train_targets, marginal_probabilities
                ),
                "cross_entropy_on_validation": _index_cross_entropy(
                    validation_targets, marginal_probabilities
                ),
                "top1_on_train": float(
                    np.mean(train_targets == int(np.argmax(marginal_probabilities)))
                ),
                "top1_on_validation": float(
                    np.mean(validation_targets == int(np.argmax(marginal_probabilities)))
                ),
                "top_byte": int(np.argmax(marginal_probabilities)),
            },
        },
        "results": results,
        "interpretation": {
            "single_field": True,
            "held_out_by_record": True,
            "shared_user_contexts": audit.shared_user_contexts,
            "measurement": "prequential output before each sample's delayed feedback; the same field continues adapting on the validation stream",
            "validation_feedback_updates_field": True,
            "teacher_forced_context": True,
            "sampled_bytes_reused_as_context": False,
            "scope": "byte prediction on a local Chinese dialogue corpus, not general language competence",
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _stream_feedback_indices(
    stream: DialogueStream,
    delay_steps: int,
    vocab_size: int,
    feedback_mask: np.ndarray | None = None,
) -> np.ndarray:
    targets = np.frombuffer(stream.tokens, dtype=np.uint8)[1:]
    feedback_indices = np.full(len(targets), vocab_size, dtype=np.uint16)
    source_targets = targets[: max(len(targets) - delay_steps, 0)]
    if feedback_mask is None:
        source_mask = np.ones(len(source_targets), dtype=bool)
    else:
        source_mask = np.asarray(feedback_mask[1 : 1 + len(source_targets)], dtype=bool)
    feedback_indices[delay_steps:][source_mask] = source_targets[source_mask]
    return feedback_indices


def _repeat_ngram_share(values: list[int], width: int = 8) -> float:
    """Fraction of n-gram windows that repeat an earlier generated window."""
    if len(values) < width:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    total = len(values) - width + 1
    for start in range(total):
        ngram = tuple(values[start : start + width])
        if ngram in seen:
            repeated += 1
        seen.add(ngram)
    return float(repeated / max(total, 1))


def _free_generate(field: InverseEntropyField, seed_bytes: bytes, steps: int) -> dict[str, float | int | str]:
    """Generate a diagnostic continuation without feeding target bytes back.

    The field is expected to be a frozen checkpoint clone.  Each sampled byte is
    fed as the next input byte; feedback stays at the continuous neutral prior.
    This measures free-running stability and collapse, not language competence.
    """
    neutral = np.full(field.vocab_size, 1.0 / field.vocab_size, dtype=np.float64)
    current = 0
    for value in seed_bytes:
        current = int(value) % field.vocab_size
        field.step_frozen(field.input_codes[:, current], neutral)
    generated: list[int] = []
    entropies: list[float] = []
    for _ in range(max(int(steps), 0)):
        field.step_frozen(field.input_codes[:, current], neutral)
        generated.append(int(field.last_token))
        entropies.append(float(field.last_metrics["output_entropy"]))
        current = int(field.last_token) % field.vocab_size
    unique_fraction = len(set(generated)) / max(len(generated), 1)
    return {
        "steps": len(generated),
        "seed_bytes": len(seed_bytes),
        "unique_token_fraction": float(unique_fraction),
        "repeat_8gram_share": _repeat_ngram_share(generated, width=8),
        "mean_output_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "first_token": int(generated[0]) if generated else -1,
        "last_token": int(generated[-1]) if generated else -1,
        "sample_preview": bytes(generated[:64]).hex(),
    }


def _source_fingerprint() -> str:
    """Identify the exact current field/experiment source in result receipts."""
    digest = hashlib.sha256()
    for name in ("inverse_entropy_field.py", "corpus_experiment.py"):
        path = Path(__file__).with_name(name)
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _run_dialogue_stream(
    field: InverseEntropyField,
    stream: DialogueStream,
    record_every: int,
    record_path: Path,
    progress_every: int = 250_000,
    *,
    learning: bool = True,
    split_override: str | None = None,
    feedback_mask: np.ndarray | None = None,
) -> dict[str, object]:
    tokens = np.frombuffer(stream.tokens, dtype=np.uint8)
    targets = tokens[1:]
    steps = len(targets)
    assistant_targets = stream.assistant_targets[1:]
    validation_targets = stream.validation_targets[1:]
    domain_targets = (stream.domain_targets[1:]
                      if stream.domain_targets is not None
                      else np.zeros(steps, dtype=np.uint8))
    feedback_indices = _stream_feedback_indices(
        stream, field.config.delay_steps, field.vocab_size, feedback_mask
    )
    feedback_codes = np.full(
        (field.vocab_size, field.vocab_size + 1),
        0.0,
        dtype=np.float64,
    )
    feedback_codes[:, : field.vocab_size] = np.eye(field.vocab_size, dtype=np.float64)

    assistant_counts = {
        "train": int(np.sum(assistant_targets & ~validation_targets)),
        "validation": int(np.sum(assistant_targets & validation_targets)),
    }
    window_sizes = {key: max(value // 10, 1) for key, value in assistant_counts.items()}
    accumulators: dict[str, dict[str, float]] = {
        split: {
            "steps": 0.0,
            "all_loss": 0.0,
            "assistant_count": 0.0,
            "assistant_loss": 0.0,
            "assistant_top1": 0.0,
            "assistant_target_probability": 0.0,
            "assistant_entropy": 0.0,
            "assistant_first10_loss": 0.0,
            "assistant_last10_loss": 0.0,
            "assistant_first10_count": 0.0,
            "assistant_last10_count": 0.0,
        }
        for split in ("train", "validation")
    }
    assistant_seen = {"train": 0, "validation": 0}
    domain_accumulators: dict[str, dict[str, dict[str, float]]] = {
        name: {
            split: {"count": 0.0, "loss": 0.0, "top1": 0.0, "entropy": 0.0}
            for split in ("train", "validation")
        }
        for name in DOMAIN_NAMES
    }
    invalid_steps = 0
    trace_columns = (
        "index",
        "split",
        "input_byte",
        "target_byte",
        "assistant_target",
        "domain",
        "loss",
        "top1",
        "output_entropy",
        "effective_dimension",
        "centered_state_energy",
        "input_context_energy",
        "q_norm",
        "g_norm",
        "soft_topology_mean",
        "r_norm",
    )
    record_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    with record_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=trace_columns)
        writer.writeheader()
        for index in range(steps):
            input_byte = int(tokens[index])
            target_byte = int(targets[index])
            feedback = feedback_codes[:, int(feedback_indices[index])]
            advance = field.step if learning else field.step_frozen
            metrics = advance(field.input_codes[:, input_byte], feedback)
            prediction = field.last_action
            target_probability = max(float(prediction[target_byte]), 1.0e-12)
            loss = -float(np.log(target_probability))
            top1 = int(np.argmax(prediction)) == target_byte
            is_validation = bool(validation_targets[index])
            is_assistant = bool(assistant_targets[index])
            split = (split_override if split_override is not None else
                     ("validation" if is_validation else "train"))
            acc = accumulators[split]
            acc["steps"] += 1.0
            acc["all_loss"] += loss
            invalid_steps += int(not np.isfinite(list(metrics.values())).all())

            entropy = float(-np.sum(prediction * np.log(np.maximum(prediction, 1.0e-12))))
            domain_index = int(domain_targets[index])
            domain_name = (DOMAIN_NAMES[domain_index]
                           if 0 <= domain_index < len(DOMAIN_NAMES) else "other")
            domain_acc = domain_accumulators[domain_name][split]
            domain_acc["count"] += 1.0
            domain_acc["loss"] += loss
            domain_acc["top1"] += float(top1)
            domain_acc["entropy"] += entropy
            if is_assistant:
                seen = assistant_seen[split]
                acc["assistant_count"] += 1.0
                acc["assistant_loss"] += loss
                acc["assistant_top1"] += float(top1)
                acc["assistant_target_probability"] += target_probability
                acc["assistant_entropy"] += entropy
                if seen < window_sizes[split]:
                    acc["assistant_first10_loss"] += loss
                    acc["assistant_first10_count"] += 1.0
                if seen >= assistant_counts[split] - window_sizes[split]:
                    acc["assistant_last10_loss"] += loss
                    acc["assistant_last10_count"] += 1.0
                assistant_seen[split] += 1

            if index % record_every == 0:
                field_metrics = field.metrics()
                writer.writerow(
                    {
                        "index": index,
                        "split": split,
                        "input_byte": input_byte,
                        "target_byte": target_byte,
                        "assistant_target": int(is_assistant),
                        "domain": domain_name,
                        "loss": loss,
                        "top1": int(top1),
                        "output_entropy": entropy,
                        "effective_dimension": field_metrics["effective_dimension"],
                        "centered_state_energy": field_metrics["centered_state_energy"],
                        "input_context_energy": field_metrics["input_context_energy"],
                        "q_norm": field_metrics["q_norm"],
                        "g_norm": field_metrics["g_norm"],
                        "soft_topology_mean": field_metrics["soft_topology_mean"],
                        "r_norm": field_metrics["r_norm"],
                    }
                )
            if progress_every > 0 and (index + 1) % progress_every == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    json.dumps(
                        {
                            "seed_progress_steps": index + 1,
                            "steps": steps,
                            "elapsed_seconds": round(elapsed, 1),
                            "assistant_train_ce": round(
                                accumulators["train"]["assistant_loss"]
                                / max(accumulators["train"]["assistant_count"], 1.0),
                                5,
                            ),
                            "assistant_validation_ce": round(
                                accumulators["validation"]["assistant_loss"]
                                / max(accumulators["validation"]["assistant_count"], 1.0),
                                5,
                            ),
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )

    final_metrics = field.metrics()
    split_results: dict[str, dict[str, float]] = {}
    for split, acc in accumulators.items():
        assistant_count = max(acc["assistant_count"], 1.0)
        split_results[split] = {
            "stream_steps": acc["steps"],
            "stream_cross_entropy": acc["all_loss"] / max(acc["steps"], 1.0),
            "assistant_target_count": acc["assistant_count"],
            "assistant_cross_entropy": acc["assistant_loss"] / assistant_count,
            "assistant_top1": acc["assistant_top1"] / assistant_count,
            "assistant_target_probability": acc["assistant_target_probability"] / assistant_count,
            "assistant_output_entropy": acc["assistant_entropy"] / assistant_count,
            "assistant_cross_entropy_first10": acc["assistant_first10_loss"]
            / max(acc["assistant_first10_count"], 1.0),
            "assistant_cross_entropy_last10": acc["assistant_last10_loss"]
            / max(acc["assistant_last10_count"], 1.0),
        }
    domain_results: dict[str, dict[str, dict[str, float]]] = {}
    for domain_name, split_values in domain_accumulators.items():
        domain_results[domain_name] = {}
        for split, acc in split_values.items():
            count = max(acc["count"], 1.0)
            domain_results[domain_name][split] = {
                "target_count": acc["count"],
                "cross_entropy": acc["loss"] / count,
                "top1": acc["top1"] / count,
                "output_entropy": acc["entropy"] / count,
            }
    return {
        "steps": steps,
        "invalid_metric_steps": invalid_steps,
        "train": split_results["train"],
        "validation_online_prequential": split_results["validation"],
        "domain_metrics": domain_results,
        "learning_enabled": bool(learning),
        "final_field_metrics": final_metrics,
        "elapsed_seconds": time.perf_counter() - start_time,
    }


def _run_full_seed(
    seed: int,
    train_stream: DialogueStream,
    validation_stream: DialogueStream,
    config: CorpusConfig,
    output_dir: Path,
) -> dict[str, object]:
    field_config = FieldConfig(
        vocab_size=config.vocab_size,
        input_dim=config.input_dim,
        state_dim=config.state_dim,
        time_scales=(1.0, 16.0, 128.0),
        dt=0.05,
        tau_input=0.10,
        tau_context=0.50,
        tau_feedback=0.05,
        # These are still the same FieldConfig and the same Euler kernel.
        # The long stream needs a readout that does not decay in a few hundred
        # steps, enough state drive to avoid representational collapse, and a
        # weak delayed input-to-output conductance for local byte transitions.
        tau_readout=16.0,
        delay_steps=4,
        input_drive_gain=4.0,
        lambda_q=0.001,
        eta_q=3.0,
        lambda_output_bias=0.001,
        eta_output_bias=0.35,
        lambda_input_output=0.01,
        eta_input_output=0.10,
        target_effective_dimension=12.0,
        open_forcing_gain=0.24,
        structural_gain=0.45,
    )
    field = InverseEntropyField(field_config, seed=seed)
    train_metrics = _run_dialogue_stream(
        field,
        train_stream,
        config.record_every,
        output_dir / f"stream_trace_seed_{seed}_train.csv",
        split_override="train",
    )
    train_state = field.state_dict()
    train_parameter_digest = field.parameter_digest()
    online_validation = _run_dialogue_stream(
        field,
        validation_stream,
        config.record_every,
        output_dir / f"stream_trace_seed_{seed}_validation_online.csv",
        split_override="validation",
    )
    online_parameter_digest = field.parameter_digest()

    frozen_field = InverseEntropyField(field_config, seed=seed + 1_000_003)
    frozen_field.load_state_dict(train_state)
    frozen_validation = _run_dialogue_stream(
        frozen_field,
        validation_stream,
        config.record_every,
        output_dir / f"stream_trace_seed_{seed}_validation_frozen.csv",
        learning=False,
        split_override="validation",
    )
    frozen_parameter_digest = frozen_field.parameter_digest()

    free_field = InverseEntropyField(field_config, seed=seed + 2_000_003)
    free_field.load_state_dict(train_state)
    free_generation = _free_generate(
        free_field,
        validation_stream.tokens[: max(1, min(len(validation_stream.tokens), config.context_chars * 4))],
        steps=min(256, max(32, int(config.context_chars * 4))),
    )
    return {
        "seed": seed,
        "field": field.config_dict(),
        "train": train_metrics["train"],
        "train_domain_metrics": train_metrics["domain_metrics"],
        "validation_online_prequential": online_validation["validation_online_prequential"],
        "validation_online_domain_metrics": online_validation["domain_metrics"],
        "validation_frozen": frozen_validation["validation_online_prequential"],
        "validation_frozen_domain_metrics": frozen_validation["domain_metrics"],
        "free_generation": free_generation,
        "train_parameter_digest": train_parameter_digest,
        "online_parameter_digest": online_parameter_digest,
        "frozen_parameter_digest": frozen_parameter_digest,
        "invalid_metric_steps": int(
            train_metrics["invalid_metric_steps"]
            + online_validation["invalid_metric_steps"]
            + frozen_validation["invalid_metric_steps"]
        ),
        "final_field_metrics": online_validation["final_field_metrics"],
        "online_final_field_metrics": online_validation["final_field_metrics"],
        "frozen_final_field_metrics": frozen_validation["final_field_metrics"],
        "elapsed_seconds": (
            train_metrics["elapsed_seconds"]
            + online_validation["elapsed_seconds"]
            + frozen_validation["elapsed_seconds"]
        ),
    }


def main(output_dir: str | None = None) -> None:
    config = CorpusConfig(output_dir=output_dir or CorpusConfig().output_dir)
    train_records, validation_records, audit = _load_corpus_records(config)
    train_stream = _dialogue_stream(train_records)
    validation_stream = _dialogue_stream(validation_records, is_validation=True)
    stream = _combine_dialogue_streams(train_stream, validation_stream)
    print(
        json.dumps(
            {
                "audit": asdict(audit),
                "stream_bytes": {
                    "train": len(train_stream.tokens),
                    "validation": len(validation_stream.tokens),
                    "combined_steps": len(stream.tokens) - 1,
                    "train_assistant_targets": int(np.sum(train_stream.assistant_targets)),
                    "validation_assistant_targets": int(
                        np.sum(validation_stream.assistant_targets)
                    ),
                },
                "phase": "preparing references, then train/online-validation/frozen-replay/free-generation on one field per seed",
            },
            ensure_ascii=True,
        ),
        flush=True,
    )
    marginal_probabilities = _stream_marginal(
        train_stream, config.vocab_size, assistant_only=True
    )
    validation_bytes = np.frombuffer(validation_stream.tokens, dtype=np.uint8)[1:]
    validation_assistant_mask = validation_stream.assistant_targets[1:]
    validation_assistant_targets = validation_bytes[validation_assistant_mask]
    marginal_validation_ce = _index_cross_entropy(
        validation_assistant_targets.astype(np.int64), marginal_probabilities
    )
    marginal_validation_top1 = float(
        np.mean(validation_assistant_targets == int(np.argmax(marginal_probabilities)))
    )
    suffix_references = _stream_suffix_references(
        train_stream, validation_stream, config.vocab_size
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        json.dumps(
            {
                "audit": asdict(audit),
                "stream_bytes": {
                    "train": len(train_stream.tokens),
                    "validation": len(validation_stream.tokens),
                    "combined_steps": len(stream.tokens) - 1,
                    "train_assistant_targets": int(np.sum(train_stream.assistant_targets)),
                    "validation_assistant_targets": int(
                        np.sum(validation_stream.assistant_targets)
                    ),
                },
                "encoding": "all conversation events in record order, byte by byte; one field with explicit train, online-validation and frozen-replay receipts",
            },
            ensure_ascii=True,
        ),
        flush=True,
    )

    results = [
        _run_full_seed(seed, train_stream, validation_stream, config, output_dir)
        for seed in config.seeds
    ]
    for result in results:
        print(
            json.dumps(
                {
                    "seed": result["seed"],
                    "train": result["train"],
                    "validation_online_prequential": result[
                        "validation_online_prequential"
                    ],
                    "validation_frozen": result["validation_frozen"],
                    "free_generation": result["free_generation"],
                    "elapsed_seconds": result["elapsed_seconds"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    validation_ce_mean = float(
        np.mean(
            [
                result["validation_online_prequential"]["assistant_cross_entropy"]
                for result in results
            ]
        )
    )
    validation_top1_mean = float(
        np.mean(
            [result["validation_online_prequential"]["assistant_top1"] for result in results]
        )
    )
    frozen_validation_ce_mean = float(
        np.mean(
            [result["validation_frozen"]["assistant_cross_entropy"] for result in results]
        )
    )
    frozen_validation_top1_mean = float(
        np.mean([result["validation_frozen"]["assistant_top1"] for result in results])
    )
    payload = {
        "source_fingerprint": _source_fingerprint(),
        "config": asdict(config),
        "audit": asdict(audit),
        "stream_counts": {
            "train_bytes": len(train_stream.tokens),
            "validation_bytes": len(validation_stream.tokens),
            "combined_fixed_steps": len(stream.tokens) - 1,
            "train_assistant_targets": int(np.sum(train_stream.assistant_targets)),
            "validation_assistant_targets": int(
                np.sum(validation_stream.assistant_targets)
            ),
        },
        "output_alphabet": {"encoding": "UTF-8 bytes", "size": config.vocab_size, "oov_rate": 0.0},
        "baselines": {
            "uniform_cross_entropy": float(np.log(config.vocab_size)),
            "train_assistant_byte_marginal_validation_cross_entropy": marginal_validation_ce,
            "train_assistant_byte_marginal_validation_top1": marginal_validation_top1,
            "train_local_suffix_references": suffix_references,
            "top_byte": int(np.argmax(marginal_probabilities)),
        },
        "results": results,
        "evidence_summary": {
            "seeds": len(results),
            "validation_assistant_cross_entropy_mean": validation_ce_mean,
            "validation_assistant_top1_mean": validation_top1_mean,
            "validation_frozen_assistant_cross_entropy_mean": frozen_validation_ce_mean,
            "validation_frozen_assistant_top1_mean": frozen_validation_top1_mean,
            "assistant_marginal_validation_cross_entropy": marginal_validation_ce,
            "best_suffix_reference_validation_cross_entropy": min(
                row["assistant_validation_cross_entropy"]
                for row in suffix_references.values()
            ),
            "supports_finite_continuous_operation": all(
                result["invalid_metric_steps"] == 0 for result in results
            ),
            "supports_field_deformation": all(
                result["final_field_metrics"]["q_norm"] > 0.0
                and result["final_field_metrics"]["g_norm"] > 0.0
                for result in results
            ),
            "supports_online_prediction_beyond_byte_marginal": validation_ce_mean
            < marginal_validation_ce,
            "supports_frozen_prediction_beyond_byte_marginal": frozen_validation_ce_mean
            < marginal_validation_ce,
            "frozen_replay_kept_parameter_digest": all(
                result["frozen_parameter_digest"] == result["train_parameter_digest"]
                for result in results
            ),
            "online_validation_changed_parameter_digest": all(
                result["online_parameter_digest"] != result["train_parameter_digest"]
                for result in results
            ),
            "supports_chinese_language_behavior": False,
            "supports_free_generation": False,
            "interpretation": "online validation, frozen replay and free-running collapse are measured separately; none alone establishes Chinese language competence",
        },
        "interpretation": {
            "single_field": True,
            "held_out_by_record": True,
            "shared_user_contexts": audit.shared_user_contexts,
            "measurement": "train bytes adapt the field; validation is measured once with continued adaptation and once from the post-train frozen clone; free generation feeds sampled bytes back instead of target bytes",
            "validation_feedback_updates_field": True,
            "teacher_forced_stream": True,
            "frozen_replay_measured": True,
            "free_generation_measured": True,
            "domain_metrics": list(DOMAIN_NAMES),
            "record_boundaries": "explicit byte markers; field state and parameters are not reset",
            "scope": "online next-byte prediction over full local Chinese dialogue records, not response quality",
        },
    }
    result_path = output_dir / "stream_results.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Wrote {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the current one-field corpus experiment")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="write current receipts and traces to this directory",
    )
    arguments = parser.parse_args()
    main(arguments.output_dir)
