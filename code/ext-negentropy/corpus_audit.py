"""Audit the corpus task and fixed input representation before changing the field.

This module contains measurement references only.  It does not add another model,
another runtime, or another learning path.  The purpose is to separate a failure
of the field dynamics from information that the current input construction has
already discarded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from corpus_experiment import (
    CorpusConfig,
    CorpusSample,
    _encode_samples,
    _index_cross_entropy,
    _load_samples,
    _marginal_byte_distribution,
)


def _suffix_key(context: bytes, width: int) -> bytes:
    return context[-width:]


def _conditional_suffix_reference(
    train_samples: list[CorpusSample],
    validation_samples: list[CorpusSample],
    vocab_size: int,
    widths: tuple[int, ...] = (1, 2, 3, 4, 8, 16),
    smoothing: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Measure how much local byte history predicts the held-out target.

    This is a non-parametric reference, not a second model implementation.  A
    missing validation key falls back to the training marginal so coverage and
    conditional quality remain visible separately.
    """

    marginal = _marginal_byte_distribution(
        np.asarray([sample.target for sample in train_samples], dtype=np.int64),
        vocab_size,
        smoothing=smoothing,
    )
    result: dict[str, dict[str, float]] = {}
    train_targets = np.asarray([sample.target for sample in train_samples], dtype=np.int64)
    validation_targets = np.asarray([sample.target for sample in validation_samples], dtype=np.int64)

    for width in widths:
        counts: dict[bytes, np.ndarray] = {}
        for sample in train_samples:
            key = _suffix_key(sample.context, width)
            bucket = counts.setdefault(key, np.zeros(vocab_size, dtype=np.float64))
            bucket[sample.target] += 1.0

        probabilities: dict[bytes, np.ndarray] = {}
        for key, bucket in counts.items():
            probabilities[key] = (bucket + smoothing) / float(np.sum(bucket) + smoothing * vocab_size)

        predictions: list[np.ndarray] = []
        hits = 0
        for sample in validation_samples:
            key = _suffix_key(sample.context, width)
            prediction = probabilities.get(key, marginal)
            predictions.append(prediction)
            hits += int(key in probabilities)
        validation_prediction = np.stack(predictions) if predictions else np.empty((0, vocab_size))
        validation_ce = float(
            -np.log(np.maximum(validation_prediction[np.arange(len(validation_targets)), validation_targets], 1.0e-12)).mean()
        ) if len(validation_targets) else float("nan")
        validation_top1 = float(
            np.mean(np.argmax(validation_prediction, axis=1) == validation_targets)
        ) if len(validation_targets) else float("nan")

        train_predictions = []
        for sample in train_samples:
            train_predictions.append(probabilities[_suffix_key(sample.context, width)])
        train_prediction = np.stack(train_predictions) if train_predictions else np.empty((0, vocab_size))
        train_ce = float(
            -np.log(np.maximum(train_prediction[np.arange(len(train_targets)), train_targets], 1.0e-12)).mean()
        ) if len(train_targets) else float("nan")

        result[str(width)] = {
            "train_cross_entropy": train_ce,
            "validation_cross_entropy": validation_ce,
            "validation_top1": validation_top1,
            "validation_key_coverage": float(hits / max(len(validation_samples), 1)),
            "unique_train_keys": float(len(counts)),
        }
    return result


def _exact_row_count(features: np.ndarray) -> int:
    contiguous = np.ascontiguousarray(features, dtype=np.float32)
    rows = contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1])))
    return int(np.unique(rows).size)


def _feature_geometry(features: np.ndarray, seed: int, sample_limit: int = 4096) -> dict[str, float]:
    """Return representation geometry without an O(N^2) full-corpus scan."""

    if len(features) == 0:
        return {
            "samples": 0.0,
            "exact_unique_fraction": float("nan"),
            "mean_norm": float("nan"),
            "min_norm": float("nan"),
            "max_norm": float("nan"),
            "effective_rank": float("nan"),
            "top_singular_value_share": float("nan"),
            "nearest_cosine_mean": float("nan"),
            "nearest_cosine_p95": float("nan"),
        }

    generator = np.random.default_rng(seed)
    indices = np.arange(len(features))
    if len(indices) > sample_limit:
        indices = generator.choice(indices, size=sample_limit, replace=False)
    sample = np.asarray(features[indices], dtype=np.float64)
    norms = np.linalg.norm(sample, axis=1)
    centered = sample - np.mean(sample, axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    power = singular_values * singular_values
    effective_rank = float((np.sum(power) ** 2) / (np.sum(power * power) + 1.0e-24))
    top_share = float(power[0] / (np.sum(power) + 1.0e-24))

    nearest: list[float] = []
    normalized = sample / np.maximum(norms[:, None], 1.0e-12)
    block_size = 256
    for start in range(0, len(normalized), block_size):
        block = normalized[start : start + block_size] @ normalized.T
        row_indices = np.arange(start, min(start + block_size, len(normalized)))
        block[np.arange(len(row_indices)), row_indices] = -np.inf
        nearest.extend(np.max(block, axis=1).tolist())

    return {
        "samples": float(len(features)),
        "geometry_sample": float(len(sample)),
        "exact_unique_fraction": float(_exact_row_count(features) / len(features)),
        "mean_norm": float(np.mean(norms)),
        "min_norm": float(np.min(norms)),
        "max_norm": float(np.max(norms)),
        "effective_rank": effective_rank,
        "top_singular_value_share": top_share,
        "nearest_cosine_mean": float(np.mean(nearest)),
        "nearest_cosine_p95": float(np.percentile(nearest, 95)),
    }


def _context_overlap(train_samples: list[CorpusSample], validation_samples: list[CorpusSample]) -> dict[str, float]:
    train_contexts = {sample.context for sample in train_samples}
    validation_contexts = {sample.context for sample in validation_samples}
    shared = train_contexts & validation_contexts
    return {
        "unique_train_contexts": float(len(train_contexts)),
        "unique_validation_contexts": float(len(validation_contexts)),
        "shared_exact_contexts": float(len(shared)),
        "validation_samples_with_shared_context": float(
            sum(sample.context in shared for sample in validation_samples)
        ),
    }


def _stream_geometry(samples: list[CorpusSample]) -> dict[str, float]:
    if len(samples) < 2:
        return {"samples": float(len(samples)), "adjacent_ordinal_fraction": 0.0, "median_ordinal_gap": 0.0}
    ordinals = np.asarray([sample.ordinal for sample in samples], dtype=np.int64)
    gaps = np.diff(ordinals)
    return {
        "samples": float(len(samples)),
        "adjacent_ordinal_fraction": float(np.mean(gaps == 1)),
        "median_ordinal_gap": float(np.median(gaps)),
        "p95_ordinal_gap": float(np.percentile(gaps, 95)),
        "max_ordinal_gap": float(np.max(gaps)),
    }


def run_audit(config: CorpusConfig | None = None) -> dict[str, object]:
    config = config or CorpusConfig()
    train_samples, validation_samples, audit = _load_samples(config)
    train_features, train_targets = _encode_samples(train_samples, config)
    validation_features, validation_targets = _encode_samples(validation_samples, config)
    train_marginal = _marginal_byte_distribution(train_targets, config.vocab_size)

    payload: dict[str, object] = {
        "config": {
            "max_train_samples": config.max_train_samples,
            "max_validation_samples": config.max_validation_samples,
            "context_chars": config.context_chars,
            "input_dim": config.input_dim,
            "vocab_size": config.vocab_size,
        },
        "corpus_audit": {
            "files": audit.files,
            "records": audit.records,
            "malformed_records": audit.malformed_records,
            "train_records": audit.train_records,
            "validation_records": audit.validation_records,
            "train_candidates": audit.train_candidates,
            "validation_candidates": audit.validation_candidates,
            "shared_user_contexts": audit.shared_user_contexts,
            "train_selected": len(train_samples),
            "validation_selected": len(validation_samples),
        },
        "context_overlap": _context_overlap(train_samples, validation_samples),
        "stream_geometry": {
            "train": _stream_geometry(train_samples),
            "validation": _stream_geometry(validation_samples),
        },
        "feature_geometry": {
            "train": _feature_geometry(train_features, seed=101),
            "validation": _feature_geometry(validation_features, seed=102),
        },
        "marginal_reference": {
            "train_cross_entropy": _index_cross_entropy(train_targets, train_marginal),
            "validation_cross_entropy": _index_cross_entropy(validation_targets, train_marginal),
            "validation_top1": float(np.mean(validation_targets == int(np.argmax(train_marginal)))),
        },
        "conditional_suffix_references": _conditional_suffix_reference(
            train_samples, validation_samples, config.vocab_size
        ),
        "interpretation": {
            "representation_geometry_is_not_learning_evidence": True,
            "conditional_references_are_not_model_variants": True,
            "fixed_feature_encoder": "signed blake2b byte n-gram hash, widths 1..4, relative positions",
        },
    }
    return payload


def main() -> None:
    payload = run_audit()
    output = Path("artifacts/corpus")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "input_audit.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
