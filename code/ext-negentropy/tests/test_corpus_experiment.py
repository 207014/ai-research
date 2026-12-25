from __future__ import annotations

import numpy as np

from corpus_experiment import (
    CorpusConfig,
    DialogueStream,
    _index_cross_entropy,
    _is_validation,
    _marginal_byte_distribution,
    _record_id,
    _dialogue_stream,
    _run_dialogue_stream,
    _free_generate,
    _stream_feedback_indices,
    _user_context_id,
    fixed_byte_ngram_features,
)
from corpus_audit import _conditional_suffix_reference, _feature_geometry
from inverse_entropy_field import FieldConfig, InverseEntropyField


def test_byte_ngram_features_are_deterministic_and_context_sensitive() -> None:
    first = fixed_byte_ngram_features("用户：你好".encode("utf-8"), 64)
    repeated = fixed_byte_ngram_features("用户：你好".encode("utf-8"), 64)
    other = fixed_byte_ngram_features("工具：打开门".encode("utf-8"), 64)

    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, other)
    assert np.isclose(np.linalg.norm(first), 1.0)


def test_record_split_is_content_stable_across_corpus_copies() -> None:
    first = {
        "sample_id": "first-copy",
        "events": [
            {"role": "user", "content": "问题"},
            {"role": "assistant", "content": "回答"},
        ],
    }
    duplicate = {
        "sample_id": "second-copy",
        "events": [
            {"role": "user", "content": "问题"},
            {"role": "assistant", "content": "回答"},
        ],
    }

    config = CorpusConfig()
    assert _record_id(first) == _record_id(duplicate)
    assert _is_validation(_record_id(first), config) == _is_validation(_record_id(duplicate), config)


def test_user_context_identity_does_not_depend_on_assistant_answer() -> None:
    first = {
        "events": [
            {"role": "user", "content": "同一个问题"},
            {"role": "assistant", "content": "回答甲"},
        ],
    }
    second = {
        "events": [
            {"role": "user", "content": "同一个问题"},
            {"role": "assistant", "content": "回答乙"},
        ],
    }

    assert _record_id(first) != _record_id(second)
    assert _user_context_id(first) == _user_context_id(second)


def test_frequency_reference_is_auditable_and_normalized() -> None:
    train_targets = np.array([65, 65, 66], dtype=np.int64)
    validation_targets = np.array([65, 66], dtype=np.int64)
    probabilities = _marginal_byte_distribution(train_targets, vocab_size=256)

    assert np.isclose(probabilities.sum(), 1.0)
    assert int(np.argmax(probabilities)) == 65
    assert _index_cross_entropy(validation_targets, probabilities) < np.log(256)


def test_dialogue_stream_keeps_events_ordered_and_marks_assistant_targets() -> None:
    record = (
        __import__("pathlib").Path("sample.jsonl"),
        1,
        "record-id",
        {
            "events": [
                {"role": "user", "content": "问", "train_target": False},
                {"role": "tool", "content": "结果", "train_target": False},
                {"role": "assistant", "content": "答", "train_target": True},
            ]
        },
    )
    stream = _dialogue_stream([record])

    assert stream.tokens.index(b"<|user|") < stream.tokens.index(b"<|tool|")
    assert stream.tokens.index(b"<|tool|") < stream.tokens.index(b"<|assistant|")
    assert int(np.sum(stream.assistant_targets)) == len("答".encode("utf-8"))
    assert not np.any(stream.validation_targets)
    assert stream.domain_targets is not None
    assert int(stream.domain_targets[-2]) == 4


def test_fixed_feedback_delay_aligns_result_with_earlier_action() -> None:
    stream = DialogueStream(
        tokens=bytes([1, 2, 3, 4, 5, 6]),
        assistant_targets=np.zeros(6, dtype=bool),
        validation_targets=np.zeros(6, dtype=bool),
    )
    indices = _stream_feedback_indices(stream, delay_steps=2, vocab_size=8)

    assert indices.tolist() == [8, 8, 2, 3, 4]


def test_stream_trace_contains_readout_and_structure_diagnostics(tmp_path) -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=31)
    stream = DialogueStream(
        tokens=bytes([1, 2, 3, 4, 5, 6]),
        assistant_targets=np.array([False, False, True, True, True, True]),
        validation_targets=np.array([False, False, False, False, True, True]),
    )
    trace_path = tmp_path / "trace.csv"

    metrics = _run_dialogue_stream(field, stream, record_every=1, record_path=trace_path, progress_every=0)

    assert metrics["steps"] == 5
    assert metrics["train"]["assistant_target_count"] == 2.0
    assert metrics["validation_online_prequential"]["assistant_target_count"] == 2.0
    assert metrics["invalid_metric_steps"] == 0
    header = trace_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"output_entropy", "target_byte", "domain", "q_norm", "g_norm", "soft_topology_mean", "r_norm"} <= set(header)


def test_frozen_stream_reports_domain_metrics_and_does_not_change_parameters(tmp_path) -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=32)
    stream = DialogueStream(
        tokens=bytes([1, 2, 3, 4, 5, 6]),
        assistant_targets=np.array([False, False, True, True, True, True]),
        validation_targets=np.ones(6, dtype=bool),
        domain_targets=np.array([0, 1, 1, 4, 4, 4], dtype=np.uint8),
    )
    for _ in range(6):
        field.step(field.input_codes[:, 1], np.full(8, 1.0 / 8.0))
    before = field.parameter_digest()
    metrics = _run_dialogue_stream(
        field, stream, record_every=1, record_path=tmp_path / "frozen.csv",
        progress_every=0, learning=False, split_override="validation",
    )
    assert field.parameter_digest() == before
    assert metrics["learning_enabled"] is False
    assert metrics["domain_metrics"]["assistant"]["validation"]["target_count"] > 0


def test_free_generation_reports_repetition_without_teacher_targets() -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=44)
    result = _free_generate(field, bytes([1]), steps=24)
    assert result["steps"] == 24
    assert 0.0 <= result["unique_token_fraction"] <= 1.0
    assert 0.0 <= result["repeat_8gram_share"] <= 1.0


def test_input_audit_reports_geometry_and_suffix_reference() -> None:
    train = [
        type("Sample", (), {"context": b"USER:a\nASSISTANT:x", "target": 65})(),
        type("Sample", (), {"context": b"USER:b\nASSISTANT:x", "target": 66})(),
    ]
    validation = [
        type("Sample", (), {"context": b"USER:c\nASSISTANT:x", "target": 65})(),
    ]
    references = _conditional_suffix_reference(train, validation, vocab_size=256, widths=(1,))
    assert "1" in references
    assert 0.0 <= references["1"]["validation_key_coverage"] <= 1.0

    geometry = _feature_geometry(np.eye(4, dtype=np.float64), seed=3, sample_limit=4)
    assert geometry["exact_unique_fraction"] == 1.0
    assert geometry["effective_rank"] > 1.0
