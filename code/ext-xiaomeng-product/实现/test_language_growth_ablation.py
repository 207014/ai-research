import hashlib

import pytest

from language_growth_ablation import (
    AblationEpisode,
    AblationError,
    ComposeAblationEvaluator,
    ComposeAblationRecord,
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def episode(name, *, context, content, vector, target):
    return AblationEpisode(
        episode_id=digest("episode:" + name), context_id=digest("context:" + context),
        content_sha256=digest("content:" + content), vector=vector, target=target,
    )


def candidate():
    return digest("candidate"), (digest("unit-a"), digest("unit-b"))


def test_paired_holdout_record_is_hash_bound_and_candidate_specific():
    evaluator = ComposeAblationEvaluator()
    candidate_id, source_ids = candidate()
    direction = evaluator._direction(
        __import__("language_growth_ablation")._digest({
            "candidate_id": candidate_id, "source_unit_ids": list(source_ids),
        }),
        2,
    )
    train = [episode("train-a", context="a", content="a", vector=(0.0, 0.0), target=direction)]
    holdout = [episode("holdout-a", context="b", content="b", vector=(0.0, 0.0), target=direction)]
    result = evaluator.evaluate(
        candidate_id=candidate_id, source_unit_ids=source_ids, train=train, holdout=holdout,
        model_digest=digest("model"), graph_digest=digest("graph"),
        evidence_refs=("evidence-a", "evidence-b"),
    )
    assert result.mean_prediction_improvement > 0.0
    assert result.mean_intervention_error < result.mean_baseline_error
    assert result.to_dict()["report_hash"] == result.report_hash
    assert result.candidate_id == candidate_id


def test_evaluator_rejects_content_context_and_episode_leakage():
    candidate_id, source_ids = candidate()
    common = episode("same", context="a", content="a", vector=(0.0,), target=(1.0,))
    evaluator = ComposeAblationEvaluator()
    with pytest.raises(AblationError, match="identities"):
        evaluator.evaluate(
            candidate_id=candidate_id, source_unit_ids=source_ids, train=[common], holdout=[common],
            model_digest=digest("model"), graph_digest=digest("graph"),
            evidence_refs=("evidence-a", "evidence-b"),
        )
    with pytest.raises(AblationError, match="content"):
        evaluator.evaluate(
            candidate_id=candidate_id, source_unit_ids=source_ids,
            train=[common], holdout=[episode("other", context="b", content="a", vector=(0.0,), target=(1.0,))],
            model_digest=digest("model"), graph_digest=digest("graph"),
            evidence_refs=("evidence-a", "evidence-b"),
        )
    with pytest.raises(AblationError, match="contexts"):
        evaluator.evaluate(
            candidate_id=candidate_id, source_unit_ids=source_ids,
            train=[common], holdout=[episode("other", context="a", content="b", vector=(0.0,), target=(1.0,))],
            model_digest=digest("model"), graph_digest=digest("graph"),
            evidence_refs=("evidence-a", "evidence-b"),
        )


def test_evaluation_is_read_only_and_rejects_report_tampering():
    candidate_id, source_ids = candidate()
    evaluator = ComposeAblationEvaluator()
    train = [episode("train", context="a", content="a", vector=(1.0,), target=(0.0,))]
    holdout = [episode("holdout", context="b", content="b", vector=(2.0,), target=(0.0,))]
    before = evaluator.__dict__.copy()
    result = evaluator.evaluate(
        candidate_id=candidate_id, source_unit_ids=source_ids, train=train, holdout=holdout,
        model_digest=digest("model"), graph_digest=digest("graph"),
        evidence_refs=("evidence-a", "evidence-b"),
    )
    assert evaluator.__dict__ == before
    raw = result.to_dict()
    raw["mean_prediction_improvement"] += 1.0
    with pytest.raises(AblationError, match="hash"):
        ComposeAblationRecord(**raw)


def test_candidate_order_changes_numeric_intervention_identity():
    evaluator = ComposeAblationEvaluator()
    candidate_id, source_ids = candidate()
    reversed_id = digest("candidate-reversed")
    train = [episode("train", context="a", content="a", vector=(0.0,), target=(1.0,))]
    holdout = [episode("holdout", context="b", content="b", vector=(0.0,), target=(1.0,))]
    first = evaluator.evaluate(
        candidate_id=candidate_id, source_unit_ids=source_ids, train=train, holdout=holdout,
        model_digest=digest("model"), graph_digest=digest("graph"),
        evidence_refs=("evidence-a", "evidence-b"),
    )
    second = evaluator.evaluate(
        candidate_id=reversed_id, source_unit_ids=tuple(reversed(source_ids)), train=train, holdout=holdout,
        model_digest=digest("model"), graph_digest=digest("graph"),
        evidence_refs=("evidence-c", "evidence-d"),
    )
    assert first.candidate_digest != second.candidate_digest
    assert first.report_hash != second.report_hash
