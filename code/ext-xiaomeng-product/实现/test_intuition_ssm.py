import json
import sys

import pytest

from intuition_ssm import (
    IntuitionSSM,
    SSMConfig,
    SSMError,
    SSMSequenceError,
    SSMBudgetError,
    SSMPromotionError,
)


def event(sequence, value=1.0, stream="text", revision=1):
    return {
        "vector": [value, value / 2.0],
        "metadata": {
            "source": "subject",
            "modality": "text",
            "stream": stream,
            "sequence": sequence,
            "subject_revision": revision,
        },
    }


def make_ssm(**kwargs):
    options = {"input_dim": 2, "state_dim": 2, "max_params": 100,
               "max_steps": 20, "max_state_values": 100}
    options.update(kwargs)
    config = SSMConfig(**options)
    return IntuitionSSM(config, subject_id="subject-1")


def test_observe_updates_state_and_exposes_prediction_error():
    ssm = make_ssm()
    first = ssm.observe(event(1, 2.0))
    second = ssm.observe(event(2, 3.0))
    assert first.sequence == 1
    assert second.sequence == 2
    assert first.state != second.state
    assert len(second.error) == 2
    assert ssm.revision == 2


def test_duplicate_is_idempotent_and_gaps_are_rejected():
    ssm = make_ssm()
    first = ssm.observe(event(1, 2.0))
    duplicate = ssm.observe(event(1, 2.0))
    assert duplicate.replay is True
    assert ssm.revision == 1
    assert duplicate.state == first.state
    with pytest.raises(SSMSequenceError):
        ssm.observe(event(3, 2.0))
    assert ssm.revision == 1


def test_streams_are_independent_but_each_stream_is_contiguous():
    ssm = make_ssm()
    ssm.observe(event(1, 1.0, stream="book"))
    ssm.observe(event(1, 2.0, stream="user"))
    ssm.observe(event(2, 3.0, stream="book"))
    assert ssm.snapshot().cursors == {"book": 2, "user": 1}


def test_disable_is_fail_closed_and_does_not_change_state():
    ssm = make_ssm()
    ssm.disable()
    before = ssm.snapshot().to_dict()
    with pytest.raises(SSMError):
        ssm.observe(event(1))
    assert ssm.snapshot().to_dict() == before


def _training_data():
    return (
        [{"vector": [1.0, 0.0], "target": [0.0, 0.0]},
         {"vector": [1.0, 0.0], "target": [0.0, 0.0]}],
        [{"vector": [2.0, 0.0], "target": [0.0, 0.0]},
         {"vector": [2.0, 0.0], "target": [0.0, 0.0]}],
    )


def test_shadow_training_does_not_change_active_and_requires_holdout():
    ssm = make_ssm()
    before = ssm.snapshot().to_dict()["active"]
    train, holdout = _training_data()
    result = ssm.fit_shadow(train, holdout, evidence_refs=("episode-a", "episode-b"))
    assert result.to_dict()["status"] == "SHADOW_CANDIDATE"
    assert ssm.snapshot().to_dict()["active"] == before
    assert result.holdout_improved is True
    with pytest.raises(SSMError):
        ssm.fit_shadow(train, [], evidence_refs=("episode-a", "episode-b"))
    with pytest.raises(SSMError, match="evidence"):
        ssm.fit_shadow(train, holdout, evidence_refs="episode-a")


def test_promotion_consumes_hash_bound_evaluation_and_persists_audit_record():
    ssm = make_ssm()
    train, holdout = _training_data()
    result = ssm.fit_shadow(train, holdout, evidence_refs=("episode-a", "episode-b"))
    with pytest.raises(TypeError):
        ssm.promote_shadow(ssm.revision, ["a", "b"], {"improved": True})
    with pytest.raises(SSMPromotionError):
        ssm.promote_shadow(result.evaluation_id, ssm_revision=ssm.revision + 1)
    promoted = ssm.promote_shadow(result.evaluation_id, ssm_revision=ssm.revision)
    assert promoted["status"] == "PROMOTED"
    assert promoted["revision"] == 1
    assert promoted["evaluation_id"] == result.evaluation_id
    assert ssm.snapshot().to_dict()["promotion_history"] == [promoted]
    assert ssm.promote_shadow(result.evaluation_id, ssm_revision=ssm.revision) == promoted


def test_shadow_evidence_rejects_overlap_and_unimproved_candidate_is_not_promotable():
    ssm = make_ssm()
    train, holdout = _training_data()
    with pytest.raises(SSMError, match="overlap"):
        ssm.fit_shadow(train, train, evidence_refs=("episode-a", "episode-b"))
    with pytest.raises(SSMError, match="evidence"):
        ssm.fit_shadow(train, holdout, evidence_refs=("episode-a", "episode-a"))

    result = ssm.fit_shadow(
        [{"vector": [1.0, 0.0], "target": [1.0, 0.0]}],
        [{"vector": [0.0, 1.0], "target": [0.0, 1.0]}],
        evidence_refs=("episode-c", "episode-d"),
    )
    assert result.holdout_improved is False
    with pytest.raises(SSMPromotionError, match="shadow candidate"):
        ssm.promote_shadow(result.evaluation_id, ssm_revision=ssm.revision)


def test_shadow_candidate_cannot_be_overwritten_before_promotion():
    ssm = make_ssm()
    train, holdout = _training_data()
    result = ssm.fit_shadow(train, holdout, evidence_refs=("episode-a", "episode-b"))
    with pytest.raises(SSMError, match="awaiting promotion"):
        ssm.fit_shadow(train, holdout, evidence_refs=("episode-c", "episode-d"))
    assert ssm.promote_shadow(result.evaluation_id, ssm_revision=ssm.revision)["status"] == "PROMOTED"


def test_rollback_restores_active_shadow_hidden_and_cursor():
    ssm = make_ssm()
    baseline = ssm.snapshot()
    ssm.observe(event(1, 2.0))
    train, holdout = _training_data()
    ssm.fit_shadow(train, holdout, evidence_refs=("episode-a", "episode-b"))
    ssm.rollback(baseline)
    restored = ssm.snapshot()
    assert restored.revision == baseline.revision
    assert restored.hidden == baseline.hidden
    assert dict(restored.cursors) == dict(baseline.cursors)
    assert restored.active == baseline.active


def test_rollback_rejects_foreign_subject_or_config_without_mutating():
    ssm = make_ssm()
    before = ssm.snapshot().to_dict()
    foreign = IntuitionSSM(SSMConfig(input_dim=2, state_dim=2, max_params=100), subject_id="other")
    with pytest.raises(SSMError, match="identity"):
        ssm.rollback(foreign.snapshot())
    assert ssm.snapshot().to_dict() == before


def test_snapshot_save_restore_and_corruption(tmp_path):
    ssm = make_ssm()
    ssm.observe(event(1, 2.0))
    path = tmp_path / "ssm.json"
    ssm.save(path)
    restored = IntuitionSSM.restore(path, subject_id="subject-1")
    assert restored.snapshot().to_dict() == ssm.snapshot().to_dict()
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["hidden"][0] += 1.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SSMError):
        IntuitionSSM.restore(path)


def test_budget_refuses_without_mutating():
    ssm = make_ssm(max_steps=1)
    ssm.observe(event(1))
    before = ssm.snapshot().to_dict()
    with pytest.raises(SSMBudgetError):
        ssm.observe(event(2))
    assert ssm.snapshot().to_dict() == before


def test_predict_next_is_passive_and_json_safe():
    ssm = make_ssm()
    ssm.observe(event(1))
    before = ssm.snapshot().to_dict()
    prediction = ssm.predict_next([0.2, 0.1])
    assert len(prediction) == 2
    assert ssm.snapshot().to_dict() == before
    json.dumps(prediction)


def test_shadow_baseline_loss_matches_online_prediction_error_definition():
    ssm = make_ssm()
    first = ssm.observe(event(1, 1.0))
    second = ssm.observe(event(2, 2.0))
    replay = make_ssm()
    items = [
        {"vector": [1.0, 0.5], "target": list(first.state)},
        {"vector": [2.0, 1.0], "target": list(second.state)},
    ]
    parsed, _ = replay._fit_sequence(items)
    expected = sum(sum(value * value for value in step.error)
                   for step in (first, second)) / 4.0
    assert replay._sequence_loss(replay.snapshot().active, parsed) == pytest.approx(expected)


def test_no_forbidden_imports():
    import ast
    source = open("intuition_ssm.py", encoding="utf-8").read()
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0].lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0].lower())
    assert not imported & {
        "lm_model", "conversation_handler", "knowledge_retriever",
        "language_engine", "tts", "audio", "visual",
    }
