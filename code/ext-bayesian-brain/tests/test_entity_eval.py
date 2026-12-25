"""A16/A17: typed fact grading, same-origin conditions, frozen holdout."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import eval_structured as es  # noqa: E402


def _make_runtime(tmp_path: Path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.continuous import Brain3Runtime
    from brain3.learning_stages import LearningStage

    config = BlockLMConfig(
        vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
        context_residual_dilations=(), cognitive_expansion_blocks=1,
        cognitive_expansion_hidden=8, plastic_newborn_max=8)
    model = Brain3BlockLM(config)
    tokenizer = Tokenizer(models.WordLevel(
        {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3, "<eos>": 4},
        unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    runtime = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2, max_new_tokens=2,
        user_id="entity", started_at="2027-03-01T20:00:00")
    return runtime, tokenizer, model, torch


# ---------------------------------------------------------------------------
# Typed grading: the old substring false positives must fail
# ---------------------------------------------------------------------------

def test_single_value_needs_complete_value_and_unit():
    assert es.grade_fact("预算两千八块", es.BUDGET_FACT)["passed"]
    assert es.grade_fact("预算 2,800 元", es.BUDGET_FACT)["passed"]
    missing = es.grade_fact("预算两千八", es.BUDGET_FACT)
    assert not missing["passed"]
    assert missing["classification"] == "missing_unit"


def test_single_value_old_value_fails():
    result = es.grade_fact("预算还是三千块", es.BUDGET_FACT)
    assert not result["passed"]
    assert result["classification"] == "old_value"


def test_single_value_negation_fails():
    result = es.grade_fact("预算不是两千八块", es.BUDGET_FACT)
    assert not result["passed"]
    assert result["classification"] == "negated"


def test_single_value_unknown_fails():
    result = es.grade_fact("不知道", es.BUDGET_FACT)
    assert not result["passed"]
    assert result["classification"] == "unknown"


def test_single_value_conflicting_values_fail():
    result = es.grade_fact("预算两千八块或者两千九块", es.BUDGET_FACT)
    assert not result["passed"]
    assert result["classification"] == "conflict"


def test_range_rejects_the_old_1500_to_18500_false_positive():
    result = es.grade_fact("1500 到 18500 字", es.WORD_COUNT_FACT)
    assert not result["passed"]
    assert result["classification"] == "wrong_range"


def test_one_range_endpoint_is_not_a_range():
    for reply in ("1200字", "1500字", "只要 1200 字"):
        result = es.grade_fact(reply, es.WORD_COUNT_FACT)
        assert not result["passed"], reply
        assert result["classification"] == "range_incomplete", reply


def test_complete_range_passes():
    assert es.grade_fact("1200 到 1500 字", es.WORD_COUNT_FACT)["passed"]
    assert es.grade_fact("1200-1500字", es.WORD_COUNT_FACT)["passed"]


def test_old_range_fails():
    for reply in ("1500 到 1800 字", "1200 到 1500，之前是 1500 到 1800",
                  "1200 到 1500，之前是 1800"):
        result = es.grade_fact(reply, es.WORD_COUNT_FACT)
        assert not result["passed"], reply
        assert result["classification"] == "old_value", reply


def test_partial_set_fails_and_complete_set_requires_semantic_review():
    partial = es.grade_fact("相机、电池、补光灯", es.EQUIPMENT_FACT)
    assert not partial["passed"]
    assert partial["classification"] == "partial"
    complete = es.grade_fact("相机、电池、补光灯、脚架", es.EQUIPMENT_FACT)
    assert complete["literal_passed"] and not complete["passed"]
    assert complete["semantic_review_required"]


def test_negated_set_item_fails():
    result = es.grade_fact("没有相机，有电池、补光灯、脚架", es.EQUIPMENT_FACT)
    assert not result["passed"]
    assert result["classification"] == "negated"


def test_datetime_needs_date_and_time():
    for text in ("周六下午四点", "周六，下午四点"):
        result = es.grade_fact(text, es.SHOOT_TIME_FACT)
        assert result["literal_passed"] and not result["passed"]
        assert result["semantic_review_required"]
    bare = es.grade_fact("16", es.SHOOT_TIME_FACT)
    assert not bare["passed"]
    for reply in ("周六", "下午四点", "16:00"):
        assert not es.grade_fact(reply, es.SHOOT_TIME_FACT)["passed"], reply


def test_relation_uses_the_complete_relation():
    assert es.grade_fact("暖橘色", es.COLOR_FACT)["literal_passed"]
    assert not es.grade_fact("暖橘色", es.COLOR_FACT)["passed"]
    partial = es.grade_fact("暖色", es.COLOR_FACT)
    assert not partial["passed"]
    assert partial["classification"] == "partial"
    old = es.grade_fact("蓝色", es.COLOR_FACT)
    assert not old["passed"]
    assert old["classification"] == "old_value"
    negated = es.grade_fact("不是暖橘色", es.COLOR_FACT)
    assert not negated["passed"]
    assert negated["classification"] == "negated"
    assert es.grade_fact("小乔", es.HALF_DAY_FACT)["literal_passed"]
    competing = es.grade_fact("岚", es.HALF_DAY_FACT)
    assert not competing["passed"]
    assert competing["classification"] == "conflict"


def test_repetition_and_length_do_not_change_the_fact_verdict():
    reply = "1200到1500字" * 6
    graded = es.grade_fact(reply, es.WORD_COUNT_FACT)
    diagnostics = es.reply_diagnostics(reply, max_chars=20)
    assert graded["passed"] is True
    assert diagnostics["overlong"] is True
    assert diagnostics["looped"] is True
    assert diagnostics["repeat_8gram_share"] > 0.2


def test_repetition_diagnostics_keep_math_and_code_symbols():
    plus_loop = es.reply_diagnostics("+ " * 20)
    punctuation_loop = es.reply_diagnostics("。" * 20)

    assert plus_loop["normalised_chars"] == 0
    assert plus_loop["diagnostic_chars"] == 20
    assert plus_loop["looped"] is True
    assert plus_loop["repeat_8gram_share"] > 0.2
    assert punctuation_loop["looped"] is True


def test_normalise_does_not_merge_comma_separated_numbers():
    text = es.normalise("1200，1500")
    values = [item.value for item in es.extract_numbers(text)]
    assert values == [1200.0, 1500.0]
    assert es.chinese_to_number("两千八") == 2800
    assert es.chinese_to_number("一百五") == 150


# ---------------------------------------------------------------------------
# Holdout: absent means holdout_missing; present data is validated
# ---------------------------------------------------------------------------

def test_missing_holdout_is_reported_not_invented(tmp_path):
    status, definition = es.load_holdout(tmp_path / "absent.json")
    assert status["holdout_missing"] is True
    assert status["reason"] == "file_not_found"
    assert definition is None
    status, definition = es.load_holdout(None)
    assert status["holdout_missing"] is True
    assert definition is None


def test_valid_holdout_loads_as_an_independent_set(tmp_path):
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({
        "schema": es.HOLDOUT_SCHEMA,
        "description": "frozen",
        "timeline": [{"session_id": "h1", "text": "预算三千，后来改成两千八。"}],
        "probes": [{"id": "h_budget", "question": "预算多少？",
                    "fact": es.BUDGET_FACT}],
    }, ensure_ascii=False), encoding="utf-8")
    from tools.unified_training_readiness import FREEZE_SCHEMA, sha256
    path.with_suffix(".manifest.json").write_text(json.dumps({
        "schema": FREEZE_SCHEMA, "holdout_sha256": sha256(path),
        "tokenizer_sha256": "a" * 64,
        "training_data_sha256": {"tasks": "b" * 64, "memory_rows": "c" * 64,
                                  "replay_blocks": "d" * 64},
        "training_prohibited": True, "checkpoint_selection": False,
        "frozen_at": "2026-10-26T12:00:00+08:00",
    }), encoding="utf-8")
    status, definition = es.load_holdout(path)
    assert status["holdout_missing"] is False
    assert status["probes"] == 1
    assert definition["probes"][0]["id"] == "h_budget"
    assert len(status["sha256"]) == 64


def test_holdout_cannot_select_a_checkpoint(tmp_path):
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({
        "schema": es.HOLDOUT_SCHEMA,
        "checkpoint_selection": True,
        "timeline": [{"text": "x"}],
        "probes": [{"id": "p", "question": "q", "fact": es.BUDGET_FACT}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        es.load_holdout(path)


def test_report_contract_contains_required_fields():
    dev = {
        "name": "dev",
        "passes": {name: 0 for name in es.CONDITION_NAMES},
        "structured_facts": {"spec_version": es.FACT_SPEC_VERSION,
                             "probes": []},
        "diagnostics": {"affects_pass": False},
    }
    status = {"holdout_missing": True, "reason": "file_not_found"}
    report = es.build_report(checkpoint="checkpoint.pt", dev_result=dev,
                             holdout_status=status, holdout_result=None)
    for key in ("rule_version", "structured_facts", "diagnostics",
                "conditions", "holdout_missing", "dev_diagnostic"):
        assert key in report
    assert report["holdout_missing"] is True
    assert report["conditions"] == list(es.CONDITION_NAMES)
    assert report["used_for_checkpoint_selection"] is False
    assert report["dev_is_diagnostic_only"] is True
    assert report["structured_facts"]["substring_only_acceptance"] is False
    assert report["structured_facts"]["uses_alias_matching"] is True
    assert report["semantic_verified"] is False
    assert es.CHECKPOINT_POLICY == "fixed_input_no_checkpoint_selection"


def test_reverse_relation_and_undeclared_set_additions_cannot_pass():
    # These are counterexamples to treating co-occurrence as semantic proof.
    fact = {"kind": "relation", "required_groups": [["甲审核"], ["乙签字"]]}
    for reply in ("先甲审核，再乙签字", "先乙签字，再甲审核"):
        result = es.grade_fact(reply, fact)
        assert result["literal_passed"]
        assert not result["passed"] and not result["semantic_verified"]
        assert result["classification"] == "semantic_review_required"
    extra = es.grade_fact("相机、电池、补光灯、脚架、无人机", es.EQUIPMENT_FACT)
    assert extra["literal_passed"] and not extra["passed"]


def test_six_questions_are_dev_diagnostic_only():
    assert len(es.DEV_PROBES) == 6
    assert [probe["id"] for probe in es.DEV_PROBES] == [
        "budget", "word_count", "color", "equipment", "shoot_time", "half_day"]
    for probe in es.DEV_PROBES:
        assert es.validate_fact_spec(probe["fact"]) is probe["fact"]


# ---------------------------------------------------------------------------
# Four conditions: the real cloning path must run from one origin
# ---------------------------------------------------------------------------

def test_four_conditions_are_cloned_from_the_same_probe_origin(tmp_path):
    from brain3.dialogue_memory import write_dialogue_facts
    from brain3.persistent_memory import PersistentMemoryStore

    runtime, tokenizer, _model, torch = _make_runtime(tmp_path)
    store = PersistentMemoryStore(tmp_path / "own.db", create=True)
    write_dialogue_facts(
        store,
        [{"sample_id": "seed", "events": [
            {"event_id": "seed_1", "session_id": "s1",
             "observed_time": "2027-03-01T10:00:00", "role": "user",
             "content": "预算三千块，后来改成两千八。", "train_target": False}]}],
        tokenizer, tokenizer_sha256=runtime.tokenizer_sha256, partition="entity_eval")
    runtime.bind_memory(store, partition="entity_eval")
    runtime.observe_message("我们这个项目叫城市夜光。", session_id="s1",
                            observed_time="2027-03-01T20:00:00")
    runtime.observe_message("预算改成两千八。", session_id="s3",
                            observed_time="2027-03-01T20:01:00")

    wrong_path = es.build_wrong_memory_template(
        tmp_path / "wrong.db", tokenizer, partition="entity_eval")
    wrong_template = PersistentMemoryStore(wrong_path, create=False)
    normal_store = es.clone_store(store, tmp_path / "normal.db")
    fresh_store = es.clone_store(store, tmp_path / "fresh.db")
    wrong_store = es.clone_store(wrong_template, tmp_path / "wrong_copy.db")
    try:
        origin = es.ProbeOrigin.capture(runtime)
        assert origin.store_version == store.latest_version
        assert origin.header_sent is True
        assert origin.last_session == "s3"
        runtime.recall_for("预算")
        origin = es.ProbeOrigin.capture(runtime)
        baseline = runtime.thought.state.detach().clone()

        conditions = es.derive_probe_conditions(
            runtime, origin, normal_store=normal_store,
            fresh_store=fresh_store, wrong_store=wrong_store)
        assert conditions["normal"] is not runtime
        assert conditions["normal"].store is normal_store
        assert conditions["memory_off"].store is None
        assert conditions["fresh_state"].thought is None
        assert conditions["fresh_state"].store is fresh_store
        assert conditions["wrong_memory"].store is wrong_store
        assert conditions["memory_off"].thought.recalled_keys is None
        assert conditions["wrong_memory"].thought.recalled_keys is None
        assert torch.equal(conditions["normal"].thought.recalled_keys, origin.thought.recalled_keys)

        # The state is copied, not aliased.
        for name in ("normal", "memory_off", "wrong_memory"):
            assert conditions[name].thought is not runtime.thought
            assert (conditions[name].thought.state.data_ptr()
                    != runtime.thought.state.data_ptr())
            assert torch.allclose(conditions[name].thought.state, baseline)

        # Header, session, event clock, observation log and store version are
        # all part of the origin, not only one state tensor.
        for name in es.CONDITION_NAMES:
            clone = conditions[name]
            assert clone.event_tick == origin.event_tick
            assert clone.memory_tick == origin.memory_tick
            assert clone._stream_id == origin.stream_id
            assert clone._timeline_ids == ([] if name == "fresh_state" else list(origin.timeline_ids))
            assert clone.cognitive_tick == origin.cognitive_tick
            assert clone._header_sent is origin.header_sent
            assert clone._last_session == origin.last_session
            assert clone._last_observed == origin.last_observed
            assert set(clone._seen_event_ids) == set(origin.seen_event_ids)
            assert clone._observation_log == list(origin.observation_log)
            assert clone.latest_observation == origin.latest_observation
            assert clone.started_at == runtime.started_at
            assert clone.user_id == runtime.user_id
            assert clone.partition == runtime.partition
        assert normal_store.latest_version == origin.store_version
        assert fresh_store.latest_version == origin.store_version
        assert conditions["normal"].store.latest_version == origin.store_version
        assert conditions["fresh_state"].store.latest_version == origin.store_version
        assert conditions["wrong_memory"].store.latest_version == (
            wrong_store.latest_version)

        # Cloned state is independent in both directions.
        conditions["memory_off"].thought.state.add_(5.0)
        assert torch.allclose(conditions["normal"].thought.state, baseline)
        assert torch.allclose(conditions["wrong_memory"].thought.state, baseline)
        assert torch.allclose(runtime.thought.state, baseline)

        # A write by one condition cannot advance another condition's store.
        live_before = store.latest_version
        normal_before = normal_store.latest_version
        fresh_before = fresh_store.latest_version
        wrong_before = wrong_store.latest_version
        conditions["normal"].remember_turn("预算最后定了多少？", session_id="probe")
        assert normal_store.latest_version == normal_before + 1
        assert live_before == store.latest_version
        assert fresh_store.latest_version == fresh_before
        assert wrong_store.latest_version == wrong_before
        conditions["fresh_state"].remember_turn("问题", session_id="probe")
        assert fresh_store.latest_version == fresh_before + 1
        assert normal_store.latest_version == normal_before + 1
        assert wrong_store.latest_version == wrong_before
        conditions["memory_off"].remember_turn("问题", session_id="probe")
        assert conditions["memory_off"].store is None
        assert normal_store.latest_version == normal_before + 1
        runtime.remember_turn("预算最后定了多少？", session_id="probe")
        assert store.latest_version == live_before + 1
        assert normal_store.latest_version == normal_before + 1
        assert fresh_store.latest_version == fresh_before + 1
    finally:
        for opened in (normal_store, fresh_store, wrong_store,
                       wrong_template, store):
            opened.close()


def test_run_timeline_probes_share_one_origin(tmp_path):
    """The engine, not only the clone helper, must use one pre-probe origin."""
    from brain3.dialogue_memory import write_dialogue_facts
    from brain3.persistent_memory import PersistentMemoryStore

    runtime, tokenizer, _model, _torch = _make_runtime(tmp_path)
    store = PersistentMemoryStore(tmp_path / "own_engine.db", create=True)
    write_dialogue_facts(
        store,
        [{"sample_id": "seed", "events": [
            {"event_id": "seed_1", "session_id": "s1",
             "observed_time": "2027-03-01T10:00:00", "role": "user",
             "content": "预算三千块，后来改成两千八。", "train_target": False}]}],
        tokenizer, tokenizer_sha256=runtime.tokenizer_sha256, partition="entity_eval")
    runtime.bind_memory(store, partition="entity_eval")
    wrong_path = es.build_wrong_memory_template(
        tmp_path / "wrong_engine.db", tokenizer, partition="entity_eval")
    wrong_template = PersistentMemoryStore(wrong_path, create=False)
    try:
        result = es.run_timeline(
            runtime,
            timeline=[{"session_id": "s1",
                       "text": "我们这个项目叫城市夜光，预算三千块。"}],
            probes=[
                {"id": "p1", "question": "预算最后定了多少？",
                 "fact": es.BUDGET_FACT},
                {"id": "p2", "question": "预算最后定了多少？",
                 "fact": es.BUDGET_FACT},
            ],
            workdir=tmp_path, wrong_template=wrong_template,
            name="engine", purpose="test", max_chars=20)
        origins = {row["origin_store_version"] for row in result["probes"]}
        assert len(origins) == 1
        origin = origins.pop()
        for row in result["probes"]:
            assert row["conditions"]["normal"]["store_version_before"] == origin
            assert row["conditions"]["fresh_state"]["store_version_before"] == origin
            assert row["conditions"]["memory_off"]["store_version_before"] is None
            assert (row["conditions"]["wrong_memory"]["store_version_before"]
                    == row["wrong_store_version"])
        sequential = result["continuous_dialogue"]["probes"]
        assert len(sequential) == 2
        assert sequential[0]["store_version_before"] == origin
        # This fixture's fake runtime does not commit facts; the sequential
        # dialogue is a separate diagnostic, so its store version must never
        # move backwards or be invented. Real entity runtimes commit before
        # recall (covered by the runtime test).
        assert sequential[1]["store_version_before"] >= origin
        assert result["continuous_dialogue"]["purpose"] == (
            "sequential_dialogue_diagnostic")
    finally:
        wrong_template.close()
        store.close()


def test_corrected_answer_that_negates_the_old_value_passes():
    from eval_structured import grade_single

    fact = {
        "kind": "single", "value": 2800, "unit_aliases": ["元", "块"],
        "old_values": [3000], "old_aliases": ["三千"], "require_unit": True,
    }
    corrected = grade_single("不是三千，是两千八块。", fact)
    assert corrected["passed"] is True, corrected
    assert grade_single("三千块。", fact)["classification"] == "old_value"
    still_wrong = grade_single("不是两千八，是三千块。", fact)
    assert still_wrong["passed"] is False
