"""Tiny-runtime contract for continuous language experience.

This test is deliberately an evidence-boundary test.  It proves that a small
continuous lesson follows the same F and memory path through a real update and
reload.  It does not claim that a randomly initialised tiny model has learned
general language; delayed and unseen-combination probes are recorded as
independent probes and remain uninterpreted by the test.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.continuous import Brain3Runtime
from brain3.language_probe import (
    LANGUAGE_PROBE_MANIFEST,
    PROBE_MANIFEST_SCHEMA,
    REFERENCE_HISTORY_END_EVENT_TICK,
    language_probe_manifest,
    run_language_probes,
    score_language_probe,
)
from brain3.learning_stages import LearningStage
from brain3.persistent_memory import PersistentMemoryStore
from brain3.checkpoint import tokenizer_hash
from tests.test_runtime_loop import make_runtime
from tools.teach_dialogue import OnlineDialogueTrainer

LANGUAGE_TEST_SEED = 20261027


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_lesson(tmp_path: Path, *, with_store: bool = True):
    """Prepare one temporary checkpoint and one bound Memory store."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(LANGUAGE_TEST_SEED)
        runtime, tokenizer, _model, store = make_runtime(
            tmp_path, with_store=with_store)
    checkpoint = tmp_path / "dialogue.pt"
    tokenizer_path = tmp_path / "tok.json"
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"

    # The fixture extends its tokenizer in memory so the tiny model has a few
    # real Chinese token identities.  Persist that exact tokenizer and bind
    # the temporary checkpoint to its actual Memory identity before opening the
    # online trainer.  This remains a test-only root and never touches the
    # active Brain3 checkpoint.
    tokenizer.save(str(tokenizer_path))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state["tokenizer_hash"] = tokenizer_hash(str(tokenizer_path))
    if store is not None:
        state.setdefault("extra", {})["persistent_memory"] = {
            "schema": "brain3-persistent-memory/v5",
            "store_uuid": store.store_uuid,
            "latest_version": int(store.latest_version),
            "transaction_id": None,
        }
    torch.save(state, checkpoint)

    trainer = OnlineDialogueTrainer(
        runtime=runtime,
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path,
        snapshot_path=snapshot,
        output_path=output,
        device="cpu",
    )
    return trainer, runtime, store, checkpoint, tokenizer_path, snapshot, output


def _reload_trainer(
    *,
    store_path: Path,
    checkpoint: Path,
    tokenizer_path: Path,
    snapshot: Path,
    output: Path,
):
    """Reload the same model, Memory and live snapshot as a fresh process."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_identity = hashlib.sha256(
        tokenizer.to_str().encode("utf-8")
    ).hexdigest()
    runtime = Brain3Runtime(
        model,
        tokenizer,
        None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False,
        ticks=2,
        max_new_tokens=4,
        user_id="u1",
        started_at="2027-03-02T10:00:00",
        tokenizer_sha256=tokenizer_identity,
    )
    runtime.checkpoint_sha256 = _sha256(checkpoint)
    store = PersistentMemoryStore(store_path, create=False)
    runtime.bind_memory(store)
    trainer = OnlineDialogueTrainer(
        runtime=runtime,
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path,
        snapshot_path=snapshot,
        output_path=output,
        device="cpu",
    )
    runtime.restore(snapshot)
    return trainer, runtime, store


def _assert_lesson_row(row: dict, *, question: str, feedback: str, target: str):
    events = row["events"]
    assert [event["role"] for event in events] == [
        "user", "assistant", "user", "assistant"
    ]
    assert [event["content"] for event in events] == [
        question,
        events[1]["content"],
        feedback,
        target,
    ]
    # Teaching rows use the stable lesson roles; the runtime observation log
    # keeps the more detailed endogenous/user_assertion provenance separately.
    assert [event["source"] for event in events] == [
        "question", "endogenous", "teacher_feedback", "teacher"
    ]
    assert row["teaching"]["credit_assignment"]["event_count"] == 4
    assert row["teaching"]["credit_assignment"]["mode"] == (
        "connected_live_span"
    )


def test_language_probe_manifest_is_fixed_and_scored_as_observation(
    tmp_path: Path,
):
    manifest = language_probe_manifest()
    assert manifest["schema"] == PROBE_MANIFEST_SCHEMA
    assert [item["split"] for item in manifest["probes"]] == [
        *(["delayed_probe"] * 5),
        *(["paraphrase_probe"] * 5),
        *(["cross_context_probe"] * 5),
    ]
    assert len(manifest["probes"]) == 15
    assert len({item["probe_id"] for item in manifest["probes"]}) == 15
    assert all(item["source_event_ticks"] for item in manifest["probes"])
    assert "observed_time" not in manifest["probes"][0]
    assert manifest["protocol"]["execution"] == (
        "single_ordered_continuous_trajectory"
    )
    assert manifest["protocol"]["reference_history_end_event_tick"] == (
        REFERENCE_HISTORY_END_EVENT_TICK
    )
    assert manifest["protocol"]["wall_clock_delay_available"] is False

    scored = score_language_probe(
        LANGUAGE_PROBE_MANIFEST[0], "我叫小梦。", ("evidence-1",)
    )
    assert scored["literal_passed"] is True
    assert scored["semantic_status"] == "unreviewed"
    assert scored["recalled"] == ["evidence-1"]

    receipt = tmp_path / "language_probe_manifest.json"
    receipt.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    assert json.loads(receipt.read_text(encoding="utf-8")) == manifest


def test_continuous_language_lesson_updates_one_f_and_survives_reload(
    tmp_path: Path,
):
    (
        trainer,
        runtime,
        store,
        checkpoint,
        tokenizer_path,
        snapshot,
        output,
    ) = _prepare_lesson(tmp_path)
    try:
        session = "language_lesson"
        before_step = trainer.global_step
        before_version = store.latest_version

        # Lesson 1: a short shared textual scene, endogenous attempt, then an
        # immediate adult expansion.  The attempt is generated by the live F;
        # it is never replaced by a test answer.
        question_1 = "小梦用户"
        feedback_1 = "对，小梦用户。"
        target_1 = "小梦用户。"
        first_attempt = trainer.dialogue_turn(
            question_1,
            session_id=session,
            observed_time="2027-03-02T10:00:01",
        )
        assert isinstance(first_attempt.reply, str)
        assert trainer._credit_span_open is True
        assert runtime.thought is not None
        assert runtime.thought.state.requires_grad
        timeline_before_feedback = list(runtime._timeline_ids)

        first = trainer.dialogue_turn(
            feedback_1,
            session_id=session,
            observed_time="2027-03-02T10:00:02",
            teacher_target=target_1,
        )
        assert isinstance(first.reply, str)
        assert trainer.global_step == before_step + 1
        assert store.latest_version == before_version + 1
        assert len(runtime._timeline_ids) > len(timeline_before_feedback)
        assert runtime._timeline_ids[: len(timeline_before_feedback)] == (
            timeline_before_feedback
        )
        first_row = trainer.last_dialogue_row
        assert first_row is not None
        _assert_lesson_row(
            first_row, question=question_1, feedback=feedback_1, target=target_1
        )
        first_receipt = first_row["teaching"]["online_update"]
        assert first_receipt["parameter_digest_before"] != first_receipt[
            "parameter_digest_after"
        ]
        assert first_receipt["token_count_basis"] == "runtime_advance_tokens"

        # Lesson 2 introduces another fact from the recorded course history
        # while keeping the same live ThoughtState and the same Memory.
        question_2 = "1+1等于多少？"
        feedback_2 = "1+1等于2。"
        target_2 = "1+1等于2。"
        second_attempt = trainer.dialogue_turn(
            question_2,
            session_id=session,
            observed_time="2027-03-02T10:00:03",
        )
        assert isinstance(second_attempt.reply, str)
        second = trainer.dialogue_turn(
            feedback_2,
            session_id=session,
            observed_time="2027-03-02T10:00:04",
            teacher_target=target_2,
        )
        assert isinstance(second.reply, str)
        assert trainer.global_step == before_step + 2
        assert store.latest_version == before_version + 2
        second_row = trainer.last_dialogue_row
        assert second_row is not None
        _assert_lesson_row(
            second_row, question=question_2, feedback=feedback_2, target=target_2
        )
        second_receipt = second_row["teaching"]["online_update"]
        assert second_receipt["parameter_digest_before"] != second_receipt[
            "parameter_digest_after"
        ]
        # Compare adjacent points in this one chronological history.  The
        # first lesson's resulting F is the second lesson's starting F.
        assert first_receipt["parameter_digest_after"] == second_receipt[
            "parameter_digest_before"
        ]
        assert second_receipt["global_step"] == before_step + 2

        # The durable artifacts describe the same one lesson stream.
        rows = [
            json.loads(line)
            for line in output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 2
        assert [row["sample_id"] for row in rows] == [
            first_row["sample_id"],
            second_row["sample_id"],
        ]
        manifest = json.loads(
            (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["row_count"] == 2
        assert manifest["checkpoint_sha256"] == _sha256(checkpoint)
        assert manifest["snapshot_sha256"] == _sha256(snapshot)
        assert manifest["memory_store_uuid"] == store.store_uuid
        assert manifest["memory_latest_version"] == store.latest_version
        assert not Path(str(snapshot) + ".online_pending").exists()

        # Reload the same checkpoint and Memory, then restore the single live
        # snapshot.  The values and timeline must be the same before any new
        # probe is allowed to run.
        saved_state = runtime.thought.state.detach().clone()
        saved_timeline = list(runtime._timeline_ids)
        reloaded_trainer, reloaded_runtime, reloaded_store = _reload_trainer(
            store_path=store.path,
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            snapshot=snapshot,
            output=output,
        )
        try:
            assert reloaded_store.store_uuid == store.store_uuid
            assert reloaded_store.latest_version == store.latest_version
            assert torch.allclose(reloaded_runtime.thought.state, saved_state)
            assert reloaded_runtime._timeline_ids == saved_timeline
            assert reloaded_runtime.thought.memory_version == store.latest_version

            # Both fixed probes are ordinary turns on this same reloaded F.
            # They deliberately do not create a third update or Memory
            # version.  The receipt stores raw replies and literal observations;
            # it does not turn a match into a semantic language claim.
            probe_step = reloaded_trainer.global_step
            probe_memory_version = reloaded_store.latest_version
            probe_results = run_language_probes(
                reloaded_runtime,
                session_id=session,
                observed_at_provider=lambda: "2027-03-05T10:00:00",
                reference_history_complete=False,
            )
            for index, (result, probe) in enumerate(
                zip(probe_results, LANGUAGE_PROBE_MANIFEST)
            ):
                assert result["observation"]["question"] == probe.question
                assert 0 < result["runtime"]["f_token_count"] <= probe.f_token_budget
                assert result["runtime"]["trajectory_index"] == index
                assert result["runtime"]["observed_at"] == "2027-03-05T10:00:00"
                assert result["runtime"]["delay_measurement"] == (
                    "unavailable_without_reference_history"
                )
                assert result["runtime"]["events_since_sources"] is None
                result["runtime"]["checkpoint_sha256"] = _sha256(checkpoint)

            assert reloaded_trainer.global_step == probe_step
            assert reloaded_store.latest_version == probe_memory_version
            assert reloaded_trainer.global_step == before_step + 2
            assert reloaded_store.latest_version == store.latest_version
            assert reloaded_runtime.thought is not None
            assert reloaded_runtime.thought.memory_version == reloaded_store.latest_version
            assert len(probe_results) == len(LANGUAGE_PROBE_MANIFEST)
            assert [item["observation"]["probe_id"] for item in probe_results] == [
                probe.probe_id for probe in LANGUAGE_PROBE_MANIFEST
            ]
            assert all(
                item["observation"]["semantic_status"] == "unreviewed"
                for item in probe_results
            )
            probe_receipt = {
                "schema": PROBE_MANIFEST_SCHEMA,
                "manifest": language_probe_manifest(),
                "seed": LANGUAGE_TEST_SEED,
                "checkpoint_sha256": _sha256(checkpoint),
                "tokenizer_sha256": tokenizer_hash(str(tokenizer_path)),
                "device": "cpu",
                "max_new_tokens": language_probe_manifest()["protocol"][
                    "max_new_tokens"
                ],
                "memory_store_uuid": reloaded_store.store_uuid,
                "memory_version": reloaded_store.latest_version,
                "global_step": reloaded_trainer.global_step,
                "results": probe_results,
            }
            receipt_path = tmp_path / "language_probe_receipt.json"
            receipt_path.write_text(
                json.dumps(probe_receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            persisted_receipt = json.loads(
                receipt_path.read_text(encoding="utf-8")
            )
            assert persisted_receipt["manifest"] == language_probe_manifest()
            assert persisted_receipt["seed"] == LANGUAGE_TEST_SEED
            assert len(persisted_receipt["results"]) == 15
            assert all(
                0 < item["runtime"]["f_token_count"]
                <= item["runtime"]["f_token_budget"]
                for item in persisted_receipt["results"]
            )
        finally:
            reloaded_store.close()
    finally:
        store.close()


def test_memory_off_control_keeps_one_f_update_without_live_memory_access(
    tmp_path: Path,
):
    """Memory-off is a probe condition, while checkpoint lineage stays bound."""
    trainer, runtime, store, checkpoint, _tokenizer_path, snapshot, output = (
        _prepare_lesson(tmp_path, with_store=False)
    )
    assert store is None
    before_step = trainer.global_step
    first = trainer.dialogue_turn(
        "小梦用户", session_id="memory_off", observed_time="2027-03-02T11:00:01"
    )
    assert isinstance(first.reply, str)
    result = trainer.dialogue_turn(
        "对，小梦用户。", session_id="memory_off",
        observed_time="2027-03-02T11:00:02", teacher_target="小梦用户。",
    )
    assert isinstance(result.reply, str)
    assert trainer.global_step == before_step + 1
    assert trainer.last_update is not None
    assert trainer.last_update["parameter_digest_before"] != (
        trainer.last_update["parameter_digest_after"]
    )
    assert runtime.store is None
    rows = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["teaching"]["memory_store_uuid"] is None
    assert rows[0]["teaching"]["memory_version"] is None
    manifest = json.loads(
        (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["memory_store_uuid"] is None
    assert manifest["memory_latest_version"] is None
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint_state["extra"]["persistent_memory"]["store_uuid"] == "store-uuid"
    assert not Path(str(snapshot) + ".online_pending").exists()
    assert _sha256(checkpoint) == manifest["checkpoint_sha256"]


def test_reset_each_event_training_control_cuts_live_credit_without_an_update(
    tmp_path: Path,
):
    """Resetting the live timeline is a probe ablation, not a hidden repair."""
    trainer, runtime, store, _checkpoint, _tokenizer_path, snapshot, output = (
        _prepare_lesson(tmp_path, with_store=True)
    )
    try:
        before_step = trainer.global_step
        before_version = store.latest_version
        trainer.dialogue_turn(
            "预算三千块", session_id="reset_probe", observed_time="2027-03-02T12:00:01"
        )
        runtime.reset_thought()
        with pytest.raises(RuntimeError, match="completed user→assistant turn"):
            trainer.dialogue_turn(
                "对，预算是三千块。", session_id="reset_probe",
                observed_time="2027-03-02T12:00:02",
                teacher_target="预算是三千块。",
            )
        assert trainer.global_step == before_step
        assert store.latest_version == before_version
        assert not output.exists()
        assert snapshot.exists()
        assert not Path(str(snapshot) + ".online_pending").exists()
    finally:
        store.close()


def test_exact_surface_repeat_keeps_each_lesson_identity_and_memory_evidence(
    tmp_path: Path,
):
    """Repeated wording is recorded as separate experiences, never deduplicated."""
    trainer, _runtime, store, _checkpoint, _tokenizer_path, _snapshot, output = (
        _prepare_lesson(tmp_path, with_store=True)
    )
    try:
        for index in range(2):
            session = "repeat_surface"
            observed = f"2027-03-02T13:00:0{index + 1}"
            trainer.dialogue_turn(
                "小梦用户", session_id=session, observed_time=observed
            )
            trainer.dialogue_turn(
                "对，小梦用户。", session_id=session,
                observed_time=observed, teacher_target="小梦用户。",
            )
        rows = [
            json.loads(line)
            for line in output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 2
        assert len({row["sample_id"] for row in rows}) == 2
        event_ids = [
            event["event_id"] for row in rows for event in row["events"]
        ]
        assert len(event_ids) == len(set(event_ids))
        feedback_ids = [row["events"][2]["event_id"] for row in rows]
        evidence = store.connection.execute(
            "SELECT source_metadata_json FROM evidence_objects "
            "WHERE json_extract(source_metadata_json,'$.source_event_id') IN (?,?)",
            tuple(feedback_ids),
        ).fetchall()
        assert len(evidence) >= 2
    finally:
        store.close()


def test_irrelevant_feedback_is_persisted_but_target_remains_explicit(
    tmp_path: Path,
):
    """An unrelated feedback string is durable evidence, not a language claim.

    The condition deliberately mixes feedback semantics with memory writing:
    it checks that the unrelated text reaches the row and Memory evidence while
    the only corrected response is the explicit ``teacher_target``.  No reply
    quality or behavioural generalisation is inferred from this update.
    """
    (
        trainer,
        runtime,
        store,
        checkpoint,
        _tokenizer_path,
        snapshot,
        output,
    ) = _prepare_lesson(tmp_path)
    try:
        before_step = trainer.global_step
        before_version = store.latest_version
        question = "预算三千块"
        irrelevant_feedback = "窗外今天下雨。"
        explicit_target = "预算是三千块。"
        trainer.dialogue_turn(
            question,
            session_id="irrelevant_feedback",
            observed_time="2027-03-04T11:00:01",
        )
        result = trainer.dialogue_turn(
            irrelevant_feedback,
            session_id="irrelevant_feedback",
            observed_time="2027-03-04T11:00:02",
            teacher_target=explicit_target,
        )
        assert isinstance(result.reply, str)
        assert trainer.global_step == before_step + 1
        assert store.latest_version == before_version + 1
        row = trainer.last_dialogue_row
        assert row is not None
        _assert_lesson_row(
            row,
            question=question,
            feedback=irrelevant_feedback,
            target=explicit_target,
        )
        events = row["events"]
        feedback_event = events[2]
        target_event = events[3]
        assert feedback_event["content"] == irrelevant_feedback
        assert feedback_event["source"] == "teacher_feedback"
        assert feedback_event["train_target"] is False
        assert target_event["content"] == explicit_target
        assert target_event["source"] == "teacher"
        assert target_event["train_target"] is True
        assert row["teaching"]["credit_assignment"]["target_event_id"] == (
            target_event["event_id"])
        update = row["teaching"]["online_update"]
        assert update["parameter_digest_before"] != update[
            "parameter_digest_after"]
        assert int(update["token_count"]) > 0

        evidence = store.connection.execute(
            "SELECT evidence_id, text, source_metadata_json "
            "FROM evidence_objects WHERE "
            "json_extract(source_metadata_json,'$.source_event_id')=?",
            (feedback_event["event_id"],),
        ).fetchall()
        assert evidence
        feedback_clause = irrelevant_feedback.rstrip("。！？!?；;\\n")
        assert any(item["text"] == feedback_clause for item in evidence)
        assert all(json.loads(item["source_metadata_json"])["source_event_id"]
                   == feedback_event["event_id"] for item in evidence)
        assert row["teaching"]["memory_version"] == store.latest_version
        assert row["teaching"]["memory_store_uuid"] == store.store_uuid
        assert _sha256(checkpoint) == update["checkpoint_sha256"]
        assert not Path(str(snapshot) + ".online_pending").exists()
        assert output.is_file()
        # The test records the mixed memory/feedback condition only; it does
        # not interpret the model's free reply as evidence of learning.
        assert runtime.store is store
    finally:
        store.close()
