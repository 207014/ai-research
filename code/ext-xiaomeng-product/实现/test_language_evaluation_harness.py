import ast
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import types

import pytest

from language_evaluation_harness import (
    EvaluationPersistenceError,
    LanguageEvalCase,
    LanguageEvalManifest,
    LanguageEvalReport,
    LanguageEvalResult,
    LanguageEvaluationError,
    LanguageEvaluationRunner,
    LanguageObservation,
    LanguageObservationReport,
    LanguageObservationRunner,
)
from subject_organ_adapters import build_language_subject


TASKS = (
    "unseen_rewrite", "entity_continuity", "timeline",
    "causal_restatement", "correction_persistence",
)


def case(case_id, task, split="test", **kwargs):
    return LanguageEvalCase(
        case_id=case_id, split=split, task=task,
        input=kwargs.pop("input", {"context": case_id}),
        gold=kwargs.pop("gold", {"expected": case_id}), **kwargs,
    )


def test_case_and_manifest_are_frozen_hash_bound_and_split_safe(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("本地来源", encoding="utf-8")
    source_hash = __import__("hashlib").sha256(source.read_bytes()).hexdigest()
    item = case("rewrite-1", "unseen_rewrite", source_path=str(source), source_sha256=source_hash)
    manifest = LanguageEvalManifest(cases=(item,))
    assert len(manifest.manifest_hash) == 64
    assert manifest.from_dict(manifest.to_dict()).manifest_hash == manifest.manifest_hash
    with pytest.raises(FrozenInstanceError):
        item.case_id = "changed"
    with pytest.raises(LanguageEvaluationError, match="content hash leaks"):
        LanguageEvalManifest(cases=(
            case("a", "timeline", split="train", content_sha256="a" * 64),
            case("b", "timeline", split="test", content_sha256="a" * 64),
        ))
    with pytest.raises(LanguageEvaluationError, match="unsupported fields"):
        LanguageEvalCase.from_dict({**item.to_dict(), "unexpected": True})


def test_manifest_rejects_source_hash_mismatch_and_duplicate_case_ids(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("内容", encoding="utf-8")
    with pytest.raises(LanguageEvaluationError, match="hash mismatch"):
        case("x", "timeline", source_path=str(source), source_sha256="0" * 64)
    same = case("same", "timeline")
    with pytest.raises(LanguageEvaluationError, match="case_id"):
        LanguageEvalManifest(cases=(same, same))


def test_runner_requires_explicit_subject_or_expression():
    manifest = LanguageEvalManifest(cases=(case("x", "timeline"),))
    with pytest.raises(LanguageEvaluationError, match="subject or expression"):
        LanguageEvaluationRunner(manifest)


def test_runner_without_verifier_is_inconclusive_and_preserves_five_tasks():
    manifest = LanguageEvalManifest(cases=tuple(case(task, task) for task in TASKS))
    runner = LanguageEvaluationRunner(manifest, expression=lambda item: "结构上可见的输出")
    report = runner.run(config={"mode": "contract"})
    assert report.verdict == "INCONCLUSIVE"
    assert [item.task for item in report.results] == list(TASKS)
    assert all(item.verdict == "INCONCLUSIVE" for item in report.results)
    assert all(item.reason == "no explicit semantic verifier" for item in report.results)


def test_runner_uses_injected_verifier_and_keeps_evidence_explicit():
    manifest = LanguageEvalManifest(cases=(case("timeline-1", "timeline"),))

    def verify(item, output):
        return {"verified": output == "正确输出", "gold_case": item.case_id}

    runner = LanguageEvaluationRunner(
        manifest, expression=lambda item: "正确输出",
        verifiers={"timeline": verify},
        model_identity="model-identity",
        checkpoint_sha256="c" * 64,
        artifact_sha256="a" * 64,
    )
    result = runner.run().results[0]
    assert result.verdict == "PASS"
    assert result.evidence["verified"] is True
    assert result.evidence["gold_case"] == "timeline-1"
    assert result.model_identity == "model-identity"
    assert result.checkpoint_sha256 == "c" * 64
    assert result.artifact_sha256 == "a" * 64


def test_runner_fails_closed_on_invalid_output_and_bad_verifier():
    manifest = LanguageEvalManifest(cases=(case("bad", "timeline"),))
    invalid = LanguageEvaluationRunner(manifest, expression=lambda item: "<UNK>").run().results[0]
    assert invalid.verdict == "FAIL"
    assert "structural integrity" in invalid.reason

    bad_verifier = LanguageEvaluationRunner(
        manifest, expression=lambda item: "正常输出",
        verifiers={"timeline": lambda item, output: {"evidence": True}},
    ).run().results[0]
    assert bad_verifier.verdict == "INCONCLUSIVE"
    assert "boolean evidence" in bad_verifier.reason


def test_subject_runner_records_plan_revision_and_topology_provenance():
    subject = build_language_subject("eval-subject", include_growth_organs=True)
    manifest = LanguageEvalManifest(cases=(case("subject-1", "entity_continuity", input="用户输入"),))
    result = LanguageEvaluationRunner(manifest, subject=subject).run().results[0]
    assert result.verdict == "INCONCLUSIVE"
    assert result.subject_id == "eval-subject"
    assert result.subject_revision == 1
    assert isinstance(result.plan_id, str) and len(result.plan_id) == 64
    assert isinstance(result.topology_hash, str) and len(result.topology_hash) == 64


def test_observation_report_preserves_actual_output_and_is_hash_bound(tmp_path):
    observation = LanguageObservation(
        turn_id=1, input_text="自由输入", raw_model_output="实际原始输出",
        output_content=None, output_source="abstain", output_status="ABSTAINED",
        subject_id="subject", subject_revision=1, plan_id="a" * 64,
        topology_hash="b" * 64, structural_integrity=False,
        human_review_status="PENDING", reason="output failed structural integrity gate",
    )
    report = LanguageObservationReport(subject_id="subject", observations=(observation,))
    path = tmp_path / "observations.json"
    report.save(path)
    restored = LanguageObservationReport.load(path)
    assert restored.to_dict() == report.to_dict()
    assert restored.observations[0].raw_model_output == "实际原始输出"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["observations"][0]["raw_model_output"] = "篡改"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(EvaluationPersistenceError, match="hash mismatch"):
        LanguageObservationReport.load(path)


def test_observation_runner_records_subject_provenance_without_gold_answer():
    subject = build_language_subject("observation-subject", include_growth_organs=True)
    runner = LanguageObservationRunner(subject)
    observation = runner.observe("自然输入")
    assert observation.input_text == "自然输入"
    assert observation.raw_model_output is None
    assert observation.output_status == "ABSTAINED"
    assert observation.semantic_understanding is False
    assert observation.subject_revision == 1
    assert len(observation.plan_id) == 64
    assert observation.human_review_status == "PENDING"


def test_observation_runner_preserves_invalid_raw_output_from_injected_cortex():
    subject = build_language_subject("observation-raw", include_growth_organs=True)
    subject.organs["language_cortex"]._expression = lambda intent, state: {
        "source": "internal_expression", "content": "字字字字",
    }
    observation = LanguageObservationRunner(subject).observe("输入")
    assert observation.output_status == "ABSTAINED"
    assert observation.raw_model_output == "字字字字"
    assert observation.output_content is None
    assert "structural integrity" in observation.reason


def test_observation_runner_uses_legacy_model_raw_output_fallback():
    expression = types.SimpleNamespace(content=None, source="abstain", status="ABSTAINED")
    receipt = types.SimpleNamespace(expression=expression, revision=4, events=(), error="")

    class LegacyModel:
        last_raw_output = "旧模型原始输出"

    class LegacyCortex:
        last_output_trace = None
        _model = LegacyModel()

    class Subject:
        subject_id = "legacy-observation"
        organs = {"language_cortex": LegacyCortex()}

        def tick(self, *, user, expression):
            assert user == "输入"
            assert expression is True
            return receipt

        def plan_snapshot(self):
            return {"plan_id": "a" * 64, "topology_hash": "b" * 64}

    observation = LanguageObservationRunner(Subject()).observe("输入")
    assert observation.raw_model_output == "旧模型原始输出"
    assert observation.output_status == "ABSTAINED"
    assert observation.output_content is None


def test_report_roundtrip_hash_and_tamper_rejection(tmp_path):
    result = LanguageEvalResult(
        case_id="x", split="test", task="timeline", verdict="INCONCLUSIVE",
        reason="no verifier", evidence={"verified": False}, raw_output="输出",
    )
    report = LanguageEvalReport(manifest_hash="a" * 64, results=(result,), config={"seed": 1})
    path = tmp_path / "report.json"
    report.save(path)
    assert LanguageEvalReport.load(path).to_dict() == report.to_dict()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["results"][0]["reason"] = "tampered"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(EvaluationPersistenceError, match="hash mismatch"):
        LanguageEvalReport.load(path)


def test_cli_read_mismatch_returns_complete_inconclusive_record(tmp_path):
    import language_learning_runtime as runtime
    source = tmp_path / "source.txt"
    source.write_text("原文", encoding="utf-8")
    state = tmp_path / "subject.json"
    reading = tmp_path / "reading.json"
    args = runtime._parse_args([
        "--read-file", str(source), "--state", str(state),
        "--reading-state", str(reading), "--chunk-size", "1",
    ])
    subject, reader = runtime._restore_or_build(args)
    runtime._read_selected(args, subject, reader)
    source.write_text("被篡改", encoding="utf-8")
    args = runtime._parse_args([
        "--read-file", str(source), "--state", str(state),
        "--reading-state", str(reading), "--chunk-size", "1",
    ])
    subject, reader = runtime._restore_or_build(args)
    result = runtime._read_selected(args, subject, reader)
    assert result["status"] == "INCONCLUSIVE"
    assert "document identity mismatch" in result["error"]
    assert "events_committed" in result and result["events_committed"] == 0
    assert "subject_revision" in result


def test_report_verdict_is_fail_closed():
    fail = LanguageEvalResult(case_id="x", split="test", task="timeline", verdict="FAIL")
    inconclusive = LanguageEvalResult(case_id="y", split="test", task="timeline", verdict="INCONCLUSIVE")
    assert LanguageEvalReport(manifest_hash="a" * 64, results=(fail, inconclusive,)).verdict == "FAIL"
    assert LanguageEvalReport(manifest_hash="a" * 64, results=(inconclusive,)).verdict == "INCONCLUSIVE"


def test_report_rejects_declared_verdict_mismatch():
    result = LanguageEvalResult(case_id="x", split="test", task="timeline", verdict="PASS")
    report = LanguageEvalReport(manifest_hash="a" * 64, results=(result,))
    raw = report.to_dict()
    raw["verdict"] = "FAIL"
    with pytest.raises(EvaluationPersistenceError, match="verdict mismatch"):
        LanguageEvalReport.from_dict(raw)


def test_forbidden_modules_are_not_imported_by_harness():
    source_path = Path(__file__).with_name("language_evaluation_harness.py")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("conversation_handler", "knowledge_retriever", "language_engine",
                 "retrieval", "templates", "tts", "audio", "visual")
    assert not any(any(part == banned or part.startswith(banned + ".")
                       for banned in forbidden for part in name.split("."))
                   for name in imported)
