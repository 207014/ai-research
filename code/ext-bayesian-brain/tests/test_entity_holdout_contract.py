"""Contract checks for the hand-authored entity holdout.

This test does not run a model. It validates the author's answer/rejection
examples against the existing typed grader and checks literal contamination
against the recovered training JSONL files. Semantic independence still needs
human review; exact text checks cannot prove it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _holdout() -> dict:
    return json.loads((ROOT / "eval" / "entity_holdout.json").read_text(encoding="utf-8"))


def test_holdout_author_examples_meet_literal_contract_without_semantic_claim():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_structured as es

    data = _holdout()
    assert data["schema"] == es.HOLDOUT_SCHEMA
    assert data["training_prohibited"] is True
    assert data["checkpoint_selection"] is False
    assert len(data["timeline"]) >= 20
    assert len({turn["session_id"] for turn in data["timeline"]}) >= 4
    assert len(data["probes"]) >= 20
    assert len({probe["id"] for probe in data["probes"]}) == len(data["probes"])
    for probe in data["probes"]:
        review = probe["review"]
        for index in review["evidence_event_indices"]:
            assert 0 <= index < len(data["timeline"])
        fact = es.validate_fact_spec(probe["fact"])
        graded = es.grade_fact(review["author_answer"], fact)
        assert graded["literal_passed"], probe["id"]
        assert graded["semantic_verified"] is False
        if fact["kind"] in {"set", "relation", "datetime"}:
            assert graded["semantic_review_required"] and not graded["passed"]
        for rejected in review["reject_answers"]:
            assert not es.grade_fact(rejected, fact)["literal_passed"], (probe["id"], rejected)


def test_holdout_has_no_exact_timeline_question_or_author_answer_in_recovered_training():
    data = _holdout()
    paths = [ROOT / "data" / "unified" / "complete_span_train.jsonl",
             ROOT / "data" / "unified" / "train_with_cot.jsonl"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip("recovered training files unavailable: " + ", ".join(missing))
    texts = [path.read_text(encoding="utf-8", errors="strict") for path in paths]
    literals = [turn["text"] for turn in data["timeline"]]
    literals += [probe["question"] for probe in data["probes"]]
    literals += [probe["review"]["author_answer"] for probe in data["probes"]]
    hits = [literal for literal in literals
            if len(literal) >= 8 and any(literal in text for text in texts)]
    assert not hits, "exact holdout literals found in recovered training data: " + repr(hits[:5])
