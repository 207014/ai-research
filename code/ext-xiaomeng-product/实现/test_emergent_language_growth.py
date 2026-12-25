import ast
import hashlib
import json
import sys
from dataclasses import FrozenInstanceError, is_dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from digital_neuron_graph import DigitalNeuronGraph  # noqa: E402
from emergent_language_growth import (  # noqa: E402
    ActivityEpisode,
    GrowthBudgetExceeded,
    GrowthProposal,
    GrowthRevisionConflict,
    GrowthValidationError,
    LanguageGrowthEngine,
    LanguageUnitCandidate,
)
from language_growth_ablation import (  # noqa: E402
    AblationEpisode,
    ComposeAblationEvaluator,
)


GRAPH_EVIDENCE = {
    "evidence_refs": ("graph-ref-1", "graph-ref-2"),
    "support": ("graph-support",),
    "counterexamples": ("graph-counterexample",),
    "holdout_markers": ("graph-holdout",),
}


def episode(
    number,
    units,
    *,
    subject="subject-a",
    context="context-a",
    error_before=2.0,
    error_after=1.0,
    cost_before=2.0,
    cost_after=1.0,
):
    return ActivityEpisode(
        subject_id=subject,
        episode_id=f"episode-{number}",
        stream_id=f"stream-{number}",
        ordered_units=tuple(units),
        context_id=context,
        prediction_error_before=error_before,
        prediction_error_after=error_after,
        encoding_cost_before=cost_before,
        encoding_cost_after=cost_after,
        evidence_ref=f"evidence-{number}",
    )


def graph_node(graph, kind, vector):
    mutation = graph.propose_mutation(
        "CREATE",
        payload={"node_kind": kind, "latent_state": vector, "scope": graph.subject_id},
        lifecycle="VERIFIED",
        **GRAPH_EVIDENCE,
    )
    graph.commit_mutation(mutation)
    return graph.nodes[-1]


def pair_candidate(engine, first, second):
    matches = [
        item
        for item in engine.candidates
        if item.operation == "COMPOSE" and item.source_unit_ids == (first, second)
    ]
    assert len(matches) == 1
    return matches[0]


def add_compose_evidence(engine, first, second):
    engine.add_episode(episode(1, (first, second), context="context-1"))
    engine.add_episode(episode(2, (first, second), context="context-2"))
    engine.add_episode(episode(3, (first, second), context="context-3"))
    # Both sources occur but the exact adjacent ordering does not.  This is a
    # structural counterfactual, not a claim about what either unit means.
    engine.add_episode(episode(4, (second, first), context="context-4"))


def add_replaceable_observations(engine, first, second):
    number = 20
    for context, left, right in (("context-x", "left-x", "right-x"), ("context-y", "left-y", "right-y")):
        for unit in (first, second):
            engine.add_episode(episode(number, (left, unit, right), context=context))
            number += 1


def add_compose_ablation(engine, candidate):
    evaluator = ComposeAblationEvaluator()
    direction = evaluator._direction(
        __import__("language_growth_ablation")._digest({
            "candidate_id": candidate.candidate_id,
            "source_unit_ids": list(candidate.source_unit_ids),
        }),
        1,
    )
    token = lambda label: hashlib.sha256(label.encode()).hexdigest()
    record = evaluator.evaluate(
        candidate_id=candidate.candidate_id, source_unit_ids=candidate.source_unit_ids,
        train=(AblationEpisode(token("train-episode"), token("train-context"), token("train-content"), (0.0,), direction),),
        holdout=(AblationEpisode(token("holdout-episode"), token("holdout-context"), token("holdout-content"), (0.0,), direction),),
        model_digest=token("model"), graph_digest=token("graph"),
        evidence_refs=("ablation-evidence-1", "ablation-evidence-2"),
    )
    assert record.mean_prediction_improvement > 0
    engine.record_compose_ablation(record)
    return record


def test_contract_types_are_frozen_and_stable_ids_are_sha256():
    activity = episode(1, ("u-1", "u-2"))
    assert is_dataclass(ActivityEpisode)
    assert ActivityEpisode.__dataclass_params__.frozen
    with pytest.raises(FrozenInstanceError):
        activity.context_id = "different"

    engine = LanguageGrowthEngine(subject_id="subject-a")
    engine.add_episode(activity)
    candidate = engine.candidates[0]
    assert isinstance(candidate, LanguageUnitCandidate)
    assert LanguageUnitCandidate.__dataclass_params__.frozen
    expected = hashlib.sha256(
        json.dumps(candidate.identity_content(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert candidate.candidate_id == expected


def test_adjacent_units_need_three_independent_episodes_and_duplicates_are_idempotent():
    engine = LanguageGrowthEngine(subject_id="subject-a")
    first = episode(1, ("u-1", "u-2"))
    engine.add_episode(first)
    candidate = engine.candidates[0]
    assert candidate.independent_episodes == 1
    assert candidate.status == "CANDIDATE"
    with pytest.raises(GrowthValidationError):
        engine.propose_compose(candidate.candidate_id, graph_parent_revision=0)

    before = engine.snapshot()
    assert engine.add_episode(first) == ()
    assert engine.snapshot() == before

    engine.add_episode(episode(2, ("u-1", "u-2"), context="context-b"))
    engine.add_episode(episode(3, ("u-1", "u-2"), context="context-c"))
    candidate = pair_candidate(
        engine,
        hashlib.sha256(json.dumps({"opaque_unit": "u-1", "subject_id": "subject-a"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        hashlib.sha256(json.dumps({"opaque_unit": "u-2", "subject_id": "subject-a"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    )
    assert candidate.independent_episodes == 3
    assert candidate.status == "SHADOW"
    # Positive observations alone are insufficient: a structural
    # counterfactual is also an explicit proposal gate.
    with pytest.raises(GrowthValidationError):
        engine.propose_compose(candidate.candidate_id, graph_parent_revision=0)


def test_order_is_structural_and_shuffled_order_does_not_share_candidate_counts():
    engine = LanguageGrowthEngine(subject_id="subject-a")
    engine.add_episode(episode(1, ("u-1", "u-2")))
    engine.add_episode(episode(2, ("u-2", "u-1")))
    candidates = [item for item in engine.candidates if item.operation == "COMPOSE"]
    assert len(candidates) == 2
    assert candidates[0].candidate_id != candidates[1].candidate_id
    assert {item.independent_episodes for item in candidates} == {1}
    assert all(item.counterexamples for item in candidates)


def test_holdout_improvement_gate_rejects_even_with_support_and_counterfactual():
    engine = LanguageGrowthEngine(subject_id="subject-a", min_holdout_improvement=2.0)
    add_compose_evidence(engine, "u-1", "u-2")
    candidate = next(item for item in engine.candidates if item.opaque_payload == ("u-1", "u-2"))
    assert candidate.stability >= 0.6
    assert candidate.counterexamples
    with pytest.raises(GrowthValidationError, match="thresholds"):
        engine.propose(candidate.candidate_id, graph_parent_revision=0)
    assert not engine.proposals


def test_compose_proposal_does_not_change_graph_until_verified_submission():
    graph = DigitalNeuronGraph(subject_id="subject-a", latent_dim=2)
    first = graph_node(graph, "unit-a", (0.0, 0.5))
    second = graph_node(graph, "unit-b", (1.0, 0.5))
    engine = LanguageGrowthEngine(subject_id="subject-a")
    add_compose_evidence(engine, first.node_id, second.node_id)
    candidate = pair_candidate(engine, first.node_id, second.node_id)

    revision_before = graph.revision
    nodes_before = graph.nodes
    with pytest.raises(GrowthValidationError, match="thresholds"):
        engine.propose_compose(candidate.candidate_id, graph_parent_revision=revision_before)
    add_compose_ablation(engine, candidate)
    proposal = engine.propose_compose(candidate.candidate_id, graph_parent_revision=revision_before)
    assert isinstance(proposal, GrowthProposal)
    assert proposal.status == "VERIFIED"
    assert graph.revision == revision_before
    assert graph.nodes == nodes_before

    digest = engine.submit_verified(proposal, graph)
    assert len(digest) == 64
    assert graph.revision == revision_before + 1
    created = graph.nodes[-1]
    assert created.node_kind == "opaque_language_unit"
    assert created.children == (first.node_id, second.node_id)
    assert created.lifecycle == "VERIFIED"
    after = graph.snapshot()
    assert engine.submit_verified(proposal, graph) == digest
    assert graph.snapshot() == after


def test_submission_checks_subject_revision_and_graph_evidence_without_side_effects():
    graph = DigitalNeuronGraph(subject_id="subject-a", latent_dim=1)
    first = graph_node(graph, "a", (0.0,))
    second = graph_node(graph, "b", (1.0,))
    engine = LanguageGrowthEngine(subject_id="subject-a")
    add_compose_evidence(engine, first.node_id, second.node_id)
    candidate = pair_candidate(engine, first.node_id, second.node_id)
    add_compose_ablation(engine, candidate)
    proposal = engine.propose(candidate.candidate_id, graph_parent_revision=graph.revision)

    other = DigitalNeuronGraph(subject_id="subject-b", latent_dim=1)
    before_other = other.snapshot()
    with pytest.raises(GrowthValidationError, match="subject"):
        engine.submit_verified(proposal, other)
    assert other.snapshot() == before_other

    graph_node(graph, "later", (0.5,))
    before = graph.snapshot()
    with pytest.raises(GrowthRevisionConflict):
        engine.submit_verified(proposal, graph)
    assert graph.snapshot() == before


def test_split_requires_same_unit_multi_context_multi_peak_observations():
    engine = LanguageGrowthEngine(subject_id="subject-a")
    for number in range(1, 4):
        engine.add_episode(episode(number, ("left-a", "unit-x", "right-a"), context="context-a"))
    with pytest.raises(GrowthValidationError, match="multi-context"):
        engine.propose_split("unit-x", graph_parent_revision=0, child_payloads=("child-1", "child-2"))

    for number in range(4, 7):
        engine.add_episode(episode(number, ("left-b", "unit-x", "right-b"), context="context-b"))
    proposal = engine.propose_split(
        "unit-x", graph_parent_revision=0, child_payloads=("child-1", "child-2")
    )
    assert proposal.operation == "SPLIT"
    assert len(proposal.child_ids) == 2
    assert proposal.parent_ids == proposal.source_unit_ids


def test_merge_requires_cross_context_behavioral_replacement_evidence():
    insufficient = LanguageGrowthEngine(subject_id="subject-a")
    insufficient.add_episode(episode(1, ("left", "unit-a", "right"), context="only-context"))
    insufficient.add_episode(episode(2, ("left", "unit-b", "right"), context="only-context"))
    with pytest.raises(GrowthValidationError, match="cross-context"):
        insufficient.propose_merge(("unit-a", "unit-b"), graph_parent_revision=0)

    engine = LanguageGrowthEngine(subject_id="subject-a")
    add_replaceable_observations(engine, "unit-a", "unit-b")
    proposal = engine.propose_merge(("unit-a", "unit-b"), graph_parent_revision=0)
    assert proposal.operation == "MERGE"
    assert proposal.counterexamples
    assert len(proposal.source_unit_ids) == 2


def test_retire_requires_zero_active_references_and_replacement_proof():
    engine = LanguageGrowthEngine(subject_id="subject-a")
    add_replaceable_observations(engine, "old-unit", "replacement-unit")
    with pytest.raises(GrowthValidationError, match="zero active"):
        engine.propose_retire(
            "old-unit", replacement_unit="replacement-unit",
            active_references=1, graph_parent_revision=0,
        )
    proposal = engine.propose_retire(
        "old-unit", replacement_unit="replacement-unit",
        active_references=0, graph_parent_revision=0,
    )
    assert proposal.operation == "RETIRE"
    assert len(proposal.child_ids) == 1

    no_proof = LanguageGrowthEngine(subject_id="subject-a")
    no_proof.add_episode(episode(1, ("x", "old", "y"), context="context-a"))
    no_proof.add_episode(episode(2, ("q", "replacement", "r"), context="context-b"))
    with pytest.raises(GrowthValidationError, match="replacement proof"):
        no_proof.propose_retire(
            "old", replacement_unit="replacement", active_references=0,
            graph_parent_revision=0,
        )


def test_snapshot_roundtrip_save_corruption_and_subject_isolation(tmp_path):
    engine = LanguageGrowthEngine(subject_id="subject-a")
    add_compose_evidence(engine, "u-1", "u-2")
    candidate = next(item for item in engine.candidates if item.opaque_payload == ("u-1", "u-2"))
    add_compose_ablation(engine, candidate)
    engine.propose(candidate.candidate_id, graph_parent_revision=7)
    snapshot = engine.snapshot()
    assert snapshot.verify()
    restored = LanguageGrowthEngine.from_snapshot(
        snapshot, subject_id="subject-a", expected_revision=snapshot.revision
    )
    assert restored.snapshot() == snapshot
    with pytest.raises(GrowthRevisionConflict, match="revision"):
        LanguageGrowthEngine.from_snapshot(snapshot, expected_revision=snapshot.revision + 1)

    path = tmp_path / "growth.json"
    engine.save(path)
    assert LanguageGrowthEngine.restore(path, subject_id="subject-a").snapshot() == snapshot
    with pytest.raises(GrowthValidationError, match="subject"):
        LanguageGrowthEngine.restore(path, subject_id="subject-b")

    corrupted = snapshot.as_dict()
    corrupted["revision"] += 1
    with pytest.raises(GrowthValidationError, match="hash"):
        LanguageGrowthEngine.from_snapshot(corrupted)


def test_episode_and_candidate_budget_rejection_are_atomic():
    episode_limited = LanguageGrowthEngine(subject_id="subject-a", max_episode_fingerprints=1)
    episode_limited.add_episode(episode(1, ("u-1", "u-2")))
    before = episode_limited.snapshot()
    with pytest.raises(GrowthBudgetExceeded, match="episode"):
        episode_limited.add_episode(episode(2, ("u-1", "u-2")))
    assert episode_limited.snapshot() == before

    candidate_limited = LanguageGrowthEngine(subject_id="subject-a", max_candidates=1)
    before = candidate_limited.snapshot()
    with pytest.raises(GrowthBudgetExceeded, match="candidate"):
        candidate_limited.add_episode(episode(1, ("u-1", "u-2", "u-3")))
    assert candidate_limited.snapshot() == before

    unit_limited = LanguageGrowthEngine(subject_id="subject-a", max_tracked_units=1)
    before = unit_limited.snapshot()
    with pytest.raises(GrowthBudgetExceeded, match="unit"):
        unit_limited.add_episode(episode(1, ("u-1", "u-2")))
    assert unit_limited.snapshot() == before


def test_long_opaque_units_are_not_saved_as_unbounded_original_text():
    long_unit = "x" * 1000
    engine = LanguageGrowthEngine(subject_id="subject-a", max_opaque_unit_bytes=16)
    engine.add_episode(episode(1, (long_unit, "short")))
    serialized = json.dumps(engine.snapshot().as_dict(), ensure_ascii=False)
    assert long_unit not in serialized
    assert "sha256:" in serialized


def test_no_forbidden_language_model_segmentation_retrieval_or_external_imports():
    source = Path(__file__).with_name("emergent_language_growth.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    forbidden = {
        "torch", "transformers", "tensorflow", "numpy", "nltk", "spacy", "jieba",
        "faiss", "sklearn", "requests", "urllib", "httpx", "openai", "anthropic",
    }
    assert not any(any(term in imported.lower() for term in forbidden) for imported in imports)
    assert "digital_neuron_graph" in imports
