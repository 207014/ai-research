import numpy as np

from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle, EvidenceRecord
from grounded_concept_candidates import (
    GroundedConceptCandidateGraph,
    stable_candidate_id,
)


def add(
    graph,
    episode,
    *,
    frame=None,
    outcome=None,
    symbols=("symbol-a", "symbol-b"),
    units=("unit-a", "unit-b"),
    status="VERIFIED",
    evidence_status=None,
):
    kwargs = {}
    if evidence_status is not None:
        kwargs["evidence_status"] = evidence_status
    return graph.add_observation(
        written_symbol_path=symbols,
        acoustic_unit_path=units,
        visual_signature=np.array([0.25, 0.75], dtype=np.float32),
        frame_ref=frame or f"frame-{episode}",
        user_pointer_ref="pointer-ref",
        action_ref="screen-click",
        outcome_ref=outcome or f"outcome-{episode}",
        episode_id=episode,
        outcome_status=status,
        screen_action_verified=True,
        **kwargs,
    )


def test_candidate_id_is_stable_across_episode_and_frame_refs():
    first = GroundedConceptCandidateGraph()
    second = GroundedConceptCandidateGraph()

    one = add(first, "episode-1", frame="frame-one", outcome="outcome-one")
    two = add(second, "episode-2", frame="frame-two", outcome="outcome-two")

    assert one is not None and two is not None
    assert one.candidate_id == two.candidate_id
    assert one.frame_ref == "frame-one"
    assert two.frame_ref == "frame-two"


def test_stable_candidate_id_uses_modality_signatures_and_context_only():
    common = {
        "written_symbol_path": ("s1", "s2"),
        "acoustic_unit_path": ("u1", "u2"),
        "visual_signature": np.array([1.0, 2.0]),
        "user_pointer_ref": "pointer",
        "action_refs": ("action",),
        "context": {"position": "opaque-ref"},
    }
    assert stable_candidate_id(**common) == stable_candidate_id(**common)
    assert stable_candidate_id(**common) != stable_candidate_id(**{**common, "context": {"position": "other"}})


def test_verified_positive_evidence_progresses_only_across_distinct_episodes():
    graph = GroundedConceptCandidateGraph(EvidenceLifecycle(shadow_evidence=2, verified_evidence=3))

    assert add(graph, "episode-1").status is LifecycleStatus.CANDIDATE
    assert add(graph, "episode-2").status is LifecycleStatus.SHADOW
    assert add(graph, "episode-3").status is LifecycleStatus.VERIFIED


def test_duplicate_positive_evidence_is_suppressed_by_episode():
    graph = GroundedConceptCandidateGraph()

    first = add(graph, "episode-1", frame="frame-one", outcome="outcome-one")
    duplicate = add(graph, "episode-1", frame="frame-repeated", outcome="outcome-repeated")

    assert first is not None and duplicate is not None
    assert len(duplicate.evidence) == 1
    assert duplicate.status is LifecycleStatus.CANDIDATE
    assert duplicate.frame_refs == ("frame-one", "frame-repeated")


def test_unverified_outcome_is_rejected_without_creating_a_node():
    graph = GroundedConceptCandidateGraph()

    rejected = add(graph, "episode-1", status="UNVERIFIED")

    assert rejected is None
    assert len(graph) == 0
    assert graph.candidates() == ()


def test_inconclusive_outcome_is_rejected_without_creating_a_node():
    graph = GroundedConceptCandidateGraph()

    rejected = add(graph, "episode-1", status="INCONCLUSIVE")

    assert rejected is None
    assert len(graph) == 0


def test_verified_outcome_requires_action_verified_evidence():
    graph = GroundedConceptCandidateGraph()

    rejected = add(graph, "episode-1", evidence_status="OBSERVED")

    assert rejected is None
    assert len(graph) == 0


def test_conflicting_screen_outcome_is_retained_and_quarantines_without_upgrade():
    graph = GroundedConceptCandidateGraph(EvidenceLifecycle(shadow_evidence=2, verified_evidence=3))

    candidate = add(graph, "episode-1")
    assert candidate is not None and candidate.status is LifecycleStatus.CANDIDATE

    conflicted = add(graph, "episode-2", status="FAILED", outcome="counterfactual-outcome")
    assert conflicted is not None
    assert conflicted.status is LifecycleStatus.QUARANTINED
    assert len(conflicted.evidence) == 1
    assert len(conflicted.conflicting_evidence) == 1

    later_positive = add(graph, "episode-3")
    assert later_positive is not None
    assert later_positive.status is LifecycleStatus.QUARANTINED
    assert len(later_positive.evidence) == 1


def test_paths_and_arrays_are_preserved_and_immutable_without_environment_state():
    graph = GroundedConceptCandidateGraph()
    visual = np.array([1.0, 2.0])
    candidate = add(graph, "episode-1", symbols=("s1", "s2", "s1"), units=("u1", "u2"))
    assert candidate is not None
    assert candidate.written_symbol_path == ("s1", "s2", "s1")
    assert candidate.acoustic_unit_path == ("u1", "u2")
    assert candidate.visual_signature.flags.writeable is False
    assert not hasattr(graph, "_environment")
    assert not hasattr(graph, "_frame_source")
    assert not hasattr(graph, "environment")
    assert isinstance(candidate.evidence[0], EvidenceRecord)

    visual[0] = 99.0
    assert candidate.visual_signature[0] == 0.25
    try:
        candidate.visual_signature[0] = 9.0
    except ValueError:
        pass
    else:
        raise AssertionError("visual signature must be immutable")
