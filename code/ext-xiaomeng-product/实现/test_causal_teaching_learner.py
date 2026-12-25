import dataclasses

import numpy as np
import pytest

from causal_teaching_learner import CausalTeachingLearner
from cognitive_contracts import LifecycleStatus, VerificationStatus
from evidence_lifecycle import EvidenceLifecycle


def settle(learner, *, action_id, episode_id, before="frame:before", after="frame:after", start=10, end=20,
           status=VerificationStatus.VERIFIED, changed=0.25, signature="action:right", refs=("diff:1",)):
    pending = learner.begin_action(action_id, episode_id, before, signature, start)
    return learner.settle_action(pending, after, status, changed, end, refs)


def test_future_frame_is_required_for_a_candidate():
    lifecycle = EvidenceLifecycle()
    learner = CausalTeachingLearner(lifecycle)

    result = settle(learner, action_id="a-1", episode_id="episode-1", after="frame:before")

    assert result.classification == "INCONCLUSIVE"
    assert result.candidate is None
    assert lifecycle.get(result.candidate_id) is None if result.candidate_id else True


def test_duplicate_episode_does_not_advance_lifecycle():
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    learner = CausalTeachingLearner(lifecycle)

    first = settle(learner, action_id="a-1", episode_id="episode-1", refs=("diff:1",))
    duplicate = settle(learner, action_id="a-2", episode_id="episode-1", refs=("diff:2",))

    assert first.candidate_id == duplicate.candidate_id
    assert first.lifecycle_status is LifecycleStatus.CANDIDATE
    assert duplicate.lifecycle_status is LifecycleStatus.CANDIDATE
    candidate = lifecycle.get(first.candidate_id)
    assert candidate is not None
    assert len(candidate.evidence) == 1
    assert candidate.evidence[0].episode_id == "episode-1"


def test_three_independent_episodes_progress_candidate_shadow_verified():
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    learner = CausalTeachingLearner(lifecycle)

    results = [
        settle(learner, action_id=f"a-{index}", episode_id=f"episode-{index}", refs=(f"diff:{index}",))
        for index in range(1, 4)
    ]

    assert [result.lifecycle_status for result in results] == [
        LifecycleStatus.CANDIDATE,
        LifecycleStatus.SHADOW,
        LifecycleStatus.VERIFIED,
    ]
    candidate = lifecycle.get(results[0].candidate_id)
    assert candidate is not None
    assert candidate.status is LifecycleStatus.VERIFIED
    assert len(candidate.evidence) == 3
    assert {record.episode_id for record in candidate.evidence} == {"episode-1", "episode-2", "episode-3"}


def test_failed_verification_is_counterevidence_without_promotion():
    lifecycle = EvidenceLifecycle()
    learner = CausalTeachingLearner(lifecycle)

    result = settle(
        learner,
        action_id="a-failed",
        episode_id="episode-failed",
        status=VerificationStatus.FAILED,
        changed=0.5,
        refs=("failure:1",),
    )

    assert result.classification == "COUNTEREVIDENCE"
    assert result.is_counterevidence
    assert result.candidate is None
    assert lifecycle.get(result.candidate_id) is None
    assert result.evidence[0].episode_id == "episode-failed"
    assert result.evidence[0].action_id == "a-failed"
    assert result.evidence[0].modality == "causal_teaching"


def test_non_monotonic_settlement_is_rejected_without_promotion():
    lifecycle = EvidenceLifecycle()
    learner = CausalTeachingLearner(lifecycle)

    result = settle(learner, action_id="a-time", episode_id="episode-time", end=10)

    assert result.classification == "INCONCLUSIVE"
    assert result.lifecycle_status is None
    assert lifecycle.get(result.candidate_id) is None


def test_candidate_id_is_stable_for_same_signature_and_frame_refs():
    first_learner = CausalTeachingLearner()
    second_learner = CausalTeachingLearner()
    signature_one = {"button": "right", "parameters": [1, 2]}
    signature_two = {"parameters": [1, 2], "button": "right"}

    first = settle(
        first_learner,
        action_id="a-one",
        episode_id="episode-one",
        signature=signature_one,
    )
    second = settle(
        second_learner,
        action_id="a-two",
        episode_id="episode-two",
        signature=signature_two,
    )

    assert first.candidate_id == second.candidate_id


def test_evidence_records_are_frozen_and_references_are_bound():
    result = settle(
        CausalTeachingLearner(),
        action_id="a-bound",
        episode_id="episode-bound",
        refs=("diff:bound",),
    )

    assert isinstance(result.evidence, tuple)
    assert dataclasses.is_dataclass(result.evidence[0])
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        result.evidence[0].episode_id = "other"
    assert np.isclose(result.changed_fraction, 0.25)
