from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle, EvidenceRecord


def test_lifecycle_requires_independent_evidence_refs():
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    make = lambda ref, episode: EvidenceRecord(ref, episode, "action-a", "screen", 1)
    candidate = lifecycle.record("pattern-a", make("frame-1", "episode-1"))
    assert candidate.status is LifecycleStatus.CANDIDATE
    candidate = lifecycle.record("pattern-a", make("frame-1", "episode-1"))
    assert candidate.status is LifecycleStatus.CANDIDATE
    candidate = lifecycle.record("pattern-a", make("frame-2", "episode-2"))
    assert candidate.status is LifecycleStatus.SHADOW
    candidate = lifecycle.record("pattern-a", make("frame-3", "episode-3"))
    assert candidate.status is LifecycleStatus.VERIFIED


def test_restore_deduplicates_same_episode_records():
    lifecycle = EvidenceLifecycle()
    restored = lifecycle.restore(
        "candidate",
        (
            EvidenceRecord("r1", "episode-1", "action", "screen", 1),
            EvidenceRecord("r2", "episode-1", "action", "screen", 2),
            EvidenceRecord("r3", "episode-2", "action", "screen", 3),
        ),
    )
    assert restored.status is LifecycleStatus.SHADOW
    assert len(restored.evidence) == 2
