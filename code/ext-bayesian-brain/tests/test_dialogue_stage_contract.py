import pytest

from brain3.learning_stages import (
    LearningStage,
    capabilities,
    may_promote,
    stage_index,
    stamp_stage,
    validate_checkpoint_contract,
)


def test_dialogue_stage_sits_between_memory_and_reasoning():
    order = list(LearningStage)
    assert order == [
        LearningStage.FOUNDATION_PRETRAINING,
        LearningStage.MEMORY_PRETRAINING,
        LearningStage.DIALOGUE_POSTTRAINING,
        LearningStage.REASONING_POSTTRAINING,
        LearningStage.EXPERIENCE_POSTTRAINING,
        LearningStage.STRUCTURAL_POSTTRAINING,
        LearningStage.AUTONOMOUS_LEARNING,
    ]
    assert stage_index(LearningStage.DIALOGUE_POSTTRAINING) == 2


def test_only_the_next_stage_can_be_promoted_into():
    assert may_promote(LearningStage.MEMORY_PRETRAINING,
                       LearningStage.DIALOGUE_POSTTRAINING)
    assert not may_promote(LearningStage.MEMORY_PRETRAINING,
                           LearningStage.REASONING_POSTTRAINING)
    assert may_promote(LearningStage.DIALOGUE_POSTTRAINING,
                       LearningStage.REASONING_POSTTRAINING)


def test_dialogue_capabilities():
    caps = capabilities(LearningStage.DIALOGUE_POSTTRAINING)
    assert caps.dialogue_behavior_training is True
    assert caps.persistent_memory_read is True
    assert caps.deep_reasoning_training is False
    assert caps.autonomous_self_directed_learning is False


def test_dialogue_checkpoint_requires_persistent_memory_identity():
    with pytest.raises(ValueError, match="persistent-memory reference"):
        validate_checkpoint_contract(stamp_stage({}, LearningStage.DIALOGUE_POSTTRAINING))
    extra = stamp_stage(
        {}, LearningStage.DIALOGUE_POSTTRAINING,
        persistent_memory={"schema": "brain3-persistent-memory/v4",
                           "store_uuid": "store-uuid", "latest_version": 0,
                           "transaction_id": None})
    assert validate_checkpoint_contract(extra) is LearningStage.DIALOGUE_POSTTRAINING
