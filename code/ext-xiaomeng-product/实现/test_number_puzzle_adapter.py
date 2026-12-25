"""Test suite for NumberPuzzleAdapter.

This test suite verifies:
1. Basic operations (increment, decrement, swap, reset)
2. Reversibility properties
3. Goal detection and terminal conditions
4. Independent verification logic
5. Observation encoding
"""

import pytest
from cognitive_contracts import (
    Action,
    EvidenceStatus,
    VerificationStatus,
)
from number_puzzle_adapter import NumberPuzzleAdapter


class TestBasicOperations:
    """Test basic puzzle operations work correctly."""
    
    def test_increment_modifies_state(self):
        """Increment operation correctly adds 1 to position."""
        adapter = NumberPuzzleAdapter(target_pattern=(1, 0, 0, 0))
        adapter.reset()
        
        # Increment position 0: [0,0,0,0] -> [1,0,0,0]
        action = Action(
            action_id="test-inc-0",
            action_code=0,  # increment position 0
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert outcome.verification_status == VerificationStatus.UNVERIFIED
        assert outcome.observation_after is not None
        assert adapter.current_state == (1, 0, 0, 0)
        assert outcome.observation_after.values[0] == 1.0
    
    def test_decrement_modifies_state(self):
        """Decrement operation correctly subtracts 1 from position."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        # Set initial state to [5,0,0,0]
        adapter._state = [5, 0, 0, 0]
        
        # Decrement position 0: [5,0,0,0] -> [4,0,0,0]
        action = Action(
            action_id="test-dec-0",
            action_code=4,  # decrement position 0
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert adapter.current_state == (4, 0, 0, 0)
        assert outcome.observation_after.values[0] == 4.0
    
    def test_decrement_wraps_around(self):
        """Decrement from 0 wraps to 9."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        # Initial state [0,0,0,0], decrement position 0
        action = Action(
            action_id="test-dec-wrap",
            action_code=4,  # decrement position 0
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert adapter.current_state == (9, 0, 0, 0)
        assert outcome.observation_after.values[0] == 9.0
    
    def test_swap_exchanges_positions(self):
        """Swap operation correctly exchanges two positions."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        adapter._state = [3, 7, 0, 0]
        
        # Swap positions 0 and 1: [3,7,0,0] -> [7,3,0,0]
        action = Action(
            action_id="test-swap-01",
            action_code=8,  # swap(0,1)
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert adapter.current_state == (7, 3, 0, 0)
        assert outcome.observation_after.values[0] == 7.0
        assert outcome.observation_after.values[1] == 3.0
    
    def test_reset_sets_to_zero(self):
        """Reset operation sets position to 0."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        adapter._state = [5, 8, 3, 9]
        
        # Reset position 1: [5,8,3,9] -> [5,0,3,9]
        action = Action(
            action_id="test-reset-1",
            action_code=15,  # reset position 1
            parameters={},
            environment_id=adapter.environment_id,
            reversible=False,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert adapter.current_state == (5, 0, 3, 9)
        assert outcome.observation_after.values[1] == 0.0
    
    def test_invalid_action_code_rejected(self):
        """Invalid action codes are rejected."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        # Action code 99 doesn't exist
        action = Action(
            action_id="test-invalid",
            action_code=99,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert outcome.verification_status == VerificationStatus.FAILED
        assert outcome.reason == "action_not_allowed"


class TestReversibility:
    """Test that operations are reversible."""
    
    def test_increment_then_decrement_returns_to_original(self):
        """Increment followed by decrement returns to original state."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        original_state = adapter.current_state
        
        # Increment position 2
        inc_action = Action(
            action_id="test-inc",
            action_code=2,  # increment position 2
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        adapter.execute(inc_action)
        
        # Decrement position 2
        dec_action = Action(
            action_id="test-dec",
            action_code=6,  # decrement position 2
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        adapter.execute(dec_action)
        
        assert adapter.current_state == original_state
    
    def test_swap_twice_returns_to_original(self):
        """Swapping twice returns to original state."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        adapter._state = [3, 7, 1, 9]
        original_state = adapter.current_state
        
        # Swap positions 1 and 3 twice
        action = Action(
            action_id="test-swap-1",
            action_code=12,  # swap(1,3)
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        adapter.execute(action)
        
        action2 = Action(
            action_id="test-swap-2",
            action_code=12,  # swap(1,3) again
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        adapter.execute(action2)
        
        assert adapter.current_state == original_state
    
    def test_complex_sequence_can_be_reversed(self):
        """Complex operation sequence can be reversed."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        original_state = adapter.current_state
        
        # Sequence: inc(0), inc(1), inc(1), swap(0,1)
        operations = [
            (0, "inc0"),   # [1,0,0,0]
            (1, "inc1-1"), # [1,1,0,0]
            (1, "inc1-2"), # [1,2,0,0]
            (8, "swap01"), # [2,1,0,0]
        ]
        
        for code, aid in operations:
            action = Action(
                action_id=aid,
                action_code=code,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            adapter.execute(action)
        
        # Reverse sequence: swap(0,1), dec(1), dec(1), dec(0)
        reverse_operations = [
            (8, "swap01-rev"),   # [1,2,0,0]
            (5, "dec1-1"),       # [1,1,0,0]
            (5, "dec1-2"),       # [1,0,0,0]
            (4, "dec0"),         # [0,0,0,0]
        ]
        
        for code, aid in reverse_operations:
            action = Action(
                action_id=aid,
                action_code=code,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            adapter.execute(action)
        
        assert adapter.current_state == original_state


class TestGoalDetection:
    """Test goal reaching and terminal conditions."""
    
    def test_reaching_goal_sets_terminal(self):
        """Reaching target pattern sets terminal=True."""
        adapter = NumberPuzzleAdapter(target_pattern=(1, 0, 0, 0))
        adapter.reset()
        
        # Increment position 0 to reach [1,0,0,0]
        action = Action(
            action_id="test-goal",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert outcome.terminal is True
        assert outcome.reason == "goal_reached"
        assert outcome.observation_after.values[4] == 1.0  # goal_reached flag
    
    def test_not_reaching_goal_keeps_terminal_false(self):
        """Not reaching target keeps terminal=False."""
        adapter = NumberPuzzleAdapter(target_pattern=(5, 5, 5, 5))
        adapter.reset()
        
        action = Action(
            action_id="test-no-goal",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert outcome.terminal is False
        assert outcome.observation_after.values[4] == 0.0  # goal not reached
    
    def test_different_target_patterns_recognized(self):
        """Different target patterns are correctly recognized."""
        # Test pattern [2,3,4,5]
        adapter = NumberPuzzleAdapter(target_pattern=(2, 3, 4, 5))
        adapter.reset()
        adapter._state = [2, 3, 4, 5]
        
        obs = adapter.observe()
        assert obs.values[4] == 1.0
        assert obs.metadata["goal_reached"] is True
        
        # Test pattern [9,9,9,9]
        adapter2 = NumberPuzzleAdapter(target_pattern=(9, 9, 9, 9))
        adapter2.reset()
        adapter2._state = [9, 9, 9, 9]
        
        obs2 = adapter2.observe()
        assert obs2.values[4] == 1.0


class TestVerification:
    """Test independent verification logic."""
    
    def test_verify_accepts_correct_outcome(self):
        """Verification accepts correctly executed outcome."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        action = Action(
            action_id="test-verify-ok",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        verified = adapter.verify(action, outcome)
        
        assert verified.verification_status == VerificationStatus.VERIFIED
        assert verified.evidence_status == EvidenceStatus.ACTION_VERIFIED
        assert len(verified.evidence_refs) > 0
    
    def test_verify_detects_state_mismatch(self):
        """Verification detects if claimed state doesn't match actual state."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        action = Action(
            action_id="test-verify-mismatch",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        # Manually change state to create mismatch
        adapter._state = [5, 5, 5, 5]
        
        verified = adapter.verify(action, outcome)
        
        assert verified.verification_status == VerificationStatus.FAILED
        assert "mismatch" in verified.reason
    
    def test_verify_rejects_unknown_outcome(self):
        """Verification rejects outcomes not issued by execute."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        action = Action(
            action_id="test-unknown",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        # Create fake outcome without executing
        from cognitive_contracts import Outcome
        fake_outcome = Outcome(
            outcome_id="fake-outcome",
            environment_id=adapter.environment_id,
            action_id=action.action_id,
            observation_after=adapter.observe(),
            verification_status=VerificationStatus.UNVERIFIED,
            evidence_status=EvidenceStatus.OBSERVED,
            terminal=False,
            reason="executed",
            evidence_refs=(),
        )
        
        verified = adapter.verify(action, fake_outcome)
        
        assert verified.verification_status == VerificationStatus.INCONCLUSIVE
        assert verified.reason == "unknown_outcome"


class TestObservationEncoding:
    """Test observation correctly encodes state and metadata."""
    
    def test_observation_encodes_current_state(self):
        """Observation correctly encodes all state digits."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        adapter._state = [3, 1, 4, 1]
        
        obs = adapter.observe()
        
        assert obs.values[0] == 3.0
        assert obs.values[1] == 1.0
        assert obs.values[2] == 4.0
        assert obs.values[3] == 1.0
    
    def test_observation_encodes_goal_status(self):
        """Observation encodes whether goal is reached."""
        adapter = NumberPuzzleAdapter(target_pattern=(1, 2, 3, 4))
        adapter.reset()
        
        # Not at goal
        obs1 = adapter.observe()
        assert obs1.values[4] == 0.0
        
        # At goal
        adapter._state = [1, 2, 3, 4]
        obs2 = adapter.observe()
        assert obs2.values[4] == 1.0
    
    def test_observation_encodes_step_count(self):
        """Observation encodes current step count."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        obs1 = adapter.observe()
        assert obs1.values[5] == 0.0
        
        # Execute some actions
        for i in range(3):
            action = Action(
                action_id=f"step-{i}",
                action_code=0,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            adapter.execute(action)
        
        obs2 = adapter.observe()
        assert obs2.values[5] == 3.0
    
    def test_observation_metadata_complete(self):
        """Observation metadata contains all required fields."""
        adapter = NumberPuzzleAdapter(target_pattern=(5, 6, 7, 8))
        adapter.reset()
        adapter._state = [1, 2, 3, 4]
        adapter._step_count = 10
        
        obs = adapter.observe()
        
        # Metadata is frozen, so state/target become tuples
        assert list(obs.metadata["state"]) == [1, 2, 3, 4]
        assert list(obs.metadata["target"]) == [5, 6, 7, 8]
        assert obs.metadata["step_count"] == 10
        assert obs.metadata["max_steps"] == 50
        assert obs.metadata["goal_reached"] is False
        assert "state_digest" in obs.metadata
        assert obs.metadata["action_space_ref"] == adapter.action_space_ref


class TestBoundaryConditions:
    """Test boundary conditions and edge cases."""
    
    def test_max_steps_terminates(self):
        """Reaching max_steps sets terminal=True."""
        adapter = NumberPuzzleAdapter(target_pattern=(9, 9, 9, 9), max_steps=5)
        adapter.reset()
        
        # Execute 5 actions
        for i in range(5):
            action = Action(
                action_id=f"step-{i}",
                action_code=0,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            outcome = adapter.execute(action)
        
        # Last outcome should be terminal
        assert outcome.terminal is True
        assert outcome.reason == "max_steps_reached"
    
    def test_increment_at_9_wraps_to_0(self):
        """Incrementing 9 wraps to 0."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        adapter._state = [9, 0, 0, 0]
        
        action = Action(
            action_id="wrap-test",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        
        assert adapter.current_state[0] == 0
    
    def test_reset_clears_history(self):
        """Reset clears execution history."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        # Execute some actions
        action = Action(
            action_id="before-reset",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        adapter.execute(action)
        
        assert len(adapter._history) > 0
        assert adapter._step_count > 0
        
        # Reset
        adapter.reset()
        
        assert len(adapter._history) == 0
        assert adapter._step_count == 0
        assert adapter.current_state == (0, 0, 0, 0)
    
    def test_interrupt_and_resume(self):
        """Interrupt blocks execution, resume allows it again."""
        adapter = NumberPuzzleAdapter()
        adapter.reset()
        
        # Interrupt
        adapter.interrupt()
        
        action = Action(
            action_id="interrupted-action",
            action_code=0,
            parameters={},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=adapter.action_space_ref,
        )
        
        outcome = adapter.execute(action)
        assert outcome.verification_status == VerificationStatus.INCONCLUSIVE
        assert outcome.reason == "interrupted"
        
        # Resume
        adapter.resume()
        
        outcome2 = adapter.execute(action)
        assert outcome2.verification_status == VerificationStatus.UNVERIFIED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
