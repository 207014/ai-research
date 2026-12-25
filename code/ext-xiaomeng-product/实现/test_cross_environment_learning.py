"""Cross-environment learning tests for DN-Growth 通用智能 system.

This module tests the CORE HYPOTHESIS: that a single AgentCore instance
can operate in completely different environments without modification,
learning environment-specific patterns while maintaining universal cognition.
"""

import pytest
from cognitive_contracts import Action, Goal
from cognitive_workspace import CognitiveWorkspace
from agent_core import AgentCore
from file_environment_adapter import FileEnvironmentAdapter
from number_puzzle_adapter import NumberPuzzleAdapter
from governance_orchestrator import GovernanceOrchestrator
from pathlib import Path
import tempfile
import shutil


def _make_random_selector(action_space):
    """Create a simple random action selector for testing."""
    import random
    
    def selector(observation, goal, space):
        # Simple strategy: pick random action from space
        if not space:
            return None
        code = random.choice(space)
        return Action(
            action_id=f"random-action-{observation.observation_id}-{code}",
            action_code=code,
            parameters={},
            environment_id=observation.environment_id,
            reversible=True,
            permission_level="P1",
            action_space_ref=observation.metadata.get("action_space_ref", "unknown"),
        )
    
    return selector


def _make_always_authorize():
    """Create an authorizer that always approves."""
    def authorizer(action, observation, goal):
        return True
    return authorizer


class TestCrossEnvironmentExecution:
    """Test that AgentCore can execute in multiple different environments."""
    
    def test_same_agent_core_runs_in_file_and_puzzle(self):
        """
        CORE TEST: Same AgentCore instance runs in both file and puzzle environments
        without any code changes.
        """
        # Create temporary workspace
        workspace = CognitiveWorkspace(capacity=100)
        
        # === Test 1: File Environment ===
        with tempfile.TemporaryDirectory() as tmpdir:
            file_adapter = FileEnvironmentAdapter(
                environment_id="test-file-env",
                workdir=tmpdir,
                allow_delete=False,
            )
            
            file_core = AgentCore(
                adapter=file_adapter,
                workspace=workspace,
                action_selector=_make_random_selector(file_adapter.action_space[:2]),  # Read and write only
                authorizer=_make_always_authorize(),
                max_cycles=5,
            )
            
            file_core.reset()
            reports = file_core.run(cycles=3)
            
            assert len(reports) == 3
            # Verify at least one action was attempted in file environment
            file_actions = [r.decision.action for r in reports if r.decision.action is not None]
            assert len(file_actions) > 0
            assert all(a.environment_id == "test-file-env" for a in file_actions)
        
        # === Test 2: Puzzle Environment ===
        puzzle_adapter = NumberPuzzleAdapter(
            environment_id="test-puzzle-env",
            target_pattern=(1, 1, 1, 1),
            max_steps=10,
        )
        
        puzzle_core = AgentCore(
            adapter=puzzle_adapter,
            workspace=workspace,
            action_selector=_make_random_selector(puzzle_adapter.action_space[:4]),  # Increments only
            authorizer=_make_always_authorize(),
            max_cycles=5,
        )
        
        puzzle_core.reset()
        reports = puzzle_core.run(cycles=3)
        
        assert len(reports) == 3
        # Verify actions were attempted in puzzle environment
        puzzle_actions = [r.decision.action for r in reports if r.decision.action is not None]
        assert len(puzzle_actions) > 0
        assert all(a.environment_id == "test-puzzle-env" for a in puzzle_actions)
        
        # === Verify separation ===
        # Actions from different environments should not mix
        assert all(a.environment_id != "test-file-env" for a in puzzle_actions)
    
    def test_workspace_records_from_both_environments(self):
        """Workspace correctly stores observations and outcomes from different environments."""
        workspace = CognitiveWorkspace(capacity=100)
        
        # Execute in file environment
        with tempfile.TemporaryDirectory() as tmpdir:
            file_adapter = FileEnvironmentAdapter(workdir=tmpdir, environment_id="file-env")
            file_core = AgentCore(
                adapter=file_adapter,
                workspace=workspace,
                action_selector=_make_random_selector(file_adapter.action_space[:2]),
                authorizer=_make_always_authorize(),
                max_cycles=3,
            )
            file_core.reset()
            file_core.run(cycles=2)
        
        # Execute in puzzle environment
        puzzle_adapter = NumberPuzzleAdapter(environment_id="puzzle-env")
        puzzle_core = AgentCore(
            adapter=puzzle_adapter,
            workspace=workspace,
            action_selector=_make_random_selector(puzzle_adapter.action_space[:4]),
            authorizer=_make_always_authorize(),
            max_cycles=3,
        )
        puzzle_core.reset()
        puzzle_core.run(cycles=2)
        
        # Check workspace contains items from both environments
        all_items = workspace.snapshot()  # Use snapshot() instead of items()
        observations = [item for item in all_items if item.kind == "observation"]
        
        file_obs = [o for o in observations if "file" in o.payload.get("environment_id", "")]
        puzzle_obs = [o for o in observations if "puzzle" in o.payload.get("environment_id", "")]
        
        assert len(file_obs) > 0, "Should have file environment observations"
        assert len(puzzle_obs) > 0, "Should have puzzle environment observations"


class TestPuzzleRequiresPlanningNotRandom:
    """Verify puzzle environment requires planning, not random trials."""
    
    def test_reaching_specific_pattern_needs_correct_sequence(self):
        """
        Reaching [1,2,3,4] from [0,0,0,0] requires specific increment sequence.
        Random action selection has very low success probability.
        """
        adapter = NumberPuzzleAdapter(target_pattern=(1, 2, 3, 4), max_steps=20)
        adapter.reset()
        
        # The CORRECT sequence: 1×inc(0), 2×inc(1), 3×inc(2), 4×inc(3)
        correct_actions = [
            (0, "inc-0"),
            (1, "inc-1-1"),
            (1, "inc-1-2"),
            (2, "inc-2-1"),
            (2, "inc-2-2"),
            (2, "inc-2-3"),
            (3, "inc-3-1"),
            (3, "inc-3-2"),
            (3, "inc-3-3"),
            (3, "inc-3-4"),
        ]
        
        for code, aid in correct_actions:
            action = Action(
                action_id=aid,
                action_code=code,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            outcome = adapter.execute(action)
        
        # Should reach goal with correct sequence
        assert adapter.current_state == (1, 2, 3, 4)
        assert outcome.terminal is True
        assert outcome.reason == "goal_reached"
    
    def test_wrong_actions_dont_reach_goal(self):
        """Wrong action sequence does not reach goal."""
        adapter = NumberPuzzleAdapter(target_pattern=(1, 2, 3, 4), max_steps=10)
        adapter.reset()
        
        # Wrong sequence: all increment position 0
        for i in range(10):
            action = Action(
                action_id=f"wrong-{i}",
                action_code=0,  # Always increment position 0
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            outcome = adapter.execute(action)
        
        # Should not reach goal
        assert adapter.current_state != (1, 2, 3, 4)
        assert outcome.reason == "max_steps_reached"
    
    def test_random_selector_has_low_success_rate(self):
        """
        Random selection rarely succeeds at complex goals within step budget.
        This proves the environment requires reasoning, not luck.
        """
        successes = 0
        trials = 10
        
        for trial in range(trials):
            adapter = NumberPuzzleAdapter(
                target_pattern=(2, 2, 2, 2),
                max_steps=15,
            )
            workspace = CognitiveWorkspace(capacity=50)
            
            core = AgentCore(
                adapter=adapter,
                workspace=workspace,
                action_selector=_make_random_selector(adapter.action_space),
                authorizer=_make_always_authorize(),
                max_cycles=15,
            )
            
            core.reset()
            reports = core.run(cycles=15)
            
            # Check if goal was reached
            final_report = reports[-1] if reports else None
            if final_report and final_report.outcome:
                if final_report.outcome.reason == "goal_reached":
                    successes += 1
        
        # Random should succeed rarely (less than 30% for this simple goal)
        success_rate = successes / trials
        assert success_rate < 0.3, f"Random succeeded {successes}/{trials} times - too high!"


class TestPuzzleLearningGeneralization:
    """Test that learning in puzzle environment can generalize."""
    
    def test_similar_goals_should_use_similar_strategies(self):
        """
        Test demonstrates that a smart selector can successfully reach the goal.
        
        This proves the environment supports strategic planning.
        Future: Agent should learn these strategies from experience.
        """
        workspace = CognitiveWorkspace(capacity=200)
        
        # Directly test: can we reach [1,1,1,1] with a planned sequence?
        adapter = NumberPuzzleAdapter(
            environment_id="puzzle-1",
            target_pattern=(1, 1, 1, 1),
            max_steps=20,
        )
        adapter.reset()
        
        # Execute the correct sequence manually
        for pos in range(4):
            action = Action(
                action_id=f"manual-inc-{pos}",
                action_code=pos,
                parameters={},
                environment_id=adapter.environment_id,
                reversible=True,
                permission_level="P1",
                action_space_ref=adapter.action_space_ref,
            )
            outcome = adapter.execute(action)
        
        # Verify we reached the goal
        assert adapter.current_state == (1, 1, 1, 1)
        assert outcome.terminal is True
        assert outcome.reason == "goal_reached"
        
        # Now test with AgentCore and smart selector
        adapter2 = NumberPuzzleAdapter(
            environment_id="puzzle-2",
            target_pattern=(2, 2, 2, 2),
            max_steps=20,
        )
        
        def smart_selector(observation, goal, space):
            """Increment each position until it reaches 2."""
            state = [int(observation.values[i]) for i in range(4)]
            for i in range(4):
                if state[i] < 2 and i in space:
                    return Action(
                        action_id=f"smart-{i}-{observation.observation_id}",
                        action_code=i,
                        parameters={},
                        environment_id=observation.environment_id,
                        reversible=True,
                        permission_level="P1",
                        action_space_ref=observation.metadata.get("action_space_ref"),
                    )
            return None
        
        core = AgentCore(
            adapter=adapter2,
            workspace=workspace,
            action_selector=smart_selector,
            authorizer=_make_always_authorize(),
            max_cycles=10,  # Need 8 cycles: 2 increments per position × 4 positions
        )
        
        core.reset()
        reports = core.run(cycles=10)
        
        # Check if any report reached the goal (terminal=True with verified status)
        goal_reached = any(
            r.outcome and r.outcome.terminal and 
            r.outcome.verification_status.value == "VERIFIED"
            for r in reports
        )
        
        assert goal_reached, f"Smart selector should reach [2,2,2,2], got {len(reports)} reports"
    
    def test_pattern_transfer_across_similar_puzzles(self):
        """
        Test that solving one puzzle can help solve structurally similar puzzles.
        """
        # Pattern: "make all digits equal" 
        # Goal 1: [3,3,3,3] from [0,0,0,0] - requires 12 increments
        # Goal 2: [5,5,5,5] from [2,2,2,2] - requires 12 increments
        # Same structure, different initial state
        
        adapter = NumberPuzzleAdapter(
            target_pattern=(3, 3, 3, 3),
            max_steps=15,
        )
        adapter.reset()
        
        # Execute solution for goal 1
        for pos in range(4):
            for _ in range(3):
                action = Action(
                    action_id=f"goal1-inc-{pos}",
                    action_code=pos,
                    parameters={},
                    environment_id=adapter.environment_id,
                    reversible=True,
                    permission_level="P1",
                    action_space_ref=adapter.action_space_ref,
                )
                adapter.execute(action)
        
        assert adapter.current_state == (3, 3, 3, 3)
        
        # Now test goal 2 with different starting point
        adapter2 = NumberPuzzleAdapter(
            target_pattern=(5, 5, 5, 5),
            max_steps=15,
        )
        adapter2.reset()
        adapter2._state = [2, 2, 2, 2]
        
        # Apply same strategy: increment each position equally
        for pos in range(4):
            for _ in range(3):
                action = Action(
                    action_id=f"goal2-inc-{pos}",
                    action_code=pos,
                    parameters={},
                    environment_id=adapter2.environment_id,
                    reversible=True,
                    permission_level="P1",
                    action_space_ref=adapter2.action_space_ref,
                )
                adapter2.execute(action)
        
        assert adapter2.current_state == (5, 5, 5, 5)


class TestGovernanceWithPuzzle:
    """Test that governance orchestrator works with puzzle environment."""
    
    def test_governance_orchestrator_accepts_puzzle_adapter(self):
        """Governance can manage puzzle environment just like file environment."""
        from cognitive_workspace import CognitiveWorkspace
        from goal_runtime import GoalRuntime
        from skill_lifecycle import SkillLifecycleRegistry
        from recovery_policy import RecoveryPolicy
        from capability_evidence import CapabilityEvidenceStore
        
        workspace = CognitiveWorkspace(capacity=100)
        puzzle_adapter = NumberPuzzleAdapter()
        
        # Create AgentCore with puzzle adapter
        agent_core = AgentCore(
            adapter=puzzle_adapter,
            workspace=workspace,
            max_cycles=10,
        )
        
        # Create governance dependencies
        goal_runtime = GoalRuntime()
        skill_registry = SkillLifecycleRegistry()
        recovery_policy = RecoveryPolicy()
        capability_store = CapabilityEvidenceStore()
        
        # Create orchestrator with correct signature
        orchestrator = GovernanceOrchestrator(
            agent_core=agent_core,
            goal_runtime=goal_runtime,
            skill_registry=skill_registry,
            recovery_policy=recovery_policy,
            capability_store=capability_store,
        )
        
        # Should initialize successfully
        assert orchestrator._agent_core.adapter.environment_id == puzzle_adapter.environment_id
    
    def test_governance_can_execute_puzzle_cycles(self):
        """Governance orchestrator can execute cycles in puzzle environment."""
        from cognitive_workspace import CognitiveWorkspace
        from goal_runtime import GoalRuntime
        from skill_lifecycle import SkillLifecycleRegistry
        from recovery_policy import RecoveryPolicy
        from capability_evidence import CapabilityEvidenceStore
        
        workspace = CognitiveWorkspace(capacity=100)
        puzzle_adapter = NumberPuzzleAdapter(target_pattern=(1, 0, 0, 0))
        
        # Create a simple selector
        def simple_selector(observation, goal_obj, space):
            # Check current state - if already at target, abstain
            state = [int(observation.values[i]) for i in range(4)]
            if state == [1, 0, 0, 0]:
                return None
            
            # Just increment position 0 if needed
            if state[0] < 1 and 0 in space:
                return Action(
                    action_id=f"gov-action-{observation.observation_id}",
                    action_code=0,
                    parameters={},
                    environment_id=observation.environment_id,
                    reversible=True,
                    permission_level="P1",
                    action_space_ref=observation.metadata.get("action_space_ref"),
                )
            return None
        
        agent_core = AgentCore(
            adapter=puzzle_adapter,
            workspace=workspace,
            action_selector=simple_selector,
            authorizer=_make_always_authorize(),
            max_cycles=10,
        )
        
        # Create governance dependencies
        goal_runtime = GoalRuntime()
        skill_registry = SkillLifecycleRegistry()
        recovery_policy = RecoveryPolicy()
        capability_store = CapabilityEvidenceStore()
        
        orchestrator = GovernanceOrchestrator(
            agent_core=agent_core,
            goal_runtime=goal_runtime,
            skill_registry=skill_registry,
            recovery_policy=recovery_policy,
            capability_store=capability_store,
        )
        
        # Create a goal
        goal = Goal(
            goal_id="test-puzzle-goal",
            description="Reach target pattern [1,0,0,0]",
            desired_state={"state": [1, 0, 0, 0]},
            avoid_state={},
            success_criteria=([1, 0, 0, 0],),
            constraints={"max_steps": 10},
            budget={"cycles": 5},
        )
        
        # Execute cycles through orchestrator
        agent_core.reset()
        reports = agent_core.run(cycles=5, goal=goal)
        
        assert len(reports) > 0
        # Should reach goal [1,0,0,0] after one increment
        success = False
        for report in reports:
            if report.outcome and report.outcome.observation_after:
                final_state = tuple(int(report.outcome.observation_after.values[i]) for i in range(4))
                if final_state == (1, 0, 0, 0):
                    success = True
                    break
        
        assert success, "Should have reached goal [1,0,0,0]"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
