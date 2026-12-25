"""Comprehensive tests for intrinsic drives system."""

import pytest
from unittest.mock import Mock
import time

from intrinsic_drives import (
    CuriosityDrive,
    IntrinsicDrives,
    InterestProfile
)
from cognitive_contracts import Observation, Goal, EvidenceStatus


def make_observation(values: tuple, obs_id: str = None) -> Observation:
    """Helper to create test observations."""
    if obs_id is None:
        obs_id = f"obs_{int(time.time() * 1000000)}"
    
    return Observation(
        observation_id=obs_id,
        environment_id="test_env",
        environment_version="1.0",
        values=values,
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED
    )


class TestCuriosityDriveInitialization:
    """Test CuriosityDrive initialization and parameters."""
    
    def test_curiosity_drive_initialization(self):
        """Verify CuriosityDrive initializes with correct parameters."""
        drive = CuriosityDrive(
            novelty_threshold=0.6,
            error_threshold=0.4,
            max_history=500
        )
        
        assert drive.novelty_threshold == 0.6
        assert drive.error_threshold == 0.4
        assert drive.max_history == 500
        assert len(drive._interest_history) == 0
        assert drive.learning_engine is None


class TestInterestComputation:
    """Test interest score computation logic."""
    
    def test_compute_interest_high_error(self):
        """High prediction error should generate high interest."""
        drive = CuriosityDrive()
        obs = make_observation((3.0, 1.0, 4.0, 1.0))
        
        interest = drive.compute_interest(obs, prediction_error=0.85)
        
        # High error (0.85) + high novelty (1.0, first time) + medium learnability (0.5)
        # Expected: 0.4 * min(1.0, 0.85/2) + 0.3 * 1.0 + 0.3 * 0.5
        # = 0.4 * 0.425 + 0.3 + 0.15 = 0.17 + 0.3 + 0.15 = 0.62
        assert interest > 0.5
        assert interest < 0.7
    
    def test_compute_interest_low_error(self):
        """Low prediction error should generate lower interest."""
        drive = CuriosityDrive()
        obs = make_observation((1.0, 1.0, 1.0, 1.0))
        
        interest = drive.compute_interest(obs, prediction_error=0.15)
        
        # Low error (0.15) + high novelty (1.0) + low learnability (0.3)
        # Expected: 0.4 * 0.075 + 0.3 * 1.0 + 0.3 * 0.3 = 0.03 + 0.3 + 0.09 = 0.42
        assert interest > 0.35
        assert interest < 0.5
    
    def test_compute_interest_moderate_error_sweet_spot(self):
        """Moderate error in sweet spot should have high learnability."""
        drive = CuriosityDrive()
        obs = make_observation((2.0, 7.0, 1.8, 2.8))
        
        interest = drive.compute_interest(obs, prediction_error=0.5)
        
        # Moderate error (0.5) + high novelty (1.0) + high learnability (1.0)
        # Expected: 0.4 * 0.25 + 0.3 * 1.0 + 0.3 * 1.0 = 0.1 + 0.3 + 0.3 = 0.7
        assert interest > 0.6
        assert interest < 0.8


class TestNovelty:
    """Test novelty computation and decay."""
    
    def test_novelty_first_time(self):
        """First exposure to phenomenon should have novelty=1.0."""
        drive = CuriosityDrive()
        obs = make_observation((5.0, 5.0, 5.0, 5.0))
        
        novelty = drive._compute_novelty(obs)
        
        assert novelty == 1.0
    
    def test_novelty_decreases_with_exposure(self):
        """Novelty should decrease with repeated exposure."""
        drive = CuriosityDrive()
        obs = make_observation((2.0, 2.0, 2.0, 2.0))
        
        # First exposure
        interest1 = drive.compute_interest(obs, prediction_error=0.5)
        
        # Repeated exposures
        for _ in range(5):
            drive.compute_interest(obs, prediction_error=0.5)
        
        # Check novelty after multiple exposures
        novelty_after = drive._compute_novelty(obs)
        
        # After 6 exposures (attention_count=6): novelty = 1.0 / (1 + 6*0.1) = 1.0/1.6 = 0.625
        assert novelty_after < 1.0
        assert novelty_after > 0.5
        assert novelty_after < 0.7


class TestLearnability:
    """Test learnability estimation."""
    
    def test_learnability_too_easy(self):
        """Very low error should indicate low learnability."""
        drive = CuriosityDrive()
        obs = make_observation((1.0, 1.0, 1.0, 1.0))
        
        learnability = drive._estimate_learnability(obs, prediction_error=0.1)
        
        assert learnability == 0.3
    
    def test_learnability_moderate_error(self):
        """Moderate error should indicate high learnability."""
        drive = CuriosityDrive()
        obs = make_observation((3.0, 3.0, 3.0, 3.0))
        
        learnability = drive._estimate_learnability(obs, prediction_error=0.5)
        
        assert learnability == 1.0
    
    def test_learnability_too_hard(self):
        """Very high error should indicate medium learnability."""
        drive = CuriosityDrive()
        obs = make_observation((9.0, 9.0, 9.0, 9.0))
        
        learnability = drive._estimate_learnability(obs, prediction_error=0.95)
        
        assert learnability == 0.5


class TestTriggeringAndGoals:
    """Test goal triggering and generation."""
    
    def test_curiosity_triggered(self):
        """is_triggered should correctly identify interesting phenomena."""
        drive = CuriosityDrive(novelty_threshold=0.5)
        
        assert drive.is_triggered(0.6) is True
        assert drive.is_triggered(0.51) is True
        assert drive.is_triggered(0.5) is False
        assert drive.is_triggered(0.3) is False
    
    def test_propose_goal_structure(self):
        """Generated goals should have correct structure."""
        drive = CuriosityDrive()
        obs = make_observation((7.0, 7.0, 7.0, 7.0))
        
        goal = drive.propose_goal(obs, prediction_error=0.8)
        
        assert isinstance(goal, Goal)
        assert goal.goal_id.startswith("curiosity_")
        assert "prediction error" in goal.description.lower()
        assert goal.desired_state["prediction_error_reduced"] is True
        assert goal.desired_state["phenomenon_understood"] is True
        assert goal.constraints["safe_exploration"] is True
        assert goal.user_control_ref is None  # Autonomous
        assert goal.parent_goal_id is None
    
    def test_get_most_interesting_phenomena(self):
        """Should return top phenomena sorted by interest."""
        drive = CuriosityDrive()
        
        # Generate several observations with different interest levels
        obs1 = make_observation((1.0, 1.0, 1.0, 1.0))
        obs2 = make_observation((2.0, 2.0, 2.0, 2.0))
        obs3 = make_observation((3.0, 3.0, 3.0, 3.0))
        
        drive.compute_interest(obs1, prediction_error=0.2)  # Low interest
        drive.compute_interest(obs2, prediction_error=0.6)  # High interest
        drive.compute_interest(obs3, prediction_error=0.4)  # Medium interest
        
        top = drive.get_most_interesting_phenomena(top_k=2)
        
        assert len(top) == 2
        assert top[0].interest_score >= top[1].interest_score
        assert all(isinstance(p, InterestProfile) for p in top)


class TestIntrinsicDrivesIntegration:
    """Test the main IntrinsicDrives interface."""
    
    def test_intrinsic_drives_initialization(self):
        """IntrinsicDrives should initialize correctly."""
        drives = IntrinsicDrives()
        
        assert drives._curiosity is not None
        assert drives._weights["curiosity"] == 1.0
        assert len(drives._goal_generation_history) == 0
    
    def test_intrinsic_drives_generate_goal_high_error(self):
        """High error should trigger goal generation."""
        drives = IntrinsicDrives()
        obs = make_observation((8.0, 8.0, 8.0, 8.0))
        
        goal = drives.generate_goal(obs, prediction_error=0.7)
        
        # With high error and first exposure, should generate goal
        assert goal is not None
        assert isinstance(goal, Goal)
        assert len(drives._goal_generation_history) == 1
        assert drives._goal_generation_history[0]["drive"] == "curiosity"
    
    def test_intrinsic_drives_no_goal_low_error(self):
        """Low error with repeated exposure might not generate goal."""
        drives = IntrinsicDrives()
        obs = make_observation((4.0, 4.0, 4.0, 4.0))
        
        # First exposure with low error
        goal = drives.generate_goal(obs, prediction_error=0.1)
        
        # Low error means low interest even with high novelty
        # Interest = 0.4 * 0.05 + 0.3 * 1.0 + 0.3 * 0.3 = 0.02 + 0.3 + 0.09 = 0.41
        # Below threshold of 0.5
        assert goal is None
        assert len(drives._goal_generation_history) == 0
    
    def test_generation_stats(self):
        """Statistics should correctly track goal generation."""
        drives = IntrinsicDrives()
        
        # Generate some goals
        obs1 = make_observation((6.0, 6.0, 6.0, 6.0))
        obs2 = make_observation((7.0, 7.0, 7.0, 7.0))
        obs3 = make_observation((8.0, 8.0, 8.0, 8.0))
        
        drives.generate_goal(obs1, prediction_error=0.7)
        drives.generate_goal(obs2, prediction_error=0.1)  # Might not generate
        drives.generate_goal(obs3, prediction_error=0.6)
        
        stats = drives.get_generation_stats()
        
        assert "total_goals_generated" in stats
        assert "curiosity_count" in stats
        assert "curiosity_rate" in stats
        assert stats["curiosity_count"] == stats["total_goals_generated"]
        assert stats["total_goals_generated"] >= 1


class TestInterestHistoryManagement:
    """Test interest history tracking and limits."""
    
    def test_interest_history_limit(self):
        """History should not exceed max_history."""
        drive = CuriosityDrive(max_history=10)
        
        # Generate more observations than max_history
        for i in range(20):
            obs = make_observation((float(i), float(i), float(i), float(i)))
            drive.compute_interest(obs, prediction_error=0.5)
        
        # Should keep only max_history entries
        assert len(drive._interest_history) == 10
    
    def test_interest_profile_updates(self):
        """Repeated observations should update profile correctly."""
        drive = CuriosityDrive()
        obs = make_observation((9.0, 9.0, 9.0, 9.0))
        
        # First observation
        drive.compute_interest(obs, prediction_error=0.5)
        phenomenon_id = drive._get_phenomenon_id(obs)
        profile1 = drive._interest_history[phenomenon_id]
        
        # Second observation
        time.sleep(0.01)  # Ensure different timestamp
        drive.compute_interest(obs, prediction_error=0.6)
        profile2 = drive._interest_history[phenomenon_id]
        
        # Check updates
        assert profile2.attention_count == 2
        assert profile1.attention_count == 1
        assert profile2.last_seen > profile1.last_seen
        assert profile2.first_seen == profile1.first_seen


class TestPhenomenonIdentification:
    """Test phenomenon ID generation."""
    
    def test_phenomenon_id_similar_values(self):
        """Similar observations should map to same phenomenon."""
        drive = CuriosityDrive()
        
        obs1 = make_observation((1.04, 2.03, 3.02, 4.01))
        obs2 = make_observation((1.03, 2.04, 3.03, 4.02))
        
        id1 = drive._get_phenomenon_id(obs1)
        id2 = drive._get_phenomenon_id(obs2)
        
        # Both round to (1.0, 2.0, 3.0, 4.0)
        assert id1 == id2
    
    def test_phenomenon_id_different_values(self):
        """Different observations should map to different phenomena."""
        drive = CuriosityDrive()
        
        obs1 = make_observation((1.0, 2.0, 3.0, 4.0))
        obs2 = make_observation((5.0, 6.0, 7.0, 8.0))
        
        id1 = drive._get_phenomenon_id(obs1)
        id2 = drive._get_phenomenon_id(obs2)
        
        assert id1 != id2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
