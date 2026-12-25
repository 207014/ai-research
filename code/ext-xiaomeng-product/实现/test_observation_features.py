"""Tests for observation feature extraction.

Test coverage:
- Statistical features (mean, variance, range)
- Structural features (uniform, monotonic, alternating, symmetric)
- Pattern features (unique values, repetitions)
- Relative features (distance to target)
- Feature comparison
- Feature-aware learning engine
"""

import pytest
import numpy as np

from cognitive_contracts import Observation, Action, EvidenceStatus
from observation_features import (
    ObservationFeatures,
    ObservationFeatureExtractor,
    FeatureAwareLearningEngine,
)
from causal_learning import CausalLearningEngine


def make_observation(values: tuple[float, ...], obs_id: str = "test") -> Observation:
    """Helper to create test observations."""
    return Observation(
        observation_id=obs_id,
        environment_id="test_env",
        environment_version="1.0",
        values=values,
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )


def make_action(action_code: int, env_id: str = "test_env") -> Action:
    """Helper to create test actions."""
    return Action(
        action_id=f"action_{action_code}",
        action_code=action_code,
        parameters={},
        environment_id=env_id,
        reversible=True,
        permission_level="safe",
        action_space_ref="test",
    )


class TestObservationFeatureExtractor:
    """Test feature extraction from observations."""
    
    def test_extract_uniform_pattern(self):
        """Identify all-equal pattern."""
        obs = make_observation((2.0, 2.0, 2.0, 2.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_uniform is True
        assert features.unique_values == 1
        assert features.variance < 0.01
        assert features.range_span == 0.0
        assert features.mean == 2.0
    
    def test_extract_monotonic_increasing(self):
        """Identify increasing sequence."""
        obs = make_observation((1.0, 2.0, 3.0, 4.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_monotonic_increasing is True
        assert features.is_monotonic_decreasing is False
        assert features.range_span == 3.0
        assert features.min_value == 1.0
        assert features.max_value == 4.0
        assert features.mean == 2.5
    
    def test_extract_monotonic_decreasing(self):
        """Identify decreasing sequence."""
        obs = make_observation((4.0, 3.0, 2.0, 1.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_monotonic_increasing is False
        assert features.is_monotonic_decreasing is True
        assert features.range_span == 3.0
    
    def test_extract_alternating_pattern(self):
        """Identify alternating pattern."""
        obs = make_observation((1.0, 3.0, 1.0, 3.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_alternating is True
        assert features.unique_values == 2
        assert features.repetition_count[1.0] == 2
        assert features.repetition_count[3.0] == 2
    
    def test_extract_symmetry(self):
        """Identify symmetric pattern."""
        obs = make_observation((1.0, 2.0, 2.0, 1.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.has_symmetry is True
        assert features.unique_values == 2
    
    def test_extract_no_special_pattern(self):
        """Random pattern has no special structure."""
        obs = make_observation((1.0, 5.0, 2.0, 8.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_uniform is False
        assert features.is_monotonic_increasing is False
        assert features.is_monotonic_decreasing is False
        assert features.is_alternating is False
        assert features.has_symmetry is False
    
    def test_distance_to_target(self):
        """Calculate distance to target state."""
        obs = make_observation((1.0, 1.0, 1.0, 1.0))
        target = (3.0, 3.0, 3.0, 3.0)
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs, target)
        
        # Distance = sqrt((2^2)*4) = sqrt(16) = 4.0
        assert features.distance_to_target == pytest.approx(4.0, abs=0.01)
        assert 0.0 <= features.similarity_to_target <= 1.0
        # Closer states have higher similarity
        assert features.similarity_to_target < 1.0
    
    def test_distance_to_target_zero(self):
        """Distance is zero when observation equals target."""
        obs = make_observation((5.0, 5.0, 5.0, 5.0))
        target = (5.0, 5.0, 5.0, 5.0)
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs, target)
        
        assert features.distance_to_target == pytest.approx(0.0, abs=0.01)
        assert features.similarity_to_target == pytest.approx(1.0, abs=0.01)
    
    def test_statistical_features(self):
        """Verify statistical feature calculation."""
        obs = make_observation((1.0, 2.0, 3.0, 4.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.mean == pytest.approx(2.5, abs=0.01)
        assert features.variance == pytest.approx(1.25, abs=0.01)
        assert features.std_dev == pytest.approx(1.118, abs=0.01)
        assert features.min_value == 1.0
        assert features.max_value == 4.0
        assert features.range_span == 3.0
    
    def test_repetition_count(self):
        """Count value repetitions correctly."""
        obs = make_observation((1.0, 2.0, 2.0, 3.0, 3.0, 3.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.repetition_count[1.0] == 1
        assert features.repetition_count[2.0] == 2
        assert features.repetition_count[3.0] == 3
        assert features.unique_values == 3
    
    def test_empty_observation(self):
        """Handle empty observation gracefully."""
        obs = make_observation(())
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        # Should not crash
        assert features.is_uniform is True  # Vacuously true
        assert features.unique_values == 0
    
    def test_single_value_observation(self):
        """Handle single-value observation."""
        obs = make_observation((5.0,))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.is_uniform is True
        assert features.is_monotonic_increasing is True
        assert features.is_monotonic_decreasing is True
        assert features.range_span == 0.0
        assert features.mean == 5.0


class TestFeatureComparison:
    """Test comparing features between observations."""
    
    def test_compare_features_value_change(self):
        """Detect value changes."""
        obs1 = make_observation((0.0, 0.0, 0.0, 0.0))
        obs2 = make_observation((1.0, 0.0, 0.0, 0.0))
        
        extractor = ObservationFeatureExtractor()
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        diff = extractor.compare_features(features1, features2)
        
        assert diff['value_change'] == pytest.approx(1.0, abs=0.01)
        assert diff['structure_change']['lost_uniformity'] is True
        assert diff['structure_change']['gained_uniformity'] is False
    
    def test_compare_features_mean_change(self):
        """Detect mean changes."""
        obs1 = make_observation((1.0, 2.0, 3.0, 4.0))
        obs2 = make_observation((2.0, 3.0, 4.0, 5.0))
        
        extractor = ObservationFeatureExtractor()
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        diff = extractor.compare_features(features1, features2)
        
        assert diff['mean_change'] == pytest.approx(1.0, abs=0.01)
        assert diff['range_change'] == pytest.approx(0.0, abs=0.01)
    
    def test_compare_features_gained_uniformity(self):
        """Detect gaining uniformity."""
        obs1 = make_observation((1.0, 2.0, 3.0, 4.0))
        obs2 = make_observation((5.0, 5.0, 5.0, 5.0))
        
        extractor = ObservationFeatureExtractor()
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        diff = extractor.compare_features(features1, features2)
        
        assert diff['structure_change']['gained_uniformity'] is True
        assert diff['structure_change']['lost_uniformity'] is False
        # Note: [5,5,5,5] is still monotonic (flat is monotonic)
        # so we don't lose monotonicity, just the increasing range
    
    def test_compare_features_symmetry_change(self):
        """Detect symmetry changes."""
        obs1 = make_observation((1.0, 2.0, 2.0, 1.0))  # Symmetric
        obs2 = make_observation((1.0, 2.0, 3.0, 4.0))  # Not symmetric
        
        extractor = ObservationFeatureExtractor()
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        diff = extractor.compare_features(features1, features2)
        
        assert diff['structure_change']['lost_symmetry'] is True
        assert diff['structure_change']['gained_symmetry'] is False


class TestFeatureAwareLearningEngine:
    """Test feature-aware learning engine."""
    
    def test_ingest_with_features(self):
        """Ingest transition and extract features."""
        base_engine = CausalLearningEngine()
        extractor = ObservationFeatureExtractor()
        feature_engine = FeatureAwareLearningEngine(base_engine, extractor)
        
        obs_before = make_observation((0.0, 0.0, 0.0, 0.0))
        obs_after = make_observation((1.0, 0.0, 0.0, 0.0))
        action = make_action(0)
        
        result = feature_engine.ingest_with_features(
            obs_before, action, obs_after, success=True
        )
        
        assert 'features_before' in result
        assert 'features_after' in result
        assert 'feature_diff' in result
        
        assert result['features_before'].is_uniform is True
        assert result['features_after'].is_uniform is False
        assert result['feature_diff']['structure_change']['lost_uniformity'] is True
    
    def test_feature_history_tracking(self):
        """Track history of feature transitions."""
        base_engine = CausalLearningEngine()
        extractor = ObservationFeatureExtractor()
        feature_engine = FeatureAwareLearningEngine(base_engine, extractor)
        
        # Ingest multiple transitions
        for i in range(3):
            obs_before = make_observation((0.0, 0.0, 0.0, 0.0), f"obs_{i}_before")
            obs_after = make_observation((1.0, 0.0, 0.0, 0.0), f"obs_{i}_after")
            action = make_action(i)
            
            feature_engine.ingest_with_features(
                obs_before, action, obs_after, success=True
            )
        
        history = feature_engine.get_feature_history()
        assert len(history) == 3
        
        # Each entry is (features_before, features_after, success)
        for before, after, success in history:
            assert isinstance(before, ObservationFeatures)
            assert isinstance(after, ObservationFeatures)
            assert success is True
    
    def test_analyze_patterns(self):
        """Analyze patterns in feature transitions."""
        base_engine = CausalLearningEngine()
        extractor = ObservationFeatureExtractor()
        feature_engine = FeatureAwareLearningEngine(base_engine, extractor)
        
        # Transition 1: Break uniformity
        obs1_before = make_observation((2.0, 2.0, 2.0, 2.0), "obs1_before")
        obs1_after = make_observation((3.0, 2.0, 2.0, 2.0), "obs1_after")
        feature_engine.ingest_with_features(
            obs1_before, make_action(0), obs1_after, success=True
        )
        
        # Transition 2: Gain uniformity
        obs2_before = make_observation((1.0, 2.0, 3.0, 4.0), "obs2_before")
        obs2_after = make_observation((5.0, 5.0, 5.0, 5.0), "obs2_after")
        feature_engine.ingest_with_features(
            obs2_before, make_action(1), obs2_after, success=True
        )
        
        stats = feature_engine.analyze_patterns()
        
        assert stats['total_transitions'] == 2
        assert stats['structure_changes']['lost_uniformity'] == 1
        assert stats['structure_changes']['gained_uniformity'] == 1


class TestFeatureGeneralization:
    """Test that features help generalize across different concrete states."""
    
    def test_different_states_same_feature(self):
        """Different concrete states can have same features."""
        extractor = ObservationFeatureExtractor()
        
        # Two different uniform states
        obs1 = make_observation((0.0, 0.0, 0.0, 0.0))
        obs2 = make_observation((5.0, 5.0, 5.0, 5.0))
        
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        # Different values, but same structure
        assert features1.raw_values != features2.raw_values
        assert features1.is_uniform is True
        assert features2.is_uniform is True
        assert features1.unique_values == features2.unique_values == 1
    
    def test_same_pattern_different_scale(self):
        """Same pattern at different scales."""
        extractor = ObservationFeatureExtractor()
        
        obs1 = make_observation((1.0, 2.0, 3.0, 4.0))
        obs2 = make_observation((10.0, 20.0, 30.0, 40.0))
        
        features1 = extractor.extract(obs1)
        features2 = extractor.extract(obs2)
        
        # Same structural pattern
        assert features1.is_monotonic_increasing is True
        assert features2.is_monotonic_increasing is True
        assert features1.unique_values == features2.unique_values == 4
        
        # Different scale
        assert features2.range_span > features1.range_span


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_tolerance_near_equality(self):
        """Handle near-equal values with tolerance."""
        obs = make_observation((2.0, 2.0000001, 2.0, 2.0))
        
        extractor = ObservationFeatureExtractor(tolerance=1e-5)
        features = extractor.extract(obs)
        
        # Should consider this uniform with appropriate tolerance
        assert features.is_uniform is True
    
    def test_large_values(self):
        """Handle large numeric values."""
        obs = make_observation((1000.0, 2000.0, 3000.0, 4000.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.mean == 2500.0
        assert features.range_span == 3000.0
        assert features.is_monotonic_increasing is True
    
    def test_negative_values(self):
        """Handle negative values."""
        obs = make_observation((-4.0, -3.0, -2.0, -1.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.min_value == -4.0
        assert features.max_value == -1.0
        assert features.is_monotonic_increasing is True
    
    def test_mixed_positive_negative(self):
        """Handle mixed positive and negative values."""
        obs = make_observation((-2.0, -1.0, 1.0, 2.0))
        
        extractor = ObservationFeatureExtractor()
        features = extractor.extract(obs)
        
        assert features.mean == 0.0
        assert features.range_span == 4.0
        # Note: [-2,-1,1,2] is NOT symmetric (would need to be [-2,-1,-1,-2] or [2,1,-1,-2])
        # It's monotonic increasing
        assert features.is_monotonic_increasing is True


class TestIntegrationWithCausalLearning:
    """Test integration with causal learning engine."""
    
    def test_feature_engine_wraps_base_engine(self):
        """Feature engine wraps base engine correctly."""
        base_engine = CausalLearningEngine()
        extractor = ObservationFeatureExtractor()
        feature_engine = FeatureAwareLearningEngine(base_engine, extractor)
        
        assert feature_engine._base_engine is base_engine
        assert feature_engine._extractor is extractor
    
    def test_features_available_for_future_use(self):
        """Features are stored for future rule generalization."""
        base_engine = CausalLearningEngine()
        extractor = ObservationFeatureExtractor()
        feature_engine = FeatureAwareLearningEngine(base_engine, extractor)
        
        obs_before = make_observation((0.0, 0.0, 0.0, 0.0))
        obs_after = make_observation((1.0, 0.0, 0.0, 0.0))
        action = make_action(0)
        
        result = feature_engine.ingest_with_features(
            obs_before, action, obs_after, success=True
        )
        
        # Features are accessible
        features_before = result['features_before']
        features_after = result['features_after']
        
        # Can be used to form rules like:
        # "uniform state + action → non-uniform state"
        assert features_before.is_uniform is True
        assert features_after.is_uniform is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
