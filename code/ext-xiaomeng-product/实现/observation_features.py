"""Observation feature extraction for DN-Growth 通用智能 system.

This module extracts statistical and structural features from observations,
enabling the system to recognize patterns beyond raw numeric values.

Core philosophy:
- Humans don't process raw perceptual data directly
- We extract features: "increasing", "uniform", "alternating"
- Features are discovered through statistical analysis, not hand-coded rules
- This enables generalization across different concrete states

Example:
    [1,2,3,4] → "monotonic increasing, range=3"
    [2,2,2,2] → "uniform, variance=0"
    [1,3,1,3] → "alternating, unique_values=2"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from cognitive_contracts import Observation


@dataclass(frozen=True)
class ObservationFeatures:
    """Feature representation of an observation.
    
    Not just raw values, but statistical properties and structural patterns.
    """
    
    # Raw data
    raw_values: tuple[float, ...]
    
    # Statistical features
    mean: float
    variance: float
    std_dev: float
    min_value: float
    max_value: float
    range_span: float
    
    # Structural features
    is_uniform: bool              # All values equal
    is_monotonic_increasing: bool
    is_monotonic_decreasing: bool
    is_alternating: bool          # Alternating pattern (e.g. [1,2,1,2])
    has_symmetry: bool            # Symmetric (e.g. [1,2,2,1])
    
    # Pattern features
    unique_values: int            # Number of distinct values
    repetition_count: dict[float, int]  # How many times each value appears
    
    # Relative features (compared to a target state)
    distance_to_target: Optional[float] = None
    similarity_to_target: Optional[float] = None


class ObservationFeatureExtractor:
    """Extract features from observations.
    
    Core principle:
    - Don't predefine "good" features
    - Compute as many statistical and structural properties as possible
    - Let the learning engine discover which features are useful
    """
    
    def __init__(self, tolerance: float = 1e-6):
        """Initialize feature extractor.
        
        Args:
            tolerance: Numerical tolerance for equality checks
        """
        self._tolerance = tolerance
    
    def extract(
        self, 
        observation: Observation,
        target_state: Optional[Sequence[float]] = None,
    ) -> ObservationFeatures:
        """Extract all features from an observation.
        
        Args:
            observation: The observation to analyze
            target_state: Optional target state for computing distance
            
        Returns:
            ObservationFeatures object containing all extracted features
        """
        values = np.array(observation.values, dtype=np.float64)
        
        # Handle empty observations
        if len(values) == 0:
            return ObservationFeatures(
                raw_values=tuple(observation.values),
                mean=0.0,
                variance=0.0,
                std_dev=0.0,
                min_value=0.0,
                max_value=0.0,
                range_span=0.0,
                is_uniform=True,
                is_monotonic_increasing=True,
                is_monotonic_decreasing=True,
                is_alternating=False,
                has_symmetry=True,
                unique_values=0,
                repetition_count={},
                distance_to_target=None,
                similarity_to_target=None,
            )
        
        # Statistical features
        mean = float(np.mean(values))
        variance = float(np.var(values))
        std_dev = float(np.std(values))
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        range_span = max_val - min_val
        
        # Structural features
        is_uniform = self._check_uniform(values)
        is_mono_inc = self._check_monotonic_increasing(values)
        is_mono_dec = self._check_monotonic_decreasing(values)
        is_alternating = self._check_alternating(values)
        has_symmetry = self._check_symmetry(values)
        
        # Pattern features
        unique_vals = len(np.unique(values))
        rep_count = self._count_repetitions(values)
        
        # Relative features
        distance = None
        similarity = None
        
        if target_state is not None:
            target = np.array(target_state, dtype=np.float64)
            if len(target) == len(values):
                distance = float(np.linalg.norm(values - target))
                
                # Similarity: based on normalized distance
                # Assume max value is 10 for normalization
                max_possible_distance = float(np.linalg.norm(np.ones_like(values) * 10))
                if max_possible_distance > 0:
                    similarity = 1.0 - (distance / max_possible_distance)
                    similarity = max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
                else:
                    similarity = 1.0
        
        return ObservationFeatures(
            raw_values=tuple(observation.values),
            mean=mean,
            variance=variance,
            std_dev=std_dev,
            min_value=min_val,
            max_value=max_val,
            range_span=range_span,
            is_uniform=is_uniform,
            is_monotonic_increasing=is_mono_inc,
            is_monotonic_decreasing=is_mono_dec,
            is_alternating=is_alternating,
            has_symmetry=has_symmetry,
            unique_values=unique_vals,
            repetition_count=rep_count,
            distance_to_target=distance,
            similarity_to_target=similarity,
        )
    
    def _check_uniform(self, values: np.ndarray) -> bool:
        """Check if all values are equal."""
        if len(values) == 0:
            return True
        return bool(np.all(np.abs(values - values[0]) < self._tolerance))
    
    def _check_monotonic_increasing(self, values: np.ndarray) -> bool:
        """Check if sequence is monotonically increasing."""
        if len(values) <= 1:
            return True
        return bool(np.all(np.diff(values) >= -self._tolerance))
    
    def _check_monotonic_decreasing(self, values: np.ndarray) -> bool:
        """Check if sequence is monotonically decreasing."""
        if len(values) <= 1:
            return True
        return bool(np.all(np.diff(values) <= self._tolerance))
    
    def _check_alternating(self, values: np.ndarray) -> bool:
        """Check for alternating pattern.
        
        Example: [1,2,1,2] or [3,5,3,5]
        Even positions have one value, odd positions have another.
        """
        if len(values) < 2:
            return False
        
        # Check if even positions are all equal
        even_vals = values[::2]
        even_uniform = bool(np.all(np.abs(even_vals - even_vals[0]) < self._tolerance))
        
        # Check if odd positions are all equal
        odd_vals = values[1::2]
        if len(odd_vals) == 0:
            return False
        odd_uniform = bool(np.all(np.abs(odd_vals - odd_vals[0]) < self._tolerance))
        
        # Must have exactly 2 unique values
        unique_check = len(np.unique(values)) == 2
        
        return even_uniform and odd_uniform and unique_check
    
    def _check_symmetry(self, values: np.ndarray) -> bool:
        """Check if sequence is symmetric (palindrome).
        
        Example: [1,2,2,1]
        """
        if len(values) == 0:
            return True
        return bool(np.allclose(values, values[::-1], atol=self._tolerance))
    
    def _count_repetitions(self, values: np.ndarray) -> dict[float, int]:
        """Count how many times each value appears."""
        unique, counts = np.unique(values, return_counts=True)
        return {float(val): int(count) for val, count in zip(unique, counts)}
    
    def compare_features(
        self,
        features1: ObservationFeatures,
        features2: ObservationFeatures,
    ) -> dict:
        """Compare two observations' features to understand change.
        
        Purpose: Understand "what changed" not just in values, but in structure.
        
        Args:
            features1: Features before action
            features2: Features after action
            
        Returns:
            Dictionary describing the differences
        """
        values1 = np.array(features1.raw_values, dtype=np.float64)
        values2 = np.array(features2.raw_values, dtype=np.float64)
        
        value_change = 0.0
        if len(values1) == len(values2):
            value_change = float(np.linalg.norm(values2 - values1))
        
        return {
            'value_change': value_change,
            'mean_change': features2.mean - features1.mean,
            'variance_change': features2.variance - features1.variance,
            'range_change': features2.range_span - features1.range_span,
            'structure_change': {
                'lost_uniformity': features1.is_uniform and not features2.is_uniform,
                'gained_uniformity': not features1.is_uniform and features2.is_uniform,
                'lost_monotonicity': (
                    (features1.is_monotonic_increasing or features1.is_monotonic_decreasing)
                    and not (features2.is_monotonic_increasing or features2.is_monotonic_decreasing)
                ),
                'gained_monotonicity': (
                    not (features1.is_monotonic_increasing or features1.is_monotonic_decreasing)
                    and (features2.is_monotonic_increasing or features2.is_monotonic_decreasing)
                ),
                'lost_symmetry': features1.has_symmetry and not features2.has_symmetry,
                'gained_symmetry': not features1.has_symmetry and features2.has_symmetry,
                'lost_alternating': features1.is_alternating and not features2.is_alternating,
                'gained_alternating': not features1.is_alternating and features2.is_alternating,
            },
            'pattern_change': {
                'unique_values_change': features2.unique_values - features1.unique_values,
            },
        }


class FeatureAwareLearningEngine:
    """Enhanced learning engine using features instead of raw values.
    
    Wraps CausalLearningEngine to add feature-based learning.
    Does not modify the base engine - just adds feature extraction layer.
    """
    
    def __init__(self, base_engine, feature_extractor: ObservationFeatureExtractor):
        """Initialize feature-aware learning engine.
        
        Args:
            base_engine: CausalLearningEngine instance
            feature_extractor: ObservationFeatureExtractor instance
        """
        self._base_engine = base_engine
        self._extractor = feature_extractor
        self._feature_history: list[tuple[ObservationFeatures, ObservationFeatures, bool]] = []
    
    def ingest_with_features(
        self,
        obs_before: Observation,
        action,
        obs_after: Observation,
        success: bool,
    ) -> dict:
        """Learn from transition with feature extraction.
        
        Args:
            obs_before: State before action
            action: Action taken
            obs_after: State after action
            success: Whether the action succeeded
            
        Returns:
            Dictionary with features and comparison
        """
        # Extract features
        features_before = self._extractor.extract(obs_before)
        features_after = self._extractor.extract(obs_after)
        
        # Compare features
        feature_diff = self._extractor.compare_features(features_before, features_after)
        
        # Store for pattern analysis
        self._feature_history.append((features_before, features_after, success))
        
        # Note: In future tasks, we'll enhance the base engine to use features
        # For now, we just track them alongside the original learning
        
        return {
            'features_before': features_before,
            'features_after': features_after,
            'feature_diff': feature_diff,
        }
    
    def get_feature_history(self) -> list[tuple[ObservationFeatures, ObservationFeatures, bool]]:
        """Get history of feature transitions."""
        return list(self._feature_history)
    
    def analyze_patterns(self) -> dict:
        """Analyze patterns in feature transitions.
        
        Returns:
            Statistics about what kinds of changes occurred
        """
        if not self._feature_history:
            return {
                'total_transitions': 0,
                'structure_changes': {},
            }
        
        structure_changes = {
            'lost_uniformity': 0,
            'gained_uniformity': 0,
            'lost_monotonicity': 0,
            'gained_monotonicity': 0,
        }
        
        for before, after, _ in self._feature_history:
            if before.is_uniform and not after.is_uniform:
                structure_changes['lost_uniformity'] += 1
            if not before.is_uniform and after.is_uniform:
                structure_changes['gained_uniformity'] += 1
            if (before.is_monotonic_increasing or before.is_monotonic_decreasing) and \
               not (after.is_monotonic_increasing or after.is_monotonic_decreasing):
                structure_changes['lost_monotonicity'] += 1
            if not (before.is_monotonic_increasing or before.is_monotonic_decreasing) and \
               (after.is_monotonic_increasing or after.is_monotonic_decreasing):
                structure_changes['gained_monotonicity'] += 1
        
        return {
            'total_transitions': len(self._feature_history),
            'structure_changes': structure_changes,
        }


__all__ = [
    "ObservationFeatures",
    "ObservationFeatureExtractor",
    "FeatureAwareLearningEngine",
]
