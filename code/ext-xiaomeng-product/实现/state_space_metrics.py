"""State space metrics for DN-Growth 通用智能 system.

Computes structured differences between states, not just scalar distances.
Enables the system to understand "what needs to change" to reach a goal.

Core philosophy:
- Distance is not enough: we need direction, magnitude, and priority
- Structure matters: which dimensions need change, in what order
- Completion tracking: how much of the goal is already achieved
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from cognitive_contracts import Observation


@dataclass(frozen=True)
class StateDifference:
    """Structured representation of the difference between two states.
    
    Not just "how far", but "what exactly needs to change".
    
    This enables goal-directed reasoning:
    - Which dimensions need adjustment
    - In what direction (increase/decrease)
    - By how much
    - Which to prioritize
    """
    
    # Global distance metrics
    euclidean_distance: float      # L2 norm
    manhattan_distance: float       # L1 norm (sum of absolute differences)
    max_element_diff: float         # Maximum single-dimension difference
    
    # Element-wise differences
    element_diffs: tuple[float, ...]  # target[i] - current[i] for each dimension
    
    # Structural analysis
    sign_pattern: tuple[int, ...]   # +1 = needs increase, -1 = needs decrease, 0 = achieved
    magnitude_pattern: tuple[float, ...]  # Absolute change needed per dimension
    
    # Priority ordering
    priority_order: tuple[int, ...]  # Indices sorted by magnitude (largest first)
    
    # Completion tracking
    completion_ratio: float  # 0.0 (nothing achieved) to 1.0 (fully achieved)
    completed_dimensions: tuple[int, ...]  # Which dimensions are within tolerance


class StateSpaceMetrics:
    """Computes metrics and differences in the state space.
    
    Responsibilities:
    1. Calculate distance between states
    2. Analyze the structure of differences
    3. Identify which dimensions need change
    4. Prioritize dimensions by urgency
    
    This is the foundation for goal understanding.
    """
    
    def __init__(self, tolerance: float = 0.1):
        """Initialize metrics calculator.
        
        Args:
            tolerance: Threshold for considering a dimension "achieved"
        """
        self._tolerance = tolerance
    
    def compute_difference(
        self,
        current: Observation,
        target: Observation,
    ) -> StateDifference:
        """Compute structured difference from current to target state.
        
        Returns not just distance, but a complete analysis of what needs to change.
        
        Args:
            current: Current state
            target: Desired target state
            
        Returns:
            StateDifference containing all structural information
            
        Raises:
            ValueError: If observations have different dimensions
        """
        curr_values = np.array(current.values, dtype=np.float64)
        target_values = np.array(target.values, dtype=np.float64)
        
        if len(curr_values) != len(target_values):
            raise ValueError(
                f"Dimension mismatch: current has {len(curr_values)}, "
                f"target has {len(target_values)}"
            )
        
        # Compute difference vector: what needs to change
        diff_vector = target_values - curr_values
        
        # Global distance metrics
        euclidean = float(np.linalg.norm(diff_vector))
        manhattan = float(np.sum(np.abs(diff_vector)))
        max_diff = float(np.max(np.abs(diff_vector))) if len(diff_vector) > 0 else 0.0
        
        # Element-wise analysis
        element_diffs = tuple(float(d) for d in diff_vector)
        
        # Sign pattern: direction of change needed
        sign_pattern = tuple(int(np.sign(d)) for d in diff_vector)
        
        # Magnitude pattern: amount of change needed
        magnitude_pattern = tuple(float(abs(d)) for d in diff_vector)
        
        # Priority ordering: sort by magnitude (descending)
        priority_order = tuple(int(i) for i in np.argsort(np.abs(diff_vector))[::-1])
        
        # Completion tracking
        completed_mask = np.abs(diff_vector) < self._tolerance
        completed_dims = tuple(int(i) for i in np.where(completed_mask)[0])
        
        if len(diff_vector) > 0:
            completion = float(np.sum(completed_mask) / len(diff_vector))
        else:
            completion = 1.0
        
        return StateDifference(
            euclidean_distance=euclidean,
            manhattan_distance=manhattan,
            max_element_diff=max_diff,
            element_diffs=element_diffs,
            sign_pattern=sign_pattern,
            magnitude_pattern=magnitude_pattern,
            priority_order=priority_order,
            completion_ratio=completion,
            completed_dimensions=completed_dims,
        )
    
    def is_goal_achieved(
        self,
        current: Observation,
        target: Observation,
        tolerance: Optional[float] = None,
    ) -> bool:
        """Check if current state satisfies the goal.
        
        Uses tolerance to handle numerical precision and "close enough" cases.
        
        Args:
            current: Current state
            target: Goal state
            tolerance: Optional override for achievement threshold
            
        Returns:
            True if goal is achieved within tolerance
        """
        threshold = tolerance if tolerance is not None else self._tolerance
        diff = self.compute_difference(current, target)
        return diff.euclidean_distance < threshold
    
    def get_most_urgent_dimension(
        self,
        difference: StateDifference,
    ) -> Optional[int]:
        """Identify the dimension that needs the most change.
        
        This is the dimension with the largest gap to target.
        
        Args:
            difference: Computed state difference
            
        Returns:
            Index of most urgent dimension, or None if all achieved
        """
        if len(difference.priority_order) == 0:
            return None
        
        # Check if the highest priority dimension is actually incomplete
        most_urgent_idx = difference.priority_order[0]
        if difference.magnitude_pattern[most_urgent_idx] < self._tolerance:
            return None  # All dimensions achieved
        
        return most_urgent_idx
    
    def get_incomplete_dimensions(
        self,
        difference: StateDifference,
    ) -> tuple[int, ...]:
        """Get all dimensions that haven't reached target.
        
        Args:
            difference: Computed state difference
            
        Returns:
            Tuple of dimension indices that need change
        """
        incomplete = [
            i for i, mag in enumerate(difference.magnitude_pattern)
            if mag >= self._tolerance
        ]
        return tuple(incomplete)
    
    def estimate_steps_needed(
        self,
        difference: StateDifference,
        avg_step_distance: float = 1.0,
    ) -> int:
        """Estimate how many steps needed to reach goal.
        
        Simple heuristic: manhattan distance / average progress per step.
        
        Args:
            difference: Computed state difference
            avg_step_distance: Expected progress per action
            
        Returns:
            Estimated number of steps
        """
        if avg_step_distance <= 0:
            raise ValueError("avg_step_distance must be positive")
        
        return max(1, int(np.ceil(difference.manhattan_distance / avg_step_distance)))


__all__ = [
    "StateDifference",
    "StateSpaceMetrics",
]
