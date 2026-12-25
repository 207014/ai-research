"""Goal analysis and decomposition for DN-Growth 通用智能 system.

Transforms high-level goals into actionable subgoals by analyzing
the gap between current state and desired state.

Core philosophy:
- Goals are understood through state space analysis
- Decomposition is automatic, not rule-based
- Subgoals emerge from structural analysis of the gap
- Progress is tracked by measuring gap reduction
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from cognitive_contracts import Goal, Observation
from state_space_metrics import StateDifference, StateSpaceMetrics


@dataclass(frozen=True)
class SubGoal:
    """A focused subgoal targeting one dimension of the state space.
    
    Represents: "Change dimension X from current_value to target_value"
    
    Not a full Goal object, but a concrete, atomic objective.
    """
    
    dimension: int              # Which dimension to change
    current_value: float        # Starting value
    target_value: float         # Desired value
    change_direction: int       # +1 (increase) or -1 (decrease)
    change_magnitude: float     # How much change is needed
    priority: float             # Normalized priority [0, 1], higher = more urgent


@dataclass
class GoalDecomposition:
    """Result of decomposing a goal into actionable subgoals.
    
    Contains:
    - List of subgoals (prioritized)
    - Metadata about difficulty and estimated effort
    - Current progress state
    """
    
    original_goal: Goal
    current_state: Observation
    target_state: Observation
    
    # Subgoals ordered by priority
    subgoals: list[SubGoal]
    
    # Overall metrics
    total_distance: float
    estimated_steps: int
    difficulty: float           # [0, 1] where 1 = hardest
    
    # Dependency graph (for future extension)
    dependencies: dict[int, list[int]]  # subgoal_idx -> [prerequisite_indices]


class GoalAnalyzer:
    """Analyzes goals and decomposes them into executable subgoals.
    
    Responsibilities:
    1. Extract target state from Goal's desired_state
    2. Compute gap between current and target
    3. Generate prioritized subgoals
    4. Estimate difficulty and required effort
    5. Track progress as state evolves
    """
    
    def __init__(self, metrics: StateSpaceMetrics):
        """Initialize goal analyzer.
        
        Args:
            metrics: StateSpaceMetrics instance for distance calculations
        """
        self._metrics = metrics
    
    def decompose_goal(
        self,
        goal: Goal,
        current_obs: Observation,
    ) -> GoalDecomposition:
        """Decompose a goal into prioritized subgoals.
        
        Strategy:
        1. Extract target state from goal.desired_state
        2. Compute structured difference
        3. Create one subgoal per incomplete dimension
        4. Prioritize by gap magnitude
        5. Estimate overall difficulty
        
        Args:
            goal: The goal to decompose
            current_obs: Current state observation
            
        Returns:
            GoalDecomposition with subgoals and metadata
            
        Raises:
            ValueError: If goal format is unsupported
        """
        # Extract target state from goal
        target_values = self._extract_target_values(goal)
        target_obs = Observation(
            observation_id=f"target_{goal.goal_id}",
            environment_id=current_obs.environment_id,
            environment_version=current_obs.environment_version,
            values=target_values,
            metadata={},
            evidence_status=current_obs.evidence_status,
            source_ref=f"goal:{goal.goal_id}",
            wall_time=current_obs.wall_time,
            mono_ns=current_obs.mono_ns,
        )
        
        # Compute structured difference
        diff = self._metrics.compute_difference(current_obs, target_obs)
        
        # Generate subgoals for incomplete dimensions
        subgoals = []
        
        for i in range(len(current_obs.values)):
            magnitude = diff.magnitude_pattern[i]
            
            # Skip dimensions that are already achieved
            if magnitude < self._metrics._tolerance:
                continue
            
            subgoal = SubGoal(
                dimension=i,
                current_value=current_obs.values[i],
                target_value=target_values[i],
                change_direction=diff.sign_pattern[i],
                change_magnitude=magnitude,
                priority=self._compute_priority(magnitude, diff.max_element_diff),
            )
            subgoals.append(subgoal)
        
        # Sort by priority (descending)
        subgoals.sort(key=lambda sg: sg.priority, reverse=True)
        
        # Estimate difficulty and steps
        estimated_steps = self._metrics.estimate_steps_needed(diff)
        difficulty = self._estimate_difficulty(diff, len(subgoals))
        
        return GoalDecomposition(
            original_goal=goal,
            current_state=current_obs,
            target_state=target_obs,
            subgoals=subgoals,
            total_distance=diff.euclidean_distance,
            estimated_steps=estimated_steps,
            difficulty=difficulty,
            dependencies={},  # No dependencies in basic version
        )
    
    def _extract_target_values(self, goal: Goal) -> tuple[float, ...]:
        """Extract numeric target values from Goal.desired_state.
        
        Supported formats:
        - {"pattern": (3, 3, 3, 3)}
        - {"values": [3, 3, 3, 3]}
        - {"target": (3, 3, 3, 3)}
        
        Args:
            goal: Goal object
            
        Returns:
            Tuple of target values
            
        Raises:
            ValueError: If format is unrecognized
        """
        desired = goal.desired_state
        
        # Try common field names
        for key in ["pattern", "values", "target", "state"]:
            if key in desired:
                value = desired[key]
                if isinstance(value, (list, tuple)):
                    return tuple(float(v) for v in value)
        
        raise ValueError(
            f"Cannot extract target values from desired_state: {desired}. "
            f"Expected one of: 'pattern', 'values', 'target', 'state'"
        )
    
    def _compute_priority(self, magnitude: float, max_magnitude: float) -> float:
        """Compute normalized priority for a subgoal.
        
        Priority is based on relative magnitude: dimensions with larger
        gaps get higher priority.
        
        Args:
            magnitude: Change magnitude for this dimension
            max_magnitude: Maximum magnitude across all dimensions
            
        Returns:
            Priority value in [0, 1]
        """
        if max_magnitude == 0:
            return 0.0
        
        return magnitude / max_magnitude
    
    def _estimate_difficulty(self, diff: StateDifference, num_subgoals: int) -> float:
        """Estimate goal difficulty.
        
        Factors:
        - Total distance to cover
        - Number of dimensions needing change
        - Maximum single-dimension gap
        
        Args:
            diff: State difference analysis
            num_subgoals: Number of subgoals generated
            
        Returns:
            Difficulty score in [0, 1]
        """
        # Combine multiple factors
        distance_factor = min(1.0, diff.euclidean_distance / 10.0)
        complexity_factor = min(1.0, num_subgoals / 5.0)
        max_gap_factor = min(1.0, diff.max_element_diff / 5.0)
        
        # Weighted average
        difficulty = (
            0.4 * distance_factor +
            0.3 * complexity_factor +
            0.3 * max_gap_factor
        )
        
        return difficulty
    
    def update_progress(
        self,
        decomposition: GoalDecomposition,
        new_observation: Observation,
    ) -> GoalDecomposition:
        """Update goal decomposition with new state.
        
        Recomputes subgoals based on current progress.
        Subgoals that were achieved are removed.
        
        Args:
            decomposition: Previous decomposition
            new_observation: Updated state
            
        Returns:
            New GoalDecomposition reflecting current state
        """
        return self.decompose_goal(
            decomposition.original_goal,
            new_observation,
        )
    
    def get_next_subgoal(
        self,
        decomposition: GoalDecomposition,
    ) -> Optional[SubGoal]:
        """Get the next subgoal to pursue.
        
        Currently returns highest priority subgoal.
        Future: could consider dependencies, resources, etc.
        
        Args:
            decomposition: Current goal decomposition
            
        Returns:
            Next subgoal to work on, or None if goal complete
        """
        if not decomposition.subgoals:
            return None
        
        # Return highest priority (first in sorted list)
        return decomposition.subgoals[0]
    
    def is_goal_complete(
        self,
        decomposition: GoalDecomposition,
    ) -> bool:
        """Check if goal is fully achieved.
        
        Args:
            decomposition: Current decomposition
            
        Returns:
            True if no subgoals remain
        """
        return len(decomposition.subgoals) == 0


@dataclass
class ProgressSnapshot:
    """Snapshot of goal progress at one point in time."""
    
    step: int
    observation: Observation
    distance_to_goal: float
    completion_ratio: float
    active_subgoals: int
    timestamp_ns: int


class ProgressMonitor:
    """Monitors goal execution progress over time.
    
    Responsibilities:
    1. Track state evolution
    2. Detect progress, stagnation, or regression
    3. Provide progress summaries
    4. Signal when replanning is needed
    """
    
    def __init__(self, metrics: StateSpaceMetrics):
        """Initialize progress monitor.
        
        Args:
            metrics: StateSpaceMetrics for distance calculations
        """
        self._metrics = metrics
        self._history: list[ProgressSnapshot] = []
    
    def record_progress(
        self,
        step: int,
        current_obs: Observation,
        decomposition: GoalDecomposition,
    ) -> None:
        """Record current progress state.
        
        Args:
            step: Step number
            current_obs: Current observation
            decomposition: Current goal decomposition
        """
        diff = self._metrics.compute_difference(
            current_obs,
            decomposition.target_state,
        )
        
        snapshot = ProgressSnapshot(
            step=step,
            observation=current_obs,
            distance_to_goal=diff.euclidean_distance,
            completion_ratio=diff.completion_ratio,
            active_subgoals=len(decomposition.subgoals),
            timestamp_ns=current_obs.mono_ns or 0,
        )
        
        self._history.append(snapshot)
    
    def is_making_progress(self, window: int = 3) -> bool:
        """Check if distance to goal is decreasing.
        
        Looks at recent history to detect progress trend.
        
        Args:
            window: Number of recent steps to consider
            
        Returns:
            True if making progress
        """
        if len(self._history) < 2:
            return True  # Insufficient data, assume progress
        
        recent = self._history[-min(window, len(self._history)):]
        
        # Compare first and last in window
        return recent[-1].distance_to_goal < recent[0].distance_to_goal
    
    def detect_stagnation(
        self,
        threshold: float = 0.01,
        window: int = 3,
    ) -> bool:
        """Detect if progress has stalled.
        
        Stagnation = distance barely changes over multiple steps.
        
        Args:
            threshold: Maximum change to consider stagnant
            window: Number of steps to examine
            
        Returns:
            True if stagnated
        """
        if len(self._history) < window:
            return False
        
        recent = self._history[-window:]
        distances = [s.distance_to_goal for s in recent]
        
        # Check maximum change in window
        max_change = max(
            abs(distances[i+1] - distances[i])
            for i in range(len(distances) - 1)
        )
        
        return max_change < threshold
    
    def detect_regression(self, threshold: float = 0.5) -> bool:
        """Detect if we're moving away from goal.
        
        Args:
            threshold: How much increase counts as regression
            
        Returns:
            True if regressing
        """
        if len(self._history) < 2:
            return False
        
        last = self._history[-1]
        previous = self._history[-2]
        
        increase = last.distance_to_goal - previous.distance_to_goal
        
        return increase > threshold
    
    def get_progress_summary(self) -> dict:
        """Generate progress summary statistics.
        
        Returns:
            Dictionary with progress metrics
        """
        if not self._history:
            return {
                "steps": 0,
                "initial_distance": 0.0,
                "current_distance": 0.0,
                "progress_ratio": 0.0,
                "completion": 0.0,
            }
        
        first = self._history[0]
        last = self._history[-1]
        
        # Progress ratio: how much of initial distance was covered
        if first.distance_to_goal > 0:
            progress = 1.0 - (last.distance_to_goal / first.distance_to_goal)
        else:
            progress = 1.0
        
        return {
            "steps": len(self._history),
            "initial_distance": first.distance_to_goal,
            "current_distance": last.distance_to_goal,
            "progress_ratio": max(0.0, progress),
            "completion": last.completion_ratio,
            "active_subgoals": last.active_subgoals,
        }
    
    def get_history(self) -> list[ProgressSnapshot]:
        """Get full progress history.
        
        Returns:
            List of all recorded snapshots
        """
        return list(self._history)
    
    def clear(self) -> None:
        """Clear progress history."""
        self._history.clear()


__all__ = [
    "SubGoal",
    "GoalDecomposition",
    "GoalAnalyzer",
    "ProgressSnapshot",
    "ProgressMonitor",
]
