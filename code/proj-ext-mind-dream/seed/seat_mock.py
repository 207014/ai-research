"""Mock Seat API for Agent-Proposal and Agent-Credit (Day 1-2)

This is a temporary mock implementation for parallel development.
Agent-Seat will deliver the real implementation by Day 3.

API Contract (to be implemented by Agent-Seat):
- Seat: dataclass with position, lifetime_credit, sampling_weight
- SeatRegistry: registry with get_or_create_seat, sample_position_by_weight, update_seat_after_trial
"""

from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional
import numpy as np


@dataclass
class MockSeat:
    """Mock Seat for Day 1-2 parallel development

    Real implementation by Agent-Seat will have full statistics tracking.
    """
    position: Tuple
    family: str
    lifetime_trials: int = 0
    lifetime_accepts: int = 0
    lifetime_credit: float = 0.0
    sampling_weight: float = 1.0

    def update_after_trial(self, accepted: bool, delta: float,
                          credit: float, r_eff: float, error: float):
        """Simplified update for mock"""
        self.lifetime_trials += 1
        if accepted:
            self.lifetime_accepts += 1
        self.lifetime_credit += credit

        # Simple weight update (real implementation will have UCB exploration bonus)
        if self.lifetime_trials > 0:
            accept_rate = self.lifetime_accepts / self.lifetime_trials
            avg_credit = self.lifetime_credit / self.lifetime_trials
            self.sampling_weight = max(0.01, accept_rate * max(0.0, avg_credit) + 0.1)


class MockSeatRegistry:
    """Mock SeatRegistry for Day 1-2 parallel development

    Real implementation by Agent-Seat will have full memory management,
    lazy allocation, periodic pruning, etc.
    """

    def __init__(self, seed: int = 42):
        self.seats: Dict[Tuple, MockSeat] = {}
        self._rng = np.random.default_rng(seed=seed)

    def get_or_create_seat(self, position: Tuple, family: str) -> MockSeat:
        """Get existing seat or create new one

        Args:
            position: Parameter position identifier
                      edge: (from_node, to_node, "edge")
                      bias: (node_id, "bias")
                      input: (channel_idx, node_id, "input")
                      gate: (channel_idx, node_id, "gate")
            family: Family tag ("connect" / "disconnect" / "add_node" / "parameter")

        Returns:
            MockSeat instance
        """
        if position not in self.seats:
            self.seats[position] = MockSeat(position=position, family=family)
        return self.seats[position]

    def sample_position_by_weight(self, candidate_positions: List[Tuple],
                                   family_filter: Optional[str] = None) -> Tuple:
        """Sample position by seat weights

        Args:
            candidate_positions: List of candidate parameter positions
            family_filter: Optional family filter (None = no filter)

        Returns:
            Sampled position
        """
        if not candidate_positions:
            raise ValueError("candidate_positions cannot be empty")

        # Get or create seats for all candidates
        # Use existing seat if present, otherwise create with family_filter
        seats = []
        for pos in candidate_positions:
            if pos in self.seats:
                seats.append(self.seats[pos])
            else:
                seats.append(self.get_or_create_seat(pos, family_filter or "unknown"))

        # Extract weights
        weights = np.array([s.sampling_weight for s in seats])
        weights = weights / weights.sum()  # normalize

        # Sample
        idx = self._rng.choice(len(seats), p=weights)
        return seats[idx].position

    def update_seat_after_trial(self, position: Tuple, accepted: bool,
                                delta: float, credit: float,
                                r_eff: float, error: float):
        """Update seat after trial

        Args:
            position: Parameter position
            accepted: Whether trial was accepted
            delta: Objective delta (improvement)
            credit: RTRL credit (contribution to prediction)
            r_eff: Effective rank
            error: Prediction error
        """
        seat = self.seats.get(position)
        if seat is None:
            # Should not happen (seat should be created before trial)
            return
        seat.update_after_trial(accepted, delta, credit, r_eff, error)

    def get_top_seats(self, top_k: int = 10,
                      metric: str = "sampling_weight") -> List[MockSeat]:
        """Get top-k seats by metric (for analysis)"""
        sorted_seats = sorted(self.seats.values(),
                            key=lambda s: getattr(s, metric, 0.0),
                            reverse=True)
        return sorted_seats[:top_k]


# API contract documentation for Agent-Proposal and Agent-Credit
"""
Expected API from Agent-Seat (real implementation):

class Seat:
    position: Tuple  # Parameter position identifier
    family: str
    lifetime_trials: int
    lifetime_accepts: int
    lifetime_credit: float
    lifetime_r_eff: float
    lifetime_error: float
    recent_avg_delta: float
    sampling_weight: float

    def update_after_trial(self, accepted, delta, credit, r_eff, error) -> None

class SeatRegistry:
    def __init__(self, seed: int = 42)
    def get_or_create_seat(self, position: Tuple, family: str) -> Seat
    def sample_position_by_weight(self, candidate_positions: List[Tuple],
                                   family_filter: Optional[str] = None) -> Tuple
    def update_seat_after_trial(self, position: Tuple, accepted: bool,
                                delta: float, credit: float,
                                r_eff: float, error: float) -> None
    def get_top_seats(self, top_k: int = 10, metric: str = "sampling_weight") -> List[Seat]

Usage example:
    registry = SeatRegistry()

    # Proposal generation (Agent-Proposal)
    candidates = [(i, j, "edge") for i in range(10) for j in range(10)]
    position = registry.sample_position_by_weight(candidates, family_filter="connect")

    # Trial (main session)
    # ... run trial, get delta/credit/r_eff/error ...

    # Update (Agent-Credit or main session)
    registry.update_seat_after_trial(position, accepted=True, delta=0.5,
                                    credit=2.1, r_eff=1.8, error=0.3)
"""
