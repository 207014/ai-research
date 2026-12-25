"""Persistent UID-position history for the seed's own proposal selection law.

Trial deltas measure proposal value. Signed RTRL gradients measure the direction
of an ordinary parameter update, NOT whether a structural edit was beneficial.
The two histories stay separate: return statistics drive proposal sampling;
lifetime signed/absolute credit remains available for on-the-job activity.
Seats are allocated only when selected or explicitly recorded, not enumerated.
Theory: SEED_LEARNING_THEORY §17.11–17.12 (position-level consequence learning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from seed.growth_policy import draw, mix


def _deep_tuple(value):
    """Restore hashable positions, including joint seats, after a JSON roundtrip."""
    return tuple(_deep_tuple(item) for item in value) if isinstance(value, (list, tuple)) else value


@dataclass
class Seat:
    """Consequence and activity histories of one stable operation position.

    ``position`` uses the codec in growth_policy, e.g. ('connect', src_uid,
    dst_uid) or ('parameter', 'nodes', uid, 'bias'). ``family`` is an analysis
    label only, never an eligibility filter.

    ``lifetime_return`` and ``return_samples`` include only observed trial
    deltas. After loading a legacy state these can cover fewer trials than
    ``lifetime_trials``: missing return history is not reconstructed from raw
    gradients, accept counts, or a delta EMA.
    """

    position: Tuple
    family: str

    lifetime_trials: int = 0
    lifetime_accepts: int = 0
    lifetime_credit: float = 0.0
    lifetime_abs_credit: float = 0.0
    lifetime_r_eff: float = 0.0
    lifetime_error: float = 0.0
    lifetime_return: float = 0.0
    return_samples: int = 0

    recent_window_size: int = 32
    recent_trials: int = 0
    recent_accepts: int = 0
    recent_avg_delta: float = 0.0

    sampling_weight: float = 1.0

    def update_after_trial(
        self,
        accepted: bool,
        delta: float,
        credit: float,
        r_eff: float,
        error: float,
        scale: float = 1.0,
    ) -> None:
        """Record measured improvement delta and separate raw-gradient activity.

        ``scale`` is the registry's EMA of absolute trial delta, not credit.
        Accept/reject is an outcome label; it does not replace the measured delta.
        """
        if not math.isfinite(delta):
            raise ValueError("trial delta must be finite")
        self.lifetime_trials += 1
        if accepted:
            self.lifetime_accepts += 1
        self.lifetime_credit += credit
        self.lifetime_abs_credit += abs(credit)
        self.lifetime_r_eff += r_eff
        self.lifetime_error += error
        self.lifetime_return += delta
        self.return_samples += 1

        alpha = 0.1
        self.recent_trials += 1
        if accepted:
            self.recent_accepts += 1
        self.recent_avg_delta = (1 - alpha) * self.recent_avg_delta + alpha * delta
        self._recompute_sampling_weight(scale)

    def _recompute_sampling_weight(self, scale: float = 1.0) -> None:
        """Weight true returns, retaining the existing bounded selection law.

        Blend recent delta with the mean of recorded lifetime returns. The small
        uncertainty bonus depends on the number of real return samples, never on
        gradient magnitude. A neutral high-activity seat is no better than a
        neutral inactive seat with the same trial history.
        """
        if self.return_samples == 0:
            self.sampling_weight = 1.0
            return
        mean_return = self.lifetime_return / self.return_samples
        signal = 0.5 * self.recent_avg_delta + 0.5 * mean_return
        z = math.tanh(signal / max(scale, 1e-300))
        exploration_bonus = 0.1 * min(1.0, 2.0 / self.return_samples)
        self.sampling_weight = max(0.01, 0.5 + 0.5 * z + exploration_bonus)


class SeatRegistry:
    """Lazy position archive, weighted selection, and trial/activity accounting."""

    def __init__(self, seed: int = 42) -> None:
        self.seats: Dict[Tuple, Seat] = {}
        self._seed = seed
        self._rng = np.random.default_rng(seed=seed)
        self._total_trials = 0
        self._delta_scale = 0.0  # EMA of |measured trial delta|, never |gradient|.

    def to_dict(self) -> dict:
        """Serialize history and the fallback RNG without materializing seats."""
        return {
            "seats": {
                str(pos): {
                    "position": list(pos),
                    "family": seat.family,
                    "lifetime_trials": seat.lifetime_trials,
                    "lifetime_accepts": seat.lifetime_accepts,
                    "lifetime_credit": seat.lifetime_credit,
                    "lifetime_abs_credit": seat.lifetime_abs_credit,
                    "lifetime_r_eff": seat.lifetime_r_eff,
                    "lifetime_error": seat.lifetime_error,
                    "lifetime_return": seat.lifetime_return,
                    "return_samples": seat.return_samples,
                    "recent_window_size": seat.recent_window_size,
                    "recent_trials": seat.recent_trials,
                    "recent_accepts": seat.recent_accepts,
                    "recent_avg_delta": seat.recent_avg_delta,
                    "sampling_weight": seat.sampling_weight,
                }
                for pos, seat in self.seats.items()
            },
            "seed": self._seed,
            "rng_state": self._rng.bit_generator.state,
            "total_trials": self._total_trials,
            "delta_scale": self._delta_scale,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SeatRegistry":
        """Restore current or legacy state without inventing missing evidence.

        Legacy credit_scale/gradient-derived weights are not proposal values:
        reset the latter to 1 until a real return is recorded. Preserve genuine
        old counters and recent_avg_delta, but start absent lifetime_return,
        return_samples, delta_scale and absolute-credit totals at zero. An EMA
        or abs(signed sum) cannot reconstruct their missing histories. Legacy
        index-based positions remain archival keys; without the birth graph
        there is no sound way to relabel them as current UID positions.
        """
        registry = cls(seed=data.get("seed", 42))
        registry._total_trials = data.get("total_trials", 0)
        registry._delta_scale = data.get("delta_scale", 0.0)
        if "rng_state" in data:
            registry._rng.bit_generator.state = data["rng_state"]

        for seat_data in data.get("seats", {}).values():
            seat = Seat(
                position=_deep_tuple(seat_data["position"]),
                family=seat_data["family"],
            )
            for name in ("lifetime_trials", "lifetime_accepts", "lifetime_credit",
                         "lifetime_abs_credit", "lifetime_r_eff", "lifetime_error",
                         "lifetime_return", "return_samples", "recent_window_size",
                         "recent_trials", "recent_accepts", "recent_avg_delta"):
                if name in seat_data:
                    setattr(seat, name, seat_data[name])
            if "lifetime_return" in seat_data and "return_samples" in seat_data:
                seat.sampling_weight = seat_data.get("sampling_weight", 1.0)
            registry.seats[seat.position] = seat
        return registry

    def get_or_create_seat(self, position: Tuple, family: str) -> Seat:
        """Look up or explicitly allocate one seat; an existing label is retained."""
        position = _deep_tuple(position)
        if position not in self.seats:
            self.seats[position] = Seat(position=position, family=family)
        return self.seats[position]

    def sample_position_by_weight(
        self,
        candidate_positions: List[Tuple],
        family_filter: Optional[str] = None,
        *,
        unit: Optional[float] = None,
        exploration: float = 0.0,
    ) -> Tuple:
        """Select one actual candidate and only then allocate/tag its seat.

        Untried positions weigh 1; tried positions use their sampling_weight.
        p = (1 - exploration) * weight/sum(weight) + exploration/n, with a
        uniform fallback for an all-zero weight vector. Positive exploration
        gives every candidate support, regardless of its old family label.
        ``family_filter`` is retained as an API name but ONLY labels the chosen
        seat. A supplied unit in [0, 1) leaves the registry RNG untouched.
        """
        if not candidate_positions:
            raise ValueError("candidate_positions cannot be empty")
        positions = [_deep_tuple(position) for position in candidate_positions]
        weights = []
        for position in positions:
            seat = self.seats.get(position)
            weight = seat.sampling_weight if seat is not None and seat.lifetime_trials else 1.0
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError("seat sampling weights must be finite and nonnegative")
            weights.append(weight)
        # Rescaling avoids overflow when summing large but finite saved weights.
        largest = max(weights)
        scaled = [weight / largest for weight in weights] if largest else [1.0] * len(weights)
        total = math.fsum(scaled)
        probabilities = mix([weight / total for weight in scaled], exploration)
        index = draw(probabilities, self._rng.random() if unit is None else unit)
        position = positions[index]
        seat = self.get_or_create_seat(position, family_filter or "unknown")
        if family_filter is not None:
            seat.family = family_filter
        return position

    def add_lifetime_credit(self, position: Tuple, credit: float) -> None:
        """Record on-the-job signed gradient and absolute activity only.

        This is not a trial or a return observation; it cannot alter proposal
        weights, return sample counts, or delta scale. Unknown positions do not
        allocate seats merely because an activity measurement was attempted.
        """
        seat = self.seats.get(_deep_tuple(position))
        if seat is None:
            return
        seat.lifetime_credit += credit
        seat.lifetime_abs_credit += abs(credit)

    def update_seat_after_trial(
        self,
        position: Tuple,
        accepted: bool,
        delta: float,
        credit: float,
        r_eff: float,
        error: float,
    ) -> None:
        """Record one true trial outcome; credit remains an activity statistic."""
        if not math.isfinite(delta):
            raise ValueError("trial delta must be finite")
        seat = self.get_or_create_seat(position, "unknown")
        self._delta_scale = 0.95 * self._delta_scale + 0.05 * abs(delta)
        seat.update_after_trial(accepted, delta, credit, r_eff, error,
                                scale=self._delta_scale)
        self._total_trials += 1

    def get_top_seats(
        self,
        top_k: int = 10,
        metric: str = "sampling_weight",
    ) -> List[Seat]:
        """Get top-k seats (for analysis/visualization).

        Args:
            top_k: Number of top seats to return
            metric: Sort metric ("sampling_weight", "lifetime_credit", etc.)

        Returns:
            List of top-k seats, sorted by metric (descending)
        """
        sorted_seats = sorted(
            self.seats.values(),
            key=lambda s: getattr(s, metric, 0.0),
            reverse=True,
        )
        return sorted_seats[:top_k]

    def get_family_stats(self) -> Dict[str, Dict]:
        """Get family statistics (for comparative analysis).

        Returns:
            Dict mapping family name to statistics:
            {family: {count, avg_weight, std_weight, max_weight, min_weight}}
        """
        family_seats: Dict[str, List[Seat]] = {}
        for seat in self.seats.values():
            if seat.family not in family_seats:
                family_seats[seat.family] = []
            family_seats[seat.family].append(seat)

        stats = {}
        for fam, seats in family_seats.items():
            weights = [s.sampling_weight for s in seats]
            stats[fam] = {
                "count": len(seats),
                "avg_weight": float(np.mean(weights)),
                "std_weight": float(np.std(weights)),
                "max_weight": float(np.max(weights)),
                "min_weight": float(np.min(weights)),
            }
        return stats

    def get_weight_distribution(self) -> Dict[str, float]:
        """Get weight distribution statistics across all seats.

        Returns:
            Dict with percentiles and moments of weight distribution
        """
        if not self.seats:
            return {
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
            }

        weights = np.array([s.sampling_weight for s in self.seats.values()])

        # For small samples, percentiles use linear interpolation
        # p99 with 5 samples will interpolate between p95 and p100
        return {
            "count": len(weights),
            "mean": float(np.mean(weights)),
            "std": float(np.std(weights)),
            "min": float(np.min(weights)),
            "max": float(np.max(weights)),
            "p50": float(np.percentile(weights, 50, method='linear')),
            "p90": float(np.percentile(weights, 90, method='linear')),
            "p95": float(np.percentile(weights, 95, method='linear')),
            "p99": float(np.percentile(weights, 99, method='linear')),
        }

    def memory_estimate_mb(self) -> float:
        """Estimate memory usage in MB.

        Returns:
            Estimated memory usage in megabytes

        Note:
            Rough estimate: ~100 bytes per seat (Python object overhead +
            tuple position + floats). Actual usage may vary.
        """
        # Rough estimate: each seat ~100 bytes
        # (position tuple + numeric statistics + Python object overhead)
        bytes_per_seat = 100
        return len(self.seats) * bytes_per_seat / (1024 * 1024)
