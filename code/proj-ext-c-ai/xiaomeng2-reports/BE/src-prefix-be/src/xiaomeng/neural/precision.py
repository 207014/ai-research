"""Precision-weighted error table: the T1 -> T2 time-folding precursor.

Every completed cycle feeds its real per-dimension prediction residuals
here; the tracker maintains per-dimension exponential moving averages of
the signed residual and its variance.  Precision (inverse variance) then
weights the error: dimensions where the hypothesis set has been
consistently accurate carry more information when they err.

Pure deterministic arithmetic on fed data -- no wall clock, no random
source.  Later mechanisms (CRP, EM, BOCPD) reuse this table unchanged.
"""
from __future__ import annotations

from typing import Any, Mapping

SCHEMA = "precision-tracker-v1"
_EPSILON = 1e-12
_DECAY = 0.95


class PrecisionTracker:
    """Per-dimension EMA residual statistics and precision weights."""

    def __init__(self, *, decay: float = _DECAY) -> None:
        if not isinstance(decay, (int, float)) or not 0.0 < float(decay) <= 1.0:
            raise ValueError("decay must be within (0, 1]")
        self._decay = float(decay)
        self._mean: dict[str, float] = {}
        self._var: dict[str, float] = {}

    @property
    def decay(self) -> float:
        return self._decay

    @property
    def dimensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._mean))

    def update(self, error_field: Any) -> None:
        """Fold one real ErrorField into the per-dimension statistics.

        Only real completed cycles reach this method; blocked or exceptional
        cycles never feed the table (they produce no evidence).
        """
        cells = getattr(error_field, "cells", None) or ()
        for cell in cells:
            dim = str(cell.dimension)
            residual = float(cell.residual)
            mean = self._mean.get(dim, 0.0)
            var = self._var.get(dim, 0.0)
            new_mean = self._decay * mean + (1.0 - self._decay) * residual
            # EMA variance around the updated mean; deterministic in the
            # fed order, which is the logical cycle order.
            self._mean[dim] = new_mean
            self._var[dim] = (
                self._decay * var
                + (1.0 - self._decay) * (residual - new_mean) ** 2
            )

    def precision(self, dim: str) -> float:
        """Inverse-variance precision for one dimension (>= 0)."""
        return 1.0 / (self._var.get(dim, 0.0) + _EPSILON)

    def mean_residual(self, dim: str) -> float:
        return self._mean.get(dim, 0.0)

    def weighted_error(self) -> Mapping[str, float]:
        """Per-dimension precision-weighted mean absolute error."""
        return {
            dim: self.precision(dim) * abs(self._mean[dim])
            for dim in self._mean
        }

    def weighted_residual(self, error_field: Any) -> float:
        """Precision-weighted surprise of one real error field.

        Sum of ``precision(dim) * |residual|`` over the field's cells: the
        T1 scalar the drive aggregates per action as its error signal.
        """
        total = 0.0
        for cell in getattr(error_field, "cells", None) or ():
            total += self.precision(str(cell.dimension)) * abs(float(cell.residual))
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "decay": self._decay,
            "mean": dict(self._mean),
            "var": dict(self._var),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PrecisionTracker":
        if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
            raise ValueError("precision tracker payload has an unknown schema")
        tracker = cls(decay=float(value["decay"]))
        mean = value["mean"]
        var = value["var"]
        if not isinstance(mean, Mapping) or not isinstance(var, Mapping):
            raise ValueError("precision tracker statistics must be mappings")
        if set(mean) != set(var):
            raise ValueError("precision tracker mean/variance keys diverge")
        for dim in mean:
            tracker._mean[str(dim)] = float(mean[dim])
            tracker._var[str(dim)] = float(var[dim])
        return tracker


__all__ = ["PrecisionTracker", "SCHEMA"]
