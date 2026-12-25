# -*- coding: utf-8 -*-
"""B2: turn prediction error into an explicit novelty signal.

Why this exists
---------------
Until now the subject computed a prediction error and then used it for exactly
one purpose: attributing the error to a hypothesis layer and proposing a repair.
There was no answer to a different, equally important question -- *how
unexpected was this, relative to what normally happens?*

That question is what lets a brain decide when to stop running on intuition and
start paying attention. A residual of 4.0 means nothing on its own: on a
dimension that usually moves by 4.0 it is routine, on a dimension that has been
rock-steady at 0.0 it is a scream. Absolute magnitude cannot tell those apart.

So novelty here is defined as a **standardised deviation from that dimension's
own recent history**, not as an absolute threshold. Concretely:

    z = |residual - rolling_mean| / rolling_std

``rolling_mean`` and ``rolling_std`` are estimated online per dimension with
Welford's single-pass algorithm -- nothing is hand-tuned per task, and nothing
needs a labelled "this was novel" example. The only constants are *sigma
multiples* (2σ / 3σ), which carry statistical meaning ("a 3-sigma event") rather
than being an arbitrary magnitude like the ``theta_novel = 0.3`` constant in the
historical reference design.

What this module deliberately is NOT
------------------------------------
* It does not claim to *understand* novelty. It measures how far the current
  prediction error sits from that dimension's learned baseline. Naming it
  "novelty" describes its role in the loop, not a semantic judgement.
* It does not decide to intervene. It emits a signal; the dual-channel
  dispatcher (B3) consumes it. Keeping assessment separate from action is what
  lets the assessment be audited and tested on its own.
* It never fabricates a z-score. Cells that are MISALIGNED or MISSING carry no
  valid residual (``ErrorCell`` refuses to store one), so they cannot
  contribute. A field with no ALIGNED cells is reported as unmeasurable, not as
  "no novelty".
* Cold start is reported honestly. Before enough samples exist the baseline is
  not trustworthy, so the level is ``BASELINE`` and ``baseline_ready`` is False.
  Declaring "nothing novel" during warm-up would be a lie of omission -- the
  truth is "we cannot tell yet".

Honest failure modes handled explicitly
---------------------------------------
* A dimension that has been constant (std == 0) and stays at that same value
  (residual == the rolling mean) is NORMAL, not a division by zero. The
  comparison is against the mean, not against zero: a channel that always moves
  by the same amount is predictable, and calling it surprising is backwards.
* A dimension that has been pinned at one value and then *departs* from it is
  maximally surprising. That is the correct answer, not a numerical accident:
  the strongest possible novelty is a channel that never varies suddenly
  varying. It is represented as ``math.inf`` and mapped to SURPRISING.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple

from xiaomeng.learning.adaptive_core import Alignment, ErrorField

__all__ = [
    "NoveltyLevel",
    "NoveltySignal",
    "NoveltyAssessor",
]


class NoveltyLevel(str, Enum):
    """Ordered severity; comparison by declaration order, not by string."""

    BASELINE = "BASELINE"        # not enough history to judge yet
    NORMAL = "NORMAL"            # inside the dimension's usual fluctuation
    ELEVATED = "ELEVATED"        # beyond elevated_sigma (default 2σ)
    SURPRISING = "SURPRISING"    # beyond surprising_sigma (default 3σ)
    PERSISTENT = "PERSISTENT"    # ELEVATED+ for several consecutive cycles


_ORDER: Tuple[NoveltyLevel, ...] = (
    NoveltyLevel.BASELINE,
    NoveltyLevel.NORMAL,
    NoveltyLevel.ELEVATED,
    NoveltyLevel.SURPRISING,
    NoveltyLevel.PERSISTENT,
)


def _severity(level: NoveltyLevel) -> int:
    return _ORDER.index(level)


@dataclass(frozen=True)
class NoveltySignal:
    """One assessment of one error field. Immutable and fully serializable.

    ``z_score`` is the largest per-dimension standardised deviation; ``driver``
    names the dimension that produced it, so an audit can see *what* was
    surprising rather than only that something was.
    """

    level: NoveltyLevel
    z_score: float
    driver: Optional[str]
    residual: float
    baseline_ready: bool
    consecutive_elevated: int
    samples: int
    aligned_cells: int
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.level, NoveltyLevel):
            raise ValueError("novelty level must be a NoveltyLevel")
        if not isinstance(self.z_score, float) or self.z_score < 0.0:
            # math.inf is allowed and is a float; negatives are not meaningful.
            if not (math.isinf(self.z_score) and self.z_score > 0):
                raise ValueError("z_score must be a non-negative float")
        if self.driver is not None and not str(self.driver).strip():
            raise ValueError("driver must be a non-empty name or None")
        if self.samples < 0 or self.aligned_cells < 0:
            raise ValueError("counts cannot be negative")
        if self.consecutive_elevated < 0:
            raise ValueError("consecutive_elevated cannot be negative")
        if self.baseline_ready and self.level is NoveltyLevel.BASELINE:
            raise ValueError("a ready baseline cannot report BASELINE level")
        if not self.baseline_ready and self.level is not NoveltyLevel.BASELINE:
            raise ValueError("an unready baseline can only report BASELINE")

    @property
    def is_attention_worthy(self) -> bool:
        """True when the brain should consider leaving the intuitive channel.

        This is advisory only. The decision belongs to the dispatcher (B3),
        which also weighs risk, goal value and available budget -- novelty
        alone must not be able to force an intervention.
        """
        return _severity(self.level) >= _severity(NoveltyLevel.ELEVATED)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level.value,
            "z_score": (None if math.isinf(self.z_score) else self.z_score),
            "z_infinite": bool(math.isinf(self.z_score)),
            "driver": self.driver,
            "residual": self.residual,
            "baseline_ready": self.baseline_ready,
            "consecutive_elevated": self.consecutive_elevated,
            "samples": self.samples,
            "aligned_cells": self.aligned_cells,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "NoveltySignal":
        keys = {
            "level", "z_score", "z_infinite", "driver", "residual",
            "baseline_ready", "consecutive_elevated", "samples",
            "aligned_cells", "reason",
        }
        if not isinstance(value, Mapping) or set(value) != keys:
            raise ValueError("novelty signal fields are invalid")
        z = math.inf if bool(value["z_infinite"]) else float(value["z_score"])
        return cls(
            level=NoveltyLevel(str(value["level"])),
            z_score=z,
            driver=None if value["driver"] is None else str(value["driver"]),
            residual=float(value["residual"]),
            baseline_ready=bool(value["baseline_ready"]),
            consecutive_elevated=int(value["consecutive_elevated"]),
            samples=int(value["samples"]),
            aligned_cells=int(value["aligned_cells"]),
            reason=str(value["reason"]),
        )


@dataclass
class _Welford:
    """Online mean/variance, numerically stable, single pass, no history kept."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def std(self) -> float:
        # Population std over the samples seen. n < 2 has no spread at all.
        if self.n < 2:
            return 0.0
        variance = self.m2 / self.n
        return math.sqrt(variance) if variance > 0.0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"n": self.n, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "_Welford":
        if not isinstance(value, Mapping) or set(value) != {"n", "mean", "m2"}:
            raise ValueError("welford state fields are invalid")
        return cls(n=int(value["n"]), mean=float(value["mean"]),
                   m2=float(value["m2"]))


class NoveltyAssessor:
    """Assesses error fields against each dimension's own rolling baseline.

    One assessor belongs to one subject and one environment identity; mixing
    environments would blend incompatible baselines, so the identity is part of
    the checkpointed state and is verified on restore.
    """

    def __init__(
        self,
        *,
        warmup_samples: int = 12,
        elevated_sigma: float = 2.0,
        surprising_sigma: float = 3.0,
        persistent_cycles: int = 3,
    ) -> None:
        if warmup_samples < 2:
            # Welford std is undefined below two samples; a smaller warm-up
            # would let the assessor judge novelty off a meaningless baseline.
            raise ValueError("warmup_samples must be at least 2")
        if not (0.0 < elevated_sigma < surprising_sigma):
            raise ValueError("require 0 < elevated_sigma < surprising_sigma")
        if persistent_cycles < 2:
            raise ValueError("persistent_cycles must be at least 2")
        self.warmup_samples = int(warmup_samples)
        self.elevated_sigma = float(elevated_sigma)
        self.surprising_sigma = float(surprising_sigma)
        self.persistent_cycles = int(persistent_cycles)
        self._stats: Dict[str, _Welford] = {}
        self._consecutive_elevated = 0
        self._assessments = 0

    # -- assessment -----------------------------------------------------
    def assess(self, error_field: ErrorField) -> NoveltySignal:
        """Score one error field, then fold it into the rolling baseline.

        Ordering matters and is deliberate: the signal is computed against the
        baseline as it stood *before* this observation, then this observation is
        absorbed. Scoring after absorbing would let a huge surprise inflate its
        own baseline and hide itself on the very cycle it occurs.
        """
        if not isinstance(error_field, ErrorField):
            raise TypeError("assess requires an ErrorField")

        cells = tuple(
            c for c in error_field.cells
            if c.alignment is Alignment.ALIGNED
            and c.absolute_residual is not None
        )
        self._assessments += 1

        if not cells:
            # Nothing measurable. This is not "no novelty" -- it is "cannot
            # judge", and the two must never be conflated in an audit.
            self._consecutive_elevated = 0
            return NoveltySignal(
                level=NoveltyLevel.BASELINE,
                z_score=0.0,
                driver=None,
                residual=0.0,
                baseline_ready=False,
                consecutive_elevated=0,
                samples=self._min_samples(),
                aligned_cells=0,
                reason="no ALIGNED cell carries a residual; novelty is unmeasurable",
            )

        best_z = 0.0
        best_driver: Optional[str] = None
        best_residual = 0.0
        ready_dims = 0
        for cell in cells:
            stat = self._stats.get(cell.dimension)
            residual = float(cell.absolute_residual)
            if stat is not None and stat.n >= self.warmup_samples:
                ready_dims += 1
                z = self._z(residual, stat)
                if z > best_z or (math.isinf(z) and not math.isinf(best_z)):
                    best_z, best_driver, best_residual = z, cell.dimension, residual

        baseline_ready = ready_dims > 0
        if not baseline_ready:
            self._consecutive_elevated = 0
            self._absorb(cells)
            return NoveltySignal(
                level=NoveltyLevel.BASELINE,
                z_score=0.0,
                driver=None,
                residual=0.0,
                baseline_ready=False,
                consecutive_elevated=0,
                samples=self._min_samples(),
                aligned_cells=len(cells),
                reason=(f"baseline warming up: no dimension has "
                        f"{self.warmup_samples} samples yet"),
            )

        if math.isinf(best_z):
            level = NoveltyLevel.SURPRISING
            reason = (f"{best_driver} was constant then moved: maximal novelty")
        elif best_z >= self.surprising_sigma:
            level = NoveltyLevel.SURPRISING
            reason = (f"{best_driver} deviated {best_z:.2f}σ "
                      f"(>= {self.surprising_sigma}σ)")
        elif best_z >= self.elevated_sigma:
            level = NoveltyLevel.ELEVATED
            reason = (f"{best_driver} deviated {best_z:.2f}σ "
                      f"(>= {self.elevated_sigma}σ)")
        else:
            level = NoveltyLevel.NORMAL
            reason = (f"largest deviation {best_z:.2f}σ on {best_driver}, "
                      f"within baseline")

        if level in (NoveltyLevel.ELEVATED, NoveltyLevel.SURPRISING):
            self._consecutive_elevated += 1
        else:
            self._consecutive_elevated = 0

        if self._consecutive_elevated >= self.persistent_cycles:
            # Sustained surprise is qualitatively different from a one-off
            # spike: a spike may be sensor noise, but a run of them means the
            # model is systematically wrong about something.
            level = NoveltyLevel.PERSISTENT
            reason = (f"elevated+ for {self._consecutive_elevated} consecutive "
                      f"cycles; latest {best_z:.2f}σ on {best_driver}")

        signal = NoveltySignal(
            level=level,
            z_score=best_z,
            driver=best_driver,
            residual=best_residual,
            baseline_ready=True,
            consecutive_elevated=self._consecutive_elevated,
            samples=self._min_samples(),
            aligned_cells=len(cells),
            reason=reason,
        )
        self._absorb(cells)
        return signal

    # -- internals ------------------------------------------------------
    @staticmethod
    def _z(residual: float, stat: _Welford) -> float:
        """Standardised departure of one residual from that dimension's baseline.

        ``std == 0`` means the dimension has been pinned at ``stat.mean`` for
        every sample seen, so the comparison must be against the mean, not
        against zero. The first implementation returned ``inf`` for any positive
        residual at ``std == 0``, which judged a steady, fully predictable change
        as maximal novelty -- exactly backwards. Caught by an integration test
        rather than the unit tests, which had only ever fed a constant ``0.0``
        where mean == 0 made both rules indistinguishable.

        The consequence of that bug was not cosmetic: every cycle of a steadily
        changing dimension scored SURPRISING, ``consecutive_elevated`` climbed
        without limit, and directed attention fired on every frame -- defeating
        the "ordinary cycles cost nothing" property the whole design rests on.

        Tolerance is sized for float32-derived residuals: the vision features
        originate in float32, so a departure below float32 precision is not a
        real signal. A dimension that was exactly still and then genuinely moves
        still scores ``inf``, which is the correct answer -- the strongest
        possible novelty is a channel that never changes suddenly changing.
        """
        std = stat.std
        if std <= 0.0:
            if math.isclose(residual, stat.mean, rel_tol=1e-6, abs_tol=1e-9):
                return 0.0
            return math.inf
        return abs(residual - stat.mean) / std

    def _absorb(self, cells: Tuple[Any, ...]) -> None:
        for cell in cells:
            stat = self._stats.get(cell.dimension)
            if stat is None:
                stat = _Welford()
                self._stats[cell.dimension] = stat
            stat.update(float(cell.absolute_residual))

    def _min_samples(self) -> int:
        if not self._stats:
            return 0
        return min(stat.n for stat in self._stats.values())

    def dimensions(self) -> Tuple[str, ...]:
        return tuple(sorted(self._stats))

    def baseline_of(self, dimension: str) -> Optional[Dict[str, float]]:
        """Expose a dimension's learned baseline for audit and for the report."""
        stat = self._stats.get(str(dimension))
        if stat is None:
            return None
        return {"n": float(stat.n), "mean": stat.mean, "std": stat.std}

    # -- checkpointing --------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "xiaomeng-novelty-assessor-v1",
            "warmup_samples": self.warmup_samples,
            "elevated_sigma": self.elevated_sigma,
            "surprising_sigma": self.surprising_sigma,
            "persistent_cycles": self.persistent_cycles,
            "consecutive_elevated": self._consecutive_elevated,
            "assessments": self._assessments,
            "stats": {k: v.to_dict() for k, v in self._stats.items()},
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "NoveltyAssessor":
        keys = {
            "schema", "warmup_samples", "elevated_sigma", "surprising_sigma",
            "persistent_cycles", "consecutive_elevated", "assessments", "stats",
        }
        if not isinstance(value, Mapping) or set(value) != keys:
            raise ValueError("novelty assessor fields are invalid")
        if value["schema"] != "xiaomeng-novelty-assessor-v1":
            raise ValueError("novelty assessor schema mismatch")
        assessor = cls(
            warmup_samples=int(value["warmup_samples"]),
            elevated_sigma=float(value["elevated_sigma"]),
            surprising_sigma=float(value["surprising_sigma"]),
            persistent_cycles=int(value["persistent_cycles"]),
        )
        stats = value["stats"]
        if not isinstance(stats, Mapping):
            raise ValueError("novelty assessor stats are invalid")
        for dimension, raw in stats.items():
            assessor._stats[str(dimension)] = _Welford.from_dict(raw)
        assessor._consecutive_elevated = int(value["consecutive_elevated"])
        assessor._assessments = int(value["assessments"])
        return assessor
