"""CRP controlled plasticity: posterior allocation and growth verdicts (T2).

Implements the Chinese-restaurant-process seating rule of the controlled-
plasticity design (spec section 2, frozen before construction):

    P(z_i = k)   ~ n_k * p(o_i | schema_k)      # join an existing schema
    P(z_i = new) ~ alpha * p(o_i | base)        # open a new table

* ``o_i`` is one CLOSED event token's error fingerprint: the action plus
  the per-dimension observed transition effect and precision weights.
* The likelihood ``p(o_i | schema_k)`` is the softmax (temperature beta)
  over each schema's precision-weighted SQUARED prediction error
  ``L_k`` (diagonal Gaussian negative log-likelihood, minus the
  schema-independent per-dim constants) with the base entering the SAME
  denominator.  Squared-loss form is the v2 frozen-vector recommit: the
  v1 mean-absolute form could not discriminate on the real precision
  table (pilot evidence data/m4-crp-pilot.archive-20260908-155436:
  luma precision 0.0012 vs noise dims 100-860 made every loss a
  ~100-unit common noise offset with a 0.1-unit signal -- the same
  weighted-mean dilution the M-G3 slicer already corrected for its own
  statistic).
* The base for the new-table slot is the v4 frozen-vector recommit: a
  FRESH-TABLE marginal (Occam form), ``L_base = occam_dim * d(o)`` with
  ``d(o)`` = number of nonzero dims the fingerprint claims.  The v1-v3
  zero-point base (generic-transition-a's likelihood under the T1
  precision table) made G3 unreachable for ANY grid c: the T1 pooled
  sigma is the ACROSS-REGIME spread of the run itself (luma sigma grows
  2.8 -> 34.1 as regimes accumulate, evidence
  data/m4-crp-pilot.archive-20260909-*), so a clean -64 observation is
  only 1.9 pooled sigma from zero and always stays far more like the
  nearest seated table (e.g. -32) than like zero: P(new)/P(B) =
  (alpha/n_B) * exp(-(L_base - L_B)) needed alpha >= 28-70 while
  alpha = c * max(mean_nk, 1.0) <= ~8 across the whole grid.  The Occam
  form is the marginal likelihood of a new mixture component: a fresh
  table fits the observation exactly, so its evidence cost is one
  penalty unit per claimed dimension -- opening is justified exactly
  when the seated tables' misfit exceeds the new-component cost.
* ``n_k`` is the weighted evidence count: sum over seated evidence of
  (verification-status weight) * exp(-lambda * (tick - evidence_tick)),
  VERIFIED=+1 / INCONCLUSIVE=0 / FAILED=-1.  A net-negative table is
  clipped to a zero prior pull (never a negative probability), but the
  negative ledger persists to offset later verified evidence.
* ``alpha = c * mean(n_k)`` with a floor of one evidence unit when the
  mean is smaller, so growth never deadlocks on scarce evidence.
* MAP decision (never sampled); a posterior whose normalized entropy
  exceeds ``entropy_fraction * ln(outcomes)`` goes to the pending pool
  and counts toward no table; the per-cycle new-table limit degrades an
  over-limit opening to pending as well (rhythm guard, not a cap).
* Falsification compares the newcomer against its nearest old schema
  per holdout transition: the margin ``m_t = L_nearest(t) - L_cand(t)``
  is noise-dim-robust by construction (dims where both predict the
  same value cancel), and the verdict is the MEDIAN margin relative to
  the median nearest loss -- scale-free, robust to one-off outlier
  transits inside the holdout (v2 recommit: v1's mean-margin form
  killed healthy tables when a single anomalous transit landed in
  their holdout).

Pure deterministic arithmetic on fed data -- no wall clock, no random
source; the whole allocator state roundtrips bit-exact.  Implemented in
plain scalar Python: at most 93 observation dimensions per fingerprint,
so numpy would add float64 wrapping costs around JSON serialization and
no vectorization win.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Sequence

SCHEMA = "crp-plasticity-v1"

STATUS_VERIFIED = "VERIFIED"
STATUS_INCONCLUSIVE = "INCONCLUSIVE"
STATUS_FAILED = "FAILED"
STATUS_WEIGHTS = {
    STATUS_VERIFIED: 1.0,
    STATUS_INCONCLUSIVE: 0.0,
    STATUS_FAILED: -1.0,
}

# Frozen before the step-4 pilot (only c is grid-scanned there, per spec
# section 2; the rest are written dead and may only change via a new
# frozen-vector commit with pilot evidence on disk).  v2 recommit
# (evidence: data/m4-crp-pilot.archive-20260908-155436):
#   * losses are squared precision-weighted errors (Gaussian NLL), so
#     beta=1 now sits at the natural log-likelihood scale;
#   * delta is RELATIVE now (fraction of the nearest schema's median
#     holdout loss the newcomer's median margin must clear) -- the v1
#     absolute delta=0.25 was frozen in gray-MAE units and unreachable
#     at the real precision weights (max luma signal 0.13).
# v4 recommit (evidence: data/m4-crp-pilot.archive-20260909-* -- the
# v3 grid rerun; see the module docstring for the pooled-sigma proof):
#   * the new-table base is a fresh-table Occam marginal
#     (DEFAULT_OCCAM_DIM per claimed dim), not the zero-point loss
#     under the T1 pooled sigma.
DEFAULT_BETA = 1.0
DEFAULT_ALPHA_C = 1.0
DEFAULT_EVIDENCE_DECAY = 0.005
DEFAULT_ENTROPY_FRACTION = 0.9
DEFAULT_CYCLE_TABLE_LIMIT = 2
DEFAULT_DELTA_REL = 0.5  # falsification: median margin / median nearest loss
DEFAULT_OCCAM_DIM = 1.0  # v4: per-claimed-dim cost of opening a fresh table
# (v5 probe 0.5, real-desktop grid data/m4-crp-pilot-run-v5.log: G1 red at
# EVERY c -- tables open late/cheap then die to claim-bloated falsification
# before same-regime holdout arrives; occam 1.0 with the v5 claim bar is the
# evidenced configuration.  Negative evidence, reverted.)

# A fingerprint dim with |effect| at/below this claims nothing (the
# zero-effect prior owns it); it neither enters the Occam count nor
# survives the fingerprint (v4 recommit: mixed-regime windows whose
# t-prune eats the signal leave exactly these zero dims behind).
CLAIM_EPSILON = 1e-9

NEW_TABLE = "__new__"
_DECISIONS = ("assign", "new_table", "pending")


class CRPObservation:
    """One sealed event's error fingerprint feeding the allocator."""

    def __init__(self, *, event_id: str, action: int,
                 effects: Mapping[str, float],
                 precision: Mapping[str, float]) -> None:
        self.event_id = str(event_id)
        self.action = int(action)
        if self.action < 0:
            raise ValueError("action must be a non-negative integer")
        self.effects = {str(d): float(v)
                        for d, v in sorted(effects.items())}
        self.precision = {str(d): float(w)
                          for d, w in sorted(precision.items())}
        for dim, weight in self.precision.items():
            if weight < 0.0 or not math.isfinite(weight):
                raise ValueError("precision weights must be finite >= 0")
        for dim, value in self.effects.items():
            if not math.isfinite(value):
                raise ValueError("effects must be finite")

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, "action": self.action,
                "effects": dict(self.effects),
                "precision": dict(self.precision)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CRPObservation":
        return cls(event_id=value["event_id"], action=value["action"],
                   effects=value["effects"], precision=value["precision"])


class SchemaEvidence:
    """Seated evidence ledger for one schema table."""

    def __init__(self, schema_id: str) -> None:
        self.schema_id = str(schema_id)
        self._entries: dict[str, list] = {}  # evidence_id -> [tick, status]

    def add(self, evidence_id: str, tick: int, status: str) -> None:
        key = str(evidence_id)
        if key in self._entries:
            raise ValueError(f"duplicate evidence id {key}")
        if status not in STATUS_WEIGHTS:
            raise ValueError(f"unknown evidence status {status}")
        self._entries[key] = [int(tick), str(status)]

    def set_status(self, evidence_id: str, status: str) -> None:
        key = str(evidence_id)
        if key not in self._entries:
            raise ValueError(f"unknown evidence id {key}")
        if status not in STATUS_WEIGHTS:
            raise ValueError(f"unknown evidence status {status}")
        self._entries[key][1] = str(status)

    def weight(self, tick: int, *, decay: float) -> float:
        """n_k at a query tick: status-weighted, time-decayed sum."""
        total = 0.0
        for evidence_tick, status in self._entries.values():
            age = int(tick) - int(evidence_tick)
            total += STATUS_WEIGHTS[status] * math.exp(-decay * age)
        return total

    def to_dict(self) -> dict[str, Any]:
        return {"schema_id": self.schema_id,
                "entries": {k: list(v) for k, v in self._entries.items()}}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SchemaEvidence":
        table = cls(str(value["schema_id"]))
        for key, entry in value["entries"].items():
            table._entries[str(key)] = [int(entry[0]), str(entry[1])]
        return table


class Allocation(NamedTuple):
    decision: str
    schema_id: str | None
    posterior: Mapping[str, float]
    likelihood: Mapping[str, float]
    entropy_fraction: float
    alpha: float
    reason: str


class CRPAllocator:
    """Deterministic CRP seating state machine (MAP, no sampling)."""

    def __init__(self, *, beta: float = DEFAULT_BETA,
                 alpha_c: float = DEFAULT_ALPHA_C,
                 evidence_decay: float = DEFAULT_EVIDENCE_DECAY,
                 entropy_fraction: float = DEFAULT_ENTROPY_FRACTION,
                 cycle_table_limit: int = DEFAULT_CYCLE_TABLE_LIMIT,
                 occam_dim: float = DEFAULT_OCCAM_DIM) -> None:
        if beta <= 0.0 or alpha_c <= 0.0 or evidence_decay < 0.0:
            raise ValueError("beta/alpha_c must be > 0, decay >= 0")
        if not 0.0 < entropy_fraction <= 1.0 or int(cycle_table_limit) < 1:
            raise ValueError("entropy_fraction in (0,1], cycle limit >= 1")
        if occam_dim < 0.0:
            raise ValueError("occam_dim must be >= 0")
        self._beta = float(beta)
        self._alpha_c = float(alpha_c)
        self._decay = float(evidence_decay)
        self._entropy_fraction = float(entropy_fraction)
        self._cycle_limit = int(cycle_table_limit)
        self._occam_dim = float(occam_dim)
        self._tables: dict[str, SchemaEvidence] = {}
        self._pending: list[list] = []  # [event_id, tick]
        self._cycle_new_tables = 0

    # -- seating ------------------------------------------------------------------
    def seat(self, *, evidence_id: str, schema_id: str, tick: int,
             status: str = STATUS_VERIFIED) -> None:
        """Record evidence at a table; only real completed events reach here."""
        key = str(schema_id)
        if key == NEW_TABLE:
            raise ValueError("cannot seat evidence on the new-table slot")
        table = self._tables.get(key)
        if table is None:
            table = SchemaEvidence(key)
            self._tables[key] = table
        table.add(evidence_id, tick, status)

    def set_status(self, *, schema_id: str, evidence_id: str,
                   status: str) -> None:
        table = self._tables.get(str(schema_id))
        if table is None:
            raise ValueError(f"unknown schema table {schema_id}")
        table.set_status(evidence_id, status)

    def table_weight(self, schema_id: str, tick: int) -> float:
        table = self._tables.get(str(schema_id))
        return 0.0 if table is None else table.weight(tick, decay=self._decay)

    def revert_evidence(self, *, source_schema_id: str,
                        target_schema_id: str) -> int:
        """Move a falsified table's evidence to another table verbatim.

        Falsification pruning (spec section 4) hands a failed newcomer's
        seated evidence back to its nearest old schema; the entries keep
        their ticks and statuses -- a mechanical move, nothing invented.
        Returns the number of moved evidence entries.
        """
        source = str(source_schema_id)
        target = str(target_schema_id)
        if source == target or source == NEW_TABLE:
            raise ValueError("source and target must differ (and not be new)")
        table = self._tables.get(source)
        if table is None:
            return 0
        destination = self._tables.get(target)
        if destination is None:
            destination = SchemaEvidence(target)
            self._tables[target] = destination
        moved = 0
        for evidence_id in sorted(table._entries):
            destination._entries[evidence_id] = list(
                table._entries[evidence_id])
            moved += 1
        del self._tables[source]
        return moved

    def begin_cycle(self) -> None:
        """Reset the per-consolidation-cycle new-table counter."""
        self._cycle_new_tables = 0

    # -- allocation ------------------------------------------------------------------
    def allocate(self, observation: CRPObservation,
                 schemas: Mapping[str, Mapping[str, Mapping[str, float]]],
                 *, tick: int) -> Allocation:
        """MAP seating verdict for one fingerprint against the schema set.

        ``schemas`` maps schema_id -> action key -> dimension -> effect;
        a schema not parametrizing the observation's action has infinite
        error and zero likelihood.
        """
        if not isinstance(observation, CRPObservation):
            raise TypeError("observation must be a CRPObservation")
        tick = int(tick)
        order = sorted(schemas)
        action_key = str(observation.action)
        losses: dict[str, float] = {}
        for schema_id in order:
            effects = schemas[schema_id].get(action_key)
            if effects is None:
                losses[schema_id] = math.inf
                continue
            losses[schema_id] = self._weighted_loss(
                observation, {str(d): float(v) for d, v in effects.items()})
        # v4 frozen-vector recommit: the new-table slot's loss is the
        # Occam cost of a fresh component, NOT the zero-point loss
        # under the T1 pooled sigma (that made regime signals < 2 pooled
        # sigma unopenable for any grid c -- see module docstring).
        # A fresh table fits the observation exactly; its marginal
        # likelihood costs occam_dim per claimed (nonzero) dimension.
        claims = sum(1 for value in observation.effects.values()
                     if abs(value) > CLAIM_EPSILON)
        loss_base = self._occam_dim * claims

        # softmax over {schemas..., base} with the max-shift for stability
        raw = [(-self._beta * losses[schema_id], schema_id)
               for schema_id in order]
        raw.append((-self._beta * loss_base, NEW_TABLE))
        shift = max(value for value, _ in raw if math.isfinite(value))
        exp_total = sum(math.exp(value - shift) for value, _ in raw
                        if math.isfinite(value))
        if exp_total <= 0.0:
            exp_total = 1.0
        likelihood = {name: (math.exp(value - shift) / exp_total
                             if math.isfinite(value) else 0.0)
                      for value, name in raw}

        weights = {}
        for schema_id in order:
            weights[schema_id] = max(
                self.table_weight(schema_id, tick), 0.0)
        mean_nk = (sum(self.table_weight(schema_id, tick) for schema_id in order)
                   / float(len(order))) if order else 0.0
        alpha = self._alpha_c * max(mean_nk, 1.0)
        weights[NEW_TABLE] = alpha

        posterior = self._normalize(
            {name: weights[name] * likelihood.get(name, 0.0)
             for name in list(order) + [NEW_TABLE]})

        outcomes = len(order) + 1
        entropy = -sum(p * math.log(p) for p in posterior.values() if p > 0.0)
        entropy_fraction = entropy / math.log(outcomes) if outcomes > 1 else 0.0

        best = max(list(order) + [NEW_TABLE],
                   key=lambda name: posterior[name])
        if entropy_fraction > self._entropy_fraction:
            decision, schema_id, reason = "pending", None, "high_entropy"
        elif best == NEW_TABLE:
            if self._cycle_new_tables >= self._cycle_limit:
                decision, schema_id, reason = "pending", None, "rate_limited"
            else:
                decision, schema_id, reason = "new_table", None, "map"
                self._cycle_new_tables += 1
        else:
            decision, schema_id, reason = "assign", best, "map"
        if decision == "pending":
            self._pending.append([observation.event_id, tick])
        return Allocation(decision, schema_id, posterior, likelihood,
                           entropy_fraction, alpha, reason)

    # -- state ------------------------------------------------------------------
    @property
    def pending(self) -> tuple[tuple[str, int], ...]:
        return tuple((str(event_id), int(tick))
                     for event_id, tick in self._pending)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "beta": self._beta, "alpha_c": self._alpha_c,
            "evidence_decay": self._decay,
            "entropy_fraction": self._entropy_fraction,
            "cycle_table_limit": self._cycle_limit,
            "occam_dim": self._occam_dim,
            "tables": {k: t.to_dict() for k, t in self._tables.items()},
            "pending": [list(p) for p in self._pending],
            "cycle_new_tables": self._cycle_new_tables,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CRPAllocator":
        if value.get("schema") != SCHEMA:
            raise ValueError("crp allocator payload has an unknown schema")
        allocator = cls(beta=float(value["beta"]),
                        alpha_c=float(value["alpha_c"]),
                        evidence_decay=float(value["evidence_decay"]),
                        entropy_fraction=float(value["entropy_fraction"]),
                        cycle_table_limit=int(value["cycle_table_limit"]),
                        occam_dim=float(value.get("occam_dim",
                                                  DEFAULT_OCCAM_DIM)))
        for key, table in value["tables"].items():
            allocator._tables[str(key)] = SchemaEvidence.from_dict(table)
        allocator._pending = [[str(e), int(t)]
                              for e, t in value.get("pending") or ()]
        allocator._cycle_new_tables = int(value["cycle_new_tables"])
        return allocator

    # -- internals -----------------------------------------------------------------
    def _weighted_loss(self, observation: CRPObservation,
                       prediction: Mapping[str, float]) -> float:
        """Precision-weighted squared error of one prediction.

        Diagonal Gaussian negative log-likelihood minus the
        schema-independent per-dimension constants (they cancel in the
        softmax): ``L = sum_d w_d * (o_d - p_d)^2``.  Dims present in
        only one side read as a zero prediction/observation on the
        other, so a schema not parametrizing a dim is judged against a
        zero-effect prediction there -- the same zero-effect semantics
        the generic-transition prior (generic-transition-a) is judged
        by whenever it sits in the schema set as a seated hypothesis.
        """
        total = 0.0
        for dim in sorted(set(observation.effects) | set(prediction)):
            weight = observation.precision.get(dim, 0.0)
            gap = observation.effects.get(dim, 0.0) - prediction.get(dim, 0.0)
            total += weight * gap * gap
        return total

    @staticmethod
    def _normalize(weights: Mapping[str, float]) -> dict[str, float]:
        total = sum(weights.values())
        if total <= 0.0:
            return {name: 0.0 for name in weights}
        return {name: value / total for name, value in weights.items()}


class FalsificationVerdict(NamedTuple):
    median_margin: float
    median_nearest_loss: float
    passed: bool


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def falsification_verdict(*, candidate_effects: Mapping[str, float],
                          nearest_effects: Mapping[str, float],
                          holdout: Sequence[Mapping[str, float]],
                          precision: Mapping[str, float],
                          delta_rel: float = DEFAULT_DELTA_REL
                          ) -> FalsificationVerdict:
    """Holdout comparison of a new table against its nearest old schema.

    Spec section 4: within one consolidation cycle the newcomer must
    predict the holdout transitions (the newest ones, never used for
    its allocation) significantly better than the "force-fit into the
    nearest old schema" control.  Per transition the margin
    ``m_t = L_nearest(t) - L_cand(t)`` (squared precision-weighted
    losses) is noise-dim-robust by construction: dims where both
    schemas predict the same value cancel inside the margin.  The
    verdict takes the MEDIAN margin -- one-off anomalous transits in
    the holdout must not kill a healthy table -- and requires it to be
    strictly positive AND at least ``delta_rel`` times the median
    nearest loss RESTRICTED TO THE CANDIDATE'S CLAIMED DIMS: the
    denominator must measure exactly the loss the newcomer claims it
    can reduce, so noise dims that cancel in the margin cannot inflate
    the bar (v3 recommit, pilot evidence
    data/m4-crp-pilot.archive-20260908-<v3 stamp>: the v2 denominator
    spanned every dim of the holdout transits and healthy +12 tables
    died because ~25 noise dims added ~1.0 weighted unit to the
    denominator against a 0.14-unit signal).  A duplicate of the
    nearest scores median margin 0 and fails; an untested newcomer with
    no holdout information never silently passes.  Deterministic in
    the fed order.
    """
    claim_dims = sorted(candidate_effects)
    margins: list[float] = []
    nearest_losses: list[float] = []
    for effects in holdout:
        candidate = 0.0
        nearest = 0.0
        for dim in sorted(set(effects) | set(candidate_effects)
                          | set(nearest_effects)):
            weight = float(precision.get(dim, 1.0))
            observed = float(effects.get(dim, 0.0))
            candidate += weight * (
                observed - float(candidate_effects.get(dim, 0.0))) ** 2
            nearest += weight * (
                observed - float(nearest_effects.get(dim, 0.0))) ** 2
        margins.append(nearest - candidate)
        claim = 0.0
        for dim in claim_dims:
            weight = float(precision.get(dim, 1.0))
            observed = float(effects.get(dim, 0.0))
            claim += weight * (
                observed - float(nearest_effects.get(dim, 0.0))) ** 2
        nearest_losses.append(claim)
    if not margins:
        return FalsificationVerdict(0.0, 0.0, False)
    median_margin = _median(margins)
    median_nearest = _median(nearest_losses)
    passed = (median_margin > 0.0
              and median_margin >= float(delta_rel) * median_nearest)
    return FalsificationVerdict(median_margin, median_nearest, passed)


__all__ = [
    "Allocation", "CLAIM_EPSILON", "CRPAllocator", "CRPObservation",
    "NEW_TABLE", "SCHEMA", "STATUS_FAILED", "STATUS_INCONCLUSIVE",
    "STATUS_VERIFIED", "STATUS_WEIGHTS", "SchemaEvidence",
    "FalsificationVerdict", "falsification_verdict",
    "DEFAULT_ALPHA_C", "DEFAULT_BETA", "DEFAULT_CYCLE_TABLE_LIMIT",
    "DEFAULT_DELTA_REL", "DEFAULT_ENTROPY_FRACTION", "DEFAULT_EVIDENCE_DECAY",
    "DEFAULT_OCCAM_DIM",
]
