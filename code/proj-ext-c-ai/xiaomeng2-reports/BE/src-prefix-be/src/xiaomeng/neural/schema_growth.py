"""T2 schema-growth wiring: sealed tokens -> CRP -> candidates -> DN (M-G4).

Consumes the M-G3 sealed event tokens on the real observation path: each
CLOSED token's error fingerprint (dominant action + per-dimension mean
observed transition effect + within-window t-unit weights, floored at
DEFAULT_ALLOC_SIGMA_FLOOR gray -- v6: NOT the T1 pooled table) feeds
the CRP allocator; a new-table verdict proposes a schema candidate via
``AdaptiveCore.propose_schema_candidate`` and creates its DN node via the
M-G1 binding; falsification then compares the newcomer against its
nearest old schema on holdout transitions recorded AFTER the allocation
tick (never the evidence that opened the table).  A failed newcomer is
QUARANTINED on both sides and its seated evidence reverts to the nearest
schema.  Pure deterministic arithmetic; state roundtrips bit-exact.

Placement note (spec deviation, registered in section 8): the
falsification verdict itself lives in ``plasticity.py``; this module is
the wiring coordinator the spec's wiring row calls for.

The transition buffer rides the checkpoint too: coordinator restarts
(M1-style per-phase lifecycles share one data root) must not lose the
raw evidence a not-yet-sealed window needs for its fingerprint -- a
token that seals after a restart spans the restart.  The buffer stays
bounded by ``buffer_size`` either way.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping, NamedTuple, Sequence

from xiaomeng.learning.adaptive_core import (
    AdaptiveCore,
    AdaptiveValidationError,
    HypothesisStatus,
)
from xiaomeng.neural.event_tokens import EventToken
from xiaomeng.neural.hypothesis_binding import BindingError, HypothesisBinding
from xiaomeng.neural.plasticity import (
    CLAIM_EPSILON,
    CRPAllocator,
    CRPObservation,
    NEW_TABLE,
    falsification_verdict,
)

SCHEMA = "schema-growth-v1"
DEFAULT_DELTA_REL = 0.5     # frozen pre-pilot (mirrors plasticity.DEFAULT_DELTA_REL)
DEFAULT_HOLDOUT_MIN = 3     # holdout transitions before a falsification verdict
DEFAULT_TRANSITION_BUFFER = 512
DEFAULT_PRUNE_SIGMA = 3.0   # v4 recommit: claim dim survives iff
                            # |mean| > k * sigma / sqrt(n) AND the window has
                            # >= 2 dominant-action transits (v3 pilot evidence:
                            # data/m4-crp-pilot.archive-20260908-165437 --
                            # sigma=2 left the healthy-table watch ratio at
                            # 0.45-0.64 across the 5 c-runs, knife-edge;
                            # sigma=3 replays 5/5 at 0.63-0.94)
DEFAULT_CLAIM_SHARE = 0.05  # v5 recommit: a t-pruned dim claims only if its
                            # squared window mean reaches this share of the
                            # dominant claim's squared mean (evidence:
                            # scripts/m4_v4_watch_replay.py over
                            # data/m4-crp-pilot.archive-20260908-180224 --
                            # the healthy A-table watch claimed 75 dims, 70 of
                            # them at exactly 0.0 via the zero-variance auto
                            # claim; the falsification denominator over those
                            # claims ran 0.696 against a 0.057 margin and the
                            # table died at its first same-regime holdout,
                            # while the identical verdict restricted to the
                            # dominant claim passes at every tested share
                            # 0.01/0.05/0.1.  Unweighted on purpose: the
                            # T1 precision table pools all regimes, so a
                            # weighted bar would re-import the pooled-sigma
                            # disease the t-prune was added to escape)
DEFAULT_ALLOC_SIGMA_FLOOR = 1.0  # v6 recommit: the allocation loss weights
                            # dims by WITHIN-WINDOW dispersion (t-units),
                            # w_d = 1/(stderr_d^2 + floor^2), not by the T1
                            # pooled table (evidence: the v5 real-desktop
                            # grid data/m4-crp-pilot-run-v6.log -- at every c
                            # the anomaly window's luma claim sat ~20-40 gray
                            # from every seated table, yet the T1 weight
                            # (sigma_luma pooled to ~44 gray by then) crushed
                            # the weighted misfit below the 1-unit Occam bar
                            # and the token ASSIGNED: late regimes are
                            # unopenable exactly as the v3 pooled-sigma proof
                            # predicted, just relocated to the seated-loss
                            # side.  The floor keeps perfectly constant
                            # windows from demanding infinite precision --
                            # real gray steps are integers by construction,
                            # so a 1-gray floor matches the sensor scale and
                            # preserves the v4 absorption band: a misfit
                            # below ~1 gray per claimed dim stays absorbed)


class GrowthRecord(NamedTuple):
    event_id: str
    decision: str
    schema_id: str | None
    new_schema_id: str | None
    quarantined: tuple[str, ...]


class _Transition:
    """One real completed cycle's observed effect for its action slot."""

    __slots__ = ("tick", "action", "verified", "effects")

    def __init__(self, tick: int, action: int, verified: bool,
                 effects: Mapping[str, float]) -> None:
        self.tick = int(tick)
        self.action = int(action)
        self.verified = bool(verified)
        self.effects = {str(dim): float(value)
                        for dim, value in sorted(effects.items())}


class SchemaGrowth:
    """CRP growth coordinator over the adaptive core and its DN binding."""

    def __init__(self, *, core: AdaptiveCore,
                 binding: HypothesisBinding | None = None,
                 precision: Any = None,
                 allocator: CRPAllocator | None = None,
                 delta_rel: float = DEFAULT_DELTA_REL,
                 holdout_min: int = DEFAULT_HOLDOUT_MIN,
                 buffer_size: int = DEFAULT_TRANSITION_BUFFER,
                 prune_sigma: float = DEFAULT_PRUNE_SIGMA,
                 claim_share: float = DEFAULT_CLAIM_SHARE,
                 alloc_sigma_floor: float = DEFAULT_ALLOC_SIGMA_FLOOR,
                 watches: Sequence[Mapping[str, Any]] | None = None) -> None:
        if not isinstance(core, AdaptiveCore):
            raise TypeError("core must be an AdaptiveCore")
        if int(holdout_min) < 1 or int(buffer_size) < 1:
            raise ValueError("holdout_min and buffer_size must be >= 1")
        if not 0.0 < float(claim_share) <= 1.0:
            raise ValueError("claim_share must be within (0, 1]")
        if not 0.0 < float(alloc_sigma_floor):
            raise ValueError("alloc_sigma_floor must be positive")
        self._core = core
        self._binding = binding
        self._precision = precision
        self._allocator = allocator if allocator is not None else CRPAllocator()
        self._delta_rel = float(delta_rel)
        self._prune_sigma = float(prune_sigma)
        self._claim_share = float(claim_share)
        self._alloc_sigma_floor = float(alloc_sigma_floor)
        self._holdout_min = int(holdout_min)
        self._transitions: deque[_Transition] = deque(maxlen=int(buffer_size))
        # falsification watches: newest tables awaiting holdout evidence
        self._watches: list[dict[str, Any]] = [
            dict(watch) for watch in (watches or ())]

    @property
    def allocator(self) -> CRPAllocator:
        return self._allocator

    # -- evidence intake ----------------------------------------------------------
    def record_transition(self, *, tick: int, action: int,
                          effects: Mapping[str, float],
                          verified: bool = True) -> None:
        """Fold one completed cycle's observed effect into the buffer."""
        self._transitions.append(
            _Transition(tick, action, verified, effects))

    # -- token consumption ---------------------------------------------------------
    def consume(self, token: EventToken) -> GrowthRecord:
        """Allocate one sealed token; grow, seat, and falsify as needed.

        The synchronous wiring processes one token per call, so each call
        is one consolidation opportunity (the allocator's per-cycle table
        limit resets here); the future sleep-channel batch consolidation
        (M-G6) will own ``begin_cycle`` itself instead.
        """
        self._allocator.begin_cycle()
        new_schema_id = None
        quarantined: list[str] = []
        fingerprint = self._fingerprint(token)
        verdict = None
        if fingerprint is not None:
            action, effects, alloc_precision = fingerprint
            observation = CRPObservation(
                event_id=token.event_id, action=action, effects=effects,
                precision=alloc_precision)
            schemas = self._schema_views()
            verdict = self._allocator.allocate(
                observation, schemas, tick=token.end_tick)
            if verdict.decision == "assign":
                self._allocator.seat(
                    evidence_id=token.event_id,
                    schema_id=verdict.schema_id, tick=token.end_tick)
            elif verdict.decision == "new_table":
                new_schema_id = self._open_table(token, observation, verdict)
                if new_schema_id is None:
                    nearest = self._nearest_schema_id(verdict)
                    if nearest is not None:
                        self._allocator.seat(
                            evidence_id=token.event_id, schema_id=nearest,
                            tick=token.end_tick)
        quarantined.extend(self._run_falsification())
        return GrowthRecord(
            event_id=token.event_id,
            decision=verdict.decision if verdict is not None else "skipped",
            schema_id=verdict.schema_id if verdict is not None else None,
            new_schema_id=new_schema_id, quarantined=tuple(quarantined))

    # -- falsification ------------------------------------------------------------
    def _run_falsification(self) -> list[str]:
        """Verdict every watch that has enough holdout evidence."""
        quarantined: list[str] = []
        remaining: list[dict[str, Any]] = []
        for watch in self._watches:
            outcome = self._falsify_watch(watch)
            if outcome is None:
                remaining.append(watch)
            elif outcome:
                quarantined.append(watch["schema_id"])
        self._watches = remaining
        return quarantined

    def _falsify_watch(self, watch: Mapping[str, Any]) -> bool | None:
        """Return True (quarantined), False (passed), or None (still waiting)."""
        hypothesis_set = self._core.read_hypotheses()
        if hypothesis_set is None:
            return None
        nearest = hypothesis_set.member(str(watch["nearest"]))
        if nearest is None:
            # v5 recommit: the comparison target was itself quarantined
            # -- re-neighbor deterministically instead of waiting
            # forever.  (Evidence: archived v4 c=0.5 run, table df936083
            # -- its nearest 15b81d1c was quarantined at the SAME token
            # that opened it, the watch could then never be falsified,
            # and the mixed-window junk table survived to end-of-run as
            # the G2/G3 misgrowth.)  A watch whose nearest dies must
            # face a live table, not immortality.
            replacement = self._reneighbor(watch, hypothesis_set)
            if replacement is None:
                return None  # no live comparison target at all yet
            watch["nearest"] = replacement
            nearest = hypothesis_set.member(replacement)
        holdout = [t for t in self._transitions
                   if t.verified and t.tick > int(watch["tick"])
                   and t.action == int(watch["action"])]
        if len(holdout) < self._holdout_min:
            return None
        dims: set[str] = set()
        for transition in holdout:
            dims.update(transition.effects)
        verdict = falsification_verdict(
            candidate_effects=watch["effects"],
            nearest_effects=nearest.action_effect.get(str(watch["action"]), {}),
            holdout=[t.effects for t in holdout],
            precision=self._precision_weights(dims),
            delta_rel=self._delta_rel)
        if verdict.passed:
            return False
        schema_id = str(watch["schema_id"])
        self._core.quarantine_hypothesis(
            schema_id, reason_ref=f"crp:{watch['allocation_id']}")
        if self._binding is not None:
            try:
                self._binding.sync_status(
                    schema_id, HypothesisStatus.QUARANTINED,
                    evidence_refs=(f"crp:{watch['allocation_id']}",))
            except BindingError:
                pass  # the hypothesis-side quarantine already succeeded
        moved = self._allocator.revert_evidence(
            source_schema_id=schema_id,
            target_schema_id=str(watch["nearest"]))
        del moved  # bookkeeping only; reversion is mechanical
        return True

    # -- internals -----------------------------------------------------------------
    def _fingerprint(self, token: EventToken) \
            -> tuple[int, dict[str, float], dict[str, float]] | None:
        """Dominant action + mean per-dimension effect over the token window.

        Significance pruning by the WITHIN-WINDOW t-statistic (v2
        frozen-vector recommit, pilot evidence
        data/m4-crp-pilot.archive-20260908-155436 and -163024): a dim
        survives iff its window mean clears ``prune_sigma`` standard
        errors of the window's OWN dispersion.  The T1 precision table
        pools all regimes, so it can never separate a constant regime
        step (pooled sigma covers it) from per-transit sensor noise
        (pooled sigma ignores it); the within-window dispersion does
        exactly that -- a constant +12 across five transits has
        t -> infinity, corner-count noise has t ~ 1, and a
        regime-mixed window (token boundary leak) has t < 2 and is
        pruned as ambiguous.

        v4 recommit (evidence: data/m4-crp-pilot.archive-20260908-165437,
        the v3 5-c grid, replayed offline in scripts/m4_v3_replay.py):
        (a) the window needs >= 2 dominant-action transits before ANY
        dim may be claimed -- a single-transit window carries no
        dispersion information at all, so its "fingerprint" claims all
        93 dimensions at their one-shot values and the falsification
        watch built on such a claim is decided by noise-dim drift (the
        v3 A-table died this way in 3 of 5 runs with the ratio pinned
        at 0.45 vs the 0.5 bar); (b) ``prune_sigma`` rises 2 -> 3
        because at 2 the surviving claim sets still carried borderline
        noise dims whose cross-window drift kept the watch ratio
        knife-edge (offline replay: sigma=2 -> 2/5 healthy watches
        pass, sigma=3 -> 5/5 at 0.63-0.94).  A single anomalous
        transition now simply claims nothing: sub-threshold evidence
        skips allocation entirely (no table, no seat) -- an anomaly
        must REPEAT to open a table, which is exactly what the
        unreliable-repeat gate wants.  (c) a dim whose window mean is
        ZERO claims nothing -- the zero-effect prior owns it -- so it
        is dropped from the fingerprint and an all-zero claim set
        skips allocation entirely (no seat, no table): mixed-regime
        windows whose t-prune eats the signal leave exactly these zero
        dims behind, and the v3 run seated both such tokens into the A
        table, inflating its evidence mass with zero information.
        """
        window = [t for t in self._transitions
                  if t.verified
                  and token.start_tick <= t.tick <= token.end_tick]
        if not window:
            return None
        counts: dict[int, int] = {}
        for transition in window:
            counts[transition.action] = counts.get(transition.action, 0) + 1
        action = min(counts, key=lambda a: (-counts[a], a))
        if counts[action] < 2:
            return None  # v4: a one-transit window claims nothing
        sums: dict[str, float] = {}
        nums: dict[str, int] = {}
        squares: dict[str, float] = {}
        for transition in window:
            if transition.action != action:
                continue
            for dim, value in transition.effects.items():
                sums[dim] = sums.get(dim, 0.0) + value
                squares[dim] = squares.get(dim, 0.0) + value * value
                nums[dim] = nums.get(dim, 0) + 1
        effects: dict[str, float] = {}
        stderrs: dict[str, float] = {}
        for dim in sorted(sums):
            count = nums[dim]
            if count < 2:
                continue  # v4: no dispersion information -> no claim
            mean = sums[dim] / count
            variance = (squares[dim] - mean * sums[dim]) / (count - 1)
            if variance <= 0.0:
                effects[dim] = mean  # perfectly constant window
                stderrs[dim] = 0.0
                continue
            stderr = math.sqrt(variance / count)
            if abs(mean) > self._prune_sigma * stderr:
                effects[dim] = mean
                stderrs[dim] = stderr
        # v4: zero-mean dims claim nothing (the zero-effect prior owns
        # them); dropping them turns a signal-free mixed window into a
        # skip instead of a junk seat.
        effects = {dim: value for dim, value in effects.items()
                   if abs(value) > CLAIM_EPSILON}
        # v5 recommit: relative-magnitude claim bar.  A t-pruned dim
        # claims only if its squared window mean reaches ``claim_share``
        # of the dominant claim's squared mean (evidence:
        # scripts/m4_v4_watch_replay.py, archived v4 c=0.5 run -- the
        # healthy A-table watch carried 75 claims, 70 at exactly 0.0
        # (zero-variance auto claims) and 4 micro-claims; the bloat
        # inflated both the Occam opening cost (75 units) and the
        # falsification denominator (high-precision dims claimed at 0
        # while the holdout carried small real values there: 0.696
        # nearest-loss against a 0.057 margin), and the same verdict
        # restricted to the dominant claim passes).  Unweighted on
        # purpose -- see DEFAULT_CLAIM_SHARE.
        if effects:
            top = max(value * value for value in effects.values())
            effects = {dim: value for dim, value in effects.items()
                       if value * value >= self._claim_share * top}
        if not effects:
            return None
        # v6: allocation weights are within-window t-units, floored at
        # DEFAULT_ALLOC_SIGMA_FLOOR gray -- the T1 pooled table is NOT
        # consulted for allocation (see the frozen-constant note above).
        alloc_precision = {
            dim: 1.0 / (stderrs[dim] * stderrs[dim]
                        + self._alloc_sigma_floor ** 2)
            for dim in effects}
        return action, effects, alloc_precision

    def _precision_weights(self, dims) -> dict[str, float]:
        """T1 precision per dim; unseen dimensions carry unit weight."""
        weights = {}
        tracker = self._precision
        seen = set(getattr(tracker, "dimensions", ()) or ())
        for dim in sorted(dims):
            if tracker is not None and dim in seen:
                weights[dim] = float(tracker.precision(dim))
            else:
                weights[dim] = 1.0
        return weights

    def _schema_views(self) -> dict[str, Any]:
        hypothesis_set = self._core.read_hypotheses()
        if hypothesis_set is None:
            return {}
        return {member.hypothesis_id: member.action_effect
                for member in hypothesis_set.members}

    def _nearest_schema_id(self, verdict) -> str | None:
        best_id = None
        best_mass = None
        for schema_id in sorted(verdict.posterior):
            if schema_id == NEW_TABLE:
                continue
            mass = verdict.posterior[schema_id]
            if best_mass is None or mass > best_mass:
                best_id, best_mass = schema_id, mass
        return best_id

    def _reneighbor(self, watch: Mapping[str, Any],
                    hypothesis_set: Any) -> str | None:
        """Live member with the min weighted loss on the watch's claims.

        Deterministic: members visited in sorted-id order, strict
        less-than keeps the first minimum.  The watch's own table is
        excluded; ties across identical grids resolve to the lowest id.
        """
        action = str(watch["action"])
        effects = watch["effects"]
        weights = self._precision_weights(effects)
        best_id = None
        best_loss = None
        for member in sorted(hypothesis_set.members,
                              key=lambda m: m.hypothesis_id):
            if member.hypothesis_id == watch["schema_id"]:
                continue
            grid = member.action_effect.get(action, {})
            loss = 0.0
            for dim, value in effects.items():
                weight = float(weights.get(dim, 1.0))
                residual = value - float(grid.get(dim, 0.0))
                loss += weight * residual * residual
            if best_loss is None or loss < best_loss:
                best_id, best_loss = member.hypothesis_id, loss
        return best_id

    def _open_table(self, token: EventToken, observation: CRPObservation,
                    verdict) -> str | None:
        """Propose, bind, seat, and register the falsification watch."""
        hypothesis_set = self._core.read_hypotheses()
        if hypothesis_set is None:
            return None
        members = hypothesis_set.members
        domain = sorted(members[0].action_effect, key=int)
        dims = sorted(next(iter(members[0].action_effect.values())))
        action_key = str(observation.action)
        # Effects round to 2 decimals: the sensor noise floor (~1e-4) must
        # not make two identical regimes produce different action_effect
        # digests -- the duplicate and quarantine-deny checks are digest
        # exact, and real gray steps are integers by construction.
        effects = {dim: float(round(value, 2))
                   for dim, value in observation.effects.items()}
        # the full action x dimension grid keeps the DN latent width stable
        action_effect = {
            key: ({dim: float(round(effects.get(dim, 0.0), 2))
                   for dim in dims} if key == action_key
                  else {dim: 0.0 for dim in dims})
            for key in domain}
        nearest = self._nearest_schema_id(verdict)
        allocation_id = f"{token.event_id}"
        provenance = {
            "crp_allocation_id": f"crp:{allocation_id}",
            "trigger_event_id": token.event_id,
            "base_likelihood": float(verdict.likelihood.get(NEW_TABLE, 0.0)),
            "nearest_schema_id": nearest,
        }
        try:
            model = self._core.propose_schema_candidate(
                parameters={"action_effect": action_effect},
                environment_scope=members[0].environment_scope,
                relation_kind=members[0].relation_kind,
                provenance=provenance)
        except AdaptiveValidationError:
            return None
        if self._binding is not None:
            try:
                self._binding.sync_schema_grown(
                    child=model, allocation_id=allocation_id,
                    trigger_event_id=token.event_id,
                    episode_refs=token.episode_refs)
            except BindingError:
                pass  # hypothesis-side growth already committed
        self._allocator.seat(evidence_id=token.event_id,
                             schema_id=model.hypothesis_id,
                             tick=token.end_tick)
        self._watches.append({
            "schema_id": model.hypothesis_id,
            "nearest": nearest,
            "tick": token.end_tick,
            "action": observation.action,
            "effects": dict(observation.effects),
            "allocation_id": allocation_id,
        })
        return model.hypothesis_id

    # -- state --------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "allocator": self._allocator.to_dict(),
            "delta_rel": self._delta_rel,
            "prune_sigma": self._prune_sigma,
            "claim_share": self._claim_share,
            "alloc_sigma_floor": self._alloc_sigma_floor,
            "holdout_min": self._holdout_min,
            "watches": [dict(watch) for watch in self._watches],
            "transitions": [
                {"tick": t.tick, "action": t.action,
                 "verified": t.verified, "effects": dict(t.effects)}
                for t in self._transitions],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, core: AdaptiveCore,
                  binding: HypothesisBinding | None = None,
                  precision: Any = None) -> "SchemaGrowth":
        if value.get("schema") != SCHEMA:
            raise ValueError("schema growth payload has an unknown schema")
        # "delta" is the pre-v2 key (absolute MAE units); the v2
        # checkpoint writes "delta_rel".
        delta_rel = value.get("delta_rel", value.get("delta"))
        growth = cls(
            core=core, binding=binding, precision=precision,
            allocator=CRPAllocator.from_dict(value["allocator"]),
            delta_rel=float(delta_rel) if delta_rel is not None
            else DEFAULT_DELTA_REL,
            prune_sigma=float(value.get("prune_sigma", DEFAULT_PRUNE_SIGMA)),
            claim_share=float(value.get("claim_share", DEFAULT_CLAIM_SHARE)),
            alloc_sigma_floor=float(
                value.get("alloc_sigma_floor", DEFAULT_ALLOC_SIGMA_FLOOR)),
            holdout_min=int(value["holdout_min"]),
            watches=value.get("watches") or ())
        for item in value.get("transitions") or ():
            growth._transitions.append(_Transition(
                item["tick"], item["action"], item["verified"],
                item["effects"]))
        return growth


__all__ = ["DEFAULT_ALLOC_SIGMA_FLOOR", "DEFAULT_CLAIM_SHARE",
           "DEFAULT_DELTA_REL", "DEFAULT_HOLDOUT_MIN",
           "DEFAULT_PRUNE_SIGMA", "DEFAULT_TRANSITION_BUFFER",
           "GrowthRecord", "SCHEMA", "SchemaGrowth"]
