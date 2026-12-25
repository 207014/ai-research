"""One persistent core, one organ boundary, and one durable transition chain."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Mapping

from .checkpoint import CheckpointError, CheckpointStore
from .history import (DEFAULT_HISTORY_STORE, EMPTY_SETTLED, HistoryValidationError,
                      _checked_settled, sha256_history)
from .ledger import Hamt, LifeMap
from .core import RewriteProposal, SeedCore, PROPOSAL_SOURCES, _legacy_archive_events
from .credit import (DEFAULT_CREDIT_STORE, CreditCapacityError, CreditLimits,
                     collect_credit_cids, collect_credit_roots, layout_bytes,
                     stage_bytes)
from .gate import (ActionProposal, BirthSpec, GoalSpec, GateError, SafetyGate, FiniteContract,
                   RiskLedger, certify_rewrite, reference_select)
from .schema import (Event, bounded_float, canonical_bytes, nonnegative_int, sha256_json,
                     freeze_json, thaw_json, capacity_contract)
from .machine import ProofError, number
from .future import (PriorSpec, FutureQuantum, causal_entry, exchange, check_future_state,
                     proof_frontier, certify_future, select_future, migration_records,
                     deployment_cost, certified_action, DecisionSpec, check_decision_state,
                     future_value_contract, _fold_likelihood, _simulation,
                     _likelihood_values, _bind_likelihood)


DEFAULT_TRIAL_FEEDBACKS = 2
# R (resource/reliability): declared mean seconds between crashes for the
# Young/Daly think checkpoint interval. Not measured, so it is a declaration;
# a 10x misestimate costs (sqrt(10)+1/sqrt(10))/2 = 1.74x the optimal waste
# sqrt(2C/mu), which is itself <1% for C ~ 5 ms. It never changes a trajectory.
DEFAULT_FAILURE_INTERVAL = 3600.0


def _accumulate(total, seconds):
    return (total[0] + seconds, total[1] + 1)


def _decision_summary(selection):
    """A compact, persisted audit receipt for one per-step certificate."""
    bounds = []
    for bound in selection.get("bounds", []):
        bounds.append({"action": copy.deepcopy(bound.get("action")),
                       "lower": bound.get("lower"), "upper": bound.get("upper"),
                       "support": (bound.get("support") or {}).get("status"),
                       "frontiers": copy.deepcopy(bound.get("frontiers", {}))})
    return {"status": selection.get("status"), "lower": selection.get("lower"),
            "rival_upper": selection.get("rival_upper"), "epsilon": selection.get("epsilon"),
            "checked_class": selection.get("checked_class"),
            "work_spent": selection.get("work_spent"),
            "work_limit": selection.get("work_limit"),
            "candidates": copy.deepcopy(selection.get("candidates")),
            "bounds": bounds}


def collect_history_cids(view):
    """Every history segment/index/blob cid reachable from a retained state view
    (§26.1 mark&sweep roots). Expands event/settled chain heads and the HAMT
    index; a resolve failure propagates so the sweep is skipped (fail-closed:
    objects are kept, never deleted on incomplete marks)."""
    store = DEFAULT_HISTORY_STORE
    cids = set()
    for container, key in SeedRuntime._core_paths(view):
        core = container[key]
        segments = core.get("event_segments")
        if isinstance(segments, dict):
            head = segments.get("head")
            while head is not None:
                cids.add(head)
                head = store.resolve(head)["prev"]
        frames = [node.get("machine_state") for node in core.get("nodes", ())]
        frames.append(core.get("learning_state"))
        for frame in frames:
            if isinstance(frame, dict) and isinstance(frame.get("context"), dict):
                cids.add(frame["context"]["memory"])
    settled = view.get("settled")
    if isinstance(settled, dict):
        head = settled.get("head")
        while head is not None:
            cids.add(head)
            head = store.resolve(head)["prev"]
        stack = [settled["index"]] if settled.get("index") else []
        while stack:
            cid = stack.pop()
            if cid in cids:
                continue
            cids.add(cid)
            node = store.resolve_index(cid)
            if node["kind"] == "branch":
                stack.extend(node["children"])
    return cids


class SeedRuntime:
    # Process-local measurements for the think checkpoint interval; re-measured
    # on every machine and never persisted (protocol §11:82, §11:87).
    _clock_seconds = (0.0, 0)
    _commit_seconds = (0.0, 0)

    def __init__(
        self, core: SeedCore, organ, *, checkpoint_dir: str | Path | None = None,
        checkpoint_every: int = 32, budget: float = 1000.0, goals=None, risk_limit="0",
        birth: BirthSpec | None = None, credit_limits: CreditLimits | None = None,
        failure_interval: float = DEFAULT_FAILURE_INTERVAL,
    ):
        if birth is None:
            raise GateError("an explicit birth contract is required")
        if core.pending:
            raise ValueError("runtime requires a settled core")
        self.failure_interval = float(failure_interval)
        if not (math.isfinite(self.failure_interval) and self.failure_interval > 0):
            raise ValueError("failure interval must be a positive number of seconds")
        self.core, self.organ = core, organ
        self.spec = organ.describe()
        birth.validate(self.spec, core.config)
        self.birth = BirthSpec(**birth.state_dict())
        if (core.prediction_channels != self.spec.observation_channels
                or core.action_channels != tuple(self.spec.action_limits)):
            core.bind_channels(self.spec.observation_channels, self.spec.action_limits)
        self.gate = self._gate(core, self.spec)
        self.goals = core.validate_goals(goals or {})
        self.goal = (GoalSpec("targets", dict(self.goals), referent="Authorized numerical target")
                     if self.goals else GoalSpec(**birth.goal))
        if self.goal.kind == "targets" and set(self.goal.targets) - set(self.spec.observation_channels):
            raise GateError("initial target refers to an unavailable sensor channel")
        if self.goals:
            self.birth = replace(self.birth, goal=self.goal.state_dict())
        if self.goal.kind == "feedback":
            for channel in self.goal.result_channels:
                core.add_result_channel(channel)
        if not core.evidence["models"]:
            core.set_prior(birth.prior["models"], birth.prior["weights"])
        elif canonical_bytes(core.evidence["models"]) != canonical_bytes(birth.prior["models"]):
            raise GateError("core prior differs from the birth authorization")
        self.checkpoint_every = nonnegative_int(checkpoint_every)
        if self.checkpoint_every < 1:
            raise ValueError("checkpoint interval must be positive")
        self.checkpoints = CheckpointStore(checkpoint_dir) if checkpoint_dir else None
        # The credit object store publishes anchors through this checkpoint root;
        # a journal record only commits after the objects it references are durable.
        DEFAULT_CREDIT_STORE.register_durable(self.checkpoints)
        DEFAULT_HISTORY_STORE.register_durable(self.checkpoints)
        # Optional tightening of the process-wide credit quotas; the default
        # (None limits) keeps admission exactly as before.
        if credit_limits is not None:
            if not isinstance(credit_limits, CreditLimits):
                raise ValueError("credit_limits must be a CreditLimits contract")
            DEFAULT_CREDIT_STORE.limits = credit_limits
        self.last_credit_gc = None
        self.initial_budget = number(budget)
        if not 0 <= self.initial_budget <= number(birth.resources["budget"]):
            raise GateError("initial budget exceeds its birth resource grant")
        self.remaining_budget = self.initial_budget
        self.halted = None
        self.pending_effect = None
        # A pre-debited in-memory think segment (only between commits of one
        # multi-Clock think) and the ledger of segments a crash cut short.
        self.think_segment = None
        self.clock_loss = None
        self.contract = None
        self.sequence = core.step_index
        self.risk = RiskLedger(limit=str(risk_limit))
        # §26.1 hot/cold split: the hot dicts hold only OPEN records and records
        # still referenced by an open obligation, cohort_contexts or an in-flight
        # pending; settled records/evaluations live in the cold chain (_settled).
        # The public records/evaluations are read-only LifeMaps over both.
        self._records, self._evaluations, self.grants = {}, {}, {}
        self._settled = {**EMPTY_SETTLED, "index": None, "tail": []}
        # §26.6: O(1) tail lookup index (c:/e:/l: key -> settled item), maintained
        # incrementally on hand-off/flush so dedup never linearly scans the tail.
        self._tail_index = {}
        self._tail_bytes = 0
        self.resource_origin_budget = self.initial_budget
        self.lesson_id = None
        # A bounded protected comparison context, never another learner.
        self.rewrite_episodes = []
        self.rewrite_due = None
        self.rewrite_status = None
        self.goal_epoch = {"number": 0, "authority": None, "goal_digest": self.goal.digest}
        self.future = None
        self.decision = None
        self.rewrite_audit = []
        self.growth_trial = None
        # §6: ONE persistent concurrent-learning baseline, established at the
        # first cohort member and never reset thereafter. It is an isolated
        # control on the same real experience, not a second subject: it never
        # executes organs, never develops structure, never sees future/teacher
        # private answers. Its private x/E/theta/memory/evidence stay its own.
        self.cohort_baseline = None
        # §6: while IDLE the persistent baseline still learns every real action;
        # its own graph-sized contexts for unscored commands are kept here so a
        # later feedback learns the same real r/targets on the baseline's native
        # graph (never the live graph's contexts across a diverged shape).
        self.cohort_contexts = {}
        self._growth_baseline_cache = None
        self._likelihood_basis = None
        self._causal_pending, self._causal_depth = [], 0

    @property
    def records(self):
        """Read-only lifetime actual-action records: hot dict + settled tail +
        cold HAMT index (§26.1). Keyed lookup is O(log n); full iteration is
        O(lifetime) and exists only for teaching tools, audit and restore."""
        settled = self._settled
        return LifeMap(DEFAULT_HISTORY_STORE, self._records, settled["tail"],
                       settled["index"], settled["head"], prefix="c:", field="record",
                       tail_index=self._tail_index)

    @property
    def evaluations(self):
        """Read-only lifetime evaluations (hot dict + settled tail + cold index)."""
        settled = self._settled
        return LifeMap(DEFAULT_HISTORY_STORE, self._evaluations, settled["tail"],
                       settled["index"], settled["head"], prefix="e:", field="evaluation",
                       tail_index=self._tail_index)

    @classmethod
    def local(cls, core, organ, **options):
        """Explicit selection of the bounded local birth contract."""
        budget = options.get("budget", 1000.0)
        birth = BirthSpec.local(organ.describe(), core.config, budget=budget)
        if core.evidence["models"]:
            birth = replace(birth, prior={"models": core.evidence["models"],
                                         "weights": core.evidence["weights"], "tail": "0"})
        return cls(core, organ, birth=birth, **options)

    @staticmethod
    def _gate(core, spec):
        return SafetyGate(spec.action_limits, max_nodes=core.config.max_nodes,
                          max_edges=core.config.max_edges)

    def _ready(self, *, in_flight=False):
        """``in_flight`` entries (think/wait/receive) also run while an accepted
        command is out in the world; every other entry waits for its result."""
        if self.halted is not None or (self.pending_effect is not None
                                       and not (in_flight and self._in_flight())):
            raise RuntimeError(f"runtime halted: {self.halted or 'external effect unresolved'}")

    @staticmethod
    def _installed(pending):
        """The accepted command's staged Core is already the live Core."""
        return (pending is not None and isinstance(pending.get("accepted"), dict)
                and pending["accepted"].get("installed") is True)

    def _in_flight(self):
        return self._installed(self.pending_effect) and "result" not in self.pending_effect

    def _spendable_budget(self):
        """Budget minus the in-flight command's settlement cost, which stays reserved."""
        if self.pending_effect is None:
            return self.remaining_budget
        return self.remaining_budget - number(self.pending_effect["cost"])

    def _halt_after_result(self):
        """Settling an installed command ends only recovery's pause; a cohort
        pause raised while it was in flight stays. Otherwise unchanged (None)."""
        if (self._installed(self.pending_effect)
                and self.halted != capacity_contract()["pending_recovery_halt"]):
            return self.halted
        return None

    @staticmethod
    def _check_state_capacity(state):
        """Enforce restore's byte bounds on every durable Core, before I/O."""
        state = freeze_json(state)
        contract = capacity_contract()
        try:
            SeedCore.check_state_capacity(state["core"])
            if state.get("growth_trial") is not None:
                SeedCore.check_state_capacity(state["growth_trial"]["baseline"])
            capacity = state["core"]["config"].get("encoding_capacity", contract["core_default_bytes"])
            pending = state.get("pending_effect")
            # Recovery fills this pause reason before installing a pending
            # state. Reserve only its actual canonical byte increase, so a
            # state admitted at the limit can still be normalized on restart.
            recovery_reserve = (max(0, len(canonical_bytes(contract["pending_recovery_halt"]))
                                    - len(canonical_bytes(state.get("halted"))))
                                if pending is not None and not state.get("halted") else 0)
            if state.byte_length + recovery_reserve > contract["runtime_core_multiplier"] * capacity:
                raise ValueError("persistent state exceeds the authorized encoding capacity")
            if pending is not None:
                SeedCore.check_state_capacity(pending["staged"])
                if pending.byte_length > contract["pending_bytes"]:
                    raise ValueError("pending effect exceeds the restorable encoding capacity")
        except ValueError as exc:
            raise GateError(str(exc)) from exc

    def _persist_credit_roots(self, cids):
        """Publish every referenced credit anchor to this checkpoint root.

        The journal/manifest stays the single writer; referenced objects become
        reliable first, so a committed record never names a missing anchor.
        """
        if self.checkpoints is None:
            return
        for cid in cids:
            DEFAULT_CREDIT_STORE.persist_cid(cid, self.checkpoints)

    def _persist_history_roots(self, state):
        """Objects first (§26.1): every history segment chain named by a Core in
        ``state`` is durable before the journal or snapshot that names it."""
        if self.checkpoints is None:
            return
        trial, pending = state.get("growth_trial"), state.get("pending_effect")
        cores = [state.get("core"), state.get("cohort_baseline"),
                 trial.get("baseline") if trial is not None else None,
                 pending.get("staged") if pending is not None else None,
                 pending.get("baseline_staged") if pending is not None else None]
        for core in cores:
            if isinstance(core, dict) and isinstance(core.get("event_segments"), dict):
                DEFAULT_HISTORY_STORE.persist_chain(core["event_segments"]["head"], self.checkpoints)
                # A suspended frame names its pinned opening-time memory (§26.3).
                frames = [node.get("machine_state") for node in core.get("nodes", ())]
                frames.append(core.get("learning_state"))
                for frame in frames:
                    if isinstance(frame, dict) and isinstance(frame.get("context"), dict):
                        DEFAULT_HISTORY_STORE.persist_blob(frame["context"]["memory"],
                                                           self.checkpoints)
        settled = state.get("settled")
        if isinstance(settled, dict):
            DEFAULT_HISTORY_STORE.persist_chain(settled.get("head"), self.checkpoints)
            DEFAULT_HISTORY_STORE.persist_index(settled.get("index"), self.checkpoints)

    def _credit_anchor_bytes(self):
        """Projected payload bytes of one full trace anchor for the live graph."""
        core = self.core
        return layout_bytes(n=core.node_count, edge_count=core.edge_count,
                            input_channels=tuple(core._peek("input_weights")),
                            gate_channels=tuple(core._peek("gate_weights")))

    @staticmethod
    def _view_anchor_bytes(view):
        """Projected anchor bytes of a serialized Core view (the baseline path)."""
        return layout_bytes(n=len(view["nodes"]), edge_count=len(view["edges"]),
                            input_channels=tuple(view["input_weights"]),
                            gate_channels=tuple(view["gate_weights"]))

    def _credit_rebuild_h(self):
        """Rebuild horizon the next action inherits: the terminal clock the
        next state step will publish minus the oldest rooted trace's terminal
        clock. Only the context roots (OPEN records, trial, pending) can be
        older than the live trace, so admission walks those instead of the
        whole event history; OPEN contexts keep old traces rooted until their
        debt is settled. The GC's full-state walk remains the complete mark.
        """
        clocks = collect_credit_roots((self.core.credit_ref, self._records,
                                       self.growth_trial, self.pending_effect,
                                       self.cohort_baseline, self.cohort_contexts))
        current = self.core.step_index
        oldest = min((clock for clock in clocks.values() if isinstance(clock, int)),
                     default=current)
        return max(0, current - oldest)

    def _credit_object_bytes(self, state=None):
        """This subject's own credit footprint: its referenced RAM anchors plus
        its own checkpoint credit namespace, not the process-wide registry total
        (which may hold other subjects' anchors). The per-subject §4 quota uses
        this so admission reflects only this subject's storage. §26.5: the cold
        history namespace (segments/index/ctxmem) counts toward the same
        external-storage authorization."""
        if state is None:
            state = self._state_view()
        return (DEFAULT_CREDIT_STORE.scoped_object_bytes(
            collect_credit_cids(state), self.checkpoints)
            + DEFAULT_HISTORY_STORE.history_object_bytes(self.checkpoints))

    def _reserve_action(self, transaction_id):
        """§4 pre-action reservation: dual path, working buffer, settlement,
        compaction and external store, checked before any allocation or organ
        call. An insufficient quota stops admission here; existing debt
        (pending effects, OPEN records, other reservations) is untouched.

        Amounts are canonical object bytes; the owned-stage RAM estimate uses
        real Python object sizes. The current growth-trial baseline is the
        second path; package B's dual native baseline extends these amounts.
        """
        state = self._state_view()
        dual = self._credit_anchor_bytes()
        if self.growth_trial is not None:
            dual += self._view_anchor_bytes(self.growth_trial["baseline"])
        elif self.cohort_baseline is not None:
            dual += self._view_anchor_bytes(self.cohort_baseline)
        settlement = (state["core"].byte_length
                      + len(canonical_bytes(self.core.capture_context())))
        compaction = state.byte_length + settlement
        contract = capacity_contract()
        if settlement > contract["pending_bytes"]:
            raise GateError("settlement reservation exceeds the restorable pending capacity")
        if compaction > contract["runtime_core_multiplier"] * self.core.config.encoding_capacity:
            raise GateError("compaction reservation exceeds the authorized encoding capacity")
        try:
            return DEFAULT_CREDIT_STORE.reserve(
                transaction_id, dual_path=dual, work_buffer=stage_bytes(dual),
                settlement=settlement, compaction=compaction,
                external_store=dual + contract["pending_bytes"],
                rebuild_h=self._credit_rebuild_h(),
                current_bytes=self._credit_object_bytes(state))
        except CreditCapacityError as exc:
            raise GateError(str(exc)) from exc

    def _record_owned_reservations(self):
        """Re-establish RAM reservation accounting for durable owned transactions.

        The debt itself is the persisted pending effect / growth trial;
        recording its reservation after restore never blocks the restore.
        """
        if self.growth_trial is not None:
            baseline_bytes = self._view_anchor_bytes(self.growth_trial["baseline"])
            DEFAULT_CREDIT_STORE.reservations.record("growth_trial", {
                "dual_path": baseline_bytes, "work_buffer": stage_bytes(baseline_bytes),
                "external_store": baseline_bytes})
        if self.pending_effect is not None:
            settlement = (len(canonical_bytes(self.pending_effect["staged"]))
                          + len(canonical_bytes(self.pending_effect["context"])))
            accepted = self.pending_effect.get("accepted")
            reserve = (accepted["reserve"] if isinstance(accepted, dict)
                       else f"action:{self.sequence + 1}")
            DEFAULT_CREDIT_STORE.reservations.record(reserve, {
                "settlement": settlement, "compaction": settlement})

    def _commit(self, *, core=None, budget=None, pending=None, halted=None, advance=True,
                risk=None, protected=None, attachment=None, cohort_stage=None):
        """Atomically journal a complete replacement before changing live state."""
        previous = self._state_view()
        candidate = self.core if core is None else core
        remaining = self.remaining_budget if budget is None else number(budget)
        sequence = self.sequence + int(advance)
        # Reuse the already materialized snapshot for unchanged top-level
        # fields.  The fields replaced below are newly owned values, so the
        # journal diff cannot observe an in-place mutation of ``previous``.
        state = dict(previous)
        state.update(core=previous["core"] if candidate is self.core else candidate._state_view(), remaining_budget=str(remaining),
                     pending_effect=pending, halted=halted, sequence=sequence)
        state.update(protected or {})
        growth_cache = cohort_stage
        # §6: the ONE persistent concurrent baseline survives cohort IDLE. A newly
        # learned view is local to this transaction and arrives only through
        # cohort_stage (active cohorts also carry it in growth_trial["baseline"]).
        # Nothing outside this commit can publish an abandoned staged Core.
        if state.get("growth_trial") is not None:
            cohort_baseline = state["growth_trial"]["baseline"]
        elif cohort_stage is not None:
            cohort_baseline = cohort_stage[0]
        elif state.get("cohort_baseline") is not None:
            cohort_baseline = state["cohort_baseline"]
        else:
            cohort_baseline = self.cohort_baseline
        pending_view = cohort_stage[0] if cohort_stage is not None else None
        if cohort_baseline is not None:
            # View-level refresh of the plain shared life facts (the same keys as
            # _copy_life). Channel binding needs the object-level _copy_life
            # (new channels get the baseline's own birth rows); every baseline
            # load (_concurrent_baseline/_growth_baseline) runs it before use.
            baseline = dict(cohort_baseline)
            current = state["core"]
            for key in ("events", "event_segments", "search_cursor",
                        "rewrite_count"):
                baseline[key] = current[key]
            if "growth_state" in current:
                baseline["growth_state"] = current["growth_state"]
            else:
                baseline.pop("growth_state", None)
            # The shared ledger carries the policy's UID, so the UID high-water
            # mark travels with it (as in _copy_life): never refunded, never behind.
            baseline["next_uid"] = max(baseline.get("next_uid", 0), current.get("next_uid", 0))
            baseline["config"] = {**baseline["config"], **{key: current["config"].get(
                key, capacity_contract()["core_default_bytes"]) for key in (
                    "max_nodes", "max_edges", "memory_capacity", "event_capacity", "encoding_capacity")}}
            cohort_baseline = baseline
            if growth_cache is not None and growth_cache[0] is not pending_view:
                growth_cache = None
        else:
            growth_cache = None
        if state.get("growth_trial") is not None:
            trial = dict(state["growth_trial"])
            trial["baseline"] = cohort_baseline
            state["growth_trial"] = trial
            # The active cohort already carries the baseline view; do not duplicate
            # it top-level (byte capacity). Restore derives it from the cohort.
            state.pop("cohort_baseline", None)
        else:
            state.pop("growth_trial", None)
            if cohort_baseline is not None:
                state["cohort_baseline"] = cohort_baseline
            else:
                state.pop("cohort_baseline", None)
        # Match _state_view: an empty cohort_contexts is absent, not a present {}.
        # Otherwise the committed head carries a key the next live view omits and
        # the single-writer diff sees a non-organ removal.
        if not state.get("cohort_contexts"):
            state.pop("cohort_contexts", None)
        if attachment is not None:
            port, spec, _ = attachment
            state.update(organ=port.state_dict(), capability=spec.state_dict())
        if state.get("future") is not None:
            future = dict(state["future"])
            future["journal"] = [*future["journal"], *self._causal_pending]
            state["future"] = future
            # Every old factor reads its own immutable event/causal prefix.
            # Growing the history does not change those inputs. Reuse only
            # the actual prefix bound at the preceding successful commit.
            if not _simulation.get():
                journal = future["journal"]
                prior = PriorSpec(**future["prior"])
                count = FutureQuantum(**future["quantum"]).models
                entries, _ = prior.prefix(count)
                history = candidate._history_view()
                new_values = _likelihood_values(
                    future, history, entries, count, self._likelihood_basis)
                future["likelihood"] = {
                    "count": count,
                    "upto": len(journal),
                    "values": [str(v) for v in new_values],
                    "history_length": len(history),
                }
                state["future"] = future
        else:
            state.pop("future", None)
        # A clearing authorization removes the key; the live state view never
        # carries `decision: null`, so the journal delta stays exact.
        if state.get("decision") is None:
            state.pop("decision", None)
        for key in ("think_segment", "clock_loss"):
            if state.get(key) is None:
                state.pop(key, None)
        if not 0 <= remaining <= number(state["initial_budget"]):
            raise GateError("resource debit exceeds the authorized budget")
        ledger = self.risk if risk is None else risk
        state["risk"] = ledger.state_dict()
        state = freeze_json(state)
        self._check_state_capacity(state)
        birth = BirthSpec(**state["birth"]) if protected and "birth" in protected else self.birth
        goal = GoalSpec(**state["goal"]) if protected and "goal" in protected else self.goal
        goal_epoch = self._goal_epoch(state.get("goal_epoch"), goal.digest, birth)
        contract = (FiniteContract(**thaw_json(state["contract"])) if state["contract"] else None
                    ) if protected and "contract" in protected else self.contract
        active_records = sum(
            self._is_open(record) for record in state["records"].values()
        )
        if active_records > candidate.config.event_capacity:
            raise GateError("actual-action record capacity exhausted; request authorized resources")
        roots = collect_credit_cids(state)
        if self.checkpoints:
            # Objects first: every credit anchor referenced by the new head or its
            # base is durable before the single-writer journal record commits.
            self._persist_credit_roots(roots | collect_credit_cids(previous))
            self._persist_history_roots(state)
            self.checkpoints.commit(state, previous, sequence,
                                    interval=self.checkpoint_every)
        # Complete-root mark&sweep after the linearization point: RAM is bounded
        # to the roots even without a durable store, so a long measured life never
        # accumulates orphan anchors; with a store, credit-namespace disk orphans
        # are reclaimed too. Best-effort: a failure keeps objects for the next
        # sweep and never breaks a committed transition.
        try:
            self.last_credit_gc = DEFAULT_CREDIT_STORE.mark_and_sweep(roots)
        except Exception as exc:
            self.last_credit_gc = {"gc_error": f"{type(exc).__name__}: {exc}"}
        # §11:79: the journaled view becomes the live Core's committed state, so
        # later reads/digests reuse it and only re-owned branches are refrozen.
        candidate._seal(state["core"])
        self.core, self.remaining_budget = candidate, remaining
        self.pending_effect, self.halted, self.sequence = state["pending_effect"], halted, sequence
        self.risk = ledger
        self.birth, self.goal, self.contract = birth, goal, contract
        self.initial_budget, self.goals = number(state["initial_budget"]), state["goals"]
        self._records, self._evaluations, self.grants = (
            state["records"], state["evaluations"], state["grants"])
        self._settled = state["settled"]
        self._rebuild_tail_index(self._settled["tail"])
        self.lesson_id = state.get("lesson_id")
        self.rewrite_episodes = state.get("rewrite_episodes", [])
        self.rewrite_due = state.get("rewrite_due")
        self.rewrite_status = state.get("rewrite_status")
        self.goal_epoch = goal_epoch
        self.future = state.get("future")
        self.decision = state.get("decision")
        self.think_segment = state.get("think_segment")
        self.clock_loss = state.get("clock_loss")
        self.rewrite_audit = state.get("rewrite_audit", [])
        self.growth_trial = state.get("growth_trial")
        self.cohort_baseline = (self.growth_trial["baseline"] if self.growth_trial is not None
                                else state.get("cohort_baseline"))
        self.cohort_contexts = state.get("cohort_contexts", {})
        # Owned-transaction reservations end with their transaction: the trial
        # reserve is held while a comparison is installed, the action reserve
        # until its pending effect settles (tick also releases in finally).
        if self.growth_trial is None:
            DEFAULT_CREDIT_STORE.release("growth_trial")
        if state["pending_effect"] is None:
            DEFAULT_CREDIT_STORE.release(f"action:{sequence}")
        # Rebind only after persistence succeeds. Checkout below always copies
        # current life onto this saved private learning state. The persistent
        # baseline cache survives cohort IDLE so the control keeps learning.
        self._growth_baseline_cache = (
            (self.cohort_baseline, growth_cache[1])
            if self.cohort_baseline is not None and growth_cache is not None else None)
        self._likelihood_basis = _bind_likelihood(self.future, candidate)
        if pending is None:
            self._prepared_core = None
        # Causal entries are staged until the complete replacement is safely
        # persisted.  Once this commit becomes the live state, those entries
        # are already part of the protected journal and must not be appended
        # again by the next commit in the same external call.
        self._causal_pending = []
        if attachment is not None:
            self.organ, self.spec, self.gate = attachment
        if protected and "organ" in protected:
            self.organ.load_state_dict(thaw_json(state["organ"]))

    @staticmethod
    def _record_obligation(record):
        """Pre-declared scoring obligation of an actual-action record (protocol §3).

        NONE/OPEN/SETTLED is fixed by the course's scoring contract at action
        time, not by whether feedback happens to be absent: a feedback goal opens
        an obligation, while any other authorized goal (targets/program/history/
        none) is self-scored and owes no teacher feedback. ``evaluation is None``
        therefore does NOT by itself mean OPEN. Pre-contract (v12) archives derive
        the obligation from the settled state and the bound feedback channel, so
        historical identity/targets acceptance is preserved, not retroactively voided.
        """
        explicit = record.get("obligation")
        if explicit is not None:
            return explicit
        if record.get("evaluation") is not None:
            return "SETTLED"
        return "OPEN" if record.get("goal_channel") is not None else "NONE"

    @classmethod
    def _is_open(cls, record):
        """True only for an unsettled obligation that owes authorized feedback."""
        return cls._record_obligation(record) == "OPEN"

    @staticmethod
    def _compact_evaluated_records(records):
        changed = False
        for record in records.values():
            context = record.get("context")
            if record.get("evaluation") is None:
                continue
            if context is not None:
                original = record.get("original_context", context)
                if "result" in record:
                    record["transition_digest"] = sha256_json({
                        "inputs": original["observations"], "actions": original["actions"],
                        "outputs": record["result"]})
                record["context_digest"] = sha256_json(original)
                record["context"] = None
                record.pop("original_context", None)
                changed = True
            if "result" in record:
                record.pop("result")
                changed = True
        return changed

    def _handoff_settled(self, records, evaluations, evaluation_id, selected, receipt):
        """Move just-settled records into the cold chain (§26.1), in the same
        transaction as the evaluation write. Drops the handed-off keys from the
        hot dicts and returns the new settled descriptor; a SETTLED record is
        never referenced by an open obligation, cohort_contexts or pending, so
        it is always eligible. The tail stays within event_capacity items and
        pending_bytes; exceeding either flushes the old tail to one segment."""
        settled = self._settled
        item = {"evaluation_id": evaluation_id, "evaluation": receipt,
                "records": {cid: records[cid] for cid in selected}}
        for cid in selected:
            del records[cid]
        evaluations.pop(evaluation_id, None)
        chain = {"head": settled["head"], "count": settled["count"],
                 "bytes": settled["bytes"], "segments": settled["segments"]}
        index, tail = settled["index"], settled["tail"]
        new_tail = [*tail, item]
        contract = capacity_contract()
        item_bytes = len(canonical_bytes(freeze_json(item)))
        tail_bytes = self._tail_bytes + item_bytes
        if len(new_tail) > self.core.config.event_capacity or tail_bytes > contract["pending_bytes"]:
            if tail:
                chain, index = self._flush_settled(tail, chain, index)
            new_tail = [item]
            self._tail_index = {}
            self._tail_bytes = item_bytes
        else:
            self._tail_bytes = tail_bytes
        self._index_tail_item(item)
        return {**chain, "index": index, "tail": new_tail}

    def _index_tail_item(self, item):
        for cid in item["records"]:
            self._tail_index["c:" + cid] = item
        self._tail_index["e:" + item["evaluation_id"]] = item
        lesson = item["evaluation"].get("lesson_id")
        if lesson is not None:
            self._tail_index["l:" + lesson] = item

    def _rebuild_tail_index(self, tail):
        self._tail_index = {}
        self._tail_bytes = 0
        for item in tail:
            self._index_tail_item(item)
            self._tail_bytes += len(canonical_bytes(freeze_json(item)))

    def _flush_settled(self, tail, chain, index):
        """Flush a bounded settled tail to one cold segment and extend the HAMT
        index. Objects are persisted later by _persist_history_roots, before the
        journal record names them (§26.1)."""
        chain = DEFAULT_HISTORY_STORE.append_settled(tail, chain)
        segment = DEFAULT_HISTORY_STORE.resolve(chain["head"])
        pairs = []
        for position, item in enumerate(segment["items"]):
            location = (chain["head"], position)
            for cid in item["records"]:
                pairs.append(("c:" + cid, location))
            pairs.append(("e:" + item["evaluation_id"], location))
            lesson = item["evaluation"].get("lesson_id")
            if lesson is not None:
                pairs.append(("l:" + lesson, location))
        index = Hamt(DEFAULT_HISTORY_STORE).put_many(index, pairs)
        return chain, index

    def _settled_organ_state(self, command_ids):
        """Retire the receipts whose actual results are now durable.

        The hot path knows exactly which command just settled. Passing the
        whole lifetime record table here would make every causal journal entry
        grow with the subject's age.
        """
        settle = getattr(self.organ, "settled_state", None)
        if settle is None:
            return self.organ.state_dict()
        command_ids = list(command_ids)
        return exchange(self, "settle", lambda: settle(command_ids),
                        command_ids=command_ids)

    @staticmethod
    def _retain_rewrite_audit(entries, entry):
        """Keep the first accepted rewrite and a bounded recent window."""
        entries = [*copy.deepcopy(entries), copy.deepcopy(entry)]
        if len(entries) > 16:
            entries = [entries[0], *entries[-15:]]
        return entries

    def _record_rewrite_audit(self, entry):
        """Bind an accepted rewrite to durable evidence before it commits.

        The state keeps a small reference with the operations. The complete
        certificate is written atomically as an artifact when a checkpoint
        directory exists; without one, a bounded inline certificate is used.
        """
        entry = copy.deepcopy(entry)
        payload = {key: entry[key] for key in (
            "sequence", "operations", "operations_digest", "certificate_digest",
            "cost", "migration_bytes", "goal_digest", "goal_epoch", "certificate")}
        if "source" in entry:
            payload["source"] = entry["source"]
        if self.checkpoints is not None:
            raw = canonical_bytes(freeze_json(payload))
            name = f"rewrite_{entry['sequence']:012d}_{entry['certificate_digest'][:16]}.json"
            try:
                entry["artifact"] = self.checkpoints.write_artifact(name, raw)
            except OSError as exc:
                raise GateError("accepted rewrite audit could not be persisted") from exc
            entry["certificate"] = None
        elif len(canonical_bytes(freeze_json(entry))) > 4 * 1024 * 1024:
            raise GateError("accepted rewrite needs a durable audit store")
        return self._retain_rewrite_audit(self.rewrite_audit, entry)

    def _restore_rewrite_audit(self, state):
        entries = copy.deepcopy(state.get("rewrite_audit", []))
        if not isinstance(entries, list) or len(entries) > 16:
            raise ValueError("invalid rewrite audit")
        legacy_fields = {"sequence", "operations", "operations_digest", "certificate_digest",
                         "cost", "migration_bytes", "goal_digest", "goal_epoch",
                         "certificate", "artifact"}
        new_fields = legacy_fields | {"source"}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid rewrite audit entry")
            entry_fields = set(entry)
            if entry_fields == legacy_fields:
                has_source = False
            elif entry_fields == new_fields:
                has_source = True
                if (not isinstance(entry["source"], str)
                        or entry["source"] not in PROPOSAL_SOURCES):
                    raise ValueError("invalid rewrite audit source")
            else:
                raise ValueError("invalid rewrite audit entry")
            nonnegative_int(entry["sequence"])
            if (not isinstance(entry["operations"], list)
                    or not isinstance(entry["operations_digest"], str)
                    or len(entry["operations_digest"]) != 64
                    or sha256_json(entry["operations"]) != entry["operations_digest"]
                    or not isinstance(entry["certificate_digest"], str)
                    or len(entry["certificate_digest"]) != 64
                    or number(entry["cost"]) < 0):
                raise ValueError("invalid rewrite audit binding")
            nonnegative_int(entry["migration_bytes"])
            if (not isinstance(entry["goal_digest"], str) or len(entry["goal_digest"]) != 64
                    or not isinstance(entry["goal_epoch"], dict)):
                raise ValueError("invalid rewrite audit goal binding")
            artifact = entry["artifact"]
            if artifact is not None:
                if (not isinstance(artifact, dict)
                        or set(artifact) != {"name", "sha256", "bytes"}
                        or not isinstance(artifact["name"], str)
                        or not isinstance(artifact["sha256"], str)
                        or len(artifact["sha256"]) != 64
                        or nonnegative_int(artifact["bytes"]) < 0
                        or self.checkpoints is None):
                    raise ValueError("invalid rewrite audit artifact reference")
                try:
                    payload = json.loads(self.checkpoints.read_artifact(
                        artifact["name"], artifact["sha256"]).decode("utf-8"))
                except (OSError, ValueError, UnicodeError, CheckpointError) as exc:
                    raise ValueError(f"invalid rewrite audit artifact: {exc}") from exc
                payload_fields = new_fields - {"artifact"} if has_source else legacy_fields - {"artifact"}
                if (not isinstance(payload, dict)
                        or set(payload) != payload_fields
                        or payload["operations"] != entry["operations"]
                        or payload["operations_digest"] != entry["operations_digest"]
                        or payload["certificate_digest"] != entry["certificate_digest"]
                        or sha256_json(payload["certificate"]) != entry["certificate_digest"]
                        or entry["certificate"] is not None):
                    raise ValueError("rewrite audit artifact does not match its state binding")
                if has_source and payload.get("source") != entry["source"]:
                    raise ValueError("rewrite audit artifact source does not match entry")
                cert = payload["certificate"]
            elif (not isinstance(entry["certificate"], dict)
                    or sha256_json(entry["certificate"]) != entry["certificate_digest"]):
                raise ValueError("invalid inline rewrite audit certificate")
            else:
                cert = entry["certificate"]
            # Verify source consistency with certificate when both carry the binding.
            # Use "proposal_source" in cert to distinguish "field absent" (legacy,
            # source unbound — accepted) from "field present with any value" (new
            # format — value must be a known source and must match entry["source"]).
            if not isinstance(cert, dict):
                raise ValueError("invalid rewrite audit certificate")
            if "proposal_source" in cert:
                cert_source = cert["proposal_source"]
                if not isinstance(cert_source, str) or cert_source not in PROPOSAL_SOURCES:
                    raise ValueError("invalid certificate proposal_source")
                if not has_source or entry["source"] != cert_source:
                    raise ValueError(
                        "rewrite audit source does not match certificate proposal_source")
        return entries

    def _verify_handoff_artifact(self, artifact, *, expected_request_id,
                                  expected_before_state_digest, expected_request_digest):
        """Verify a future handoff artifact is readable, intact, and bound to its prior event.

        Used in three places:
          1. After writing the artifact, before the authorize_future commit.
          2. When returning an ALREADY_AUTHORIZED receipt from a prior event scan.
          3. In restore_latest() when scanning prior events that carry handoff_artifact.

        Raises ValueError on any failure.
        Returns the parsed archive dict on success.
        """
        if artifact is None:
            raise ValueError(
                "prior event handoff_artifact is None; "
                "a durable artifact is required for course transitions with checkpoints")
        if not isinstance(artifact, dict):
            raise ValueError("prior event handoff_artifact reference is not a dict")
        for key in ("name", "sha256", "bytes"):
            if key not in artifact:
                raise ValueError(
                    f"prior event handoff_artifact reference missing {key!r}")
        if self.checkpoints is None:
            raise ValueError(
                "handoff artifact verification requires a checkpoint store")
        try:
            raw = self.checkpoints.read_artifact(artifact["name"], artifact["sha256"])
        except CheckpointError as exc:
            raise ValueError(
                f"handoff artifact missing or corrupt: {exc}") from exc
        if len(raw) != nonnegative_int(artifact["bytes"]):
            raise ValueError("handoff artifact byte count mismatch")
        try:
            archive = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(
                f"handoff artifact is not valid JSON: {exc}") from exc
        if not isinstance(archive, dict) or archive.get("schema") != 1:
            raise ValueError("handoff artifact has invalid schema")
        required = ("schema", "request_id", "request_digest", "authority",
                    "before_state_digest", "future", "goal", "goal_epoch",
                    "support", "rewrite_due", "rewrite_status")
        for field in required:
            if field not in archive:
                raise ValueError(f"handoff artifact missing required field {field!r}")
        future_archive = archive["future"]
        if not isinstance(future_archive, dict):
            raise ValueError("handoff artifact future is not a dict")
        for field in ("prior", "quantum", "authority", "anchor", "anchor_digest", "journal"):
            if field not in future_archive:
                raise ValueError(f"handoff artifact future missing field {field!r}")
        # Binding checks: event payload fields must match archive content.
        if archive["request_id"] != expected_request_id:
            raise ValueError(
                f"handoff artifact request_id mismatch: "
                f"event has {expected_request_id!r}, archive has {archive['request_id']!r}")
        if archive["before_state_digest"] != expected_before_state_digest:
            raise ValueError(
                f"handoff artifact before_state_digest mismatch")
        if archive["request_digest"] != expected_request_digest:
            raise ValueError("handoff artifact request_digest mismatch")
        return archive

    def authorize_future(self, prior, quantum, *, authority,
                         request_id=None, expected_state_digest=None,
                         goal=None, resource_grant=None):
        """Authorize a causal prior conditional on the entire present history.

        Atomic course-switch transaction: resource + goal + prior commit in one
        _commit. The complete authorization receipt is stored in the prior event
        so a retry returns the SAME original receipt without recomputing from
        the (possibly advanced) live state.

        _ready() is called AFTER the idempotency scan so a completed
        authorization can be retrieved even when the runtime later entered an
        unresolved-effect state.
        """
        self.birth.authorize(authority)

        # --- 1. Compute request digest ---
        request_digest = None
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id:
                raise GateError("authorize_future request_id must be a non-empty string")
            if not isinstance(expected_state_digest, str) or not expected_state_digest:
                raise GateError(
                    "authorize_future: expected_state_digest required with request_id")
            rg_summary = ({"grant_id": resource_grant["grant_id"],
                           "amount": resource_grant["amount"],
                           "capacities": resource_grant.get("capacities", {})}
                          if resource_grant is not None else None)
            request_digest = sha256_json({
                "request_id": request_id,
                "expected_state_digest": expected_state_digest,
                "goal_digest": goal.digest if goal is not None else None,
                "prior_digest": prior.digest,
                "quantum": quantum.state_dict(),
                "resource_grant": rg_summary,
                "authority": authority,
            })

        # --- 2. Idempotency scan: return the SAME original receipt ---
        if request_id is not None:
            for event in self.core.iter_history_reversed():
                if event.get("type") != "prior":
                    continue
                ev = event.get("payload") or {}
                if ev.get("request_id") != request_id:
                    continue
                if ev.get("request_digest") != request_digest:
                    raise GateError(
                        "authorize_future: request_id already recorded with "
                        "different content; cannot reuse the same request_id "
                        "for a different authorization")
                handoff_ref = ev.get("handoff_artifact")
                handoff_required = ev.get(
                    "handoff_required", ev.get("before_state_digest") is not None)
                if handoff_required:
                    if handoff_ref is None:
                        raise GateError(
                            "prior event requires a handoff artifact but has "
                            "none; the departing course evidence is missing")
                    if self.checkpoints is not None:
                        try:
                            self._verify_handoff_artifact(
                                handoff_ref,
                                expected_request_id=request_id,
                                expected_before_state_digest=ev.get(
                                    "before_state_digest"),
                                expected_request_digest=request_digest)
                        except ValueError as exc:
                            raise GateError(str(exc)) from exc
                # Return the original receipt stored in the event.  Do NOT
                # recompute goal/epoch/quantum from current live state — the
                # subject may have advanced into a later course.
                receipt = self._authorization_receipt_from_event(ev)
                return {"status": "ALREADY_AUTHORIZED", **receipt}

        # --- 3. _ready() AFTER the idempotency scan ---
        self._ready()

        # --- 4. Capability and start-state check ---
        if prior.capability != sha256_json(self.spec.state_dict()):
            raise GateError("causal prior belongs to another capability")
        if (request_id is not None
                and expected_state_digest != self.state_digest()):
            raise GateError(
                "authorize_future expected_state_digest does not match "
                "the live state")

        # --- 5. Pre-flight: settled state required ---
        if self.pending_effect is not None:
            raise GateError(
                "an unresolved external outcome must be settled before "
                "authorizing a new future")
        _ungraded = sum(1 for rec in self._records.values() if self._is_open(rec))
        if _ungraded:
            raise GateError(
                "outstanding actual actions must be graded before "
                "authorizing a new future")
        if self._causal_pending:
            raise GateError(
                "uncommitted causal entries must be flushed before "
                "authorizing a new future")

        # --- 6. Existing future: require checkpoint store for handoff ---
        handoff_artifact = None
        handoff_required = False
        before_digest = self.state_digest()
        if self.future is not None:
            from .future import posterior_bounds as _pb
            _support = _pb(self)
            if _support["status"] == "MODEL_CLASS_FALSIFIED":
                raise GateError(
                    "the existing causal prior is falsified; call "
                    "close_failed_future before authorizing a new prior")
            handoff_required = True
            if self.checkpoints is None:
                raise GateError(
                    "course handoff requires a checkpoint store; attach "
                    "a checkpoint_dir when a live future exists")
            _archive = {
                "schema": 1,
                "request_id": request_id,
                "request_digest": request_digest,
                "authority": authority,
                "before_state_digest": before_digest,
                "future": copy.deepcopy(self.future),
                "goal": self.goal.state_dict(),
                "goal_epoch": copy.deepcopy(self.goal_epoch),
                "support": _support,
                "rewrite_due": copy.deepcopy(self.rewrite_due),
                "rewrite_status": copy.deepcopy(self.rewrite_status),
            }
            _archive_bytes = canonical_bytes(_archive)
            _archive_digest = sha256_json(_archive)
            _artifact_name = f"future_handoff_{_archive_digest}"
            try:
                _rec = self.checkpoints.write_artifact(_artifact_name, _archive_bytes)
            except (OSError, ValueError) as exc:
                raise GateError(
                    f"authorize_future handoff artifact write failed: {exc}") from exc
            handoff_artifact = {
                "name": _rec["name"], "sha256": _rec["sha256"], "bytes": _rec["bytes"]}
            try:
                self._verify_handoff_artifact(
                    handoff_artifact,
                    expected_request_id=request_id,
                    expected_before_state_digest=before_digest,
                    expected_request_digest=request_digest)
            except ValueError as exc:
                raise GateError(str(exc)) from exc

        # --- 7. Build staged core: resources -> goal -> prior ---
        staged = self.core.clone()
        protected = {"decision": None, "rewrite_due": None, "rewrite_status": None}
        new_budget = self.remaining_budget
        new_initial_budget = self.initial_budget
        new_birth = self.birth
        new_grants = dict(self.grants)

        if resource_grant is not None:
            grant_id = resource_grant["grant_id"]
            raw_amount = resource_grant["amount"]
            amount = number(raw_amount)
            capacities = resource_grant.get("capacities", {})
            if (not isinstance(grant_id, str) or not grant_id or len(grant_id) > 256):
                raise GateError("invalid resource grant identity")
            if amount < 0:
                raise GateError("negative resource supply")
            rg_receipt = {"amount": str(amount), "capacities": dict(capacities),
                          "authority": authority}
            if grant_id in self.grants:
                if self.grants[grant_id] != rg_receipt:
                    raise GateError("resource grant identity conflict")
            else:
                _allowed = {"max_nodes", "max_edges", "memory_capacity",
                            "event_capacity", "encoding_capacity"}
                if set(capacities) - _allowed:
                    raise GateError(
                        "resource grant cannot change computation or "
                        "authorization semantics")
                for cap_name, cap_val in capacities.items():
                    if number(cap_val) < getattr(staged.config, cap_name):
                        raise GateError(
                            "resource supply cannot lower the live capacity")
                    _max = (capacity_contract()["core_max_bytes"] if cap_name == "encoding_capacity" else 1_000_000)
                    if cap_val > _max:
                        raise GateError(
                            "resource capacity exceeds this executor's "
                            "finite address space")
                staged.config = replace(staged.config, **capacities)
                resources = {**new_birth.resources, **capacities,
                             "budget": str(new_initial_budget + amount)}
                new_birth = replace(new_birth, resources=resources)
                new_grants[grant_id] = rg_receipt
                new_budget = new_budget + amount
                new_initial_budget = new_initial_budget + amount
                self._event(staged, "resources", {"grant_id": grant_id, **rg_receipt},
                            authority)
                protected["birth"] = new_birth.state_dict()
                protected["grants"] = new_grants
                protected["initial_budget"] = str(new_initial_budget)

        new_goal_digest = self.goal.digest
        new_goal_epoch = self.goal_epoch
        if goal is not None:
            epoch = self._apply_goal_to_staged(staged, goal, authority)
            protected["goal"] = goal.state_dict()
            protected["goal_epoch"] = epoch
            protected["goals"] = dict(goal.targets)
            protected["contract"] = None
            protected["rewrite_episodes"] = []
            new_goal_digest = goal.digest
            new_goal_epoch = epoch

        # Anchor: after resource + goal events, before prior event.
        history_before = staged.all_events()
        anchor_len = len(history_before)
        anchor_digest = sha256_json(history_before)
        quantum_digest = sha256_json(quantum.state_dict())
        future_dict = {
            "prior": prior.state_dict(), "quantum": quantum.state_dict(),
            "authority": authority, "anchor": anchor_len,
            "anchor_digest": anchor_digest, "journal": [],
        }

        # Store the COMPLETE receipt in the prior event so retries can return it
        # without recomputing from possibly-advanced live state.
        prior_payload = {
            "authorization_schema": 1,
            "request_id": request_id,
            "request_digest": request_digest,
            "authority": authority,
            "before_state_digest": before_digest,
            "prior_digest": prior.digest,
            "anchor": anchor_len,
            "anchor_digest": anchor_digest,
            "goal_digest": new_goal_digest,
            "goal_epoch": copy.deepcopy(new_goal_epoch),
            "quantum_digest": quantum_digest,
            "handoff_required": handoff_required,
        }
        if handoff_artifact is not None:
            prior_payload["handoff_artifact"] = handoff_artifact
        self._event(staged, "prior", prior_payload, authority)
        protected["future"] = future_dict

        self._commit(core=staged, budget=new_budget, protected=protected)
        receipt = {
            "request_id": request_id,
            "request_digest": request_digest,
            "authority": authority,
            "before_state_digest": before_digest,
            "prior_digest": prior.digest,
            "anchor": anchor_len,
            "anchor_digest": anchor_digest,
            "goal_digest": new_goal_digest,
            "goal_epoch": copy.deepcopy(new_goal_epoch),
            "quantum_digest": quantum_digest,
            "handoff_required": handoff_required,
            "handoff_artifact": handoff_artifact,
        }
        return {"status": "AUTHORIZED", **receipt}

    def _authorization_receipt_from_event(self, ev):
        """Return the original authorization receipt stored in a prior event.

        Used by the idempotency-replay path so a retry returns the same receipt
        that was persisted at authorization time.  Fields absent in old-format
        events (pre-authorization_schema) are returned as None — callers that
        need them must treat None as a missing receipt.
        """
        return {
            "request_id": ev.get("request_id"),
            "request_digest": ev.get("request_digest"),
            "authority": ev.get("authority"),
            "before_state_digest": ev.get("before_state_digest"),
            "prior_digest": ev.get("prior_digest"),
            "anchor": ev.get("anchor"),
            "anchor_digest": ev.get("anchor_digest"),
            "goal_digest": ev.get("goal_digest"),
            "goal_epoch": copy.deepcopy(ev.get("goal_epoch")),
            "quantum_digest": ev.get("quantum_digest"),
            "handoff_required": ev.get(
                "handoff_required", ev.get("before_state_digest") is not None),
            "handoff_artifact": ev.get("handoff_artifact"),
        }


    def close_failed_future(self, *, expected_state_digest, reason, authority):
        """Close a falsified causal course contract and archive its evidence.

        This is an explicitly authorized maintenance operation, not a modeled
        teaching call.  It is recorded as a ``future.closed`` life event rather
        than a schedule intervention; it does not carry ``@causal_entry``.  The
        falsified prior, its full journal, and the resulting zero support are
        written to a content-addressed artifact before the live state drops
        the contract, so the failure remains a recoverable record rather than
        a deleted log.

        The same request (same ``expected_state_digest``, ``reason`` and
        ``authority``) is idempotent: a second call returns the original
        result without re-writing the archive or modifying live state.
        A conflicting request (same digest, different reason or authority)
        raises GateError without modifying anything.
        """
        # 1. Authority and parameter checks first.  _ready() is deferred to
        #    step 3 so that querying a completed close succeeds even when the
        #    runtime has subsequently entered an unresolved-effect state.
        self.birth.authorize(authority)
        if not isinstance(reason, str) or not reason:
            raise GateError("close_failed_future requires a non-empty reason")

        # 2. Scan the full event history for an existing close of this state
        #    digest before checking live state.  No early exit on ``prior``
        #    events: a close may precede a later authorization.
        for event in self.core.iter_history_reversed():
            if event.get("type") != "future.closed":
                continue
            closed = event.get("payload", {})
            if closed.get("before_state_digest") != expected_state_digest:
                continue
            # Found a prior close of this exact state.
            if closed.get("reason") != reason:
                raise GateError(
                    "close_failed_future reason conflicts with an existing close record")
            # ``authority`` was added to the payload in a later schema version;
            # skip the check when absent (backward compatible with old events).
            stored_authority = closed.get("authority")
            if stored_authority is not None and stored_authority != authority:
                raise GateError(
                    "close_failed_future authority conflicts with an existing close record")
            try:
                self._verify_close_artifact(
                    closed.get("artifact"),
                    expected={
                        "before_state_digest": expected_state_digest,
                        "reason": reason,
                        "support": closed.get("support"),
                    })
            except ValueError as exc:
                raise GateError(str(exc)) from exc
            return {"status": "ALREADY_CLOSED",
                    "artifact": closed.get("artifact"),
                    "support": closed.get("support")}

        # 3. Verify the runtime is in a state that allows a new close.
        self._ready()
        if self.future is None:
            raise GateError("no authorized causal prior to close")
        if self.pending_effect is not None:
            raise GateError("an unresolved external outcome must be settled before closing")
        if self._causal_pending:
            raise GateError("uncommitted causal entries must be flushed before closing")
        if self.core.pending:
            raise GateError("an unsettled core prediction must be settled before closing")
        ungraded = sum(1 for record in self._records.values() if self._is_open(record))
        if ungraded:
            raise GateError("outstanding actual actions must be graded before closing")
        if expected_state_digest != self.state_digest():
            raise GateError("close_failed_future expected_state_digest does not match the live state")
        from .future import posterior_bounds
        support = posterior_bounds(self)
        if support["status"] != "MODEL_CLASS_FALSIFIED":
            raise GateError("close_failed_future only closes a falsified causal prior")

        # 4. A persistent store is mandatory: the archive must survive a
        #    process restart and be verifiable on the next restore.
        if not self.checkpoints:
            raise GateError(
                "close_failed_future requires a persistent checkpoint store")

        # 5. Build the archive and persist it atomically before any state
        #    change.  ``write_artifact`` is idempotent for the same content,
        #    so a retry after a crash that happened after the write but before
        #    the commit will reuse the existing artifact.
        archive = {
            "schema": 1, "reason": reason,
            "before_state_digest": expected_state_digest,
            "future": copy.deepcopy(self.future),
            "goal": self.goal.state_dict(),
            "goal_epoch": copy.deepcopy(self.goal_epoch),
            "support": support,
            "rewrite_due": copy.deepcopy(self.rewrite_due),
            "rewrite_status": copy.deepcopy(self.rewrite_status),
        }
        payload = canonical_bytes(archive)
        digest = sha256_json(archive)
        artifact_name = f"closed_future_{digest}"
        try:
            record = self.checkpoints.write_artifact(artifact_name, payload)
        except (OSError, ValueError) as exc:
            raise GateError(
                f"close_failed_future artifact write failed: {exc}") from exc
        artifact_reference = {"name": record["name"], "sha256": record["sha256"],
                              "bytes": record["bytes"]}
        # Read back and verify (including binding field comparison) before commit.
        try:
            self._verify_close_artifact(
                artifact_reference,
                expected={
                    "before_state_digest": expected_state_digest,
                    "reason": reason,
                    "support": support,
                })
        except ValueError as exc:
            raise GateError(str(exc)) from exc

        # 6. Atomically append the event and clear the live contract.
        staged = self.core.clone()
        self._event(staged, "future.closed", {
            "reason": reason,
            "authority": authority,
            "before_state_digest": expected_state_digest,
            "support": support,
            "artifact": artifact_reference,
        }, authority)
        self._commit(core=staged, protected={"future": None, "decision": None,
                                             "rewrite_due": None, "rewrite_status": None})
        return {"status": "CLOSED", "artifact": artifact_reference, "support": support}

    def _verify_close_artifact(self, artifact, *, expected):
        """Verify a future.closed artifact is readable, intact, and bound to the event.

        ``artifact`` must not be None; a missing reference is always an error.
        ``expected`` is a dict with the event payload fields the archive must
        match: ``before_state_digest``, ``reason``, ``support``.

        Returns the parsed archive dict on success.  Raises ValueError on any
        failure so that callers in close_failed_future and restore_latest can
        convert to the appropriate exception type for their context.

        The archive must contain the complete evidence of the closed course:
        the prior, its journal, the goal and goal_epoch, the support, and the
        rewrite_due/rewrite_status at close time.  A structurally valid archive
        that is missing the ``future`` field would pass the binding-field check
        but lose the actual falsified prior evidence, so every required field
        is checked explicitly here.
        """
        if artifact is None:
            raise ValueError(
                "future.closed event has no artifact reference; "
                "a durable artifact is required for every close")
        if not isinstance(artifact, dict):
            raise ValueError("future.closed artifact reference is not a dict")
        for key in ("name", "sha256", "bytes"):
            if key not in artifact:
                raise ValueError(f"future.closed artifact reference missing {key!r}")
        if self.checkpoints is None:
            raise ValueError(
                "future.closed artifact verification requires a checkpoint store")
        try:
            raw = self.checkpoints.read_artifact(artifact["name"], artifact["sha256"])
        except CheckpointError as exc:
            raise ValueError(
                f"future.closed artifact missing or corrupt: {exc}") from exc
        if len(raw) != nonnegative_int(artifact["bytes"]):
            raise ValueError("future.closed artifact byte count mismatch")
        try:
            archive = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(
                f"future.closed artifact is not valid JSON: {exc}") from exc
        if not isinstance(archive, dict) or archive.get("schema") != 1:
            raise ValueError("future.closed artifact has invalid schema")
        # Nine required fields written by close_failed_future's archive dict.
        required = ("schema", "reason", "before_state_digest", "future", "goal",
                    "goal_epoch", "support", "rewrite_due", "rewrite_status")
        for field in required:
            if field not in archive:
                raise ValueError(
                    f"future.closed artifact missing required field {field!r}")
        # The closed course evidence: prior, quantum, authority, anchor,
        # anchor_digest, journal must all be present inside ``future``.
        future_archive = archive["future"]
        if not isinstance(future_archive, dict):
            raise ValueError("future.closed artifact future is not a dict")
        for field in ("prior", "quantum", "authority", "anchor", "anchor_digest",
                      "journal"):
            if field not in future_archive:
                raise ValueError(
                    f"future.closed artifact future missing field {field!r}")
        if not isinstance(future_archive["journal"], list):
            raise ValueError("future.closed artifact journal is not a list")
        # Binding fields must match the event that references this artifact.
        for field in ("before_state_digest", "reason", "support"):
            ev_val = expected.get(field)
            ar_val = archive.get(field)
            if ev_val != ar_val:
                raise ValueError(
                    f"future.closed artifact field {field!r} mismatch: "
                    f"event has {ev_val!r}, archive has {ar_val!r}")
        return archive

    def learn_prior_from_experience(self, quantum: FutureQuantum, *,
                                     max_hypotheses=16, authority="owner"):
        """Generate causal prior from the Core's actual experience and authorize it.

        Extracts observation/action/feedback triplets from the Core's event history,
        generates a finite hypothesis set via experience.causal_hypotheses_from_history,
        and commits the resulting prior. This replaces hand-written world models with
        hypotheses the Core forms from its own life.

        Arguments:
            quantum: FutureQuantum contract for the decision proof
            max_hypotheses: maximum world models to generate (default 16)
            authority: authorization level (default "owner")

        Returns:
            {"status": "AUTHORIZED", "prior_digest": ..., "models_count": ...}
        """
        self._ready()
        self.birth.authorize(authority)

        # Extract (obs, act, feedback) triplets from Core's event history
        from . import experience as exp_module

        observations, actions, feedbacks = [], [], []
        history = self.core.all_events()

        # Index the lifetime stream once. Evaluations retain their exact ordered
        # command range, including delayed and multi-command lessons; distance
        # in the event stream has no causal meaning.
        transitions, observed = {}, None
        for event in history:
            payload = event.get("payload", {})
            if event.get("source") == self.spec.organ_id and event["type"] != "action.result":
                raw = payload.get("value", payload)
                if isinstance(raw, dict) and set(raw) == set(self.spec.observation_channels):
                    observed = copy.deepcopy(raw)
                elif event["type"] in ("observation", "clock"):
                    data = canonical_bytes(raw)
                    observed = {key: (data[i % len(data)] / 127.5 - 1.0) if data else 0.0
                                for i, key in enumerate(self.spec.observation_channels)}
            if event["type"] == "action.result" and payload.get("command_id") is not None:
                inputs = payload.get("observations", observed)
                if inputs is not None:
                    transitions[payload["command_id"]] = (copy.deepcopy(inputs),
                                                          copy.deepcopy(payload["actions"]))
        for evaluation in self.evaluations.values():
            for identity in self._saved_command_ids(evaluation):
                transition = transitions.get(identity)
                if transition is not None:
                    obs, act = transition
                    observations.append(obs)
                    actions.append(act)
                    feedbacks.append(float(number(evaluation["value"])))

        if len(observations) < 1:
            raise GateError("no experience triplets found in history")

        # Generate hypotheses from experience
        capability = sha256_json(self.spec.state_dict())
        result = exp_module.causal_hypotheses_from_history(
            observations, actions, feedbacks,
            capability=capability,
            max_hypotheses=max_hypotheses,
            model_programs=self.core.causal_model_programs(),
        )

        # Construct PriorSpec and authorize it
        prior = PriorSpec(**result)
        self.authorize_future(prior, quantum, authority=authority)

        return {
            "status": "AUTHORIZED",
            "prior_digest": prior.digest,
            "models_count": len(prior.models),
            "triplets_used": len(observations)
        }

    def begin_experience_episode(self, *, label=None, authority="owner"):
        """Mark a generic trial/episode boundary for experience conditioning.

        The boundary is a life event, not an external teaching call; it lets
        the same Core distinguish "no previous evidence in this episode" from
        evidence from an earlier trial without a task-specific lesson rule.
        """
        self._ready()
        self.birth.authorize(authority)
        staged = self.core.clone()
        self._event(staged, "experience.episode", {"label": label}, authority)
        self._commit(core=staged)
        return {"status": "OPEN", "sequence": self.sequence}

    def authorize_decision(self, decision, *, authority="owner"):
        """Persist one owner authorization for per-step certified action choice.

        The authorization is bound to the current GoalEpoch, capability and
        causal prior. It is not an external teaching interaction, so it is
        recorded as a life event rather than a school schedule.
        """
        self._ready()
        self.birth.authorize(authority)
        if not isinstance(decision, DecisionSpec):
            raise GateError("decision authorization requires a finite decision specification")
        try:
            checked = check_decision_state(decision.state_dict(), self.core, self.spec,
                                           self.birth, self.goal, self.goal_epoch, self.future)
        except ProofError as exc:
            raise GateError(str(exc)) from exc
        unit = number(self.core.config.tick_cost) / self.core.config.machine_fuel
        ceiling = number(decision.work) * unit
        action_cost = (number(self.core.config.tick_cost)
                       + len(self.core.action_channels) * number(self.core.config.action_cost))
        if ceiling + action_cost > self.remaining_budget:
            raise GateError("authorized decision work exceeds the remaining resource budget")
        digest = sha256_json(checked)
        candidates = checked["candidates"]
        staged = self.core.clone()
        self._event(staged, "decision", {
            "decision_digest": digest, "goal_epoch": checked["goal_epoch"],
            "prior_digest": checked["prior_digest"], "quantum": checked["quantum"],
            "epsilon": checked["epsilon"], "work": checked["work"],
            "candidates": (None if candidates is None else len(candidates)),
            "candidates_digest": (None if candidates is None else sha256_json(candidates)),
        }, authority)
        self._commit(core=staged, protected={"decision": checked})
        return {"status": "AUTHORIZED", "decision_digest": digest, "work": checked["work"]}

    def _wait_decision(self, decision, debit, summary):
        """Record an unproven decision attempt without issuing an external action.

        This is not a modeled teacher request: it is the subject's internal
        no-action opportunity. The certificate attempt's work is debited and
        the removed work is persisted; no success is fabricated.
        """
        self._ready()
        receipt = (_decision_summary(summary) if isinstance(summary, dict)
                   and summary.get("bounds") is not None else copy.deepcopy(summary))
        fuel = self.core.config.machine_fuel
        comparison_cost = self.growth_comparison_cost()
        clock_cost = 2 * (number(self.core.config.tick_cost) + comparison_cost)
        total = number(debit) + clock_cost
        if total > self.remaining_budget:
            raise GateError("insufficient budget to record an unproven decision")
        staged = self.core.clone()
        staged, _, _, protected, _, cohort_stage = self._advance_clock(
            staged, {"waiting": True, "decision": receipt}, fuel=fuel, inputs=None,
            cost=total, comparison_cost=comparison_cost, protected={"decision": decision})
        self._commit(core=staged, budget=self.remaining_budget - total,
                     protected=protected, cohort_stage=cohort_stage)
        return {"status": "WAITING", "step": staged.step_index, "decision": receipt}

    @causal_entry
    def wait(self):
        """A clock opportunity without issuing a physical command."""
        self._ready(in_flight=True)
        fuel = self.core.config.machine_fuel
        comparison_cost = self.growth_comparison_cost()
        cost = 2 * (number(self.core.config.tick_cost) + comparison_cost)
        if cost > self._spendable_budget():
            raise GateError("insufficient waiting budget")
        staged = self.core.clone()
        staged, _, _, protected, _, cohort_stage = self._advance_clock(
            staged, {"waiting": True}, fuel=fuel, inputs=None,
            cost=cost, comparison_cost=comparison_cost)
        self._commit(core=staged, budget=self.remaining_budget - cost, pending=self.pending_effect,
                     protected=protected, cohort_stage=cohort_stage)
        return {"status": "WAITING", "step": staged.step_index}

    @staticmethod
    def _validate_lesson_id(lesson_id):
        if not isinstance(lesson_id, str) or not lesson_id or len(lesson_id) > 256:
            raise GateError("invalid lesson identity")
        return lesson_id

    @staticmethod
    def _saved_command_ids(evaluation):
        if not isinstance(evaluation, dict):
            raise ValueError("invalid saved evaluation")
        command_ids = evaluation.get("command_ids")
        if command_ids is None:
            command_id = evaluation.get("command_id")
            command_ids = [command_id] if command_id is not None else []
        if (not isinstance(command_ids, list) or not command_ids
                or any(not isinstance(command_id, str) or not command_id for command_id in command_ids)
                or len(set(command_ids)) != len(command_ids)):
            raise ValueError("invalid saved evaluation command range")
        return list(command_ids)

    @classmethod
    def _same_evaluation(cls, left, right):
        left_ids, right_ids = cls._saved_command_ids(left), cls._saved_command_ids(right)
        if left_ids != right_ids or left.get("value") != right.get("value") \
                or left.get("authority") != right.get("authority") \
                or left.get("targets") != right.get("targets") \
                or left.get("comparison_value") != right.get("comparison_value"):
            return False
        for key in ("lesson_id", "goal_digest"):
            if key in left and key in right and left[key] != right[key]:
                return False
        if ("command_ids_digest" in left and "command_ids_digest" in right
                and left["command_ids_digest"] != right["command_ids_digest"]):
            return False
        return True

    def _lesson_selection(self, lesson_id):
        lesson_id = self._validate_lesson_id(lesson_id)
        if self.lesson_id == lesson_id:
            if not self._lesson_is_contiguous(lesson_id):
                raise GateError("lesson identity already refers to multiple segments")
            if self._lesson_has_evaluation(lesson_id):
                raise GateError("an evaluated lesson cannot receive more actions")
            return lesson_id
        if any(record.get("lesson_id") == lesson_id for record in self.records.values()):
            raise GateError("lesson identity has already been used")
        pending = max(0, len(getattr(self.organ, "queue", []))
                      - int(getattr(self.organ, "cursor", 0)))
        if (pending and self.lesson_id is not None
                and not self._lesson_has_evaluation(self.lesson_id)
                and self._lesson_is_contiguous(self.lesson_id)):
            raise GateError("cannot switch lesson while input bytes remain")
        return lesson_id

    @causal_entry
    def begin_lesson(self, lesson_id):
        """Select the persistent teaching segment for subsequent real actions."""
        self._ready()
        lesson_id = self._lesson_selection(lesson_id)
        self._commit(advance=False, protected={"lesson_id": lesson_id})
        return lesson_id

    @causal_entry
    def receive(self, *, payload, lesson_id=None, authority):
        """Atomically admit external input and its lesson through one port."""
        self._ready(in_flight=True)
        comparison_cost = self.growth_comparison_cost()
        if self._spendable_budget() < comparison_cost:
            raise GateError("insufficient experience comparison budget")
        self.birth.authorize(authority)
        selected = self.lesson_id if lesson_id is None else self._lesson_selection(lesson_id)
        preview = getattr(self.organ, "input_state", None)
        if preview is None:
            raise GateError("attached port has no passive inbox")
        state = exchange(self, "receive", lambda: preview(payload), payload=payload)
        staged = self.core.clone()
        from .experience import raw_data_symbols
        symbols = raw_data_symbols(payload)
        received = len(symbols) if symbols is not None else 0
        budget = staged.experience_budget_bytes()
        trial_failure = None
        rollback_records = self._records
        cohort_stage = None
        try:
            results = staged.experience_observe_data(payload, source=self.spec.organ_id,
                                                     budget_bytes=budget)
            failed = next((entry for entry in results
                           if entry.get("status") == "EXPERIENCE_PROGRAM_FAILED"), None)
            if failed is not None and self.growth_trial is not None:
                raise ValueError("experience input program failed: " + str(failed))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            if self.growth_trial is None:
                raise
            trial = thaw_json(self.growth_trial)
            trial["cost"] = str(number(trial["cost"]) + comparison_cost)
            staged, rollback_records, trial_failure = self._finish_growth_trial(
                staged, trial, self._records,
                failure={"type": type(exc).__name__, "message": str(exc)})
            budget = staged.experience_budget_bytes()
            results = staged.experience_observe_data(payload, source=self.spec.organ_id,
                                                     budget_bytes=budget)
        learned = sum(1 for entry in results
                      if entry.get("status", "OBSERVED") == "OBSERVED")
        attempted = len(results)
        # Symbols received but not incorporated into the experience model. They
        # are not lost: the admitted bytes stay in the organ inbox and in this
        # event payload. They are simply not learned yet, and the report says so
        # instead of claiming the whole input was processed.
        deferred = max(0, received - learned)
        failures = [entry for entry in results if entry.get("status", "OBSERVED") != "OBSERVED"]
        learn_status = ("ACCEPTED" if deferred == 0 else
                        "PARTIAL_" + failures[0]["status"] if failures else "PARTIAL_UNLEARNED")
        input_receipt = {"lesson_id": selected, "payload": payload,
                         "received_symbols": received,
                         "attempted_symbols": attempted,
                         "learned_symbols": learned,
                         "deferred_symbols": deferred,
                         "learner_budget_bytes": budget,
                         "learn_status": learn_status}
        if failures:
            input_receipt["learning_failure"] = {
                key: failures[0][key] for key in ("status", "reason") if key in failures[0]}
        self._event(staged, "input.accepted", input_receipt, authority)
        protected = {"organ": state, "lesson_id": selected}
        if trial_failure is not None:
            if self.cohort_baseline is not None:
                # The rejected candidate has already resumed on the persistent
                # baseline, which just learned this real input as the live Core.
                _, cohort_stage = self._save_growth_baseline(None, staged, staged)
                protected["cohort_contexts"] = {
                    identity: copy.deepcopy(record["context"])
                    for identity, record in rollback_records.items()
                    if record["evaluation"] is None}
            protected.update(growth_trial=None, records=rollback_records,
                             rewrite_status=trial_failure)
        elif self.cohort_baseline is not None:
            if self.growth_trial is not None:
                trial, baseline = self._growth_baseline()
            else:
                trial, baseline = None, self._concurrent_baseline()
            baseline.experience_observe_data(payload, source=self.spec.organ_id,
                                             budget_bytes=baseline.experience_budget_bytes())
            if trial is not None:
                trial["cost"] = str(number(trial["cost"]) + comparison_cost)
            trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
            if trial is not None:
                protected["growth_trial"] = trial
        self._commit(core=staged, budget=self.remaining_budget - comparison_cost,
                     pending=self.pending_effect, protected=protected, cohort_stage=cohort_stage)
        return {"status": learn_status, "lesson_id": selected,
                "received_symbols": received,
                "attempted_symbols": attempted,
                "learned_symbols": learned,
                "deferred_symbols": deferred,
                "learning_results": results, "trial_failure": trial_failure}

    def _lesson_has_evaluation(self, lesson_id):
        return lesson_id is not None and any(
            record.get("lesson_id") == lesson_id and record.get("evaluation") is not None
            for record in self.records.values())

    def _lesson_is_contiguous(self, lesson_id):
        if lesson_id is None:
            return True
        try:
            self.lesson_command_ids(lesson_id)
            return True
        except GateError:
            return False

    def lesson_command_ids(self, lesson_id=None):
        current_segment = lesson_id is None
        lesson_id = self.lesson_id if lesson_id is None else self._validate_lesson_id(lesson_id)
        if lesson_id is None:
            return []
        indexed = list(enumerate(self.records.items()))
        indexed.sort(key=lambda item: (item[1][1].get("step", item[0]), item[0]))
        selected = [(position, command_id) for position, (_, (command_id, record))
                    in enumerate(indexed) if record.get("lesson_id") == lesson_id]
        positions = [position for position, _ in selected]
        if positions and positions != list(range(positions[0], positions[-1] + 1)):
            if not current_segment:
                raise GateError("lesson actions do not form one continuous segment")
            last_run = 0
            for index in range(1, len(positions)):
                if positions[index] != positions[index - 1] + 1:
                    last_run = index
            selected = selected[last_run:]
        return [command_id for _, command_id in selected]

    def authorize_epoch(self, allocation):
        self._ready()
        ledger = copy.deepcopy(self.risk)
        ledger.allocate(str(allocation))
        self._commit(risk=ledger)

    def set_goals(self, goals, *, authority="owner"):
        parsed = self.core.validate_goals(goals)
        self.set_goal(GoalSpec("targets", parsed, referent="Authorized numerical target")
                      if parsed else GoalSpec(), authority=authority)

    def _apply_goal_to_staged(self, staged, goal, authority):
        """Stage a goal event on a cloned core and return the new epoch.

        Shared by set_goal (its own commit) and authorize_future (one atomic
        commit covering resources + goal + prior).  Only mutates ``staged``;
        the caller is responsible for the protected dict and the single commit.
        """
        if goal.kind == "targets" and set(goal.targets) - set(self.spec.observation_channels):
            raise GateError("authorized target refers to an unavailable sensor channel")
        if goal.kind == "feedback":
            for channel in goal.result_channels:
                staged.add_result_channel(channel)
        epoch = {"number": self.goal_epoch["number"] + 1, "authority": authority,
                 "goal_digest": goal.digest}
        self._event(staged, "goal", {**epoch, "referent": goal.referent,
                                     "role": goal.role,
                                     "history": goal.history is not None}, authority)
        return epoch

    @causal_entry
    def set_goal(self, goal: GoalSpec, *, authority):
        self._ready()
        self.birth.authorize(authority)
        staged = self.core.clone()
        epoch = self._apply_goal_to_staged(staged, goal, authority)
        self._commit(core=staged, protected={"goal": goal.state_dict(),
                                             "goal_epoch": epoch,
                                             "goals": dict(goal.targets), "contract": None,
                                             "decision": None,
                                             "rewrite_episodes": [], "rewrite_due": None,
                                             "rewrite_status": None})

    def authorize_contract(self, contract: FiniteContract, *, authority="owner"):
        self._ready()
        self.birth.authorize(authority)
        goal = GoalSpec(**contract.goal)
        staged = self.core.clone()
        if goal.kind == "feedback":
            for channel in goal.result_channels:
                staged.add_result_channel(channel)
        if goal.history is not None:
            raise GateError("a whole-history goal needs future semantics, not a finite replay contract")
        epoch = {"number": self.goal_epoch["number"] + 1, "authority": authority,
                 "goal_digest": goal.digest}
        self._event(staged, "goal", {**epoch, "contract": contract.digest,
                                   "referent": goal.referent, "role": goal.role}, authority)
        self._commit(core=staged, protected={"contract": contract.state_dict(),
                                           "goal_epoch": epoch,
                                           "goal": goal.state_dict(), "goals": dict(goal.targets),
                                           "rewrite_episodes": [], "rewrite_due": None,
                                           "rewrite_status": None})

    def _rewrite_context(self):
        """One goal; an explicit finite domain or the actually scored episodes."""
        if self.goal.history is not None:
            # Prefix bounds belong to G. A replay average is not E_xi[G].
            # Do not silently discard the newly authorized history semantics.
            return None
        if self.contract is not None and self.contract.entry == "behavior":
            return replace(self.contract,
                           action_limits=copy.deepcopy(self.spec.action_limits),
                           action_values=copy.deepcopy(self.spec.action_values))
        if self.contract is not None:
            return self.contract
        if self.goal.kind == "feedback" and self.rewrite_episodes:
            return FiniteContract(
                copy.deepcopy(self.rewrite_episodes), entry="feedback", sequential=True,
                fuel=min(self.core.config.machine_fuel, 4096),
                capacity=min(self.core.config.memory_capacity, 65536),
                goal=self.goal.state_dict(),
                action_limits=copy.deepcopy(self.spec.action_limits),
                action_values=copy.deepcopy(self.spec.action_values))
        return None

    @staticmethod
    def _retain_rewrite_episode(episodes, episode):
        """Bound the active replay window; the lifetime event archive is untouched."""
        episodes = copy.deepcopy(episodes) + [episode]
        while episodes and (sum(len(item["trace"]) for item in episodes) > 256
                            or len(canonical_bytes(episodes)) > 262144):
            episodes.pop(0)
        return episodes

    def _resume_rewrite(self):
        """Resume cheap growth; explicit strict searches retain their own entry."""
        if self.rewrite_due is None:
            pending = self.rewrite_status
            if not (isinstance(pending, dict) and pending.get("status") == "CANDIDATE_PENDING"
                    and pending.get("search_request") is None):
                return self.rewrite_status
        elif self.rewrite_due["goal_digest"] != self.goal.digest:
            raise GateError("pending rewrite belongs to another authorized goal")
        pending = self.rewrite_status
        if isinstance(pending, dict) and pending.get("status") == "CANDIDATE_PENDING":
            return self.search_once(search_request=thaw_json(pending.get("search_request")))
        due = self.rewrite_due or {}
        return self.develop(trial_feedbacks=due.get("trial_feedbacks", DEFAULT_TRIAL_FEEDBACKS),
                            resource_limit=due.get("resource_limit"), roll=False)

    def growth_comparison_cost(self, *, commands=1):
        """Extra internal compute for the persistent concurrent baseline (§6).

        Once established the baseline learns on every real event even while the
        cohort is IDLE, so this cost is charged whenever it exists — an honest
        compute increase over the old per-trial window, not a free control.
        """
        return (number(self.core.config.tick_cost) * nonnegative_int(commands)
                if self.cohort_baseline is not None else Fraction(0))

    def growth_reserve(self, candidate=None):
        """Estimate the changed representation, not all unchanged lifetime data."""
        candidate = self.core if candidate is None else candidate
        size = self._growth_migration_bytes(self.core, candidate)
        return number(self.core.config.tick_cost) * (2 + Fraction(size, 65536))

    @staticmethod
    def _growth_migration_bytes(before, after):
        return len(canonical_bytes(CheckpointStore._diff(before._state_view(), after._state_view())))

    @staticmethod
    def _copy_life(source, destination):
        """Share real life facts onto a concurrent baseline without overwriting
        its private learning (§1/§6).

        Event facts, the growth disposition ledger and resource grants are shared
        life accounting; the baseline's private x/E/theta/memory/evidence are its
        own concurrent learning and are NEVER copied over from live. A reject
        changes computation while keeping every real life event.
        """
        if (destination.prediction_channels != source.prediction_channels
                or destination.action_channels != source.action_channels):
            # The authorized capability binding is shared life. Existing private
            # weights stay untouched; new channels get each Core's own birth rows.
            destination.bind_channels(source.prediction_channels, source.action_channels)
        for channel in source.result_channels:
            destination.add_result_channel(channel)
        destination.events = list(source.events)
        destination.event_segments = source.event_segments
        # evidence is privately learned by each side (observe_symbol during the
        # same real experience); copying live's over the baseline would erase the
        # baseline's concurrent learning. It is deliberately NOT shared here.
        destination.search_cursor = source.search_cursor
        destination.rewrite_count = source.rewrite_count
        destination.growth_state = copy.deepcopy(source.growth_state)
        # Resource grants remain live even when a trial restores an older shape.
        destination.config = replace(destination.config, **{key: getattr(source.config, key)
            for key in ("max_nodes", "max_edges", "memory_capacity", "event_capacity",
                        "encoding_capacity")})
        # Protocol §3/§6: a reject restores an older shape but never refunds UID.
        # The allocator is a high-water mark, so it only advances across a rollback
        # and a retired identity is never reissued to a later node or edge.
        destination._next_uid = max(destination._next_uid, source._next_uid)

    def _load_growth_baseline(self, snapshot):
        cached = getattr(self, "_growth_baseline_cache", None)
        return (cached[1].clone() if cached is not None and cached[0] is snapshot
                else SeedCore.from_state_dict(snapshot))

    def _pause_cohort(self, reason):
        """§6: a baseline computation failure pauses the cohort (live never runs
        alone). Returns the paused cohort view, or None when no cohort is active.
        An infra failure is a typed pause, not a brain-negative score."""
        if self.growth_trial is None:
            return None
        trial = thaw_json(self.growth_trial)
        trial["state"] = "PAUSED"
        trial["pause_reason"] = str(reason)[:256]
        return trial

    def _concurrent_baseline(self):
        """Load the ONE persistent concurrent-learning baseline (§6) and bind the
        shared life facts onto it, leaving its private learning intact. Returns
        None before the first cohort member establishes it. The baseline learns
        on every real event even while the cohort is IDLE."""
        if self.cohort_baseline is None:
            return None
        baseline = self._load_growth_baseline(self.cohort_baseline)
        self._copy_life(self.core, baseline)
        return baseline

    def _growth_baseline(self):
        # Only the working metadata needs thawing. The immutable persistent
        # baseline and its live Core already describe the same learned control.
        trial = {key: (value if key == "baseline" else thaw_json(value))
                 for key, value in self.growth_trial.items()}
        if "selection_comparison" not in trial:
            self._record_selection_comparison(trial, {}, ())
        baseline = self._load_growth_baseline(trial["baseline"])
        self._copy_life(self.core, baseline)
        return trial, baseline

    def _save_growth_baseline(self, trial, baseline, staged):
        self._copy_life(staged, baseline)
        # Stage locally for this exact transaction. Neither the view nor its Core
        # cache becomes visible to a later commit before persistence succeeds.
        view = baseline._state_view()
        if trial is not None:
            trial["baseline"] = view
        return trial, (view, baseline)

    def _stage_baseline(self, pending, trial_failure):
        """§10 dual-side pre-execute staging: forward the concurrent baseline on
        the SAME Clock as the live staged Core, before the organ executes, and
        return the durable pending fields (both sides' staged Core, private
        context, base digest, comparison selection, learning phase) together
        with the sealed staged baseline Core.

        Returns None when there is no separate baseline: no cohort yet, or a
        converged trial_failure where the live staged Core already IS the
        baseline. The forward happens exactly once here; settlement only learns
        the real result on the persisted stage, and recovery never re-forwards or
        re-selects. A baseline forward failure therefore aborts before any
        external effect, instead of stranding an already-executed command.
        """
        if trial_failure is not None:
            return None
        if self.growth_trial is not None:
            _, baseline = self._growth_baseline()
            mode = "trial"
        elif self.cohort_baseline is not None:
            baseline = self._concurrent_baseline()
            mode = "idle"
        else:
            return None
        self._checked_event_space(baseline, 1)
        baseline.integrate_event(Event(**thaw_json(pending["observation_event"])))
        baseline.tick(pending["context"]["observations"], goals=self.goals,
                      action_limits=self.spec.action_limits, objective=self.goal,
                      action_values=self.spec.action_values)
        comparison_actions = dict(baseline.last_actions)
        comparison_selection = copy.deepcopy(baseline.last_selection)
        baseline.last_actions = thaw_json(pending["actions"])
        baseline.last_predictions = baseline._predict(baseline.last_actions)
        # Read the context before sealing so the settlement clone reuses this view.
        context = baseline.capture_context()
        view = baseline._state_view()
        baseline._seal(view)
        return {
            "baseline_staged": view,
            "baseline_context": context,
            "baseline_base_digest": self._baseline_head_digest(),
            "baseline_mode": mode,
            "comparison_actions": comparison_actions,
            "comparison_selection": comparison_selection,
            "learning_phase": "staged",
        }, baseline

    def _baseline_head_digest(self):
        """The baseline side's base digest (§10): the CID of its committed head.

        The pre-forward baseline is _copy_life(live, head), so this CID together
        with the live base_digest fixes the baseline's base exactly, without a
        second baseline load at settlement.
        """
        head = (self.growth_trial["baseline"] if self.growth_trial is not None
                else self.cohort_baseline)
        return None if head is None else sha256_json(head)

    def _finish_growth_trial(self, staged, trial, records, *, failure=None):
        """Compare on the same new data; no historical score is a control."""
        keep, changed = number(trial["baseline_loss"]), number(trial["trial_loss"])
        before, after = (-keep,), (-changed,)
        performance = trial.get("performance")
        if performance is not None:
            # A supplied task comparison is the objective. Prediction loss
            # remains diagnostic; an easier prediction is not a better action.
            before = (number(performance["baseline_score"]),)
            after = (number(performance["trial_score"]),)
        retained = failure is None and after >= before
        proposal = RewriteProposal(staged.state_digest(), trial["operations"],
                                   source=trial["source"])
        if not retained:
            baseline = self._load_growth_baseline(trial["baseline"])
            self._copy_life(staged, baseline)
            # The baseline contexts belong to its own graph, and only to the
            # still unscored actual commands. All receipts remain the real ones.
            records = thaw_json(records)
            for identity, context in trial["contexts"].items():
                if identity in records and records[identity]["evaluation"] is None:
                    records[identity].setdefault("original_context", copy.deepcopy(records[identity]["context"]))
                    records[identity]["context"] = copy.deepcopy(context)
            staged = baseline
        status = "TRIAL_RETAINED" if retained else "TRIAL_REVERTED"
        result = {"accepted": retained, "certified": False, "status": status,
                  "source": trial["source"], "operations_digest": sha256_json(trial["operations"]),
                  "evidence_kind": "same-experience-prediction-loss",
                  "observed_improvement": failure is None and after > before,
                  "neutral": failure is None and after == before,
                  "baseline_loss": str(keep), "trial_loss": str(changed),
                  "samples": trial["samples"], "feedbacks": trial["feedbacks"],
                  "expected_feedbacks": trial["expected_feedbacks"],
                  "start_step": trial["start_step"], "cost": trial["cost"]}
        if performance is not None:
            result.update(evidence_kind="same-input-teacher-score",
                          comparison_feedbacks=performance["feedbacks"],
                          baseline_score=performance["baseline_score"],
                          trial_score=performance["trial_score"])
        if "selection_comparison" in trial:
            result["selection_comparison"] = copy.deepcopy(trial["selection_comparison"])
        if failure is not None:
            result["failure"] = failure
        # §6 group verdict: the whole cohort is judged together by the authorized
        # objective Δ (main judge); the local birth logitΔ is only an auxiliary
        # admission/differentiation label. A member has no independent counterfactual
        # once the group rolls, so its causal local_score_delta stays UNKNOWN — the
        # group Δ is never borrowed to fabricate per-member causality. A positive
        # group Δ cannot launder a member's proven harmful churn.
        members = trial.get("members", [])
        group_delta = float(after[0] - before[0])
        result["cohort_state"] = ("PAUSED" if failure is not None and trial.get("state") == "PAUSED"
                                  else "KEEP" if retained else "REJECT")
        result["group_delta"] = group_delta
        result["group_judgment"] = "authorized-objective-delta"
        # §9 exactly once, in this verdict transaction: every real draw of the
        # cohort credits the surviving Core's growth policy. The policy is shared
        # life (copied onto the baseline with the growth ledger), so live and
        # baseline hold the same pinned source. A paused cohort is UNKNOWN.
        policy = staged.settle_growth_policy(
            trial.get("draws", []), None if result["cohort_state"] == "PAUSED" else group_delta)
        policy.update(cohort_id=sha256_json([trial["start_step"], trial["operations"]]),
                      objective_kind=result["evidence_kind"])
        result["growth_policy"] = policy
        result["members"] = [
            {"operations_digest": m.get("operations_digest"),
             "local_score_delta": "UNKNOWN",
             "local_birth_logit": m.get("local_birth_logit", "UNAVAILABLE"),
             "quadrant_auxiliary": self._quadrant_label(m.get("local_birth_logit"), group_delta)}
            for m in members]
        staged.record_growth_result(proposal, accepted=retained, reason=status,
                                    before_score=float(before[0]), after_score=float(after[0]),
                                    cost=number(trial["cost"]))
        self._event(staged, "growth", result, "core")
        return staged, records, result

    @staticmethod
    def _quadrant_label(local_birth_logit, group_delta):
        """§6 four-quadrant AUXILIARY label (admission/differentiation only).

        d≈0 is finite-sample near-neutrality, not a whole-domain preservation
        certificate; UNAVAILABLE (logits=None) is never read as a zero difference.
        The group authorized objective Δ remains the main retention judge.
        """
        if local_birth_logit == "UNAVAILABLE" or local_birth_logit is None:
            return "UNAVAILABLE"
        if group_delta > 0:
            return "beneficial"
        if group_delta < 0:
            return "harmful"
        if float(local_birth_logit) <= 0.05:
            return "near-neutral-preserving"
        return "near-neutral-changing"

    @staticmethod
    def _growth_has_change(before, after):
        """Compare computation, keeping retired parameter identities meaningful."""
        old, new = before.state_dict(), after.state_dict()
        for data in (old, new):
            data.pop("rewrite_count", None)
            data.pop("search_cursor", None)
        if ("parameter_layout" not in old
                and new.get("parameter_layout") == before._parameter_descriptors()):
            new.pop("parameter_layout")
        return bool(CheckpointStore._diff(old, new))

    @staticmethod
    def _local_birth_logit_diff(trial, parent, context, actions):
        """§6 local birth auxiliary: |logitΔ| between a trial core and its immediate
        parent live on the SAME captured context, by pure forward/readout only.

        It never calls _activate (no full-E recursion), copies no whole E and adds
        no real Clock. logits=None (a grown non-default prediction program) is
        UNAVAILABLE — never coerced to {} and claimed as a zero function-preserving
        difference. d≈0 is only finite-sample near-neutrality, not a whole-domain
        preservation certificate; the group authorized objective Δ is the main judge.
        """
        _, trial_logits = trial._prediction_evaluator(context)(actions)
        _, parent_logits = parent._prediction_evaluator(context)(actions)
        if trial_logits is None or parent_logits is None:
            return "UNAVAILABLE"
        channels = [c for c in trial_logits if c in parent_logits]
        if not channels:
            return "UNAVAILABLE"
        return sum(abs(float(trial_logits[c]) - float(parent_logits[c])) for c in channels)

    @staticmethod
    def _record_selection_comparison(trial, records, selected):
        """Describe each newly scored command; never change the trial objective."""
        comparison = trial.get("selection_comparison")
        if comparison is None:
            comparison = {"compared_actions": 0, "different_actions": 0,
                          "same_actions": 0, "shared_sample_only": 0,
                          "origin_unknown": 0}
            # Older samples include sensory and feedback updates, so they are
            # not a count of historical commands with known choice origins.
            if trial["samples"]:
                comparison["prior_samples_unknown"] = trial["samples"]
            trial["selection_comparison"] = comparison
        for identity in selected:
            record = records[identity]
            actual = record["context"]["actions"]
            alternative = record.get("comparison_actions")
            if alternative is None:
                comparison["origin_unknown"] += 1
                continue
            comparison["compared_actions"] += 1
            same = actual == alternative
            comparison["same_actions" if same else "different_actions"] += 1
            left, right = record.get("selection") or {}, record.get("comparison_selection") or {}
            left_origins, right_origins = left.get("channel_origins", {}), right.get("channel_origins", {})
            channels = set(actual)
            if set(left_origins) != channels or set(right_origins) != channels:
                comparison["origin_unknown"] += 1
                continue
            if (same and channels and left.get("sample_digest") is not None
                    and left["sample_digest"] == right.get("sample_digest")
                    and all(left_origins[key] in ("birth_sample", "selection_sample")
                            and right_origins[key] in ("birth_sample", "selection_sample")
                            for key in channels)):
                comparison["shared_sample_only"] += 1

    def develop(self, *, trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS, resource_limit=None, roll=True):
        """Roll one proposal into the concurrent cohort, without a proof-tree admission.

        §6: the first member establishes the ONE persistent concurrent-learning
        baseline (never reset thereafter). An ACTIVE cohort rolls further members
        in the same group — there is no 2-step seal and no fixed member count. The
        short observation window is a local label, not a separate rollback domain.
        ``roll=False`` (the automatic post-feedback resume) only starts a cohort
        when IDLE and never auto-grows an active one on every tick.
        """
        if self._in_flight() and self.halted is None:
            # §3 barrier: a structural trial cannot start while an act is out.
            return {"accepted": False, "certified": False, "status": "EFFECT_IN_FLIGHT",
                    "cost": "0"}
        self._ready()
        trial_feedbacks = nonnegative_int(trial_feedbacks)
        if trial_feedbacks < 1:
            raise ValueError("a trial needs a positive feedback window")
        limit = self.remaining_budget if resource_limit is None else min(
            self.remaining_budget, number(resource_limit))
        if limit < 0:
            raise ValueError("growth resource limit must be nonnegative")
        rolling = (roll and self.growth_trial is not None
                   and self.growth_trial.get("state") == "ACTIVE")
        if self.growth_trial is not None and not rolling:
            # DRAINING/PAUSED cohorts do not admit new members.
            return {"accepted": False, "certified": False, "status": "TRIAL_ACTIVE",
                    "feedbacks": self.growth_trial["feedbacks"],
                    "expected_feedbacks": self.growth_trial["expected_feedbacks"], "cost": "0"}
        if (isinstance(self.rewrite_status, dict)
                and self.rewrite_status.get("status") == "CANDIDATE_PENDING"):
            return {"accepted": False, "certified": False, "status": "CERTIFICATE_PENDING",
                    "cost": "0"}
        # §8: the pool is the L gene proposal_pool, bounded by the granted budget;
        # every generator opportunity in it costs one tick_cost.
        unit = number(self.core.config.tick_cost)
        pool_size = min(self.core.config.proposal_pool, int(limit // unit))
        if pool_size < 1:
            return {"accepted": False, "certified": False,
                    "status": "INSUFFICIENT_BUDGET", "cost": "0"}
        generation = unit * pool_size
        # §4 reservation before allocation: the owned comparison transaction
        # secures its baseline path before any clone/candidate work. It is
        # released when no trial installs, held until the trial's final commit.
        baseline_bytes = self._credit_anchor_bytes()
        try:
            DEFAULT_CREDIT_STORE.reserve(
                "growth_trial", dual_path=baseline_bytes,
                work_buffer=stage_bytes(baseline_bytes), external_store=baseline_bytes,
                rebuild_h=self._credit_rebuild_h(),
                current_bytes=self._credit_object_bytes())
        except CreditCapacityError as exc:
            return {"accepted": False, "certified": False,
                    "status": "INSUFFICIENT_CREDIT_CAPACITY", "cost": "0",
                    "reason": str(exc)}
        trial = None
        try:
            staged = self.core.clone()
            proposal, draw, candidate, reason = None, None, None, None
            try:
                proposal, draw = staged.draw_rewrite(pool_size)
                if proposal is not None:
                    candidate = staged.rewrite_candidate(proposal)
            except (ProofError, ValueError, TypeError, KeyError, IndexError,
                    OverflowError, RecursionError) as exc:
                reason = str(exc)
            spent = generation
            result = {"accepted": False, "certified": False, "cost": str(spent),
                      "status": "INVALID_CANDIDATE" if reason else "NO_CANDIDATE",
                      "source": proposal.source if proposal is not None else None,
                      "operations_digest": sha256_json(proposal.operations) if proposal is not None else None}
            records = self._records
            if candidate is not None and not self._growth_has_change(staged, candidate):
                result["status"] = "NO_CHANGE"
                candidate = None
            if candidate is not None:
                migration_bytes = self._growth_migration_bytes(staged, candidate)
                migration = unit * (1 + Fraction(migration_bytes, 65536))
                if spent + migration <= limit:
                    spent += migration
                    if self.cohort_baseline is None:
                        # First member ever: establish the ONE persistent baseline
                        # from the pre-candidate live clone. It is never re-cloned
                        # or reset; it keeps learning the same real experience. The
                        # committed view is rebound only at this transaction's commit.
                        baseline = staged
                    else:
                        baseline = self._load_growth_baseline(self.cohort_baseline)
                    # §6 local birth auxiliary d vs the immediate parent live, by
                    # pure forward/readout on the same captured context (no _activate,
                    # no whole-E copy, no extra real Clock). logits=None → UNAVAILABLE.
                    try:
                        probe_context = staged.capture_context()
                        probe_actions = {ch: 0.0 for ch in staged.action_channels}
                        birth_logit = self._local_birth_logit_diff(
                            candidate, staged, probe_context, probe_actions)
                    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                        birth_logit = "UNAVAILABLE"
                    member = {"operations": copy.deepcopy(proposal.operations),
                              "source": proposal.source,
                              "start_step": self.core.step_index,
                              "operations_digest": sha256_json(proposal.operations),
                              # §6: a member has no independent counterfactual once
                              # the group rolls; its causal local delta is UNKNOWN,
                              # never borrowed from the group Δ. The local birth
                              # logitΔ below is only an auxiliary admission label.
                              "local_score_delta": "UNKNOWN",
                              "local_birth_logit": birth_logit}
                    if rolling:
                        trial = thaw_json(self.growth_trial)
                        trial["members"].append(member)
                        trial["operations"] = trial["operations"] + copy.deepcopy(proposal.operations)
                        # A new member never extends the group age or its window.
                    else:
                        unscored = {identity: record for identity, record in self._records.items()
                                    if record["evaluation"] is None}
                        if self.cohort_baseline is None:
                            # At the first member the baseline is the exact live
                            # clone, so these are already its native contexts.
                            contexts = {identity: thaw_json(record["context"])
                                        for identity, record in unscored.items()}
                        else:
                            try:
                                contexts = {identity: thaw_json(self.cohort_contexts[identity])
                                            for identity in unscored}
                            except KeyError as exc:
                                raise GateError(
                                    "persistent baseline is missing an unscored action context") from exc
                        trial = {"state": "ACTIVE", "baseline": self.cohort_baseline,
                                 "members": [member], "contexts": contexts,
                            "operations": copy.deepcopy(proposal.operations), "source": proposal.source,
                            "start_step": self.core.step_index, "started_step": self.core.step_index,
                            "expected_feedbacks": trial_feedbacks,
                            "feedbacks": 0, "samples": 0, "baseline_loss": "0", "trial_loss": "0",
                             "selection_comparison": {"compared_actions": 0, "different_actions": 0,
                                                      "same_actions": 0, "shared_sample_only": 0,
                                                      "origin_unknown": 0},
                            "cost": str(spent)}
                    trial["baseline"] = self.cohort_baseline
                    staged = candidate
                    records = migration_records(self, proposal.operations)
                    # These actions predate this candidate: both versions share
                    # the real action, not a comparison left by an older trial.
                    for record in records.values():
                        if record["evaluation"] is None:
                            record["comparison_actions"] = copy.deepcopy(
                                record.get("original_context", record["context"])["actions"])
                            record.pop("comparison_selection", None)
                    result.update(status="TRIAL_STARTED", cost=str(spent),
                                  migration_bytes=migration_bytes,
                                  start_step=trial["start_step"], expected_feedbacks=trial["expected_feedbacks"],
                                  feedbacks=trial["feedbacks"], evidence_kind="uncertified-live-trial",
                                  cohort_state=trial["state"], members=len(trial["members"]))
                else:
                    result.update(status="INSUFFICIENT_BUDGET", required=str(spent + migration))
            if reason:
                result["reason"] = reason
            if proposal is not None and trial is None:
                staged.record_growth_result(proposal, accepted=False,
                                            reason=result["status"], cost=spent)
            # §9: every real draw is accounted. An installed or filtered draw of an
            # active cohort is credited at that cohort's verdict; a filtered draw
            # with no cohort has no defined return, so its credit is UNKNOWN.
            in_cohort = trial is not None or rolling
            if draw is not None:
                draw["status"] = "installed" if trial is not None else result["status"]
                result["growth_draw"] = {
                    "draw_id": draw["draw_id"], "status": draw["status"],
                    "pool_size": draw["pool_size"], "pool": len(draw["families"]),
                    "chosen": draw["chosen"], "p_selected": draw["p_selected"],
                    "credit": "COHORT" if in_cohort else "UNKNOWN"}
            self._event(staged, "growth", result, "core")
            cohort_stage = None
            if trial is not None:
                trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
            # A rolling member that produced no change must not wipe the active
            # cohort; preserve it. Only a non-rolling no-candidate clears to IDLE.
            cohort = trial if trial is not None else (
                thaw_json(self.growth_trial) if rolling else None)
            if draw is not None and cohort is not None:
                cohort["draws"] = [*cohort.get("draws", []), draw]
            protected = {"growth_trial": cohort, "records": records,
                         "rewrite_due": None, "rewrite_status": result}
            if trial is not None and not rolling:
                # Baseline contexts have one owner: the ACTIVE trial while it is
                # open, then cohort_contexts again after its verdict.
                protected["cohort_contexts"] = {}
            self._commit(core=staged, budget=self.remaining_budget - spent,
                         protected=protected, cohort_stage=cohort_stage)
            return result
        finally:
            if self.growth_trial is None:
                DEFAULT_CREDIT_STORE.release("growth_trial")

    def _checked_event_space(self, core, needed):
        """§26.5 quota-checked event packing for life-path callers. Computes the
        current footprint only when a storage limit is authorized (zero overhead
        otherwise). Migration callers use _event_space directly (separately
        authorized)."""
        limit = DEFAULT_CREDIT_STORE.limits.max_object_bytes
        object_bytes = self._credit_object_bytes() if limit is not None else None
        self._event_space(core, needed, self.checkpoints, object_bytes)

    def _event(self, core, kind, payload, source):
        self._checked_event_space(core, 1)
        core.integrate_event(Event(self.sequence + 1, source, kind, payload, source))

    @staticmethod
    def _event_space(core, needed, disk_root=None, object_bytes=None):
        if needed > core.config.event_capacity:
            raise GateError("event quantum exceeds the granted capacity")
        if len(core.events) + needed > core.config.event_capacity:
            # §26.5: cold storage counts against the external authorization.
            # Refuse the pack before any state change when the projected object
            # bytes exceed the granted limit; experience is neither deleted nor
            # the grant increased.
            limit = DEFAULT_CREDIT_STORE.limits.max_object_bytes
            if limit is not None and disk_root is not None and object_bytes is not None:
                packed_bytes = sum(len(canonical_bytes(event)) for event in core._peek("events"))
                if object_bytes + packed_bytes > limit:
                    raise GateError("history storage authorization exhausted; request authorized resources")
            # Storage representation only: preserve the complete semantic event
            # sequence. O(segment) (§26.1): the new head holds exactly the live
            # events packed after the previous head, and the length is unchanged.
            live, segments = list(core._peek("events")), core._peek("event_segments")
            length = core.history_length()
            packed = core.rewrite_candidate(RewriteProposal(
                core.state_digest(), [{"op": "pack_events"}], source="external"))
            head = DEFAULT_HISTORY_STORE.resolve(packed.event_segments["head"])
            if (packed.history_length() != length or packed._peek("events")
                    or head["prev"] != segments["head"] or list(head["items"]) != live):
                raise GateError("event packing changed experience")
            core.event_segments, core.events = packed.event_segments, []

    def _feedback_command_ids(self, *, command_id=None, lesson_id=None):
        if (command_id is None) == (lesson_id is None):
            raise GateError("feedback requires exactly one command ID or lesson ID")
        if lesson_id is not None:
            lesson_id = self._validate_lesson_id(lesson_id)
            command_ids = self.lesson_command_ids(lesson_id)
            if not command_ids:
                raise GateError("lesson has no actual-action records")
            return command_ids, lesson_id
        if not isinstance(command_id, str) or not command_id:
            raise GateError("invalid actual-action command ID")
        if command_id not in self.records:
            raise GateError("evaluation has no actual-action record")
        return [command_id], self.records[command_id].get("lesson_id")

    @causal_entry
    def feedback(self, evaluation_id, command_id=None, value=None, *, authority,
                 lesson_id=None, search=True, trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS, resource_limit=None,
                 comparison_value=None):
        self._ready()
        self.birth.authorize(authority)
        if type(search) is not bool:
            raise GateError("feedback search flag must be boolean")
        trial_feedbacks = nonnegative_int(trial_feedbacks)
        if trial_feedbacks < 1:
            raise ValueError("a trial needs a positive feedback window")
        resource_limit = (None if resource_limit is None else number(resource_limit))
        if resource_limit is not None and resource_limit < 0:
            raise ValueError("feedback resource limit must be nonnegative")
        if not isinstance(evaluation_id, str) or not evaluation_id or len(evaluation_id) > 256:
            raise GateError("invalid evaluation identity")
        channels = self.goal.result_channels
        multi = len(channels) > 1
        if isinstance(value, dict):
            if not value:
                raise GateError("feedback targets cannot be empty")
            if set(value) - set(channels):
                raise GateError("feedback targets an unauthorized result channel")
            targets = {channel: bounded_float(target) for channel, target in value.items()}
            value = sum(targets[channel] for channel in sorted(targets)) / len(targets)
        else:
            value = bounded_float(value)
            targets = {channel: value for channel in channels}
        comparison_value = (None if comparison_value is None else bounded_float(comparison_value))
        selected, selected_lesson = self._feedback_command_ids(
            command_id=command_id, lesson_id=lesson_id)
        receipt = {"command_ids": selected, "value": value, "authority": authority,
                   "goal_digest": self.goal.digest,
                   "command_ids_digest": sha256_json(selected)}
        if multi:
            receipt["targets"] = targets
        if comparison_value is not None:
            receipt["comparison_value"] = comparison_value
        if len(selected) == 1:
            receipt["command_id"] = selected[0]
        if selected_lesson is not None:
            receipt["lesson_id"] = selected_lesson
        if evaluation_id in self.evaluations:
            if not self._same_evaluation(self.evaluations[evaluation_id], receipt):
                raise GateError("evaluation identity conflict")
            return {"status": "ALREADY_SETTLED", "rewrite": self._resume_rewrite()}

        for selected_id in selected:
            record = self.records[selected_id]
            obligation = self._record_obligation(record)
            if obligation == "SETTLED" or record["evaluation"] is not None:
                raise GateError("actual action already evaluated; conflicting evaluation")
            # NONE owes no teacher feedback: an unauthorized additional evaluation
            # is rejected by the pre-declared contract, not by absent feedback (§3).
            if obligation == "NONE":
                raise GateError("actual action owes no evaluation: NONE obligation rejects unauthorized feedback")
            if record.get("goal_channel") is None or self.goal.kind != "feedback":
                raise GateError("actual action has no authorized goal: feedback goal required")
            if record["goal_digest"] != self.goal.digest:
                raise GateError("restore the action's authorized goal before applying its evaluation")
            if comparison_value is not None and "comparison_actions" not in record:
                raise GateError("comparison score requires saved offline actions")

        staged = self.core.clone()
        comparison_cost = self.growth_comparison_cost(commands=len(selected))
        cost = number(staged.config.tick_cost) * len(selected) + comparison_cost
        if (number(self.remaining_budget) < cost
                or resource_limit is not None and resource_limit < cost):
            raise GateError("insufficient feedback learning budget")
        errors, experience_results = [], []
        if self.growth_trial is not None:
            trial, baseline = self._growth_baseline()
        elif self.cohort_baseline is not None:
            trial, baseline = None, self._concurrent_baseline()
        else:
            trial, baseline = None, None
        cohort_contexts = dict(self.cohort_contexts)
        from .experience import previous_evaluation_context_reversed
        previous_evaluation, previous_observations, previous_actions = (
            thaw_json(item) for item in
            previous_evaluation_context_reversed(staged.iter_history_reversed()))

        def absorb(core, contexts):
            losses, results = [], []
            for identity in selected:
                context = contexts[identity]
                losses.append(core.learn_result(context, targets))
                result = core.experience_observe_evaluation(
                    value, context["observations"], context["actions"],
                    previous=previous_evaluation, previous_observations=previous_observations,
                    previous_actions=previous_actions)
                results.append(result)
                if trial is not None and result.get("status") == "EXPERIENCE_PROGRAM_FAILED":
                    raise ValueError("experience evaluation program failed: " + str(result))
                if core.evidence["models"] and core.evidence["status"] == "VALID":
                    inputs = {**context["observations"],
                              **{f"action.{k}": v for k, v in context["actions"].items()}}
                    core.observe_symbol(canonical_bytes(targets).decode("utf-8"), inputs)
            return losses, results

        failure = None
        if trial is not None:
            base_errors, base_results = absorb(baseline, trial["contexts"])
        elif baseline is not None:
            # §6 IDLE: the persistent baseline learns the same real teacher
            # feedback on its own native graph; it never skips a real r/targets.
            # A baseline computation failure here raises before live learns, so
            # live never runs alone (fail-closed pause; nothing is committed).
            base_errors, base_results = absorb(baseline, cohort_contexts)
        try:
            errors, experience_results = absorb(staged, {
                identity: self.records[identity]["context"] for identity in selected})
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            if trial is None:
                raise
            failure = {"type": type(exc).__name__, "message": str(exc)}
            # The real feedback is learned once in the original structure.
            # Discard only the failed trial's partial computation.
            staged = baseline.clone()
            errors, experience_results = base_errors, base_results
        if trial is not None:
            self._record_selection_comparison(trial, self._records, selected)
            for identity in selected:
                trial["contexts"].pop(identity)
            trial["baseline_loss"] = str(number(trial["baseline_loss"]) + sum(map(number, base_errors)))
            trial["trial_loss"] = str(number(trial["trial_loss"]) + sum(map(number, errors)))
            trial["samples"] += len(selected)
            if comparison_value is not None:
                performance = trial.setdefault("performance", {
                    "baseline_score": "0", "trial_score": "0", "feedbacks": 0})
                performance["baseline_score"] = str(number(performance["baseline_score"])
                                                     + number(comparison_value))
                performance["trial_score"] = str(number(performance["trial_score"]) + number(value))
                performance["feedbacks"] += 1
        event_receipt = {
            "evaluation_id": evaluation_id, "value": value, "authority": authority,
            "goal_digest": self.goal.digest, "lesson_id": selected_lesson,
            "command_count": len(selected), "command_ids_digest": receipt["command_ids_digest"],
            "experience": copy.deepcopy(experience_results),
        }
        if multi:
            event_receipt["targets"] = copy.deepcopy(targets)
        if comparison_value is not None:
            event_receipt["comparison_value"] = comparison_value
        if failure is not None:
            event_receipt["trial_failure"] = failure
        if len(selected) == 1:
            event_receipt["command_id"] = selected[0]
        self._event(staged, "evaluation", event_receipt, authority)
        records, evaluations = dict(self._records), dict(self._evaluations)
        for selected_id in selected:
            records[selected_id] = thaw_json(records[selected_id])
        episode = {
            "evaluation_id": evaluation_id, "command_ids": selected,
            "authority": authority, "value": value,
            "trace": [{"inputs": copy.deepcopy(records[key]["context"]["observations"]),
                       "actions": copy.deepcopy(records[key]["context"]["actions"]),
                       "outputs": copy.deepcopy(records[key]["result"])} for key in selected],
        }
        if multi:
            episode["targets"] = copy.deepcopy(targets)
        episodes = self._retain_rewrite_episode(self.rewrite_episodes, episode)
        for selected_id in selected:
            records[selected_id]["evaluation"] = evaluation_id
            records[selected_id]["obligation"] = "SETTLED"
        evaluations[evaluation_id] = receipt
        self._compact_evaluated_records(records)
        trial_result = None
        cohort_stage = None
        if trial is not None:
            trial["feedbacks"] += 1
            trial["cost"] = str(number(trial["cost"]) + comparison_cost)
            trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
            if failure is not None or trial["feedbacks"] >= trial["expected_feedbacks"]:
                finishing = trial
                staged, records, trial_result = self._finish_growth_trial(
                    staged, finishing, records, failure=failure)
                # Leftover unscored baseline contexts survive into IDLE so the
                # persistent baseline keeps learning them when their feedback
                # arrives (§6: every real a/r/targets, never skipped).
                for identity, context in finishing["contexts"].items():
                    if identity in records and records[identity]["evaluation"] is None:
                        cohort_contexts[identity] = context
                trial = None
        elif baseline is not None:
            # IDLE: consume each settled private context exactly once and persist
            # the baseline's newly learned view through the commit boundary.
            for identity in selected:
                cohort_contexts.pop(identity, None)
            _, cohort_stage = self._save_growth_baseline(None, baseline, staged)
        due = ({"evaluation_id": evaluation_id, "goal_digest": self.goal.digest,
                "trial_feedbacks": trial_feedbacks,
                "resource_limit": (None if resource_limit is None
                                   else str(max(Fraction(0), resource_limit - cost)))}
               if search and trial is None and trial_result is None else None)
        settled = self._handoff_settled(records, evaluations, evaluation_id, selected, receipt)
        self._commit(core=staged, budget=self.remaining_budget - cost,
                     protected={"records": records, "evaluations": evaluations,
                                "settled": settled,
                                "rewrite_episodes": episodes,
                                "rewrite_due": due, "growth_trial": trial,
                                "cohort_contexts": cohort_contexts,
                                # A feedback-only settlement retains the original
                                # course search receipt for crash recovery. Goal and
                                # prior authorization already clear old course state.
                                "rewrite_status": (trial_result if trial_result is not None else
                                                   None if search else self.rewrite_status)},
                     cohort_stage=cohort_stage)
        rewrite = trial_result if trial_result is not None else self._resume_rewrite() if search else None
        return {"status": "SETTLED", "error": errors[0] if len(errors) == 1 else errors,
                "errors": errors, "experience": experience_results, "rewrite": rewrite}

    @causal_entry
    def grant_resources(self, grant_id, amount, capacities, *, authority):
        self._ready()
        self.birth.authorize(authority)
        amount = number(amount)
        if amount < 0:
            raise GateError("negative resource supply")
        receipt = {"amount": str(amount), "capacities": dict(capacities), "authority": authority}
        if not isinstance(grant_id, str) or not grant_id or len(grant_id) > 256:
            raise GateError("invalid resource grant identity")
        if grant_id in self.grants:
            if self.grants[grant_id] != receipt:
                raise GateError("resource grant identity conflict")
            return
        if set(capacities) - {"max_nodes", "max_edges", "memory_capacity", "event_capacity",
                             "encoding_capacity"}:
            raise GateError("resource grant cannot change computation or authorization semantics")
        staged = self.core.clone()
        for name, capacity in capacities.items():
            if nonnegative_int(capacity) < getattr(staged.config, name):
                raise GateError("resource supply cannot lower the live capacity")
            if capacity > (capacity_contract()["core_max_bytes"] if name == "encoding_capacity" else 1_000_000):
                raise GateError("resource capacity exceeds this executor's finite address space")
        staged.config = replace(staged.config, **capacities)
        resources = {**self.birth.resources, **capacities,
                     "budget": str(self.initial_budget + amount)}
        birth = replace(self.birth, resources=resources)
        grants = {**self.grants, grant_id: receipt}
        self._event(staged, "resources", {"grant_id": grant_id, **receipt}, authority)
        self._commit(core=staged, budget=self.remaining_budget + amount,
                     protected={"birth": birth.state_dict(), "grants": grants,
                                "initial_budget": resources["budget"]})

    def attach_organ(self, organ, *, authority="owner"):
        self._ready()
        self.birth.authorize(authority)
        spec = organ.describe()
        if set(self.goals) - set(spec.observation_channels):
            raise ValueError("clear unavailable goals before attaching an organ")
        candidate = self.core.clone()
        records = self._records
        trial_result = None
        if self.growth_trial is not None:
            candidate, records, trial_result = self._finish_growth_trial(
                candidate, thaw_json(self.growth_trial), records,
                failure={"type": "organ-change", "message": "trial ended at authorized capability change"})
        candidate.bind_channels(spec.observation_channels, spec.action_limits)
        gate = self._gate(candidate, spec)
        # Stage the attachment in the same durable transition; the previous
        # head still describes the previous port until the journal is written.
        birth = replace(self.birth, capability=spec.state_dict(), goal=self.goal.state_dict(),
                        fallback={key: max(lo, min(hi, 0.0))
                                  for key, (lo, hi) in spec.action_limits.items()})
        protected = {"birth": birth.state_dict(), "future": None,
                     "decision": None,
                     "rewrite_episodes": [], "rewrite_due": None,
                     "rewrite_status": trial_result, "contract": None,
                     "records": records, "growth_trial": None}
        cohort_stage = None
        if self.cohort_baseline is not None:
            baseline = self._load_growth_baseline(self.cohort_baseline)
            _, cohort_stage = self._save_growth_baseline(None, baseline, candidate)
            if trial_result is not None:
                protected["cohort_contexts"] = {
                    identity: copy.deepcopy(record["context"])
                    for identity, record in records.items() if record["evaluation"] is None}
        self._commit(core=candidate, attachment=(organ, spec, gate), protected=protected,
                     cohort_stage=cohort_stage)

    def _observation(self, raw, sequence, kind):
        if isinstance(raw, Event):
            if raw.source != self.spec.organ_id or raw.provenance != self.spec.organ_id:
                raise GateError("event origin differs from the attached capability")
            event = Event(sequence, raw.source, raw.type,
                          {"origin_time": raw.time, "value": raw.payload}, raw.provenance)
            payload = raw.payload
        else:
            event = Event(sequence, self.spec.organ_id, kind, dict(raw), self.spec.organ_id)
            payload = raw
        if isinstance(payload, dict) and set(payload) == set(self.spec.observation_channels):
            observations = self.core._observations(payload)
        else:
            # A physical encoding only; the original payload remains in the core's evidence.
            data = canonical_bytes(payload)
            observations = {key: (data[i % len(data)] / 127.5 - 1.0) if data else 0.0
                            for i, key in enumerate(self.spec.observation_channels)}
        return observations, event

    @causal_entry
    def tick(self, *, learn=True):
        self._ready()
        forced_actions = None
        decision_update = None
        decision_debit = Fraction(0)
        selection = None
        pending_forced = getattr(self, "_pending_forced", None)
        if pending_forced is not None:
            self._pending_forced = None
            forced_actions = pending_forced
        decision = self.decision
        if decision is not None and forced_actions is None:
            try:
                checked = check_decision_state(decision, self.core, self.spec, self.birth,
                                               self.goal, self.goal_epoch, self.future)
            except ProofError as exc:
                raise GateError(str(exc)) from exc
            unit = number(self.core.config.tick_cost) / self.core.config.machine_fuel
            action_cost = (number(self.core.config.tick_cost)
                           + len(self.core.action_channels) * number(self.core.config.action_cost))
            ceiling = number(checked["work"]) * unit
            if checked["work"] <= 0 or ceiling + action_cost > self.remaining_budget:
                reason = "WORK_EXHAUSTED" if checked["work"] <= 0 else "INSUFFICIENT_BUDGET"
                return self._wait_decision(checked, Fraction(0),
                                           {"status": reason, "checked_class": "not-run",
                                            "candidates": checked["candidates"],
                                            "lower": "0", "rival_upper": "1",
                                            "epsilon": checked["epsilon"], "work_spent": 0})
            selection = certified_action(self, checked["candidates"],
                                         FutureQuantum(**checked["quantum"]),
                                         epsilon=checked["epsilon"],
                                         limit=checked["limit"], work=checked["work"])
            self._last_decision = copy.deepcopy(selection)
            spent = int(selection["work_spent"])
            decision_update = {**checked, "work": max(0, int(checked["work"]) - spent)}
            decision_debit = number(spent) * unit
            if selection["status"] != "CERTIFIED":
                return self._wait_decision(decision_update, decision_debit, selection)
            forced_actions = selection["action"]
        if self.goal.kind == "none":
            return {"status": "WAITING_AUTHORIZATION", "step": self.core.step_index}
        self._resume_rewrite()
        if not self._lesson_is_contiguous(self.lesson_id):
            raise GateError("lesson identity already refers to multiple segments")
        if self._lesson_has_evaluation(self.lesson_id):
            raise GateError("an evaluated lesson cannot receive more actions")
        if type(learn) is not bool:
            raise ValueError("learn must be boolean")
        active_records = sum(self._is_open(record) for record in self._records.values())
        if active_records >= self.core.config.event_capacity:
            raise GateError("actual-action record capacity exhausted; settle feedback or request resources")
        cost = (number(self.core.config.tick_cost)
                + len(self.core.action_channels) * number(self.core.config.action_cost)
                + self.growth_comparison_cost())
        if number(self.remaining_budget) < number(cost):
            raise GateError("insufficient compute budget")
        # §4 pre-action reservation: the dual path, working buffer, settlement,
        # compaction and external store quotas are secured before any staging,
        # allocation or organ call; insufficient quota stops admission here.
        reserve_id = f"action:{self.sequence + 1}"
        self._reserve_action(reserve_id)
        try:
            observed, event = self._observation(exchange(self, "observe", self.organ.observe), self.sequence + 1, "observation")
            staged = self.core.clone()
            self._checked_event_space(staged, 2)
            staged.integrate_event(event)
            trial_failure = None
            trial_records = self._records
            try:
                prediction, proposals = staged.tick(
                    observed, goals=self.goals, action_limits=self.spec.action_limits,
                    objective=self.goal, action_values=self.spec.action_values,
                    forced_actions=forced_actions,
                )
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                if self.growth_trial is None:
                    raise
                # No command was issued. Withdraw the failed computation, retain
                # the observation already obtained, and continue on that same input.
                trial = thaw_json(self.growth_trial)
                trial["cost"] = str(number(trial["cost"]) + self.growth_comparison_cost())
                staged, trial_records, trial_failure = self._finish_growth_trial(
                    staged, trial, self._records,
                    failure={"type": type(exc).__name__, "message": str(exc)})
                prediction, proposals = staged.tick(
                    observed, goals=self.goals, action_limits=self.spec.action_limits,
                    objective=self.goal, action_values=self.spec.action_values,
                    forced_actions=forced_actions,
                )
            fallback_used = False
            try:
                self.gate.approve_actions(proposals, remaining_budget=(
                    self.remaining_budget - number(staged.config.tick_cost)))
                actions = {item.channel: item.value for item in proposals}
            except GateError:
                # The protected birth controller is finite data, not another solver.
                actions = dict(self.birth.fallback)
                proposals = [ActionProposal(channel, value, 0.0)
                             for channel, value in actions.items()]
                self.gate.approve_actions(proposals, remaining_budget=(
                    self.remaining_budget - number(staged.config.tick_cost)))
                staged.last_actions = actions
                try:
                    prediction = staged._predict(actions)
                except (ValueError, KeyError, TypeError, IndexError, OverflowError):
                    prediction = {key: 0.0 for key in staged.output_channels}
                staged.last_predictions = prediction
                fallback_used = True
            # The staged Core is complete here; sealing it lets the settlement
            # clone below reuse this exact view instead of refreezing it.
            staged_view = staged._state_view()
            staged._seal(staged_view)
            pending = {
                "id": f"{self.sequence + 1}:{sha256_json(actions)[:16]}",
                "base_digest": self.core.state_digest(), "staged": staged_view,
                "actions": actions, "predictions": prediction, "cost": str(cost),
                "comparison_cost": str(cost - number(self.core.config.tick_cost)
                                       - len(self.core.action_channels) * number(self.core.config.action_cost)),
                "learn": learn and not fallback_used,
                "context": staged.capture_context(), "goal_digest": self.goal.digest,
                "observation_event": event.state_dict(),
                "goal_epoch": copy.deepcopy(self.goal_epoch),
                "lesson_id": self.lesson_id,
                "fallback": fallback_used,
                "selection": ({"policy": "fallback", "node_channels": [],
                               "birth_sampled_channels": []} if fallback_used else
                              copy.deepcopy(staged.last_selection)),
            }
            if trial_failure is not None:
                pending["trial_failure"] = trial_failure
                pending["rollback_contexts"] = {identity: record["context"]
                    for identity, record in trial_records.items() if record["evaluation"] is None}
            if selection is not None:
                pending["decision"] = _decision_summary(selection)
            # §10: persist BOTH sides' same-Clock staged Core before any organ
            # check/execute, so a crash leaves a durable dual stage to recover.
            staged_baseline = self._stage_baseline(pending, trial_failure)
            if staged_baseline is not None:
                pending.update(staged_baseline[0])
            check = getattr(self.organ, "check_command", None)
            if check is not None:
                exchange(self, "check", lambda: check(pending["id"]), command_id=pending["id"])
            protected = ({"decision": decision_update}
                         if decision_update is not None else {})
            self._commit(pending=pending, advance=False,
                         budget=(self.remaining_budget - decision_debit
                                 if decision_debit else None),
                         protected=protected)
            # Retain this already computed staging object until settlement. Recovery
            # still uses the durable serialization; there is only one in-flight I/O.
            self._prepared_core = (pending["id"], self.pending_effect["staged"], staged,
                                   self.pending_effect.get("baseline_staged"),
                                   None if staged_baseline is None else staged_baseline[1])
            starter = getattr(self.organ, "start_command", None)
            try:
                if starter is not None:
                    exchange(self, "execute", lambda: starter(pending["id"], actions),
                             command_id=pending["id"], actions=actions)
                else:
                    executor = getattr(self.organ, "execute_command", None)
                    result = exchange(self, "execute", lambda: executor(pending["id"], actions)
                                      if executor else self.organ.execute(actions),
                                      command_id=pending["id"], actions=actions)
                    observations, event = self._observation(result, self.sequence + 1, "action.result")
                    acknowledged = {**pending, "result": observations, "result_event": event.state_dict()}
                    self._commit(pending=acknowledged, advance=False)
            except Exception as exc:
                self._commit(pending=self.pending_effect,
                             halted=f"organ execution failed ({type(exc).__name__})", advance=False)
                raise RuntimeError(self.halted) from exc
            if starter is not None:
                return self._accept_command(staged, reserve_id)
            return self._finish_effect()
        finally:
            if not self._installed(self.pending_effect):
                DEFAULT_CREDIT_STORE.release(reserve_id)

    def _accept_command(self, staged, reserve_id):
        """The body accepted the command: the subject is now the Core that chose it.

        §3/§10 revision: the staged Core (and the IDLE baseline's same-Clock
        stage) become the live heads, so thinking, waiting and perception go on
        while the act is out in the world; the result later settles on those heads
        with the action-time contexts. An active cohort keeps the blocking form:
        a trial verdict changes the credit epoch and cannot land mid-effect.
        """
        installed = self.growth_trial is None and "trial_failure" not in self.pending_effect
        pending = {**self.pending_effect,
                   "accepted": {"installed": installed, "reserve": reserve_id}}
        if not installed:
            self._commit(pending=pending, advance=False)
            return {"status": "PENDING", "command_id": pending["id"], "installed": False}
        cohort_stage = None
        if "baseline_staged" in pending:
            view = pending["baseline_staged"]
            cohort_stage = (view, SeedCore.from_state_dict(view))
        # Acceptance is its own persistent event (the act left); the result will
        # be another, with the thinking in between.
        self._commit(core=staged, pending=pending, cohort_stage=cohort_stage)
        self._prepared_core = None
        return {"status": "PENDING", "command_id": pending["id"], "installed": True,
                "step": self.core.step_index}

    def _finish_effect(self):
        pending = self.pending_effect
        installed = self._installed(pending)
        if pending is None or (not installed and pending["base_digest"] != self.core.state_digest()):
            raise RuntimeError("external result does not match its prepared state")
        if installed and (not self.core.pending or self.core.last_actions != pending["actions"]):
            raise RuntimeError("the live Core no longer awaits this in-flight command")
        # §10/§12 fail-closed: a non-converged action with an active concurrent
        # baseline MUST carry its pre-execute dual stage. A pending without it
        # predates the B5 contract (or is corrupt); never silently skip baseline
        # learning, and never re-forward at settle to fabricate the missing stage.
        if (pending.get("trial_failure") is None
                and (self.growth_trial is not None or self.cohort_baseline is not None)
                and "baseline_staged" not in pending):
            raise RuntimeError("pending effect lacks the persisted dual baseline stage (pre-B5 or corrupt)")
        if (not installed and "baseline_staged" in pending
                and pending.get("baseline_base_digest") != self._baseline_head_digest()):
            raise RuntimeError("baseline stage does not match its prepared baseline")
        prepared = getattr(self, "_prepared_core", None)
        if installed:
            # Accepted earlier and installed: the subject kept living; settle on now.
            staged = self.core.clone()
            self._checked_event_space(staged, 1)
        else:
            staged = (prepared[2].clone() if prepared is not None and prepared[0] == pending["id"]
                      and prepared[1] is pending["staged"] else SeedCore.from_state_dict(pending["staged"]))
        receipt = Event(**pending["result_event"])
        result_payload = {"command_id": pending["id"], "actions": pending["actions"],
                          "observations": pending["context"]["observations"],
                          "lesson_id": pending.get("lesson_id"),
                          "selection": pending.get("selection"),
                          "result": receipt.payload, "result_type": receipt.type}
        if pending.get("decision") is not None:
            result_payload["decision"] = copy.deepcopy(pending["decision"])
        action_event = Event(
            receipt.time, receipt.source, "action.result",
            result_payload,
            receipt.provenance,
        )
        staged.integrate_event(action_event)
        experience_payload = receipt.payload
        if isinstance(experience_payload, dict) and set(experience_payload) == {"origin_time", "value"}:
            experience_payload = experience_payload["value"]
        trial = None
        baseline = None
        trial_failure = pending.get("trial_failure")
        learning_context = pending["context"]
        comparison_actions = None
        comparison_selection = None
        cohort_contexts = self.cohort_contexts
        cohort_stage = None

        def absorb_effect(core, context):
            result = core.experience_observe_action(
                experience_payload, pending["context"]["observations"], pending["actions"])
            if self.growth_trial is not None and any(
                    entry.get("status") == "EXPERIENCE_PROGRAM_FAILED" for entry in result):
                raise ValueError("experience action program failed: " + str(result))
            if core.evidence["models"]:
                symbol = canonical_bytes(pending["result_event"]["payload"]).decode("utf-8")
                inputs = {**pending["context"]["observations"],
                          **{f"action.{k}": v for k, v in pending["actions"].items()}}
                core.observe_symbol(symbol, inputs)
            return result, core.learn_action(pending["result"], context, update=pending["learn"])

        if "baseline_staged" in pending and pending.get("trial_failure") is None:
            # §10: the baseline was forwarded on the SAME Clock before execute and
            # persisted in the pending effect. Settlement reloads that durable
            # stage and only learns the real result on it — never re-forwards or
            # re-selects, so recovery is exactly-once even after a crash. An
            # installed in-flight command already made that stage the baseline head.
            if installed:
                baseline = self._concurrent_baseline()
            elif (prepared is not None and prepared[0] == pending["id"]
                  and prepared[4] is not None and prepared[3] is pending["baseline_staged"]):
                baseline = prepared[4].clone()
            else:
                baseline = SeedCore.from_state_dict(pending["baseline_staged"])
            self._checked_event_space(baseline, 1)
            baseline.integrate_event(action_event)
            if pending.get("baseline_mode") == "trial":
                trial = {key: (value if key == "baseline" else thaw_json(value))
                         for key, value in self.growth_trial.items()}
                if "selection_comparison" not in trial:
                    self._record_selection_comparison(trial, {}, ())
                comparison_actions = pending.get("comparison_actions")
                comparison_selection = pending.get("comparison_selection")
                trial["contexts"][pending["id"]] = copy.deepcopy(pending["baseline_context"])
                base_experience, base_error = absorb_effect(baseline, pending["baseline_context"])
            else:
                # §6 IDLE: the persistent baseline learns this real action on its
                # own native graph; its graph-sized context is kept for the later
                # feedback so the same real r/targets is learned, not skipped.
                cohort_contexts = {**self.cohort_contexts,
                                   pending["id"]: copy.deepcopy(pending["baseline_context"])}
                absorb_effect(baseline, pending["baseline_context"])
                _, cohort_stage = self._save_growth_baseline(None, baseline, staged)
        try:
            experience_result, error = absorb_effect(staged, pending["context"])
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            if trial is None:
                raise
            failure = {"type": type(exc).__name__, "message": str(exc)}
            staged.evidence = copy.deepcopy(baseline.evidence)
            trial["cost"] = str(number(trial["cost"]) + self.growth_comparison_cost())
            trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
            staged, rollback_records, trial_failure = self._finish_growth_trial(
                staged, trial, self._records, failure=failure)
            learning_context = trial["contexts"][pending["id"]]
            experience_result, error = base_experience, base_error
            trial = None
        if trial is not None:
            trial["baseline_loss"] = str(number(trial["baseline_loss"]) + number(base_error))
            trial["trial_loss"] = str(number(trial["trial_loss"]) + number(error))
            trial["samples"] += 1
            trial["cost"] = str(number(trial["cost"]) + self.growth_comparison_cost())
            trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
        records = thaw_json(rollback_records if trial_failure is not None
                            and pending.get("trial_failure") is None else self._records)
        for identity, context in pending.get("rollback_contexts", {}).items():
            records[identity].setdefault("original_context", copy.deepcopy(records[identity]["context"]))
            records[identity]["context"] = copy.deepcopy(context)
        records[pending["id"]] = {
            "context": learning_context, "result": pending["result"],
            "original_context": pending["context"],
            "goal_digest": pending["goal_digest"], "evaluation": None,
            # The scoring contract is declared before the action: a feedback goal
            # opens an obligation, any other authorized goal owes none (§3).
            "obligation": "OPEN" if self.goal.kind == "feedback" else "NONE",
            "goal_epoch": copy.deepcopy(pending.get("goal_epoch")),
            "goal_channel": self.goal.result_channel,
            **({"goal_channels": list(self.goal.result_channels)}
               if self.goal.feedback_channels else {}),
            "lesson_id": pending.get("lesson_id"),
            "selection": copy.deepcopy(pending.get("selection")),
            "step": staged.step_index,
        }
        if comparison_actions is not None:
            records[pending["id"]]["comparison_actions"] = comparison_actions
            records[pending["id"]]["comparison_selection"] = comparison_selection
        if trial_failure is not None and self.cohort_baseline is not None:
            # REJECT converges live and the baseline on this one learned Core.
            # Every still-unscored record therefore belongs to that same native
            # graph; save the view once, without learning the real result twice.
            cohort_contexts = {
                identity: copy.deepcopy(record["context"])
                for identity, record in records.items() if record["evaluation"] is None}
            _, cohort_stage = self._save_growth_baseline(None, staged, staged)
        organ_state = self._settled_organ_state([pending["id"]])
        protected = {"records": records, "organ": organ_state, "growth_trial": trial,
                     "cohort_contexts": cohort_contexts}
        if trial_failure is not None:
            protected["rewrite_status"] = trial_failure
        self._commit(core=staged, budget=self.remaining_budget - number(pending["cost"]),
                     protected=protected, cohort_stage=cohort_stage,
                     halted=self._halt_after_result())
        if isinstance(pending.get("accepted"), dict):
            DEFAULT_CREDIT_STORE.release(pending["accepted"]["reserve"])
        record = {"step": self.core.step_index, "predictions": pending["predictions"],
                "actions": pending["actions"], "effects": pending["result"],
                "error": error, "budget": str(self.remaining_budget),
                "nodes": self.core.node_count, "edges": self.core.edge_count,
                "learning_updated": pending["learn"], "state_digest": self.core.state_digest()}
        record["command_id"] = pending["id"]
        record["fallback"] = pending.get("fallback", False)
        record["selection"] = copy.deepcopy(pending.get("selection"))
        record["experience"] = experience_result
        if pending.get("decision") is not None:
            record["decision"] = copy.deepcopy(pending["decision"])
        # Feedback completes the experience only when its trusted evaluation
        # arrives. Search then, once, with the original action context settled.
        if self.halted is None and (self.contract is not None or (self.future is not None
                and self.goal.history is not None and self.goal.kind != "feedback")):
            record["rewrite"] = self.develop(roll=False)
        return record

    @causal_entry
    def reconcile_pending(self):
        if self.pending_effect is None:
            return {"status": "SETTLED"}
        if "result" in self.pending_effect:
            return {"status": "SETTLED", "record": self._finish_effect()}
        query = getattr(self.organ, "query_command", None)
        response = exchange(self, "query", lambda: query(self.pending_effect["id"]),
                            command_id=self.pending_effect["id"]) if query else {"status": "unknown"}
        if response.get("status") == "done":
            values, event = self._observation(response["result"], self.sequence + 1, "action.result")
            self._commit(pending={**self.pending_effect, "result": values,
                                  "result_event": event.state_dict()}, advance=False,
                         halted=self._halt_after_result())
            return {"status": "SETTLED", "record": self._finish_effect()}
        if response.get("status") == "not_executed":
            command_id = self.pending_effect["id"]
            if self._installed(self.pending_effect):
                self._withdraw_installed()
            else:
                self._commit(pending=None, halted=None, advance=False)
            return {"status": "CANCELLED", "command_id": command_id}
        if response.get("status") == "started" and self._installed(self.pending_effect):
            # A reliable organ receipt says the accepted act is still running:
            # the outcome is not unknown, so recovery need not stop thinking.
            if self.halted == capacity_contract()["pending_recovery_halt"]:
                self._commit(pending=self.pending_effect, halted=None, advance=False)
            return {"status": "IN_FLIGHT", "command_id": self.pending_effect["id"]}
        return {"status": "UNRESOLVED", "command_id": self.pending_effect["id"]}

    def _withdraw_installed(self):
        """The organ never executed an accepted command. The life lived since
        acceptance stays; only the unanswered prediction is dropped. The Clock
        that chose the act became life and is charged, the unexecuted act is not."""
        pending = self.pending_effect
        staged = self.core.clone()
        staged.withdraw_prediction()
        self._event(staged, "action.not_executed", {"command_id": pending["id"]},
                    self.spec.organ_id)
        cohort_stage = None
        if self.cohort_baseline is not None:
            baseline = self._concurrent_baseline()
            baseline.withdraw_prediction()
            _, cohort_stage = self._save_growth_baseline(None, baseline, staged)
        cost = number(self.core.config.tick_cost) + number(pending["comparison_cost"])
        self._commit(core=staged, budget=self.remaining_budget - cost, cohort_stage=cohort_stage,
                     halted=self._halt_after_result())
        DEFAULT_CREDIT_STORE.release(pending["accepted"]["reserve"])

    def rewrite_certificate_context(self):
        """Bind a proof to the complete current protected snapshot, not just c.

        ``rule_call_contract`` captures the per-role fuel allocation and the
        selection-input specification in effect when the certificate was issued.
        A changed contract (e.g. a different ``machine_fuel`` or a modified
        selection input set) produces a different context digest, which
        automatically invalidates certificates issued under the old contract.
        ``capacity_contract`` likewise binds the byte-admission rules of the
        simulated continuation, including rejection before external execution.
        """
        return {"runtime_digest": self.state_digest(), "execution": self.birth.execution,
                "goal_digest": self.goal.digest, "goal_epoch": copy.deepcopy(self.goal_epoch),
                "scope": "bounded-computation-only",
                "rule_call_contract": self.core.rule_call_contract(),
                "capacity_contract": capacity_contract(),
                "future_value_contract": future_value_contract()}

    def _rewrite_quantum(self, contract):
        transitions = (3 * sum(len(item["trace"]) for item in contract.samples)
                       if contract.entry == "feedback" else
                       (3 if contract.entry == "behavior" else 1) * len(contract.samples))
        logical = 2 * transitions * contract.fuel
        proof = min(4_000_000, logical * (self.core.node_count + self.core.edge_count + 1))
        return logical, proof, 2 * self.core.config.encoding_capacity

    def _rewrite_barrier(self, proposal):
        """Safety commit boundary for a credit-epoch-changing rewrite (protocol §3).

        A graph edit zero-resets the eligibility epoch, so the commit (and its
        reject) must not strand an unresolved external effect or a running frame
        whose address bindings the edit would break. OPEN obligations are
        re-established under the declared initial-trace rule (x preserved, E reset
        to zero, never the current advanced E), so they need no impossible old-E
        transport. Ordinary numeric learning, perception and memory writes are not
        epoch changes and are never stopped by this barrier.
        """
        if self.pending_effect is not None:
            raise GateError("rewrite barrier: settle the unresolved external effect first")
        graph_ops = [op for op in proposal.operations
                     if op["op"] in ("add_node", "delete_node", "connect", "disconnect")]
        if not graph_ops:
            return
        if self.core.learning_state is not None and not self.core.learning_state["halted"]:
            raise GateError("rewrite barrier: finish or migrate the running learning computation")
        for op in graph_ops:
            if op["op"] != "delete_node":
                continue
            index = op["node"]
            if type(index) is not int or not 0 <= index < self.core.node_count:
                raise GateError("rewrite barrier: delete_node addresses an absent node")
            frame = self.core.nodes[index].machine_state
            if frame is not None and not frame["halted"]:
                raise GateError("rewrite barrier: cannot discard an unfinished computation")

    def commit_rewrite(self, proposal, certificate=None, *,
                       search_request_id=None, search_context=None):
        self._ready()
        proof_frontier()
        if self.goal.history is not None:
            return self._commit_future_rewrite(
                proposal, certificate,
                search_request_id=search_request_id,
                search_context=search_context)
        contract = self._rewrite_context()
        if contract is None:
            raise GateError("no actual feedback or authorized finite evaluation context")
        proposal = copy.deepcopy(proposal)
        if proposal.base_digest != self.core.state_digest():
            raise ValueError("stale rewrite base state")
        self._rewrite_barrier(proposal)
        unit = number(self.core.config.tick_cost) / self.core.config.machine_fuel
        reserve = self._rewrite_reserve(contract)
        if self.remaining_budget < reserve:
            raise GateError("insufficient verification reserve")
        snapshot = self.rewrite_certificate_context()
        logical, proof_limit, byte_limit = self._rewrite_quantum(contract)
        produced = 0
        certificate = proposal.certificate if certificate is None else certificate
        try:
            if certificate is None:
                certificate = certify_rewrite(
                    self.core, proposal, contract, context=snapshot,
                    byte_limit=byte_limit, step_limit=proof_limit)
                produced = logical + certificate["proof_steps"]
            selection = reference_select(
                self.core, contract,
                [{"operations": proposal.operations, "certificate": certificate,
                  "source": proposal.source}],
                context=snapshot, encoding_bound=byte_limit, step_limit=proof_limit)
        except (ProofError, ValueError, KeyError, TypeError, IndexError,
                OverflowError, RecursionError):
            selection = {"status": "NO_CERT", "claims": [], "proof_steps": proof_limit}
            produced = logical + proof_limit
        if not selection["claims"]:
            spent = ((produced + logical + selection["proof_steps"]) * unit
                     + number(self.core.config.tick_cost))
            result = {"accepted": False, "status": "INVALID_CERTIFICATE",
                      "verification_cost": str(spent), "source": proposal.source,
                      "operations_digest": sha256_json(proposal.operations)}
            if search_request_id is not None:
                result["search_request_id"] = search_request_id
            staged = self.core.clone()
            staged.record_growth_result(proposal, accepted=False,
                                        reason=result["status"], cost=spent)
            self._commit(core=staged, budget=self.remaining_budget - spent,
                         protected={"rewrite_due": None, "rewrite_status": result})
            return result
        expected = selection["claims"][0]
        if expected["goal_digest"] != self.goal.digest:
            raise GateError("rewrite evaluation differs from the authorized goal")
        accepted = selection["status"] == "CERTIFIED"
        spent = ((produced + logical + selection["proof_steps"]) * unit
                 + number(self.core.config.tick_cost)
                 + (number(expected["migration_bytes"]) / 65536
                    * number(self.core.config.tick_cost) if accepted else 0))
        candidate = self.core.rewrite_candidate(proposal) if accepted else self.core
        if accepted and expected["scope"] != "bounded-computation-only":
            raise GateError("no certified safety semantics for this rewrite scope")
        if accepted and (candidate.state_digest() != expected["candidate_digest"]
                         or not candidate.same_history(self.core)
                         or candidate.evidence != self.core.evidence
                         or candidate.search_cursor != self.core.search_cursor):
            raise GateError("rewrite lost experience or its certified context")
        records = (migration_records(self, proposal.operations) if accepted
                   else thaw_json(self._records))
        status = ("ACCEPTED" if accepted else "REPLAY_EVIDENCE_ONLY"
                  if not expected.get("deployment_admissible", True) else "NOT_IMPROVED")
        result = {"accepted": accepted, "status": status,
                  "certificate": expected, "verification_cost": str(spent),
                  "source": proposal.source,
                  "operations_digest": sha256_json(proposal.operations)}
        if search_request_id is not None:
            result["search_request_id"] = search_request_id
        rewrite_audit = self.rewrite_audit
        if accepted:
            rewrite_audit = self._record_rewrite_audit({
                "sequence": self.sequence + 1,
                "operations": copy.deepcopy(proposal.operations),
                "operations_digest": sha256_json(proposal.operations),
                "certificate_digest": sha256_json(expected),
                "cost": str(spent),
                "migration_bytes": expected["migration_bytes"],
                "goal_digest": self.goal.digest,
                "goal_epoch": copy.deepcopy(self.goal_epoch),
                "certificate": copy.deepcopy(expected),
                "artifact": None,
                "source": proposal.source,
            })
        if self.rewrite_certificate_context() != snapshot:
            raise GateError("rewrite certificate snapshot changed before commit")
        candidate = candidate.clone() if candidate is self.core else candidate
        candidate.record_growth_result(proposal, accepted=accepted, reason=status, cost=spent)
        protected = {"records": records, "rewrite_due": None, "rewrite_status": result}
        if accepted:
            protected["growth_trial"] = None
            if self.growth_trial is not None:
                # A certified live migration ends the comparison without inventing
                # a brain-negative verdict. The persistent baseline keeps its own
                # graph and every still-unscored native context becomes IDLE-owned.
                protected["cohort_contexts"] = {
                    identity: copy.deepcopy(context)
                    for identity, context in self.growth_trial["contexts"].items()
                    if identity in records and records[identity]["evaluation"] is None}
        if rewrite_audit:
            protected["rewrite_audit"] = rewrite_audit
        self._commit(core=candidate, budget=self.remaining_budget - spent,
                     protected=protected)
        return result


    def _rewrite_reserve(self, contract):
        logical, proof, _ = self._rewrite_quantum(contract)
        unit = number(self.core.config.tick_cost) / self.core.config.machine_fuel
        return (2 * (logical + proof) * unit
                + (1 + number(self.core.config.encoding_capacity) / 65536)
                * number(self.core.config.tick_cost))

    def _commit_future_rewrite(self, proposal, certificate=None, *,
                               search_request_id=None, search_context=None):
        """The same atomic commit outlet, using future rather than replay J."""
        if self.future is None:
            raise GateError("an authorized causal PriorSpec is required")
        if proposal.base_digest != self.core.state_digest():
            raise GateError("stale rewrite base state")
        try:
            candidate = self.core.rewrite_candidate(proposal)
        except (ProofError, ValueError, TypeError, KeyError, IndexError,
                OverflowError, RecursionError) as exc:
            if search_context is None:
                raise
            result = self._search_final_result(
                status="INVALID_CANDIDATE", search_context=search_context,
                proposal=proposal, reason=type(exc).__name__)
            staged = self.core.clone()
            staged.record_growth_result(proposal, accepted=False,
                                        reason=result["status"], cost=0)
            self._commit(core=staged, advance=False, protected={"rewrite_status": result})
            return result
        spent = deployment_cost(self, candidate)
        if spent > self.remaining_budget:
            raise GateError("insufficient future proof and migration reserve")
        snapshot = self.rewrite_certificate_context()
        certificate = proposal.certificate if certificate is None else certificate
        screening = None
        failure = None
        producing = certificate is None
        try:
            if certificate is None:
                certificate = certify_future(self, proposal)
                if (certificate.get("strict_improvement") is False
                        and number(certificate["rewrite_bounds"][0])
                        <= number(certificate["keep_bounds"][1])):
                    screening = {
                        key: copy.deepcopy(certificate[key]) for key in (
                            "keep_bounds", "rewrite_bounds", "support", "frontiers",
                            "strict_improvement", "proof_steps", "quantum", "context_digest")}
                    screening.update(proof_checked=False, evidence_kind="generator_diagnostic")
            selected = ({"status": "NO_CERT", "claims": []} if screening is not None else
                        select_future(self, [{"operations": proposal.operations,
                                             "certificate": certificate,
                                             "source": proposal.source}]))
        except (ProofError, ValueError, TypeError, KeyError, IndexError,
                OverflowError, RecursionError) as exc:
            failure = {"type": type(exc).__name__, "message": str(exc)}
            selected = {"status": "NO_CERT", "claims": []}
        accepted = selected["status"] == "CERTIFIED"
        claim = selected.get("certificate") or next(iter(selected["claims"]), None)
        evidence = claim if claim is not None else screening
        evidence_kind = ("checked_certificate" if claim is not None else
                         "generator_diagnostic" if screening is not None else "no_checked_certificate")
        if evidence is not None:
            if evidence["support"]["status"] != "VALID":
                reason = evidence["support"]["status"]
            elif accepted:
                reason = "CERTIFIED_STRICT_IMPROVEMENT"
            elif number(evidence["rewrite_bounds"][1]) <= number(evidence["keep_bounds"][0]):
                reason = ("PROVEN_NON_IMPROVEMENT" if claim is not None
                          else "GENERATOR_NON_IMPROVEMENT_BOUND")
            else:
                reason = ("STRICT_IMPROVEMENT_NOT_ESTABLISHED" if claim is not None
                          else "GENERATOR_BOUNDS_OVERLAP")
        else:
            reason = "PROOF_PRODUCTION_FAILED" if producing and failure else "CERTIFICATE_NOT_VERIFIED"
        if self.rewrite_certificate_context() != snapshot:
            raise GateError("future certificate life context changed before commit")
        if accepted:
            if (claim["candidate_digest"] != candidate.state_digest()
                    or claim["scope"] != "bounded-computation-only"
                    or not number(claim["rewrite_bounds"][0]) > number(claim["keep_bounds"][1])
                    or claim["goal_digest"] != self.goal.digest):
                raise GateError("future claim does not authorize this migration")
            records = migration_records(self, proposal.operations)
            staged = candidate
            rewrite_audit = self._record_rewrite_audit({
                "sequence": self.sequence + 1,
                "operations": copy.deepcopy(proposal.operations),
                "operations_digest": sha256_json(proposal.operations),
                "certificate_digest": sha256_json(claim),
                "cost": str(spent),
                "migration_bytes": claim["migration_bytes"],
                "goal_digest": self.goal.digest,
                "goal_epoch": copy.deepcopy(self.goal_epoch),
                "certificate": copy.deepcopy(claim),
                "artifact": None,
                "source": proposal.source,
            })
            event = {"operations_digest": sha256_json(proposal.operations),
                     "certificate_digest": sha256_json(claim),
                     "cost": str(spent), "migration_bytes": claim["migration_bytes"]}
            if len(canonical_bytes(proposal.operations)) <= 8192:
                event["operations"] = copy.deepcopy(proposal.operations)
            self._event(staged, "rewrite", event, "gate")
            status = "ACCEPTED"
        else:
            staged, records = self.core.clone(), self._records
            rewrite_audit = self.rewrite_audit
            quantum = FutureQuantum(**self.future["quantum"])
            spent = (2 * quantum.instructions * number(self.core.config.tick_cost)
                     / self.core.config.machine_fuel + number(self.core.config.tick_cost))
            status = ("NOT_IMPROVED" if claim is not None or screening is not None
                      else "INVALID_CERTIFICATE")
            self._event(staged, "rewrite.rejected",
                        {"operations_digest": sha256_json(proposal.operations),
                         "cost": str(spent), "status": status,
                         "source": proposal.source, "reason": reason,
                         "evidence_kind": evidence_kind, "proof_checked": claim is not None,
                         "value_evidence": ({key: copy.deepcopy(evidence[key]) for key in (
                             "keep_bounds", "rewrite_bounds", "support", "frontiers",
                             "strict_improvement", "proof_steps", "quantum", "context_digest")}
                             if evidence is not None else None),
                         "failure": failure}, "gate")
        result = {"accepted": accepted, "status": status, "certificate": claim,
                  "verification_cost": str(spent), "proof_checked": claim is not None,
                  "reason": reason, "evidence_kind": evidence_kind,
                  "source": proposal.source,
                  "operations_digest": sha256_json(proposal.operations)}
        if screening is not None:
            result["screening"] = screening
        if failure is not None:
            result["failure"] = failure
        # Merge search-context fields into the final result so one _commit
        # persists both the rewrite outcome and the search identity/binding.
        _eff_id = (search_context.get("search_request_id") if search_context
                   else search_request_id)
        if _eff_id is not None:
            result["search_request_id"] = _eff_id
        if search_context is not None:
            for _k in ("search_request_id", "search_request_digest", "authorization_request_id",
                       "authorization_request_digest", "goal_digest", "goal_epoch",
                       "prior_digest", "quantum_digest", "anchor", "anchor_digest",
                       "journal_digest", "candidate_digest",
                       "candidate_generated", "cursor_after_generation",
                       "generation_cost"):
                if _k in search_context:
                    result[_k] = copy.deepcopy(search_context[_k])
            result["certification_cost"] = str(spent)
        staged.record_growth_result(proposal, accepted=accepted, reason=reason, cost=spent)
        protected = {"records": records, "rewrite_due": None, "rewrite_status": result}
        if accepted:
            protected["growth_trial"] = None
            if self.growth_trial is not None:
                # A certified live migration ends the comparison without inventing
                # a brain-negative verdict. The persistent baseline keeps its own
                # graph and every still-unscored native context becomes IDLE-owned.
                protected["cohort_contexts"] = {
                    identity: copy.deepcopy(context)
                    for identity, context in self.growth_trial["contexts"].items()
                    if identity in records and records[identity]["evaluation"] is None}
        if rewrite_audit:
            protected["rewrite_audit"] = rewrite_audit
        self._commit(core=staged, budget=self.remaining_budget - spent,
                     protected=protected)
        return result



    def _search_final_result_from_status(self, rs):
        """Return a copy of a saved final search result for idempotent replay."""
        return thaw_json(rs)

    def _search_final_result(self, *, status, search_context=None,
                             proposal=None, candidate_digest=None,
                             cursor_after=None, generation_cost=None,
                             certification_cost=None, candidate_generated=None,
                             reason=None):
        """Build a canonical final search-result dict for future-course searches."""
        prior_digest = None
        quantum_digest = None
        if self.future is not None:
            prior_digest = PriorSpec(**self.future["prior"]).digest
            quantum_digest = sha256_json(
                FutureQuantum(**self.future["quantum"]).state_dict())
        result = {
            "accepted": status == "ACCEPTED",
            "status": status,
            "search_request_id": (search_context.get("search_request_id")
                                  if search_context else None),
            "search_request_digest": (search_context.get("search_request_digest")
                                      if search_context else None),
            "authorization_request_id": (search_context.get("authorization_request_id")
                                         if search_context else None),
            "authorization_request_digest": (
                search_context.get("authorization_request_digest")
                if search_context else None),
            "goal_digest": self.goal.digest,
            "goal_epoch": copy.deepcopy(self.goal_epoch),
            "prior_digest": prior_digest,
            "quantum_digest": quantum_digest,
            "anchor": self.future["anchor"] if self.future is not None else None,
            "anchor_digest": self.future["anchor_digest"] if self.future is not None else None,
            "journal_digest": (sha256_json(self.future["journal"])
                               if self.future is not None else None),
            "candidate_digest": candidate_digest,
            "candidate_generated": (
                candidate_generated if candidate_generated is not None
                else proposal is not None),
            "cursor_after_generation": cursor_after,
            "generation_cost": generation_cost,
            "certification_cost": certification_cost,
            "source": proposal.source if proposal is not None else None,
            "operations_digest": (sha256_json(proposal.operations)
                                  if proposal is not None else None),
        }
        # Explicit arguments override context; omitted evidence never erases it.
        for key in ("candidate_digest", "cursor_after_generation", "generation_cost",
                    "certification_cost", "source", "operations_digest"):
            if result[key] is None and search_context is not None:
                result[key] = copy.deepcopy(search_context.get(key))
        if candidate_generated is None and search_context is not None:
            result["candidate_generated"] = search_context.get(
                "candidate_generated", result["candidate_generated"])
        if reason is not None:
            result["reason"] = reason
        return result

    @staticmethod
    def _validate_search_request(search_request):
        """Explicit requests require complete identity; None is internal only."""
        fields = {"request_id", "authorization_request_id",
                  "authorization_request_digest", "expected_state_digest"}
        if not isinstance(search_request, dict) or set(search_request) != fields:
            raise GateError("search_request requires exactly four identity and binding fields")
        for key in fields:
            value = search_request.get(key)
            if not isinstance(value, str) or not value.strip():
                raise GateError(f"search_request requires non-empty {key}")
            if key.endswith("digest") and (len(value) != 64 or any(
                    char not in "0123456789abcdef" for char in value)):
                raise GateError(f"search_request has invalid {key}")

    def _search_bindings_match(self, saved_rs, search_request):
        """Validate saved request identity and live pending-candidate bindings."""
        if not isinstance(saved_rs, dict):
            return False
        saved_proposal = saved_rs.get("proposal")
        if not isinstance(saved_proposal, dict) or "search_request" not in saved_rs:
            return False
        saved_request = saved_rs["search_request"]
        if search_request is None:
            if (saved_request is not None or saved_rs.get("search_request_id") is not None
                    or saved_rs.get("search_request_digest") is not None
                    or saved_rs.get("authorization_request_id") is not None
                    or saved_rs.get("authorization_request_digest") is not None):
                return False
        else:
            self._validate_search_request(saved_request)
            digest = sha256_json(search_request)
            if (sha256_json(saved_request) != digest
                    or saved_rs.get("search_request_digest") != digest
                    or saved_rs.get("search_request_id") != search_request["request_id"]
                    or ("authorization_request_id" in saved_rs and
                        saved_rs["authorization_request_id"] != search_request["authorization_request_id"])
                    or ("authorization_request_digest" in saved_rs and
                        saved_rs["authorization_request_digest"] != search_request["authorization_request_digest"])):
                return False
            self._verify_search_request_binding(saved_request, check_state=False)
        return (
            self.future is not None
            and saved_proposal.get("base_digest") == self.core.state_digest()
            and saved_rs.get("goal_digest") == self.goal.digest
            and saved_rs.get("goal_epoch") == self.goal_epoch
            and saved_rs.get("prior_digest") == PriorSpec(**self.future["prior"]).digest
            and saved_rs.get("quantum_digest") == sha256_json(FutureQuantum(**self.future["quantum"]).state_dict())
            and saved_rs.get("anchor", self.future["anchor"]) == self.future["anchor"]
            and saved_rs.get("anchor_digest", self.future["anchor_digest"]) == self.future["anchor_digest"]
            and saved_rs.get("journal_digest") == sha256_json(self.future["journal"])
            and saved_rs.get("cursor_after_generation") == self.core.search_cursor
            and saved_rs.get("source", saved_proposal.get("source")) == saved_proposal.get("source")
            and saved_rs.get("operations_digest", sha256_json(saved_proposal.get("operations")))
                == sha256_json(saved_proposal.get("operations"))
        )

    def _verify_search_request_binding(self, search_request, *, check_state=True):
        """Bind authorization to the live course, not merely a historical ID."""
        self._validate_search_request(search_request)
        for event in self.core.iter_history_reversed():
            if event.get("type") != "prior":
                continue
            ev = event.get("payload") or {}
            if ev.get("request_id") == search_request["authorization_request_id"]:
                break
        else:
            raise GateError("search_request authorization is not in the event history")
        if ev.get("request_digest") != search_request["authorization_request_digest"]:
            raise GateError("search_request authorization_request_digest does not match the stored prior event")
        if self.future is None:
            raise GateError("search_request has no current future authorization")
        bindings = {
            "anchor": self.future["anchor"], "anchor_digest": self.future["anchor_digest"],
            "prior_digest": PriorSpec(**self.future["prior"]).digest,
            "quantum_digest": sha256_json(FutureQuantum(**self.future["quantum"]).state_dict()),
            "goal_digest": self.goal.digest, "goal_epoch": self.goal_epoch,
        }
        if any(key not in ev or ev[key] != value for key, value in bindings.items()):
            raise GateError("search_request authorization does not match the current course binding")
        if check_state and search_request["expected_state_digest"] != self.state_digest():
            raise GateError("search_request expected_state_digest does not match the live state")

    def _search_reserve_result(self, context, required, *, pending):
        """A pause is not permission to start a lesson; preserve all evidence."""
        result = self._search_final_result(status="INSUFFICIENT_RESERVE", search_context=context)
        result.update(paused=True, candidate_pending=pending,
                      required=str(required), available=str(self.remaining_budget))
        return result

    def _future_search_reserve(self):
        """Reserve generation, bounded proof work and maximum migration bytes."""
        quantum = FutureQuantum(**self.future["quantum"])
        cost = number(self.core.config.tick_cost)
        return (2 * quantum.instructions * cost / self.core.config.machine_fuel
                + (2 + number(self.core.config.encoding_capacity) / 65536) * cost)

    def _search_future_once(self, *, search_request=None):
        """Search one candidate under an authorized causal prior.

        search_request: dict with request_id, authorization_request_id,
          authorization_request_digest, expected_state_digest.
          None for internal post-feedback searches.
        """
        if search_request is not None:
            self._validate_search_request(search_request)
        quantum = FutureQuantum(**self.future["quantum"])
        prior = PriorSpec(**self.future["prior"])
        search_request_id = (search_request.get("request_id")
                             if search_request is not None else None)
        search_request_digest = (sha256_json(search_request)
                                 if search_request is not None else None)
        _ctx_base = {
            "search_request_id": search_request_id,
            "search_request_digest": search_request_digest,
            "authorization_request_id": (
                search_request.get("authorization_request_id")
                if search_request is not None else None),
            "authorization_request_digest": (
                search_request.get("authorization_request_digest")
                if search_request is not None else None),
        }

        _rs = self.rewrite_status
        if isinstance(_rs, dict):
            _status = _rs.get("status")
            # Case A: same request already has a final result.
            if _status in ("NO_CERT", "INVALID_CANDIDATE", "NOT_IMPROVED",
                           "INVALID_CERTIFICATE", "ACCEPTED",
                           "INSUFFICIENT_RESERVE"):
                saved_id = _rs.get("search_request_id")
                if search_request is not None and saved_id == search_request_id:
                    if _rs.get("search_request_digest") != search_request_digest:
                        raise GateError(
                            "search_once: final result exists for this "
                            "search_request_id with different content")
                    return self._search_final_result_from_status(_rs)
            # Case B: CANDIDATE_PENDING with matching bindings.
            if _status == "CANDIDATE_PENDING":
                if self._search_bindings_match(_rs, search_request):
                    try:
                        _saved = _rs["proposal"]
                        proposal = RewriteProposal(
                            _saved["base_digest"], copy.deepcopy(_saved["operations"]),
                            copy.deepcopy(_saved["certificate"]), _saved["source"])
                        candidate = self.core.rewrite_candidate(proposal)
                        if candidate.state_digest() != _rs.get("candidate_digest"):
                            raise GateError("search_once: pending candidate_digest mismatch")
                    except (ProofError, ValueError, TypeError, KeyError, IndexError,
                            OverflowError, RecursionError) as exc:
                        raise GateError("search_once: invalid saved pending candidate") from exc
                    # Older pending records store identities inside search_request
                    # and provenance inside proposal. Derive only these known facts.
                    pending_context = {
                        **_rs, **_ctx_base, "source": proposal.source,
                        "operations_digest": sha256_json(proposal.operations),
                        "candidate_generated": True,
                        "certification_cost": _rs.get("certification_cost", "0"),
                        "anchor": self.future["anchor"],
                        "anchor_digest": self.future["anchor_digest"],
                    }
                    required = deployment_cost(self, candidate)
                    if self.remaining_budget < required:
                        return self._search_reserve_result(pending_context, required, pending=True)
                    return self.commit_rewrite(
                        proposal, search_request_id=search_request_id, search_context=pending_context)
                # Bindings mismatch: preserve original candidate, reject call.
                raise GateError(
                    "search_once: a candidate is already pending for a "
                    "different request or binding; call rejected to preserve "
                    "the existing candidate")

        # --- New search: verify full reserve (generation + certification) ---
        if search_request is not None:
            self._verify_search_request_binding(search_request)
        reserve = self._future_search_reserve()
        if self.remaining_budget < reserve:
            _ctx_base.update(candidate_generated=False, cursor_after_generation=self.core.search_cursor,
                             generation_cost="0", certification_cost="0")
            result = self._search_reserve_result(_ctx_base, reserve, pending=False)
            self._commit(advance=False, protected={"rewrite_status": result})
            return result
        staged = self.core.clone()
        proposal = None
        candidate_digest = None
        invalid = None
        try:
            proposal = staged.next_rewrite(None)
            if proposal is not None:
                candidate = staged.rewrite_candidate(proposal)
                candidate_digest = candidate.state_digest()
        except (ProofError, ValueError, TypeError, KeyError, IndexError,
                OverflowError, RecursionError) as exc:
            invalid = type(exc).__name__
        search_ctx = {
            **_ctx_base, "goal_digest": self.goal.digest,
            "goal_epoch": copy.deepcopy(self.goal_epoch), "prior_digest": prior.digest,
            "quantum_digest": sha256_json(quantum.state_dict()),
            "anchor": self.future["anchor"], "anchor_digest": self.future["anchor_digest"],
            "journal_digest": sha256_json(self.future["journal"]),
            "candidate_digest": candidate_digest, "candidate_generated": proposal is not None,
            "cursor_after_generation": staged.search_cursor,
            "generation_cost": str(number(staged.config.tick_cost)), "certification_cost": "0",
            "source": proposal.source if proposal is not None else None,
            "operations_digest": sha256_json(proposal.operations) if proposal is not None else None,
        }
        if proposal is None or invalid is not None:
            result = self._search_final_result(
                status="INVALID_CANDIDATE" if invalid else "NO_CERT",
                search_context=search_ctx, proposal=proposal, reason=invalid)
            if proposal is not None:
                staged.record_growth_result(proposal, accepted=False,
                                            reason=result["status"],
                                            cost=number(staged.config.tick_cost))
        else:
            result = {
                **search_ctx, "accepted": False, "status": "CANDIDATE_PENDING",
                "search_request": copy.deepcopy(search_request),
                "proposal": {"base_digest": proposal.base_digest,
                             "operations": copy.deepcopy(proposal.operations),
                             "certificate": copy.deepcopy(proposal.certificate), "source": proposal.source},
            }
        self._commit(core=staged, budget=self.remaining_budget - number(staged.config.tick_cost),
                     protected={"rewrite_due": None, "rewrite_status": result})
        if result["status"] != "CANDIDATE_PENDING":
            return self._search_final_result_from_status(result)
        required = deployment_cost(self, candidate)
        if self.remaining_budget < required:
            return self._search_reserve_result(result, required, pending=True)
        return self.commit_rewrite(proposal, search_request_id=search_request_id,
                                   search_context=search_ctx)


    def search_once(self, *, search_request=None):
        if search_request is not None:
            self._validate_search_request(search_request)
            if self.goal.history is None or self.future is None:
                raise GateError("search_request requires an authorized future course")
        self._ready()
        if self.goal.history is not None and self.future is not None:
            return self._search_future_once(search_request=search_request)
        contract = self._rewrite_context()
        if contract is None:
            result = {"accepted": False, "status": (
                "FUTURE_PRIOR_REQUIRED" if self.goal.history is not None
                else "NO_SCORED_CONTEXT")}
            self._commit(advance=False, protected={"rewrite_due": None,
                                                   "rewrite_status": result})
            return result
        reserve = self._rewrite_reserve(contract) + number(self.core.config.tick_cost)
        if self.remaining_budget < reserve:
            result = {"accepted": False, "status": "INSUFFICIENT_RESERVE"}
            self._commit(advance=False, protected={"rewrite_status": result})
            return result
        candidate = self.core.clone()
        proposal = candidate.next_rewrite(contract)
        self._commit(core=candidate,
                     budget=self.remaining_budget - number(self.core.config.tick_cost),
                     protected={"rewrite_due": None,
                                "rewrite_status": {"accepted": False,
                                                   "status": "NO_CERT"}})
        if proposal is None:
            return {"accepted": False, "status": "NO_CERT"}
        try:
            candidate.rewrite_candidate(proposal)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            result = {"accepted": False, "status": "INVALID_CANDIDATE",
                      "reason": type(exc).__name__}
            self._commit(advance=False, protected={"rewrite_status": result})
            return result
        try:
            return self.commit_rewrite(proposal)
        except (GateError, ProofError, ValueError, KeyError, TypeError,
                IndexError, OverflowError) as exc:
            result = {"accepted": False, "status": "INVALID_CANDIDATE",
                      "reason": type(exc).__name__}
            spent = (self._rewrite_reserve(contract)
                     - number(self.core.config.encoding_capacity) / 65536
                     * number(self.core.config.tick_cost))
            self._commit(budget=self.remaining_budget - spent,
                         protected={"rewrite_status": result})
            return result

    def _internal_drive(self, core):
        """§2 input physics for an internal Clock: level wires hold the last real
        observation until a new one enters the state; pulse wires return to their
        declared neutral after their single event step. No new perception is
        invented (self-prediction is not sensing) and the organ latch is untouched."""
        declare = getattr(self.organ, "input_semantics", None)
        semantics = declare() if callable(declare) else {}
        held = core.last_observations
        drive = {}
        for channel in self.spec.observation_channels:
            entry = semantics.get(channel) or {}
            neutral = entry.get("neutral", 0.0)
            drive[channel] = (neutral if entry.get("kind") == "pulse"
                              else held.get(channel, neutral))
        return drive

    @staticmethod
    def _think_state_step(core, drive, inputs, fuel):
        """Run the one whole-graph forward for this Clock, reporting node 0's
        program outcome. A failed node program (Invalid/MemoryLimit) is a typed
        computation failure, not a crash of the internal opportunity."""
        try:
            result = core.state_step(drive, vm_inputs=inputs or {}, fuel=fuel)
            return result, result.status
        except ValueError as exc:
            message = str(exc)
            for status in ("Invalid", "MemoryLimit"):
                if message.endswith(f"computation returned {status}"):
                    return None, status
            raise

    def _advance_clock(self, staged, payload, *, fuel, inputs, cost, comparison_cost,
                       protected=None, sequence=None, carry=None, flush=None, publish=True):
        """The one full-graph Clock path shared by think, wait and decision wait.

        A multi-Clock think passes its in-memory continuation: ``sequence`` is the
        event clock base, ``carry`` holds the (trial, baseline) a previous Clock of
        the same call left, ``flush`` commits that in-memory progress before a
        pause commit, and ``publish=False`` defers the baseline view to the commit.
        The baseline steps before live (independent Cores, the same inputs), so a
        baseline failure pauses with live exactly at its pre-Clock state.
        """
        protected = dict(protected or {})
        self._checked_event_space(staged, 1)
        clock = Event((self.sequence if sequence is None else sequence) + 1,
                      "system", "clock", payload, "trusted.clock")
        staged.integrate_event(clock)
        drive = self._internal_drive(staged)
        baseline = trial = None
        if self.cohort_baseline is not None:
            if carry is not None and carry.get("state") is not None:
                trial, baseline = carry["state"]
            elif self.growth_trial is not None:
                trial, baseline = self._growth_baseline()
            else:
                trial, baseline = None, self._concurrent_baseline()
            self._checked_event_space(baseline, 1)
            baseline.integrate_event(clock)
            base_result, base_status = self._think_state_step(baseline, drive, inputs, fuel)
            baseline._state_stepped = False
            if base_status in ("Invalid", "MemoryLimit"):
                if flush is not None:
                    flush()
                reason = "cohort paused: baseline computation failed: " + base_status
                paused = self._pause_cohort(reason)
                pause_protected = dict(protected)
                pause_protected["growth_trial"] = paused
                self._commit(core=self.core, budget=self.remaining_budget - cost,
                             halted=reason, advance=False, protected=pause_protected,
                             pending=self.pending_effect)
                raise GateError(reason)
        result, status = self._think_state_step(staged, drive, inputs, fuel)
        staged._state_stepped = False
        trial_failure = None
        cohort_stage = None
        if baseline is not None:
            if trial is not None:
                trial["cost"] = str(number(trial["cost"]) + comparison_cost)
            failed = status in ("Invalid", "MemoryLimit")
            if publish or failed:
                trial, cohort_stage = self._save_growth_baseline(trial, baseline, staged)
            else:
                self._copy_life(staged, baseline)
            if carry is not None:
                carry["state"] = (trial, baseline)
            if trial is not None:
                if failed:
                    staged, records, trial_failure = self._finish_growth_trial(
                        staged, trial, self._records,
                        failure={"type": status, "message": "trial internal computation failed"})
                    result, status = base_result, base_status
                    protected.update(growth_trial=None, records=records,
                                     rewrite_status=trial_failure,
                                     cohort_contexts={
                                         identity: copy.deepcopy(record["context"])
                                         for identity, record in records.items()
                                         if record["evaluation"] is None})
                else:
                    protected["growth_trial"] = trial
            elif failed and not self._in_flight():
                # IDLE has no trial verdict to fabricate: the failed live frame
                # drains to the same already-forwarded persistent baseline. While
                # an accepted act is in flight the drain waits (§3 barrier: it
                # changes live's computation); the frame counts as one without a
                # baseline, exactly like a Core that has none.
                # As on REJECT, the unscored records now belong to the baseline
                # graph: they take its native contexts, keeping the real one.
                unscored = [identity for identity in self.cohort_contexts
                            if identity in self._records and self._records[identity]["evaluation"] is None]
                if unscored:
                    records = dict(protected.get("records", self._records))
                    for identity in unscored:
                        record = records[identity] = thaw_json(records[identity])
                        record.setdefault("original_context", copy.deepcopy(record["context"]))
                        record["context"] = copy.deepcopy(self.cohort_contexts[identity])
                    protected["records"] = records
                staged = baseline
                result, status = base_result, base_status
        return staged, result, status, protected, trial_failure, cohort_stage

    @causal_entry
    def think(self, inputs=None, *, fuel=None, clocks=1):
        """``clocks`` consecutive internal Clocks of one scheduled opportunity.

        The Clocks run in memory and commit after the first Clock, after each
        Young/Daly segment, at every boundary Clock (trial failure or baseline
        drain) and at the end. Each later segment's cost is debited, with a
        ``think_segment`` record, in the commit before it runs: a crash loses at
        most that already-paid segment, which restore books as crash loss. The
        first segment is one Clock, exactly the single-Clock loss of a plain
        think. Without a crash the trajectory equals ``clocks`` single thinks.
        """
        self._ready(in_flight=True)
        clocks = nonnegative_int(clocks)
        if clocks < 1:
            raise ValueError("think needs at least one Clock")
        fuel = self.core.config.machine_fuel if fuel is None else nonnegative_int(fuel)
        cost = number(self.core.config.tick_cost) * (1 + number(fuel) / self.core.config.machine_fuel)
        comparison_cost = (self.growth_comparison_cost()
                           * (1 + number(fuel) / self.core.config.machine_fuel))
        cost += comparison_cost
        if self._spendable_budget() < cost * clocks:
            raise GateError("insufficient internal compute budget")
        base_budget = self.remaining_budget
        staged = self.core.clone()
        carry = {} if clocks > 1 else None
        committed = pending = 0
        planned = 1
        protected = cohort_stage = None
        receipt, failures = None, []
        superseded, roots = (), None
        try:
            while committed + pending < clocks:

                def flush():
                    # Exact progress before a pause commit: no pre-debit remains,
                    # and the cached baseline object is rebuilt from its own view.
                    if pending or self.think_segment is not None:
                        stage = (None if cohort_stage is None else
                                 (cohort_stage[0], SeedCore.from_state_dict(cohort_stage[0])))
                        self._commit(core=staged, budget=base_budget - cost * (committed + pending),
                                     pending=self.pending_effect,
                                     protected={**(protected or {}), "think_segment": None},
                                     cohort_stage=stage, advance=pending)

                last = pending + 1 == planned or committed + pending + 1 == clocks
                started = time.perf_counter()
                staged, result, status, protected, trial_failure, cohort_stage = self._advance_clock(
                    staged, {}, fuel=fuel, inputs=inputs, cost=cost, comparison_cost=comparison_cost,
                    sequence=self.sequence + pending, carry=carry,
                    flush=flush if carry is not None else None,
                    publish=last or self.cohort_baseline is not None)
                self._clock_seconds = _accumulate(self._clock_seconds, time.perf_counter() - started)
                pending += 1
                receipt = {"status": status,
                           "outputs": result.outputs if result is not None else {},
                           "used": result.used if result is not None else 0}
                if trial_failure is not None:
                    receipt["trial_failure"] = trial_failure
                    failures.append(trial_failure)
                drained = carry is not None and carry.get("state", (None, None))[1] is staged
                if not (last or trial_failure is not None or drained):
                    if roots is None:
                        roots = collect_credit_cids(self._state_view())
                    superseded = self._retire_superseded(superseded, staged, carry, roots)
                    continue
                remaining = clocks - committed - pending
                following = self._segment_clocks(remaining) if remaining else 0
                segment = ({"sequence": self.sequence + pending, "clocks": following,
                            "cost": str(cost * following)} if following else None)
                started = time.perf_counter()
                self._commit(core=staged,
                             budget=base_budget - cost * (committed + pending + following),
                             pending=self.pending_effect,
                             protected={**protected, "think_segment": segment},
                             cohort_stage=cohort_stage, advance=pending)
                self._commit_seconds = _accumulate(self._commit_seconds,
                                                   time.perf_counter() - started)
                committed, pending, planned = committed + pending, 0, following
                superseded, roots = (), None
                if committed < clocks:
                    staged = self.core.clone()
                    carry = {}
        except BaseException:
            if self.think_segment is not None:
                # The paid segment did not finish: book it now, like restore would.
                # If this commit fails too, restore books it from the durable record.
                try:
                    self._commit(pending=self.pending_effect,
                                 protected={"think_segment": None,
                                            "clock_loss": self._booked_loss(
                                                self.clock_loss, self.think_segment)},
                                 advance=False)
                except Exception:
                    pass
            raise
        if clocks > 1:
            receipt = {**receipt, "clocks": clocks}
            if failures:
                receipt["trial_failures"] = failures
        return receipt

    @staticmethod
    def _booked_loss(booked, segment):
        """Clock-loss ledger after an unfinished pre-debited think segment."""
        booked = booked or {"segments": 0, "clocks": 0, "budget": "0"}
        return {"segments": booked["segments"] + 1,
                "clocks": booked["clocks"] + nonnegative_int(segment["clocks"]),
                "budget": str(number(booked["budget"]) + number(segment["cost"]))}

    def _segment_clocks(self, remaining):
        """Young/Daly interval W = sqrt(2*mu*C) in measured Clocks (protocol §11:82).

        C is this process's mean durable commit time and the Clock time is its
        mean in-memory Clock time; both are re-measured on every machine and
        never persisted. mu is the declared failure interval (R class). Without
        a durable store a crash loses everything anyway, so one segment remains.
        """
        if self.checkpoints is None:
            return remaining
        commit_total, commits = self._commit_seconds
        clock_total, steps = self._clock_seconds
        if not commits or not steps or clock_total <= 0:
            return 1
        interval = math.sqrt(2 * self.failure_interval * commit_total / commits)
        return max(1, min(remaining, int(interval / (clock_total / steps))))

    @staticmethod
    def _retire_superseded(previous, staged, carry, committed):
        """Drop the previous in-memory Clock's anchors once nothing references them.

        Only anchors no committed root names and no live CreditRef holds go; a
        content-equal anchor of the committed state stays.
        """
        current = [staged.credit_ref]
        state = carry.get("state") if carry is not None else None
        if state is not None:
            current.append(state[1].credit_ref)
        keep = {ref.cid for ref in current if ref is not None}
        DEFAULT_CREDIT_STORE.drop_unreferenced(
            [cid for cid in previous if cid not in keep and cid not in committed])
        return tuple(keep)

    def run_life(self, *, opportunities=1, resource_limit=None, trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS):
        """One opportunity is this same Core's think followed by cheap develop.

        This call neither invents teacher feedback nor executes an organ action.
        The caller supplies further opportunities, observations and authorized
        resources; the subject is not ended when this finite call returns.
        """
        opportunities = nonnegative_int(opportunities)
        spendable = self._spendable_budget()
        limit = spendable if resource_limit is None else min(spendable, number(resource_limit))
        if limit < 0:
            raise ValueError("life resource limit must be nonnegative")
        before, receipts = self.remaining_budget, []
        for _ in range(opportunities):
            available = limit - (before - self.remaining_budget)
            think_cost = 2 * (number(self.core.config.tick_cost) + self.growth_comparison_cost())
            if available < think_cost:
                break
            thought = self.think()
            available = limit - (before - self.remaining_budget)
            growth = self.develop(trial_feedbacks=trial_feedbacks,
                                  resource_limit=max(Fraction(0), available))
            receipts.append({"think": thought, "growth": growth})
        return {"status": "COMPLETED" if len(receipts) == opportunities else "INSUFFICIENT_BUDGET",
                "opportunities": len(receipts), "requested": opportunities,
                "cost": str(before - self.remaining_budget), "receipts": receipts}

    def _state_view(self):
        state = {
            "schema": 4, "core": self.core._state_view(), "capability": self.spec.state_dict(),
            "organ": self.organ.state_dict(), "initial_budget": str(self.initial_budget),
            "remaining_budget": str(self.remaining_budget), "goals": self.goals,
            "checkpoint_every": self.checkpoint_every, "halted": self.halted,
            "pending_effect": self.pending_effect, "sequence": self.sequence,
            "lesson_id": self.lesson_id,
            "contract": self.contract.state_dict() if self.contract else None,
            "risk": self.risk.state_dict(),
            "birth": self.birth.state_dict(), "goal": self.goal.state_dict(),
            "goal_epoch": self.goal_epoch,
            "records": self._records, "evaluations": self._evaluations, "grants": self.grants,
            "settled": self._settled,
            "resource_origin_budget": str(self.resource_origin_budget),
            "rewrite_episodes": self.rewrite_episodes,
            "rewrite_due": self.rewrite_due, "rewrite_status": self.rewrite_status,
        }
        if self.future is not None:
            state["future"] = self.future
        if self.decision is not None:
            state["decision"] = self.decision
        if self.think_segment is not None:
            state["think_segment"] = self.think_segment
        if self.clock_loss is not None:
            state["clock_loss"] = self.clock_loss
        if self.rewrite_audit:
            state["rewrite_audit"] = self.rewrite_audit
        if self.growth_trial is not None:
            state["growth_trial"] = self.growth_trial
        elif self.cohort_baseline is not None:
            state["cohort_baseline"] = self.cohort_baseline
        if self.cohort_contexts:
            state["cohort_contexts"] = self.cohort_contexts
        return freeze_json(state)

    def state_dict(self):
        return thaw_json(self._state_view())

    def state_digest(self):
        return sha256_json(self._state_view())

    def save_checkpoint(self):
        if not self.checkpoints:
            return None
        state = self._state_view()
        self._check_state_capacity(state)
        roots = collect_credit_cids(state)
        self._persist_credit_roots(roots)
        self._persist_history_roots(state)
        meta = self.checkpoints.snapshot(state, self.sequence)
        # The snapshot retired journal entries it contains; reclaim the objects
        # those entries were the last root of, on the same complete roots.
        try:
            self.last_credit_gc = DEFAULT_CREDIT_STORE.mark_and_sweep(roots)
        except Exception as exc:
            self.last_credit_gc = {"gc_error": f"{type(exc).__name__}: {exc}"}
        # §26.1: reclaim orphan history segments/index nodes/ctxmem left by
        # crashes or rejected candidates. Roots = live chain heads + index roots
        # + pinned ctxmem, plus every retained snapshot/journal's reachable set.
        heads, indexes, blobs = [], [], []
        for container, key in self._core_paths(state):
            core = container[key]
            segments = core.get("event_segments")
            if isinstance(segments, dict) and segments.get("head"):
                heads.append(segments["head"])
            frames = [node.get("machine_state") for node in core.get("nodes", ())]
            frames.append(core.get("learning_state"))
            for frame in frames:
                if isinstance(frame, dict) and isinstance(frame.get("context"), dict):
                    blobs.append(frame["context"]["memory"])
        settled = state.get("settled")
        if isinstance(settled, dict):
            if settled.get("head"):
                heads.append(settled["head"])
            if settled.get("index"):
                indexes.append(settled["index"])
        try:
            self.last_history_gc = DEFAULT_HISTORY_STORE.mark_and_sweep(
                segment_heads=heads, index_roots=indexes, blobs=blobs,
                collect=collect_history_cids)
        except Exception as exc:
            self.last_history_gc = {"gc_error": f"{type(exc).__name__}: {exc}"}
        return meta

    @staticmethod
    def _core_paths(state):
        """Every Core dict a runtime state carries, as (container, key) pairs."""
        paths = [(state, "core"), (state, "cohort_baseline")]
        if isinstance(state.get("growth_trial"), dict):
            paths.append((state["growth_trial"], "baseline"))
        if isinstance(state.get("pending_effect"), dict):
            paths += [(state["pending_effect"], "staged"), (state["pending_effect"], "baseline_staged")]
        return [(container, key) for container, key in paths
                if isinstance(container.get(key), dict)]

    def _upgrade_cores(self, state):
        """Schema-1 Core dicts -> schema 2 (packed archive -> history segments)."""
        for container, key in self._core_paths(state):
            if container[key].get("schema") == 1:
                container[key] = SeedCore.migrate_legacy_history(container[key])

    @staticmethod
    def _history_manifest(state):
        """Storage-independent digest of the live Core's whole history and the
        runtime's actual-action records and evaluations (§26.4)."""
        core = state["core"]
        if core.get("schema") == 1:
            archive = core.get("event_archive", "")
            events = [*(_legacy_archive_events(archive) if archive else []), *core["events"]]
        else:
            events = [*DEFAULT_HISTORY_STORE.events(core["event_segments"]["head"]), *core["events"]]
        records, evaluations = state["records"], state["evaluations"]
        settled = state.get("settled")
        if isinstance(settled, dict):
            records, evaluations = dict(records), dict(evaluations)
            for item in [*settled["tail"], *DEFAULT_HISTORY_STORE.settled_items(settled["head"])]:
                evaluations[item["evaluation_id"]] = item["evaluation"]
                records.update(item["records"])
        return sha256_json({"events": sha256_history(events), "records": records,
                            "evaluations": evaluations})

    def _migrate_history(self, state, *, authority):
        """§26.4: explicit, authorized schema 3 -> 4 history migration."""
        BirthSpec(**state["birth"]).authorize(authority)
        if state.get("pending_effect") is not None:
            raise GateError("history migration requires no pending external effect; reconcile first")
        state = thaw_json(state)
        before = self._history_manifest(state)
        self._upgrade_cores(state)
        after = self._history_manifest(state)
        if after != before:
            raise ValueError("history migration changed experience")
        sequence = state["sequence"] + 1
        segments = state["core"]["event_segments"]["segments"]
        receipt = Event(sequence, authority, "history.migrate",
                        {"from_schema": 3, "to_schema": 4, "before": before, "after": after,
                         "segments": segments}, authority)
        for container, key in self._core_paths(state):
            core = SeedCore.from_state_dict(container[key])
            self._event_space(core, 1)
            core.integrate_event(receipt)
            container[key] = core.state_dict()
        state.update(schema=4, sequence=sequence)
        return state

    def _adopt_legacy_birth(self, state, *, authority):
        """An explicit external authorization transports the old live computation."""
        self.birth.authorize(authority)
        state = copy.deepcopy(state)
        # The explicit adoption authorizes the history format conversion too.
        self._upgrade_cores(state)
        core = SeedCore.from_state_dict(state["core"])
        self.birth.validate(self.spec, core.config)
        original_budget = number(state["initial_budget"])
        if original_budget > number(self.birth.resources["budget"]):
            raise GateError("legacy budget exceeds the explicit birth authorization")
        if core.evidence["models"]:
            if canonical_bytes(core.evidence["models"]) != canonical_bytes(self.birth.prior["models"]):
                raise GateError("legacy prior needs a matching explicit birth contract")
        else:
            core.set_prior(self.birth.prior["models"], self.birth.prior["weights"])
        contract = FiniteContract(**state["contract"]) if state.get("contract") else None
        goal = (GoalSpec(**contract.goal) if contract else
                GoalSpec("targets", state["goals"], referent="Adopted authorized numerical target")
                if state["goals"] else GoalSpec())
        birth = replace(self.birth, goal=goal.state_dict(),
                        resources={**self.birth.resources, "budget": str(original_budget)})
        sequence = state.get("sequence", core.step_index) + 1
        adoption = Event(sequence, authority, "birth.adopt",
                         {"previous_schema": state["schema"], "epoch": birth.epoch}, authority)
        self._event_space(core, 1)
        core.integrate_event(adoption)
        state.update(schema=4, core=core.state_dict(), birth=birth.state_dict(),
                     goal=goal.state_dict(), records={}, evaluations={}, grants={},
                     settled={**EMPTY_SETTLED, "index": None, "tail": []},
                     resource_origin_budget=str(original_budget),
                     initial_budget=str(original_budget),
                     remaining_budget=str(number(state["remaining_budget"])),
                     sequence=sequence,
                     contract=contract.state_dict() if contract else None)
        pending = state.get("pending_effect")
        if pending is not None:
            staged = SeedCore.from_state_dict(pending["staged"])
            if not staged.evidence["models"]:
                staged.set_prior(birth.prior["models"], birth.prior["weights"])
            self._event_space(staged, 1)
            staged.integrate_event(adoption)
            pending.update(base_digest=core.state_digest(), staged=staged.state_dict(),
                           context=staged.capture_context(), goal_digest=goal.digest,
                           cost=str(number(pending["cost"])))
        return state

    def _verify_course_artifacts(self, events):
        """Validate future.closed/prior event artifacts within ``events`` (§26.2).

        Restore passes the current future evidence window; audit_history passes
        the full history. A missing or invalid artifact reference raises
        ValueError (the outer restore handler converts it)."""
        if self.checkpoints is None:
            return
        for event in events:
            kind = event.get("type")
            if kind == "future.closed":
                payload_data = event.get("payload", {})
                self._verify_close_artifact(
                    payload_data.get("artifact"),
                    expected={
                        "before_state_digest": payload_data.get("before_state_digest"),
                        "reason": payload_data.get("reason"),
                        "support": payload_data.get("support"),
                    })
            elif kind == "prior":
                payload_data = event.get("payload") or {}
                req_id = payload_data.get("request_id")
                req_digest = payload_data.get("request_digest")
                before_digest = payload_data.get("before_state_digest")
                handoff_required = payload_data.get(
                    "handoff_required", before_digest is not None)
                if not handoff_required:
                    continue
                handoff_ref = payload_data.get("handoff_artifact")
                if handoff_ref is None:
                    raise ValueError(
                        "prior event requires a handoff artifact but "
                        "has none; the departing course evidence is "
                        "missing")
                if req_id is not None and req_digest is None:
                    raise ValueError(
                        "prior event has request_id but missing "
                        "request_digest")
                try:
                    self._verify_handoff_artifact(
                        handoff_ref,
                        expected_request_id=req_id,
                        expected_before_state_digest=before_digest,
                        expected_request_digest=req_digest)
                except ValueError as exc:
                    raise ValueError(
                        f"prior event handoff artifact invalid: "
                        f"{exc}") from exc

    def audit_history(self):
        """§26.2: explicit O(lifetime) full-history validation.

        Decodes every event and settled segment of every Core in the state
        (semantic + pairwise chain-link checks), validates the unflushed tail,
        rebuilds the settled HAMT index from the cold segments and compares it to
        the stored root. Used for §12 migration, on-demand audit and the migration
        receipt. Raises HistoryValidationError on any illegal content.
        """
        store = DEFAULT_HISTORY_STORE
        state = self._state_view()
        event_segments = 0
        for container, key in self._core_paths(state):
            segments = container[key].get("event_segments")
            if isinstance(segments, dict) and segments["head"] is not None:
                head = segments["head"]
                while head is not None:
                    segment = store.resolve(head)
                    store.check_link(segment)
                    event_segments += 1
                    head = segment["prev"]
        settled = self._settled
        for item in settled["tail"]:
            _checked_settled(item)
        pairs, settled_segments = [], 0
        head = settled["head"]
        while head is not None:
            segment = store.resolve(head)
            store.check_link(segment)
            settled_segments += 1
            for position, item in enumerate(segment["items"]):
                location = (head, position)
                for cid in item["records"]:
                    pairs.append(("c:" + cid, location))
                pairs.append(("e:" + item["evaluation_id"], location))
                lesson = item["evaluation"].get("lesson_id")
                if lesson is not None:
                    pairs.append(("l:" + lesson, location))
            head = segment["prev"]
        rebuilt = Hamt(store).put_many(None, pairs)
        if rebuilt != settled["index"]:
            raise HistoryValidationError("settled index does not match its segments")
        # Full-history course artifact integrity (restore only checks the current
        # evidence window; out-of-window artifacts are audited here, §26.2).
        self._verify_course_artifacts(self.core.all_events())
        return {"event_segments": event_segments, "settled_segments": settled_segments,
                "settled_keys": len(pairs), "tail_items": len(settled["tail"])}

    def restore_latest(self, *, adopt_birth=False, migrate_history=False, authority="owner"):
        if self.checkpoints is None or (loaded := self.checkpoints.latest()) is None:
            return False
        state, meta = loaded
        adopted = False
        try:
            if state.get("schema") in (1, 2) and adopt_birth:
                state = self._adopt_legacy_birth(state, authority=authority)
                meta = {**meta, "step": state["sequence"]}
                adopted = True
            elif state.get("schema") == 3:
                # §26.4: a schema-3 history is converted only on explicit request.
                if not migrate_history:
                    raise ValueError("schema-3 runtime needs explicit history migration")
                state = self._migrate_history(state, authority=authority)
                meta = {**meta, "step": state["sequence"]}
                adopted = True
            if state.get("schema") != 4:
                raise ValueError("legacy runtime needs explicit birth migration")
            self._check_state_capacity(state)
            if canonical_bytes(state["capability"]) != canonical_bytes(self.spec.state_dict()):
                raise ValueError("checkpoint organ capability mismatch")
            core = SeedCore.from_state_dict(state["core"])
            birth = BirthSpec(**state["birth"])
            birth.validate(self.spec, core.config)
            goal = GoalSpec(**state["goal"])
            goal_epoch = self._goal_epoch(state.get("goal_epoch"), goal.digest, birth)
            future = copy.deepcopy(state.get("future"))
            check_future_state(future, core, self.spec, birth)
            likelihood_basis = _bind_likelihood(future, core)
            decision = check_decision_state(state.get("decision"), core, self.spec, birth,
                                            goal, goal_epoch, future)
            rewrite_audit = self._restore_rewrite_audit(state)
            # §26.2 scheme A: validate close/prior artifacts only within the
            # current future evidence window history[:needed] (the same prefix
            # check_future_state reads). Out-of-window artifacts do not affect
            # the current future; they are verified at transition and by
            # audit_history. needed = max(anchor, journal prefixes).
            needed = 0
            if isinstance(future, dict):
                needed = nonnegative_int(future.get("anchor", 0))
                for item in future.get("journal", []):
                    if isinstance(item, dict) and type(item.get("prefix")) is int:
                        needed = max(needed, item["prefix"])
            evidence_window = core.history_slice(0, needed)
            self._verify_course_artifacts(evidence_window)
            hot_records, hot_evaluations, grants = (copy.deepcopy(state[key])
                                            for key in ("records", "evaluations", "grants"))
            settled = copy.deepcopy(state.get("settled",
                                              {**EMPTY_SETTLED, "index": None, "tail": []}))
            # Scheme A (§26.2): validate the hot tables and the unflushed tail in
            # full at restore; cold segments are validated on first use (resolve
            # + LifeMap cross-key), not decoded here. The settled head segment and
            # its counters are checked now; the rest of the cold chain is checked
            # on demand and by audit_history(). The global "more evaluations than
            # records" count cancels over self-contained cold items, so it runs on
            # the hot+tail tables alone.
            records, evaluations = dict(hot_records), dict(hot_evaluations)
            for item in settled["tail"]:
                evaluations[item["evaluation_id"]] = thaw_json(item["evaluation"])
                records.update(thaw_json(item["records"]))
            # Legacy tail items may predate compaction; cold segments are already
            # compacted at hand-off. Normalize the mutable tail before installing.
            for item in settled["tail"]:
                self._compact_evaluated_records(item["records"])
            DEFAULT_HISTORY_STORE.check_settled_head(
                {key: settled[key] for key in ("head", "count", "bytes", "segments")})
            cold_records = LifeMap(DEFAULT_HISTORY_STORE, hot_records, settled["tail"],
                                   settled["index"], settled["head"], prefix="c:", field="record")
            cold_evaluations = LifeMap(DEFAULT_HISTORY_STORE, hot_evaluations, settled["tail"],
                                       settled["index"], settled["head"], prefix="e:", field="evaluation")
            episodes = copy.deepcopy(state.get("rewrite_episodes", []))
            rewrite_due = copy.deepcopy(state.get("rewrite_due"))
            rewrite_status = copy.deepcopy(state.get("rewrite_status"))
            if not isinstance(episodes, list):
                raise ValueError("invalid protected rewrite episodes")
            lesson_id = state.get("lesson_id")
            if (lesson_id is not None
                    and (not isinstance(lesson_id, str) or not lesson_id or len(lesson_id) > 256)):
                raise ValueError("invalid saved lesson identity")
            if any(not isinstance(value, dict) for value in (records, evaluations, grants)):
                raise ValueError("invalid protected lifetime records")
            active_records = sum(self._is_open(record) for record in records.values())
            if active_records > core.config.event_capacity:
                raise ValueError("saved actual-action records exceed capacity")
            for command_id, record in records.items():
                context = record.get("context")
                record_lesson = record.get("lesson_id")
                if (record_lesson is not None
                        and (not isinstance(record_lesson, str) or not record_lesson
                             or len(record_lesson) > 256)):
                    raise ValueError("invalid action lesson identity")
                if not isinstance(command_id, str):
                    raise ValueError("invalid action-record migration")
                if "goal_channels" in record:
                    channels = record["goal_channels"]
                    if (not isinstance(channels, list) or not channels
                            or any(not isinstance(channel, str) for channel in channels)
                            or len(set(channels)) != len(channels)
                            or not set(channels) <= set(core.result_channels)
                            or not isinstance(record["goal_digest"], str)
                            or len(record["goal_digest"]) != 64
                            or record["goal_channel"] != "evaluation." + record["goal_digest"][:16]
                            or (record["goal_digest"] == goal.digest
                                and tuple(channels) != goal.result_channels)):
                        raise ValueError("invalid action goal binding")
                elif record["goal_channel"] is not None:
                    if (record["goal_channel"] not in core.output_channels
                            or not isinstance(record["goal_digest"], str)
                            or len(record["goal_digest"]) != 64):
                        raise ValueError("invalid action goal binding")
                if record.get("goal_epoch") is not None:
                    action_epoch = self._goal_epoch(record["goal_epoch"], record["goal_digest"], birth)
                    if action_epoch["number"] > goal_epoch["number"]:
                        raise ValueError("action belongs to a future goal epoch")
                if context is None:
                    digest = record.get("context_digest")
                    if (record["evaluation"] is None or not isinstance(digest, str)
                            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
                        raise ValueError("invalid compact action record")
                else:
                    if (len(context["states"]) != core.node_count
                            or len(context["previous"]) != core.node_count
                            or set(context["actions"]) - set(core.action_effects[next(iter(core.action_effects))])):
                        raise ValueError("invalid action-record migration")
                    for value in (*context["states"], *context["previous"],
                                  *context["observations"].values(), *context["actions"].values()):
                        bounded_float(value)
                if "step" in record:
                    nonnegative_int(record["step"])
                if record["evaluation"] is not None and record["evaluation"] not in evaluations:
                    raise ValueError("action references missing evaluation")
            for identity, evaluation in evaluations.items():
                birth.authorize(evaluation["authority"])
                bounded_float(evaluation["value"])
                command_ids = self._saved_command_ids(evaluation)
                if (not isinstance(identity, str) or not identity
                        or any(command_id not in records for command_id in command_ids)):
                    raise ValueError("invalid evaluation identity")
                command_channels = [tuple(records[command_id].get("goal_channels")
                                          or (records[command_id]["goal_channel"],))
                                    for command_id in command_ids]
                if len(set(command_channels)) != 1:
                    raise ValueError("evaluation channel bindings differ")
                if len(command_channels[0]) > 1 and "targets" not in evaluation:
                    raise ValueError("multi-channel evaluation lost its discrete targets")
                if "targets" in evaluation:
                    targets = evaluation["targets"]
                    if not isinstance(targets, dict) or not targets:
                        raise ValueError("invalid evaluation targets")
                    if set(targets) - set(command_channels[0]):
                        raise ValueError("evaluation targets an unauthorized channel")
                    values = [bounded_float(targets[channel]) for channel in sorted(targets)]
                    value = bounded_float(evaluation["value"])
                    if value != sum(values) / len(values) and any(target != value for target in values):
                        raise ValueError("evaluation summary differs from its discrete targets")
                if "comparison_value" in evaluation:
                    bounded_float(evaluation["comparison_value"])
                if evaluation.get("command_id") not in (None, command_ids[0]):
                    raise ValueError("single-command evaluation binding mismatch")
                if (evaluation.get("command_ids_digest") is not None
                        and evaluation["command_ids_digest"] != sha256_json(command_ids)):
                    raise ValueError("evaluation command digest mismatch")
                if any(records[command_id]["evaluation"] != identity for command_id in command_ids):
                    raise ValueError("evaluation references another action")
                record_lessons = {records[command_id].get("lesson_id") for command_id in command_ids}
                if len(command_ids) > 1 and (len(record_lessons) != 1 or None in record_lessons):
                    raise ValueError("evaluation command range crosses lessons")
                evaluation_lesson = evaluation.get("lesson_id")
                if evaluation_lesson is not None:
                    if (not isinstance(evaluation_lesson, str) or not evaluation_lesson
                            or len(evaluation_lesson) > 256):
                        raise ValueError("invalid evaluation lesson identity")
                    if record_lessons != {evaluation_lesson}:
                        raise ValueError("evaluation lesson binding mismatch")
                if evaluation.get("goal_digest") is not None and any(
                        records[command_id]["goal_digest"] != evaluation["goal_digest"]
                        for command_id in command_ids):
                    raise ValueError("evaluation goal binding mismatch")
            if sum(len(self._saved_command_ids(evaluation)) for evaluation in evaluations.values()) > len(records):
                raise ValueError("more evaluations than actual action records")
            if episodes:
                FiniteContract(
                    episodes, entry="feedback", sequential=True,
                    fuel=min(core.config.machine_fuel, 4096),
                    capacity=min(core.config.memory_capacity, 65536),
                    goal=goal.state_dict(), action_limits=dict(self.spec.action_limits),
                    action_values=dict(self.spec.action_values))
                for episode in episodes:
                    evaluation = cold_evaluations.get(episode["evaluation_id"])
                    if (evaluation is None
                            or self._saved_command_ids(evaluation) != episode["command_ids"]
                            or evaluation["authority"] != episode["authority"]
                            or evaluation["value"] != episode["value"]
                            or evaluation.get("targets") != episode.get("targets")
                            or evaluation.get("goal_digest") != goal.digest):
                        raise ValueError("rewrite replay is not bound to actual authorized feedback")
                    for command_id, transition in zip(episode["command_ids"], episode["trace"]):
                        core._observations(transition["inputs"])
                        core._observations(transition["outputs"])
                        if cold_records[command_id].get("transition_digest") != sha256_json(transition):
                            raise ValueError("rewrite replay differs from its actual transition")
            if rewrite_due is not None:
                if (not isinstance(rewrite_due, dict)
                        or not {"evaluation_id", "goal_digest"} <= set(rewrite_due)
                        <= {"evaluation_id", "goal_digest", "trial_feedbacks", "resource_limit"}
                        or rewrite_due["goal_digest"] != goal.digest
                        or rewrite_due["evaluation_id"] not in cold_evaluations):
                    raise ValueError("invalid outstanding rewrite quantum")
                if ("trial_feedbacks" in rewrite_due
                        and nonnegative_int(rewrite_due["trial_feedbacks"]) < 1):
                    raise ValueError("invalid outstanding trial window")
                if (rewrite_due.get("resource_limit") is not None
                        and number(rewrite_due["resource_limit"]) < 0):
                    raise ValueError("invalid outstanding growth budget")
            if rewrite_status is not None and not isinstance(rewrite_status, dict):
                raise ValueError("invalid saved rewrite result")
            sequence = nonnegative_int(state.get("sequence", core.step_index))
            if ((core.pending and not self._installed(state.get("pending_effect")))
                    or sequence != meta["step"] or core.step_index > sequence):
                raise ValueError("checkpoint is not a settled state")
            if (core.prediction_channels != self.spec.observation_channels
                    or core.action_channels != tuple(self.spec.action_limits)):
                raise ValueError("checkpoint core capability mismatch")
            initial, remaining, origin_budget = (number(state[key]) for key in
                ("initial_budget", "remaining_budget", "resource_origin_budget"))
            if not 0 <= remaining <= initial or not 0 <= origin_budget <= initial:
                raise ValueError("invalid saved resource budget")
            supplied = number(origin_budget)
            for grant_id, grant in grants.items():
                if not isinstance(grant_id, str) or not grant_id or len(grant_id) > 256:
                    raise ValueError("invalid saved resource grant identity")
                birth.authorize(grant["authority"])
                amount = number(grant["amount"])
                if amount < 0:
                    raise ValueError("negative saved resource grant")
                supplied += amount
                if set(grant["capacities"]) - {"max_nodes", "max_edges", "memory_capacity", "event_capacity",
                                               "encoding_capacity"}:
                    raise ValueError("invalid saved resource semantics")
                for name, value in grant["capacities"].items():
                    if nonnegative_int(value) > getattr(core.config, name):
                        raise ValueError("resource grant exceeds saved live capacity")
            if supplied != number(initial) or number(initial) != number(birth.resources["budget"]):
                raise ValueError("resource supply does not match its protected ledger")
            every = nonnegative_int(state["checkpoint_every"])
            if every < 1:
                raise ValueError("invalid checkpoint interval")
            goals = core.validate_goals(state["goals"])
            contract = FiniteContract(**state["contract"]) if state.get("contract") else None
            risk = RiskLedger(**state.get("risk", {}))
            pending = copy.deepcopy(state.get("pending_effect"))
            halted = state["halted"]
            if halted is not None and not isinstance(halted, str):
                raise ValueError("invalid checkpoint halt state")
            clock_loss = copy.deepcopy(state.get("clock_loss"))
            if clock_loss is not None and (
                    not isinstance(clock_loss, dict)
                    or set(clock_loss) != {"segments", "clocks", "budget"}
                    or nonnegative_int(clock_loss["segments"]) < 1
                    or nonnegative_int(clock_loss["clocks"]) < 1
                    or number(clock_loss["budget"]) < 0):
                raise ValueError("invalid clock loss ledger")
            segment = state.get("think_segment")
            if segment is not None:
                # A crash cut this pre-debited think segment short. Its budget is
                # already debited and never refunded; its Clocks are booked as
                # lost and life continues from the last commit.
                if (not isinstance(segment, dict) or set(segment) != {"sequence", "clocks", "cost"}
                        or nonnegative_int(segment["sequence"]) != nonnegative_int(state["sequence"])
                        or nonnegative_int(segment["clocks"]) < 1
                        or number(segment["cost"]) < 0):
                    raise ValueError("invalid think segment record")
                clock_loss = self._booked_loss(clock_loss, segment)
            installed = self._installed(pending)
            if pending is not None:
                if pending.get("goal_digest") != goal.digest:
                    raise ValueError("pending action belongs to another goal")
                if (pending.get("goal_epoch") is not None
                        and self._goal_epoch(pending["goal_epoch"], goal.digest, birth) != goal_epoch):
                    raise ValueError("pending action belongs to another goal epoch")
                accepted = pending.get("accepted")
                if accepted is not None and (
                        not isinstance(accepted, dict) or set(accepted) != {"installed", "reserve"}
                        or type(accepted["installed"]) is not bool
                        or not isinstance(accepted["reserve"], str)):
                    raise ValueError("invalid accepted command record")
                if not installed and pending["base_digest"] != core.state_digest():
                    raise ValueError("pending effect base mismatch")
                staged = SeedCore.from_state_dict(pending["staged"])
                if installed:
                    # The live Core descends from the accepted stage: it still
                    # awaits this result and its history extends the stage's.
                    if (not staged.pending or not core.pending
                            or core.step_index != staged.step_index
                            or core.last_actions != pending["actions"]
                            or not core.history_extends(staged)):
                        raise ValueError("in-flight Core does not descend from its accepted stage")
                elif not staged.pending or staged.step_index != core.step_index + 1:
                    raise ValueError("pending effect phase mismatch")
                if (staged.last_actions != pending["actions"]
                        or type(pending["learn"]) is not bool
                        or number(pending["cost"]) != number(core.config.tick_cost)
                            + len(core.action_channels) * number(core.config.action_cost)
                            + number(pending.get("comparison_cost", "0"))):
                    raise ValueError("pending action contract mismatch")
                if not isinstance(pending["id"], str):
                    raise ValueError("invalid pending effect")
                if "result" in pending:
                    staged._observations(pending["result"])
                    Event(**pending["result_event"])
                halted = halted or capacity_contract()["pending_recovery_halt"]
            # Migrate old numerical proposals as inert data; never adopt them silently.
            if state.get("trial") is not None:
                core.memory["retired_empirical_trial"] = copy.deepcopy(state["trial"])
            growth_trial = copy.deepcopy(state.get("growth_trial"))
            # §6: the persistent concurrent baseline survives IDLE top-level, and
            # is carried inside the active cohort otherwise. Derive one source.
            cohort_baseline = (growth_trial["baseline"] if growth_trial is not None
                               else copy.deepcopy(state.get("cohort_baseline")))
            if growth_trial is not None:
                if installed:
                    raise ValueError("an in-flight installed command cannot overlap an active cohort")
                baseline = SeedCore.from_state_dict(growth_trial["baseline"])
                expected = nonnegative_int(growth_trial["expected_feedbacks"])
                received = nonnegative_int(growth_trial["feedbacks"])
                if (baseline.pending or baseline.step_index != core.step_index
                        or not baseline.same_history(core)
                        or expected < 1
                        or not isinstance(growth_trial["contexts"], dict)
                        or number(growth_trial["cost"]) < 0):
                    raise ValueError("invalid ongoing growth comparison")
                for identity, context in growth_trial["contexts"].items():
                    if (identity not in records or records[identity]["evaluation"] is not None
                            or len(context["states"]) != baseline.node_count
                            or len(context["previous"]) != baseline.node_count):
                        raise ValueError("growth context is not an unscored actual command")
            elif cohort_baseline is not None:
                baseline = SeedCore.from_state_dict(cohort_baseline)
                # An installed in-flight command made the baseline's same-Clock
                # stage its head, so it awaits the same result; otherwise none.
                if baseline.pending != installed or not baseline.same_history(core):
                    raise ValueError("invalid persistent cohort baseline")
                for identity, context in state.get("cohort_contexts", {}).items():
                    if (identity not in records or records[identity]["evaluation"] is not None
                            or len(context["states"]) != baseline.node_count
                            or len(context["previous"]) != baseline.node_count):
                        raise ValueError("cohort context is not an unscored actual command")
            gate = self._gate(core, self.spec)
            replacement = {
                "core": core, "gate": gate, "goals": goals,
                "initial_budget": initial, "remaining_budget": remaining,
                "checkpoint_every": every, "contract": contract,
                "pending_effect": pending, "halted": halted, "sequence": sequence,
                "risk": risk, "birth": birth, "goal": goal, "goal_epoch": goal_epoch,
                "_records": hot_records, "_evaluations": hot_evaluations, "grants": grants,
                "_settled": settled,
                "resource_origin_budget": origin_budget, "lesson_id": lesson_id,
                "rewrite_episodes": episodes, "rewrite_due": rewrite_due,
                "rewrite_status": rewrite_status, "future": future,
                "decision": decision,
                "think_segment": None, "clock_loss": clock_loss,
                "rewrite_audit": rewrite_audit,
                "growth_trial": growth_trial,
                "cohort_baseline": cohort_baseline,
                "cohort_contexts": copy.deepcopy(state.get("cohort_contexts", {})),
                "_growth_baseline_cache": None,
                "_likelihood_basis": likelihood_basis,
                "_causal_pending": [], "_causal_depth": 0, "_prepared_core": None,
            }
            previous_organ = self.organ.state_dict()
            try:
                self.organ.load_state_dict(state["organ"])
                self._compact_evaluated_records(records)
                organ_state = self._settled_organ_state(list(records))
                self.organ.load_state_dict(organ_state)
                restored = object.__new__(type(self))
                restored.__dict__ = {**self.__dict__, **replacement}
                restored._rebuild_tail_index(restored._settled["tail"])
                normalized = restored._state_view()
                self._check_state_capacity(normalized)
                if adopted or sha256_json(normalized) != meta.get("state_sha256"):
                    # Objects first: normalization can republish traces (legacy
                    # adoption); they must be durable before the snapshot names them.
                    self._persist_credit_roots(collect_credit_cids(normalized))
                    self._persist_history_roots(normalized)
                    migration_meta = self.checkpoints.snapshot(normalized, sequence)
                    meta = {**meta, **migration_meta, "step": sequence,
                            "state_sha256": migration_meta["payload_sha256"]}
                # Bind before installing live references. Failed normalization
                # or persistence leaves the original live subject untouched.
                self.checkpoints.set_head(normalized, meta)
            except Exception:
                self.organ.load_state_dict(previous_organ)
                raise
        except (GateError, ProofError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise CheckpointError(f"invalid runtime state: {exc}") from exc
        self.__dict__.update(replacement)
        self._rebuild_tail_index(self._settled["tail"])
        self._record_owned_reservations()
        return True

    @staticmethod
    def _goal_epoch(saved, goal_digest, birth):
        # Old schema-3 subjects retain their goal identity. No authorization
        # event, owner signature or historical epoch is fabricated on load.
        if saved is None:
            return {"number": 0, "authority": None, "goal_digest": goal_digest}
        if (not isinstance(saved, dict)
                or set(saved) != {"number", "authority", "goal_digest"}
                or saved["goal_digest"] != goal_digest):
            raise GateError("goal epoch does not match its authorized definition")
        index = nonnegative_int(saved["number"])
        if index == 0 and saved["authority"] is None:
            return copy.deepcopy(saved)
        birth.authorize(saved["authority"])
        if index < 1:
            raise GateError("invalid authorized goal epoch")
        return copy.deepcopy(saved)
