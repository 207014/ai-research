"""The one read-only acceptance authority for a durable production data root.

This module answers one question -- *is this data root an acceptable record of
the complete subject?* -- from durable facts only, and it composes the
project's existing authorities instead of restating any of their algorithms:

* the run-lifecycle chain is verified by ``EventStore.verify_run_lifecycle``
  (one genesis, closed predecessors, explicit interruption, no fork/cycle);
* observation provenance is the durable boot declaration of every run the
  verified chain covers (``production_boot`` payload ``observation_source``):
  a non-synthetic real source passes -- ``physical`` (a real physical surface)
  or ``external`` (a real external source that is not a physical surface, such
  as a read-only real text stream) -- and a missing boot record, a missing
  declaration, ``unknown``, ``synthetic`` or a foreign value fails closed with
  an explicit blocker.  The declaration is recorded verbatim: ``external`` is
  never rewritten to ``physical``;
* recovery is reconciled by :class:`RecoveryCoordinator`; a root that carries
  several environment ledger accounts (one subject across environments) and no
  caller-named namespace is judged by **run ledger attribution** instead of a
  root-wide coin flip: every verified run is bound to the account its own
  durable boot record declared, each account must reconcile READY and declare
  that run's environment, and an account no verified run used is a blocker
  (``namespace_resolution="per_run"``);
* disk structure is audited by :class:`FullChainAuditor`;
* the durable subject checkpoint is validated by
  ``SubjectStateStore.validate_readonly`` (strict, no repair);
* episode admission uses the one ``EpisodeAdmissionResolver`` criterion and the
  runtime's own canonical-event loaders;
* episode order is established by ``order_episodes`` (never from clocks, and
  never inferred across sessions: the *verified* run chain names the sessions,
  so a root whose sessions are not covered by it is refused);
* the restart boundary is derived from that same verified run chain: every
  accepted episode is attributed to the run that admitted it (its own
  ``learning_admission.run_id``), the accepted set is ordered by that chain at
  **run** granularity (a ``session_id`` is not restart evidence -- production
  writes one fixed session id for every run -- so the within-session monotonic
  order, which a reboot restarts, never orders runs), and the boundary is the
  first episode of the last contributing run.  Nothing is ever guessed from file
  order, mtimes or clocks: an unattributable episode, a run outside the chain,
  an unverified chain, a single contributing run or clock evidence that
  contradicts the chain where the chain's own facts prove one clock ran all
  yield ``restart_boundary=None`` with a stable reason;
* the learning assessment is ``HumanLearningEvaluator.assess`` fed by
  ``measure_behavior_evidence``.

Read-only boundary.  The pass creates no directory, changes no file, touches
no checkpoint and writes no evidence: the store objects it needs are borrowed
without their writing constructors (``EventStore`` and ``EpisodeRepository``
``__init__`` create directories) and the episode-admission loader host is the
runtime's own unbound loader bound to that read-only store.  The report is
returned, never persisted, so a caller that wants the JSON on disk decides
where and when to write it.

Fail-closed.  ``status`` is ``"passed"`` only when *every* structural check
passed **and** observation provenance passed.  A single green item can never
make the whole report green, a missing field makes it ``"failed_closed"`` with
explicit blockers, and the verdicts are strictly separated:

* ``structure_complete`` -- disk structure, checkpoint, admission accounting
  and chronology verified;
* ``provenance_complete`` -- every run in the verified chain durably declared a
  non-synthetic real source at boot (``observation_source`` ``physical`` or
  ``external``).  A sandbox/simulated/fixture body only ever produces
  engineering regression evidence: its root may be structurally complete, but
  its ``status`` is ``failed_closed`` with a provenance blocker and there is no
  switch, caller boolean or label that can override this;
* ``experience_retained`` -- the evaluator's own retained-experience fact over
  an accepted training set that is clean (no admission integrity failure);
* ``behavior_improved_on_held_out`` -- only when the caller supplied a held-out
  set that this root's durable declarations prove was *not* updated by
  training, and the evaluation reached ``LEARNED``.

``task_learning_verified`` is always ``False``: declaring task learning needs a
complete task-level contract (a declared task, its success criterion, and the
independent task owner's acceptance over real runs), which this read-only
structural authority deliberately does not own.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping, Sequence

from xiaomeng.episodes.repository import (
    EpisodeAssembler,
    EpisodeChronologyError,
    EpisodeRepository,
    LearningEpisode,
    order_episodes,
)
from xiaomeng.learning.behavior_evidence import measure_behavior_evidence
from xiaomeng.learning.human_learning import HumanLearningEvaluator
# The one acceptance-criterion implementation the growth engine itself calls
# (``growth.py`` module-level ``acceptance_verdict``): the gate-input replay
# below composes this authority instead of restating its arithmetic, so the
# re-derived ``gate_kind``/verdict is the gate's own rule and cannot drift.
from xiaomeng.neural.growth import acceptance_verdict as _growth_acceptance_verdict
from xiaomeng.runtime.full_chain_audit import (
    FullChainAuditor,
    account_identity,
    discover_ledger_accounts,
)
from xiaomeng.runtime.production import (
    ADMISSION_CAUSAL_EVENT_UNAVAILABLE,
    ADMISSION_CONFLICTING_DECLARATIONS,
    ADMISSION_CORRUPT_DECLARATION,
    ADMISSION_EPISODE_REBUILD_MISMATCH,
    ADMISSION_HELDOUT_DECLARED,
    ADMISSION_PARTIAL_DECLARATION,
    ADMISSION_RUN_ID_NOT_IN_CHAIN,
    EpisodeAdmissionResolver,
    EventStore,
    ProductionRuntime,
)
from xiaomeng.runtime.recovery import RecoveryCoordinator
from xiaomeng.runtime.subject_state import SubjectStateStore
# The one run-order/boundary derivation, shared verbatim with the runtime
# (``ProductionRuntime.assess_human_learning`` calls the same function): the
# restart boundary is a fact about the *verified run chain*, never a second
# criterion stated here.  The private aliases keep this module's historical
# names importable for existing consumers.
from xiaomeng.runtime.verified_run_order import (
    RESTART_BOUNDARY_BASIS_NONE,
    RESTART_BOUNDARY_BASIS_VERIFIED_RUN_CHAIN,
    RESTART_BOUNDARY_REASON_ATTRIBUTION_MISSING,
    RESTART_BOUNDARY_REASON_NO_ACCEPTED_EPISODES,
    RESTART_BOUNDARY_REASON_NOT_ESTABLISHED,
    RESTART_BOUNDARY_REASON_ORDER_CONFLICT,
    RESTART_BOUNDARY_REASON_RUN_CHAIN_UNVERIFIED,
    RESTART_BOUNDARY_REASON_RUN_NOT_IN_CHAIN,
    RESTART_BOUNDARY_REASON_SINGLE_RUN,
    RESTART_BOUNDARY_REASON_VERIFIED_RUN_CHAIN,
    no_restart_boundary as _no_restart_boundary,
    verified_run_order as _verified_run_order,
    verified_run_restart_boundary as _verified_run_restart_boundary,
)

ACCEPTANCE_SCHEMA = "xiaomeng.acceptance-report/v1"
ACCEPTANCE_PERMISSION_SCOPE = "acceptance-readonly"

# The durable locations the production runtime writes; acceptance reads exactly
# these and invents no second authority.
SUBJECT_ACTIVE_CHECKPOINT = ("subject", "active.json")
SUBJECT_BEST_CHECKPOINT = ("subject", "best-verified.json")

TASK_LEARNING_NOTE = (
    "not declared by this read-only acceptance authority: task_learning_verified "
    "requires a complete task-level contract (a declared task, its success "
    "criterion, and the independent task owner's acceptance verdict over real "
    "runs). This report verifies structure, retained-evidence links and held-out "
    "behavior only, so the flag stays False.")

ACCEPTANCE_SCOPE = (
    "read-only: composes the project's existing authorities (run-lifecycle "
    "verification, the verified chain's production_boot provenance facts, "
    "RecoveryCoordinator, FullChainAuditor, "
    "SubjectStateStore.validate_readonly, EpisodeAdmissionResolver, "
    "order_episodes, measure_behavior_evidence, HumanLearningEvaluator); creates "
    "no directory, changes no file, touches no checkpoint and writes no evidence")

# Provenance: the durable producer/source labels this authority reads.  A boot
# fact is the one the runtime writes (`production_boot`) with the declaring
# run's ``run_lifecycle.run_id``; the declaration itself is the body
# descriptor's ``observation_source`` recorded verbatim at boot.  Two labels are
# accepted, and both mean the same thing for evidence: **not simulated**.
#   * ``physical`` -- observation came from a real physical surface;
#   * ``external``  -- observation came from a real external source that is not
#     a physical surface (e.g. a read-only real text stream).  It is recorded
#     under its own label (never rewritten to ``physical``) and passes exactly
#     like ``physical``; it does not claim any physical surface.
# ``synthetic``, ``unknown``, a missing declaration, a foreign value or a run
# without a boot record still fail closed -- there is no override, caller
# boolean or label that can relax this.
BOOT_EVENT_SOURCE = "production_boot"
BOOT_RUN_ID_LOCATION = ("run_lifecycle", "run_id")
PHYSICAL_OBSERVATION_SOURCE = "physical"
EXTERNAL_OBSERVATION_SOURCE = "external"
SYNTHETIC_OBSERVATION_SOURCE = "synthetic"
UNKNOWN_OBSERVATION_SOURCE = "unknown"
# The reference label a physical body declares (kept for consumers that key on
# it); ``accepted_sources`` is the actionable list, and every listed label is
# non-synthetic.
NON_SYNTHETIC_OBSERVATION_SOURCES: tuple[str, ...] = (
    PHYSICAL_OBSERVATION_SOURCE, EXTERNAL_OBSERVATION_SOURCE)
OBSERVATION_SOURCE_FIELD = "observation_source"

# Admission refusals that mean the *evidence itself* is damaged or unverifiable.
# ``heldout_declared`` and ``observation_unchanged`` are legitimate outcomes of
# real training and never block the structure.
_ADMISSION_INTEGRITY_REASONS = frozenset({
    ADMISSION_CAUSAL_EVENT_UNAVAILABLE,
    ADMISSION_EPISODE_REBUILD_MISMATCH,
    ADMISSION_PARTIAL_DECLARATION,
    ADMISSION_CONFLICTING_DECLARATIONS,
    ADMISSION_CORRUPT_DECLARATION,
    ADMISSION_RUN_ID_NOT_IN_CHAIN,
})
_ADMISSION_ACCEPTED_DECISIONS = frozenset({"admitted", "legacy"})

# Every field a caller may rely on; a missing (or unexpectedly null) field is a
# report defect and forces ``failed_closed`` instead of a partial claim.
_REQUIRED_REPORT_FIELDS = (
    "schema", "status", "data_root", "namespace", "namespace_resolution",
    "read_only", "scope", "entrypoint_identity", "provenance", "recovery",
    "full_chain_audit", "checkpoint", "admission", "chronology",
    "human_learning", "growth_gate_inputs", "durable_learning_provenance",
    "verdicts", "structure_complete", "provenance_complete",
    "experience_retained", "behavior_improved_on_held_out",
    "task_learning_verified", "task_learning_note", "missing", "blockers",
)
_NULLABLE_REPORT_FIELDS = frozenset({"namespace"})

# ---------------------------------------------------------------------------
# Additive evidence sections (never gates).
#
# A. Growth-gate input replay.  The acceptance criterion lives in the growth
#    engine and is untouched here.  Every accepted growth's decision event
#    (source ``production_dn_growth``) already lands ``holdout_error_before`` /
#    ``holdout_error_after`` / ``holdout_improvement`` /
#    ``holdout_standard_error`` / ``improved_fraction`` / ``gate_kind`` /
#    ``dimension_paired_gain`` / ``dimension_paired_se`` / ``min_effect_size``.
#    That event is durable, but the acceptance *product* did not carry those
#    inputs, so a third party could not recompute the acceptance from the
#    product alone.  This section lands the inputs verbatim and re-derives
#    ``gate_kind`` and the accept verdict by calling the growth engine's own
#    criterion function on landed scalars only (it never reads the landed
#    ``gate_kind`` to reproduce it).  It is an appendix: it is not part of
#    ``structure_complete`` and never adds a blocker, so a disagreement it
#    reports cannot silently rewrite the report status.
# B. Durable-learning provenance.  The durable checkpoint embeds a
#    ``human_learning_assessment`` that the runtime may write on a path with no
#    BehaviorEvidence and no held-out set (``production.py`` fallback), so it is
#    a *no-evidence snapshot*, not the authoritative verdict.  This section
#    labels which of the two it is and compares it field-by-field with the
#    acceptance verdict, so a reader can never mistake the snapshot for the
#    verdict.  It is additive; no state format changes.
GROWTH_DECISION_EVENT_SOURCE = "production_dn_growth"
GROWTH_DECISION_ACCEPTED_STATUS = "ACCEPTED"
GROWTH_GATE_LANDED_FIELDS = (
    "dimension", "holdout_size",
    "holdout_error_before", "holdout_error_after",
    "holdout_improvement", "holdout_standard_error", "improved_fraction",
    "gate_kind", "dimension_paired_gain", "dimension_paired_se",
    "min_effect_size",
)
DURABLE_LEARNING_SECTION = "durable_learning_provenance"
CHECKPOINT_ASSESSMENT_SOURCE_FIELD = "assessment_source"
CHECKPOINT_ASSESSMENT_SOURCE_MEASURED = "measured_behavior_evidence"
CHECKPOINT_ASSESSMENT_SOURCE_NO_EVIDENCE = "no_evidence_snapshot"
CHECKPOINT_ASSESSMENT_PROVENANCE_ABSENT = "absent"
CHECKPOINT_ASSESSMENT_PROVENANCE_UNKNOWN = "unknown"
DURABLE_LEARNING_SAME_SOURCE = "same_source"
DURABLE_LEARNING_NO_EVIDENCE_SNAPSHOT = "no_evidence_snapshot"
DURABLE_LEARNING_DIVERGED = "diverged"
_DURABLE_ASSESSMENT_COMPARABLE_FIELDS = (
    "status", "held_out_verified", "behavior_change_observed",
    "restart_recovered", "parameter_evidence_state",
)


def _is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def recompute_growth_gate(record: Mapping[str, Any]) -> dict[str, Any]:
    """Re-derive ``gate_kind`` and the accept verdict from one landed record.

    Reads only the scalars the gate itself consumed -- never the landed
    ``gate_kind`` -- and calls the growth engine's own criterion
    (``growth.acceptance_verdict``), so a third party reading the acceptance
    product alone reproduces the acceptance with the one authority's rule.
    ``paired_dimension`` is inferred exactly as the gate itself treats it: a
    verdict reached with the paired criterion always landed both
    ``dimension_paired_gain`` and ``dimension_paired_se``, and the unpaired
    criterion landed neither.

    Fail closed: a missing or non-finite input yields ``gate_kind=None`` and
    ``gate_passed=None`` with an explicit ``error`` -- never a guessed verdict.
    """
    for name in ("holdout_improvement", "holdout_standard_error",
                 "improved_fraction"):
        if not _is_finite_number(record.get(name)):
            return {
                "gate_kind": None, "gate_passed": None, "paired_dimension": None,
                "error": f"gate input {name!r} is missing or non-finite"}
    paired_gain = record.get("dimension_paired_gain")
    paired_se = record.get("dimension_paired_se")
    paired = _is_finite_number(paired_gain) and _is_finite_number(paired_se)
    min_effect = record.get("min_effect_size")
    ok, kind, _ = _growth_acceptance_verdict(
        paired_dimension=paired,
        total_mean=float(record["holdout_improvement"]),
        standard_error=float(record["holdout_standard_error"]),
        fraction=float(record["improved_fraction"]),
        paired_gain=float(paired_gain) if paired else None,
        paired_se=float(paired_se) if paired else None,
        min_effect_size=(float(min_effect)
                         if _is_finite_number(min_effect) else None),
    )
    return {"gate_kind": kind, "gate_passed": bool(ok),
            "paired_dimension": paired, "error": None}


def _assessment_is_evidence_backed(assessment: Mapping[str, Any]) -> bool:
    """Whether a durable assessment carries evidence a default one cannot.

    The same test the learner's own snapshot path uses to decide whether a
    persisted assessment is an explicit audit (holdout, observed behaviour,
    restart recovery, or a measured parameter channel) rather than a
    no-evidence default.
    """
    if assessment.get(CHECKPOINT_ASSESSMENT_SOURCE_FIELD) == \
            CHECKPOINT_ASSESSMENT_SOURCE_MEASURED:
        return True
    if assessment.get(CHECKPOINT_ASSESSMENT_SOURCE_FIELD) == \
            CHECKPOINT_ASSESSMENT_SOURCE_NO_EVIDENCE:
        return False
    state = assessment.get("parameter_evidence_state")
    return bool(
        int(assessment.get("held_out_verified", 0) or 0) > 0
        or assessment.get("behavior_change_observed")
        or assessment.get("restart_recovered")
        or (state not in (None, "not_provided")))



def _readonly_event_store(root: Path) -> EventStore:
    """An ``EventStore`` that reads like the real one and writes nothing.

    ``EventStore.__init__`` creates ``events/`` and ``artifacts/frames/``; an
    acceptance pass must not create anything, so the instance is borrowed
    without that constructor and only the read paths are used
    (``verify_run_lifecycle``, ``verify_all``, the runtime's own episode-event
    loader).  Every verification rule stays the one the runtime uses.
    """
    store = EventStore.__new__(EventStore)
    store.root = Path(root)
    store.event_root = Path(root) / "events"
    store.artifact_root = Path(root) / "artifacts" / "frames"
    store.permission_scope = ACCEPTANCE_PERMISSION_SCOPE
    store._lifecycle_lock = RLock()
    return store


def _readonly_episode_repository(root: Path) -> EpisodeRepository:
    """An ``EpisodeRepository`` whose ``load_all`` never creates ``episodes/``."""
    repository = EpisodeRepository.__new__(EpisodeRepository)
    repository._root = Path(root) / "episodes"
    return repository


class _CanonicalEventHost:
    """Host that lends the runtime's own canonical-event/episode loaders a store.

    ``ProductionRuntime._load_episode_events`` / ``._load_canonical_event`` are
    the authorities that reload an episode's four events with hash, identity and
    path safety; they need only ``.events``.  Binding them here composes those
    loaders instead of copying their rules.
    """

    _load_canonical_event = ProductionRuntime._load_canonical_event
    _load_episode_events = ProductionRuntime._load_episode_events

    def __init__(self, events: EventStore) -> None:
        self.events = events


# Per-run ledger attribution: one subject root may carry several environment
# ledger accounts (one subject across environments).  Every verified run is
# bound to the account its **own durable boot record** declared; nothing is
# collapsed root-wide and no run is allowed to fall back to another
# environment's account.  ``namespace_resolution="per_run"`` names this mode.
PER_RUN_NAMESPACE_RESOLUTION = "per_run"
RUN_LEDGER_SOURCE_BOOT_RECORD = "boot_record"
RUN_LEDGER_SOURCE_ACCOUNT_ENVIRONMENT = "account_environment_match"
RUN_LEDGER_SOURCE_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class _RunLedgerAttribution:
    """The ledger account one verified run used, from durable facts only."""

    run_id: str
    session_id: str
    environment_id: str
    ledger_namespace: str | None
    account_present: bool
    account_environment_id: str | None
    declaration_source: str
    diagnostic: str | None
    status: str
    recovery_status: str
    errors: tuple[str, ...]

    def as_record(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "environment_id": self.environment_id,
            "ledger_namespace": self.ledger_namespace,
            "account_present": self.account_present,
            "account_environment_id": self.account_environment_id,
            "declaration_source": self.declaration_source,
            "diagnostic": self.diagnostic,
            "status": self.status,
            "recovery_status": self.recovery_status,
            "errors": list(self.errors),
        }


def _boot_declares_ledger_namespace(event: Any) -> bool:
    """Whether one boot record durably declared the ledger account it used."""
    payload = event.payload if isinstance(event.payload, Mapping) else {}
    lifecycle = payload.get("run_lifecycle")
    if not isinstance(lifecycle, Mapping):
        return False
    ledger_account = lifecycle.get("ledger_account")
    if isinstance(ledger_account, Mapping):
        declared = ledger_account.get("declared_ledger_namespace")
        if isinstance(declared, str) and declared.strip():
            return True
    recovery = lifecycle.get("recovery")
    declared = recovery.get("namespace") if isinstance(recovery, Mapping) else None
    return isinstance(declared, str) and bool(declared.strip())


def _run_ledger_attributions(
    root: Path,
    chain_records: Sequence[Any],
    events: Iterable[Any],
) -> tuple[_RunLedgerAttribution, ...]:
    """Attribute every verified run to its own environment's ledger account.

    The account a run used is the one its own durable boot record declared
    (``run_lifecycle.ledger_account.declared_ledger_namespace``, falling back
    to ``run_lifecycle.recovery.namespace``).  A legacy boot record that
    declared none is attributed by the account's own checkpoint-declared
    environment **only** when exactly one account on the root declares that
    environment; anything else stays unresolved and fails closed.  Each
    attributed account is then reconciled by ``RecoveryCoordinator`` with the
    run's environment identity -- the same gate the run booted under.
    """
    accounts = discover_ledger_accounts(root).accounts
    account_identities = {
        account.namespace: account_identity(account) for account in accounts}
    available = tuple(sorted(account_identities))
    boot_by_run: dict[str, Any] = {}
    for event in events:
        if event.source != BOOT_EVENT_SOURCE:
            continue
        payload = event.payload if isinstance(event.payload, Mapping) else {}
        lifecycle = payload.get("run_lifecycle")
        run_id = lifecycle.get("run_id") if isinstance(lifecycle, Mapping) else None
        if isinstance(run_id, str) and run_id:
            boot_by_run.setdefault(run_id, event)

    attributions: list[_RunLedgerAttribution] = []
    for record in chain_records:
        run_id = str(record.run_id)
        session_id = str(record.start_event.session_id)
        environment_id = str(record.start_event.environment_id)
        declared: str | None = None
        source = RUN_LEDGER_SOURCE_UNRESOLVED
        boot = boot_by_run.get(run_id)
        if boot is not None:
            payload = boot.payload if isinstance(boot.payload, Mapping) else {}
            lifecycle = payload.get("run_lifecycle")
            if isinstance(lifecycle, Mapping):
                ledger_account = lifecycle.get("ledger_account")
                if isinstance(ledger_account, Mapping):
                    value = ledger_account.get("declared_ledger_namespace")
                    if isinstance(value, str) and value.strip():
                        declared = value.strip()
                        source = RUN_LEDGER_SOURCE_BOOT_RECORD
                if declared is None:
                    recovery = lifecycle.get("recovery")
                    value = (recovery.get("namespace")
                             if isinstance(recovery, Mapping) else None)
                    if isinstance(value, str) and value.strip():
                        declared = value.strip()
                        source = RUN_LEDGER_SOURCE_BOOT_RECORD
        if declared is None:
            matches = sorted(
                namespace for namespace, identity in account_identities.items()
                if identity.environment_id == environment_id)
            if len(matches) == 1:
                declared = matches[0]
                source = RUN_LEDGER_SOURCE_ACCOUNT_ENVIRONMENT
        if declared is None:
            attributions.append(_RunLedgerAttribution(
                run_id=run_id, session_id=session_id,
                environment_id=environment_id, ledger_namespace=None,
                account_present=False, account_environment_id=None,
                declaration_source=RUN_LEDGER_SOURCE_UNRESOLVED,
                diagnostic=(
                    "the run's boot record declares no ledger namespace and no "
                    "single account on this root declares its environment; "
                    f"accounts on this root: {list(available)!r}"),
                status="failed_closed", recovery_status="UNRESOLVED", errors=(
                    f"run {run_id} (environment {environment_id!r}): no ledger "
                    "account could be attributed; refusing to pick one for "
                    f"convenience (accounts on this root: {list(available)!r})",)))
            continue
        report = RecoveryCoordinator(root).inspect(
            namespace=declared, declared_environment_id=environment_id)
        identity = account_identities.get(declared)
        attributions.append(_RunLedgerAttribution(
            run_id=run_id, session_id=session_id,
            environment_id=environment_id, ledger_namespace=declared,
            account_present=bool(report.account_present),
            account_environment_id=report.account_environment_id,
            declaration_source=source,
            diagnostic=None if identity is None else identity.error,
            status="passed" if report.ready else "failed_closed",
            recovery_status=report.status, errors=report.errors))
    return tuple(attributions)


@dataclass(frozen=True)
class AcceptanceReport:
    """One canonical ``xiaomeng.acceptance-report/v1`` document."""

    report: Mapping[str, Any]

    @property
    def status(self) -> str:
        return str(self.report["status"])

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    @property
    def blockers(self) -> tuple[str, ...]:
        return tuple(self.report["blockers"])

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, compact separators, one trailing newline."""
        return json.dumps(dict(self.report), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """The report body as plain JSON-safe data (a copy, never a live view).

        Round-tripping through the canonical JSON guarantees that every value a
        consumer receives is exactly the JSON type it will read back: tuples
        become lists, and a non-serializable value can never hide inside the
        document (``evaluate`` already rejects one as ``failed_closed``).
        """
        return json.loads(self.to_json())


class AcceptanceAuthority:
    """The single read-only acceptance verifier for one data root.

    ``data_root`` plus an optional ``namespace`` are the only inputs from the
    disk side; the caller additionally supplies the held-out episodes it wants
    the learning claim judged against (empty by default, which keeps
    ``behavior_improved_on_held_out`` false).
    """

    def __init__(self, data_root: Path | str, *, namespace: str | None = None) -> None:
        self.data_root = Path(data_root)
        if namespace is not None:
            name = str(namespace).strip()
            if not name:
                raise ValueError("acceptance namespace cannot be empty")
            namespace = name
        self.namespace = namespace

    # ------------------------------------------------------------------ public
    def declared_held_out(self) -> tuple[LearningEpisode, ...]:
        """Held-out episodes this root's own durable declarations prove held out.

        A held-out episode is one the *same* admission criterion refuses with
        ``heldout_declared``: the declaring run had its learning gate off, so
        training never updated the subject from it.  Nothing is inferred from
        file names, session labels or the caller's word; the resolver over the
        durable events is the only source.  Read-only: no directory, file or
        checkpoint is touched.

        The order is deterministic but carries no meaning: the evaluator uses
        held-out membership (verified status and unseen initial state), never a
        position inside the set.
        """
        records = _readonly_event_store(self.data_root).verify_run_lifecycle()
        bindings = {
            record.run_id: (record.start_event.session_id,
                            record.start_event.environment_id)
            for record in records}
        resolver = EpisodeAdmissionResolver(
            assembler=EpisodeAssembler(), run_bindings=bindings,
            run_chain_verified=bool(records), current_run_id=None)
        host = _CanonicalEventHost(_readonly_event_store(self.data_root))
        held_out: list[LearningEpisode] = []
        for episode in _readonly_episode_repository(self.data_root).load_all():
            try:
                events = host._load_episode_events(episode)
                decision = resolver.resolve(episode, events)
            except Exception:  # noqa: BLE001 - damaged evidence is not held-out proof
                continue
            if decision.reason == ADMISSION_HELDOUT_DECLARED:
                held_out.append(episode)
        held_out.sort(key=lambda episode: (episode.session_id, episode.episode_id))
        return tuple(held_out)

    def evaluate(
        self,
        *,
        held_out: Iterable[LearningEpisode] = (),
    ) -> AcceptanceReport:
        """Verify the root in the fixed order and return one canonical report."""
        root = self.data_root
        held_out_records = tuple(held_out)
        for episode in held_out_records:
            if not isinstance(episode, LearningEpisode):
                raise TypeError(
                    "held_out must contain LearningEpisode records, got "
                    f"{type(episode).__name__}")

        entrypoint, entrypoint_blockers, chain_records = (
            self._entrypoint_identity())
        # A root may carry several environment ledger accounts (one subject
        # across environments).  When it does and the caller named none, each
        # run is attributed to its own account; otherwise the single account /
        # caller namespace governs as before.
        run_ledger_attributions = self._run_ledger_attributions(chain_records)
        provenance, provenance_blockers = self._provenance(chain_records)
        recovery, recovery_blockers = self._recovery(
            chain_records, run_ledger_attributions)
        audit, audit_blockers = self._full_chain_audit(
            chain_records, run_ledger_attributions)
        checkpoint, checkpoint_blockers = self._checkpoint()
        admission, admission_blockers, decisions = self._admission(chain_records)
        chronology, chronology_blockers, ordered = self._chronology(
            chain_records, decisions)
        learning, learning_blockers = self._human_learning(
            ordered, decisions, held_out_records, chronology,
            chronology_blockers,
            admission_clean=admission["status"] == "passed")
        # Additive evidence appendices (A: gate-input replay; B: durable
        # learning provenance).  They never feed ``structure_complete`` or the
        # blockers: this authority's gates are untouched.
        growth_gate_inputs, _growth_gate_blockers = self._growth_gate_inputs()
        durable_learning = self._durable_learning_provenance(learning, checkpoint)

        structure_complete = all(
            section["status"] == "passed"
            for section in (entrypoint, recovery, audit, checkpoint, admission,
                            chronology))
        # A sandbox root can be structurally complete; it still cannot pass.
        # Provenance is a separate, mandatory axis read from the durable boot
        # record of every run the verified chain covers.
        provenance_complete = provenance["status"] == "passed"
        blockers = _dedupe([
            *entrypoint_blockers, *provenance_blockers, *recovery_blockers,
            *audit_blockers, *checkpoint_blockers, *admission_blockers,
            *chronology_blockers, *learning_blockers,
        ])
        if not structure_complete and not any(
                blocker.startswith(("entrypoint_identity:", "provenance:",
                                    "recovery:", "full_chain_audit:",
                                    "checkpoint:", "admission:", "chronology:"))
                for blocker in blockers):
            blockers = _dedupe([*blockers, "structure_complete:unverified"])

        verdicts = {
            "structure_complete": {
                "value": structure_complete,
                "missing": list(blockers) if not structure_complete else [],
            },
            "provenance_complete": {
                "value": provenance_complete,
                "missing": (list(provenance_blockers)
                            if not provenance_complete else []),
            },
            "experience_retained": {
                "value": learning["experience_retained"],
                "missing": list(learning["experience_retained_missing"]),
            },
            "behavior_improved_on_held_out": {
                "value": learning["behavior_improved_on_held_out"],
                "missing": list(learning["behavior_improved_missing"]),
            },
        }
        namespace_resolution = recovery["namespace_resolution"]
        report: dict[str, Any] = {
            "schema": ACCEPTANCE_SCHEMA,
            "status": ("passed" if structure_complete and provenance_complete
                       else "failed_closed"),
            "data_root": str(root),
            "namespace": self.namespace,
            "namespace_resolution": namespace_resolution,
            "read_only": True,
            "scope": ACCEPTANCE_SCOPE,
            "entrypoint_identity": entrypoint,
            "provenance": provenance,
            "recovery": recovery,
            "full_chain_audit": audit,
            "checkpoint": checkpoint,
            "admission": admission,
            "chronology": chronology,
            "human_learning": {
                key: value for key, value in learning.items()
                if not key.endswith("_missing") and key not in
                {"experience_retained", "behavior_improved_on_held_out"}},
            "growth_gate_inputs": growth_gate_inputs,
            "durable_learning_provenance": durable_learning,
            "verdicts": verdicts,
            "structure_complete": structure_complete,
            "provenance_complete": provenance_complete,
            "experience_retained": learning["experience_retained"],
            "behavior_improved_on_held_out": learning["behavior_improved_on_held_out"],
            "task_learning_verified": False,
            "task_learning_note": TASK_LEARNING_NOTE,
            "missing": _dedupe([
                *verdicts["structure_complete"]["missing"],
                *verdicts["provenance_complete"]["missing"],
                *verdicts["experience_retained"]["missing"],
                *verdicts["behavior_improved_on_held_out"]["missing"],
            ]),
            "blockers": blockers,
        }
        # Final fail-closed shape check: a field this report promises but did
        # not carry is a defect, and the report must say so instead of letting a
        # consumer read a partial claim as a pass.
        shape_problems = _report_shape_problems(report)
        try:
            json.dumps(report, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            shape_problems.append(
                f"report:not_json_serializable:{type(exc).__name__}: {exc}")
        if shape_problems:
            report["blockers"] = _dedupe([*report["blockers"], *shape_problems])
            report["status"] = "failed_closed"
            report["structure_complete"] = False
            report["verdicts"]["structure_complete"] = {
                "value": False, "missing": list(report["blockers"])}
            report["missing"] = _dedupe([*report["missing"], *shape_problems])
        return AcceptanceReport(report)

    # ------------------------------------------------------- 1.entrypoint identity
    def _entrypoint_identity(self) -> tuple[dict[str, Any], list[str], tuple[Any, ...]]:
        """Verify the run-lifecycle chain: one entrypoint, closed, explicit."""
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "chain_verified": False,
            "run_count": 0,
            "unique_entrypoint": False,
            "genesis_run_id": None,
            "head_run_id": None,
            "head_state": None,
            "runs": [],
            "error": None,
            "blockers": blockers,
        }
        try:
            records = _readonly_event_store(self.data_root).verify_run_lifecycle()
        except Exception as exc:  # noqa: BLE001 - an unverifiable chain is a refusal
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(
                "entrypoint_identity:run_lifecycle_unverified:"
                f"{payload['error']}")
            return payload, blockers, ()
        payload["chain_verified"] = True
        runs: list[dict[str, Any]] = []
        for record in records:
            end_clean = record.end_clean
            # The chain verifier refuses a fabricated or missing predecessor
            # anchor, so a non-genesis start can only be closed by an ended
            # predecessor or by an explicit interruption declaration.
            predecessor_closed: bool | None = None
            if record.predecessor_run_id is not None:
                predecessor_closed = (
                    record.history_boundary == "linked_verified_predecessor")
            if record.state == "unterminated":
                blockers.append(
                    f"entrypoint_identity:unterminated_run:{record.run_id}")
            if end_clean is False:
                blockers.append(
                    f"entrypoint_identity:unclean_teardown:{record.run_id}")
            runs.append({
                "run_id": record.run_id,
                "state": record.state,
                "history_boundary": record.history_boundary,
                "start_event_id": record.start_event_id,
                "end_event_id": record.end_event_id,
                "end_clean": end_clean,
                "interrupted_declared_by_event_id": (
                    record.interrupted_declared_by_event_id),
                "predecessor_run_id": record.predecessor_run_id,
                "predecessor_start_event_id": record.predecessor_start_event_id,
                "predecessor_end_event_id": record.predecessor_end_event_id,
                "predecessor_closed": predecessor_closed,
                "same_process_instance_as_predecessor": (
                    record.same_process_instance_as_predecessor),
            })
        payload["runs"] = runs
        payload["run_count"] = len(records)
        if not records:
            blockers.append("entrypoint_identity:no_verified_run_boundary")
        payload["genesis_run_id"] = records[0].run_id if records else None
        payload["unique_entrypoint"] = bool(
            records and records[0].history_boundary
            == "legacy_history_not_a_verified_run")
        if records and not payload["unique_entrypoint"]:
            blockers.append("entrypoint_identity:genesis_not_declared")
        payload["head_run_id"] = records[-1].run_id if records else None
        payload["head_state"] = records[-1].state if records else None
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers, tuple(records)

    # ----------------------------------------------------- 2.provenance
    def _provenance(
        self, chain_records: Sequence[Any],
    ) -> tuple[dict[str, Any], list[str]]:
        """Observation provenance of every run the verified chain covers.

        The fact read is the *durable boot record*: an event with source
        ``production_boot`` whose payload binds it to a verified run
        (``run_lifecycle.run_id``) and carries the attached body descriptor's
        own declaration ``observation_source`` (plus the reported ``surface``
        and ``capture_backend``).  Nothing here accepts a caller boolean or a
        label: an absent declaration, ``unknown``, ``synthetic``, a foreign
        value, or a run with no boot record all fail closed.  A declaration of
        ``physical`` **or** ``external`` passes -- both state that the
        observation was not simulated, and ``external`` (a real external source
        that is not a physical surface, e.g. a read-only real text stream) is
        recorded under its own label, never rewritten to ``physical``.  A
        sandbox/simulated body therefore only ever produces engineering
        regression evidence: its root may be structurally complete, but its
        report status is ``failed_closed``.

        A root may carry several environments (one subject across environments):
        every run is listed with the environment identity its own durable boot
        record declares, so provenance names each environment/run as a fact and
        nothing is collapsed root-wide.  The sandbox prohibition does not depend
        on how many environments a root covers: a synthetic/unknown run blocks
        the section exactly as before.
        """
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "run_chain_verified": bool(chain_records),
            "required_source": PHYSICAL_OBSERVATION_SOURCE,
            "accepted_sources": list(NON_SYNTHETIC_OBSERVATION_SOURCES),
            "runs": [],
            "error": None,
            "blockers": blockers,
        }
        if not chain_records:
            # Without a verified run chain there is no run whose boot fact could
            # establish provenance; the section can never pass on its own.
            blockers.append("provenance:run_chain_unverified")
            return payload, blockers
        try:
            events = _readonly_event_store(self.data_root).verify_all()
        except Exception as exc:  # noqa: BLE001 - an unreadable store is a refusal
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"provenance:event_store_unreadable:{payload['error']}")
            return payload, blockers
        boot_events_by_run: dict[str, list[Any]] = {}
        for event in events:
            if event.source != BOOT_EVENT_SOURCE:
                continue
            event_payload = event.payload if isinstance(event.payload, Mapping) else {}
            lifecycle = event_payload.get(BOOT_RUN_ID_LOCATION[0])
            run_id = (lifecycle.get(BOOT_RUN_ID_LOCATION[1])
                      if isinstance(lifecycle, Mapping) else None)
            if isinstance(run_id, str) and run_id:
                boot_events_by_run.setdefault(run_id, []).append(event)
        unknown_declaration_reported = False
        runs: list[dict[str, Any]] = []
        for record in chain_records:
            run_id = str(record.run_id)
            boots = boot_events_by_run.get(run_id, [])
            if not boots:
                blockers.append(f"provenance:run_{run_id}:boot_missing")
                runs.append({
                    "run_id": run_id, "observation_source": None,
                    "environment_id": None,
                    "surface": None, "capture_backend": None,
                    "boot_record_count": 0})
                continue
            declared = {
                boot.payload.get(OBSERVATION_SOURCE_FIELD) for boot in boots}
            # The run's environment identity, read from its own boot records (the
            # same durable facts the source declaration comes from).  Records of
            # one run that disagree on the environment name no environment: None
            # is reported, never one of them picked for convenience.
            environments = {boot.environment_id for boot in boots}
            environment_id = (environments.pop() if len(environments) == 1
                              else None)
            boot = boots[0]
            surface = boot.payload.get("surface")
            capture_backend = boot.payload.get("capture_backend")
            if len(declared) > 1:
                # Several boot records for one run disagree: the run cannot be
                # attributed to one source, so nothing is picked for convenience.
                blockers.append(
                    f"provenance:run_{run_id}:boot_records_conflict")
                runs.append({
                    "run_id": run_id, "observation_source": None,
                    "environment_id": environment_id,
                    "surface": surface, "capture_backend": capture_backend,
                    "boot_record_count": len(boots)})
                continue
            value = declared.pop() if declared else None
            runs.append({
                "run_id": run_id, "observation_source": value,
                "environment_id": environment_id,
                "surface": surface, "capture_backend": capture_backend,
                "boot_record_count": len(boots)})
            if not isinstance(value, str) or not value:
                # An absent (or non-string) declaration is not physical evidence.
                blockers.append(
                    f"provenance:run_{run_id}:observation_source_missing")
                if not unknown_declaration_reported:
                    unknown_declaration_reported = True
                    blockers.append("provenance:observation_source_unknown")
                continue
            if value in NON_SYNTHETIC_OBSERVATION_SOURCES:
                continue
            if value == SYNTHETIC_OBSERVATION_SOURCE:
                blockers.append(
                    f"provenance:run_{run_id}:observation_source=synthetic")
                continue
            if value == UNKNOWN_OBSERVATION_SOURCE:
                blockers.append(
                    f"provenance:run_{run_id}:observation_source=unknown")
                if not unknown_declaration_reported:
                    unknown_declaration_reported = True
                    blockers.append("provenance:observation_source_unknown")
                continue
            blockers.append(
                f"provenance:run_{run_id}:observation_source_invalid:{value}")
        payload["runs"] = runs
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers

    # ------------------------------------------------------------- 3.recovery
    def _run_ledger_attributions(
        self, chain_records: Sequence[Any],
    ) -> tuple[_RunLedgerAttribution, ...] | None:
        """Per-run attribution facts, or ``None`` for a single-account root.

        ``None`` keeps the historical single-account/caller-namespace behavior
        byte-for-byte.  Attribution is used when the caller named no namespace
        and either the root currently carries several ledger accounts, or the
        verified chain covers several environments whose runs **declared** the
        account they used (the durable boot declaration).  A missing account of
        such a multi-environment root therefore cannot slip through as "one
        account is all there is", while a crafted/legacy single-account root
        without per-run declarations keeps its historical reading.
        """
        if self.namespace is not None or not chain_records:
            return None
        environments = {
            str(record.start_event.environment_id) for record in chain_records}
        multi_account = discover_ledger_accounts(self.data_root).ambiguous
        if not multi_account and len(environments) <= 1:
            return None
        try:
            events = _readonly_event_store(self.data_root).verify_all()
        except Exception:  # noqa: BLE001 - an unreadable store is another blocker
            if not multi_account:
                # The legacy path reports the unreadable store as its blocker.
                return None
            # ``_provenance`` reports the unreadable store as its own blocker;
            # no attribution can be read from it either.  Return an empty
            # attribution set so the recovery section fails closed per run
            # instead of claiming a resolution it could not verify.
            return tuple(
                _RunLedgerAttribution(
                    run_id=str(record.run_id),
                    session_id=str(record.start_event.session_id),
                    environment_id=str(record.start_event.environment_id),
                    ledger_namespace=None, account_present=False,
                    account_environment_id=None,
                    declaration_source=RUN_LEDGER_SOURCE_UNRESOLVED,
                    diagnostic="event store unreadable",
                    status="failed_closed", recovery_status="UNREADABLE",
                    errors=(f"run {record.run_id}: event store unreadable",))
                for record in chain_records)
        if not multi_account and not any(
                _boot_declares_ledger_namespace(event) for event in events):
            # Several environments, one account, and no run ever declared the
            # account it used: no per-run fact exists to attribute against, so
            # the single-account reading stands (as it always did).
            return None
        return _run_ledger_attributions(self.data_root, chain_records, events)

    def _recovery(
        self,
        chain_records: Sequence[Any],
        run_ledger_attributions: Sequence[_RunLedgerAttribution] | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        if run_ledger_attributions is not None:
            return self._recovery_per_run(run_ledger_attributions)
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "ready": False,
            "ledger_namespace": None,
            "namespace_resolution": "none",
            "verified_event_count": 0,
            "verified_episode_count": 0,
            "corrupt_event_count": 0,
            "corrupt_episode_count": 0,
            "recovered_prediction_ids": [],
            "event_layouts": [],
            "errors": [],
            "blockers": blockers,
        }
        try:
            report = RecoveryCoordinator(self.data_root).inspect(
                namespace=self.namespace)
        except Exception as exc:  # noqa: BLE001 - a refused reconciliation is a blocker
            payload["errors"] = [f"{type(exc).__name__}: {exc}"]
            blockers.append(f"recovery:unavailable:{payload['errors'][0]}")
            return payload, blockers
        payload.update({
            "ready": bool(report.ready),
            "ledger_namespace": report.ledger_namespace,
            "namespace_resolution": report.namespace_resolution,
            "verified_event_count": int(report.verified_event_count),
            "verified_episode_count": int(report.verified_episode_count),
            "corrupt_event_count": int(report.corrupt_event_count),
            "corrupt_episode_count": int(report.corrupt_episode_count),
            "recovered_prediction_ids": list(report.recovered_prediction_ids),
            "event_layouts": list(report.event_layouts),
            "errors": list(report.errors),
        })
        for error in report.errors:
            blockers.append(f"recovery:{error}")
        if report.ready and report.ledger_namespace is None:
            # The reconciler can only report READY for a root it could actually
            # reconcile; acceptance additionally requires an identified durable
            # account, because structure without a ledger identity is not
            # evidence of the subject.
            blockers.append("recovery:no_ledger_account_resolved")
        elif not report.ready and not report.errors:
            blockers.append("recovery:blocked_without_error")
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers

    def _recovery_per_run(
        self, attributions: Sequence[_RunLedgerAttribution],
    ) -> tuple[dict[str, Any], list[str]]:
        """Reconcile every run against the account it actually used.

        A multi-account root is judged by **run** attribution: each run's own
        declared account must exist, declare the run's environment and
        reconcile READY, and every account present on the root must be
        attributed to at least one verified run.  The sandbox prohibition and
        every other gate are untouched.
        """
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "ready": False,
            "ledger_namespace": None,
            "namespace_resolution": PER_RUN_NAMESPACE_RESOLUTION,
            "verified_event_count": 0,
            "verified_episode_count": 0,
            "corrupt_event_count": 0,
            "corrupt_episode_count": 0,
            "recovered_prediction_ids": [],
            "event_layouts": [],
            "errors": [],
            "runs": [item.as_record() for item in attributions],
            "unattributed_accounts": [],
            "blockers": blockers,
        }
        for item in attributions:
            for error in item.errors:
                blockers.append(f"recovery:run_{item.run_id}:{error}")
        attributed_namespaces = {
            item.ledger_namespace for item in attributions
            if item.ledger_namespace is not None}
        present_namespaces = {
            account.namespace
            for account in discover_ledger_accounts(self.data_root).accounts}
        unattributed = sorted(present_namespaces - attributed_namespaces)
        payload["unattributed_accounts"] = unattributed
        for namespace in unattributed:
            blockers.append(
                f"recovery:unattributed_ledger_account:{namespace}")
        payload["ready"] = not blockers
        payload["errors"] = [blocker.split("recovery:", 1)[-1] for blocker in blockers]
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers

    # -------------------------------------------------------- 4.full-chain audit
    def _full_chain_audit(
        self,
        chain_records: Sequence[Any],
        run_ledger_attributions: Sequence[_RunLedgerAttribution] | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        if run_ledger_attributions is not None:
            return self._full_chain_audit_per_run(run_ledger_attributions)
        blockers: list[str] = []
        payload: dict[str, Any] = {"status": "failed_closed", "blockers": blockers}
        try:
            audit = FullChainAuditor().audit(
                self.data_root, require_training_episode=True,
                namespace=self.namespace)
        except Exception as exc:  # noqa: BLE001
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"full_chain_audit:unavailable:{payload['error']}")
            return payload, blockers
        passed = (
            audit.status == "PASSED"
            and audit.structure_complete is True
            and audit.verified_transition_evidence_complete is True
            and audit.corrupt_event_count == 0
            and audit.corrupt_episode_count == 0
            and audit.pending_predictions == 0
            and audit.task_learning_verified is False)
        payload.update({
            "status": "passed" if passed else "failed_closed",
            "audit_status": audit.status,
            "ledger_namespace": audit.ledger_namespace,
            "namespace_resolution": audit.namespace_resolution,
            "event_count": audit.event_count,
            "event_layouts": list(audit.event_layouts),
            "corrupt_event_count": audit.corrupt_event_count,
            "frame_artifact_count": audit.frame_artifact_count,
            "episode_count": audit.episode_count,
            "verified_episode_count": audit.verified_episode_count,
            "verified_transition_complete_count": (
                audit.verified_transition_complete_count),
            "corrupt_episode_count": audit.corrupt_episode_count,
            "pending_predictions": audit.pending_predictions,
            "present_sources": list(audit.present_sources),
            "required_sources": list(audit.required_sources),
            "missing_requirements": list(audit.missing_requirements),
            "structure_complete": bool(audit.structure_complete),
            "verified_transition_evidence_complete": bool(
                audit.verified_transition_evidence_complete),
            "task_learning_verified": bool(audit.task_learning_verified),
            "task_learning_note": audit.task_learning_note,
            "errors": list(audit.errors),
        })
        for item in audit.missing_requirements:
            blockers.append(f"full_chain_audit:{item}")
        for error in audit.errors:
            blockers.append(f"full_chain_audit:error:{error}")
        if not passed and not blockers:
            blockers.append("full_chain_audit:not_passed")
        return payload, blockers

    def _full_chain_audit_per_run(
        self, attributions: Sequence[_RunLedgerAttribution],
    ) -> tuple[dict[str, Any], list[str]]:
        """Audit the root account-by-account for a multi-environment root.

        Every environment account a verified run used must pass the same
        structural audit a single-account root passes; the section passes only
        when all of them do.  An account that could not be attributed is a
        blocker, never skipped.
        """
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "ledger_namespace": None,
            "namespace_resolution": PER_RUN_NAMESPACE_RESOLUTION,
            "structure_complete": False,
            "verified_transition_evidence_complete": False,
            "task_learning_verified": False,
            "task_learning_note": TASK_LEARNING_NOTE,
            "per_namespace": {},
            "blockers": blockers,
        }
        namespaces: list[str] = []
        for item in attributions:
            if item.ledger_namespace is None:
                blockers.append(
                    f"full_chain_audit:run_{item.run_id}:no_ledger_account_attributed")
                continue
            if item.ledger_namespace not in namespaces:
                namespaces.append(item.ledger_namespace)
        audits: dict[str, Any] = {}
        all_passed = bool(namespaces)
        for namespace in namespaces:
            try:
                audit = FullChainAuditor().audit(
                    self.data_root, require_training_episode=True,
                    namespace=namespace)
            except Exception as exc:  # noqa: BLE001
                blockers.append(
                    f"full_chain_audit:{namespace}:unavailable:"
                    f"{type(exc).__name__}: {exc}")
                all_passed = False
                continue
            audits[namespace] = audit.to_dict()
            passed = (
                audit.status == "PASSED"
                and audit.structure_complete is True
                and audit.verified_transition_evidence_complete is True
                and audit.corrupt_event_count == 0
                and audit.corrupt_episode_count == 0
                and audit.pending_predictions == 0
                and audit.task_learning_verified is False)
            if not passed:
                all_passed = False
                for item in audit.missing_requirements:
                    blockers.append(f"full_chain_audit:{namespace}:{item}")
                for error in audit.errors:
                    blockers.append(f"full_chain_audit:{namespace}:error:{error}")
                if not audit.missing_requirements and not audit.errors:
                    blockers.append(f"full_chain_audit:{namespace}:not_passed")
        payload.update({
            "status": "passed" if all_passed else "failed_closed",
            "audit_status": "PASSED" if all_passed else "BLOCKED",
            "per_namespace": audits,
            "structure_complete": all_passed,
            "audited_namespaces": namespaces,
        })
        if not all_passed and not blockers:
            blockers.append("full_chain_audit:not_passed")
        return payload, blockers

    # --------------------------------------------------------- 5.checkpoint
    def _checkpoint(self) -> tuple[dict[str, Any], list[str]]:
        """Strict read-only verdict of both durable slots and their archives."""
        blockers: list[str] = []
        payload: dict[str, Any] = {"status": "failed_closed", "blockers": blockers}
        active_path = self.data_root.joinpath(*SUBJECT_ACTIVE_CHECKPOINT)
        best_path = self.data_root.joinpath(*SUBJECT_BEST_CHECKPOINT)
        try:
            store = SubjectStateStore(active_path, best_path, read_only=True)
            validation = store.validate_readonly()
        except Exception as exc:  # noqa: BLE001
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"checkpoint:unavailable:{payload['error']}")
            return payload, blockers
        active = validation.active.to_dict()
        best = validation.best.to_dict()
        payload.update({
            "read_only": bool(validation.read_only),
            "schema": validation.schema,
            "scope": validation.scope,
            "active": active,
            "best": best,
            "load_would_restore": validation.load_would_restore,
            "fallback_to_best": bool(validation.fallback_to_best),
            "active_rejected": bool(validation.active_rejected),
            "repair_required_on_restore": bool(
                validation.repair_required_on_restore),
            "creation_required_on_restore": bool(
                validation.creation_required_on_restore),
            "unstable": bool(validation.unstable),
        })
        if validation.read_only is not True:
            blockers.append("checkpoint:not_read_only")
        if active["status"] != "valid":
            blockers.append(f"checkpoint:active:{active['status']}")
        elif active["valid"] is not True:
            blockers.append("checkpoint:active:not_valid")
        elif active["stable"] is not True:
            blockers.append("checkpoint:active:unstable")
        if best["status"] not in {"valid", "missing"}:
            blockers.append(f"checkpoint:best:{best['status']}")
        elif best["status"] == "valid" and best["valid"] is not True:
            blockers.append("checkpoint:best:not_valid")
        elif best["status"] == "valid" and best["stable"] is not True:
            blockers.append("checkpoint:best:unstable")
        if validation.unstable:
            blockers.append("checkpoint:unstable")
        if validation.load_would_restore != "active":
            blockers.append(
                f"checkpoint:load_would_restore:{validation.load_would_restore}")
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers

    # --------------------------------------------------------- 6.admission
    def _admission(self, chain_records: Sequence[Any]) -> tuple[
            dict[str, Any], list[str], dict[str, tuple[Any, LearningEpisode]]]:
        """Recompute the one admission criterion from durable evidence."""
        blockers: list[str] = []
        decisions: dict[str, tuple[Any, LearningEpisode]] = {}
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "criterion": "xiaomeng.learning-admission/v1 via EpisodeAdmissionResolver",
            "run_chain_verified": bool(chain_records),
            "counts": {"total": 0, "admitted": 0, "legacy": 0, "refused": 0,
                       "accepted_for_training": 0},
            "refusals": [],
            "legacy_episode_ids": [],
            "accepted_episode_ids": [],
            "integrity_failures": [],
            "error": None,
            "blockers": blockers,
        }
        try:
            episodes = _readonly_episode_repository(self.data_root).load_all()
        except Exception as exc:  # noqa: BLE001 - an unreadable repository is a refusal
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"admission:episode_repository_unreadable:"
                            f"{payload['error']}")
            return payload, blockers, decisions
        chain_verified = bool(chain_records)
        bindings = {
            record.run_id: (record.start_event.session_id,
                            record.start_event.environment_id)
            for record in chain_records}
        resolver = EpisodeAdmissionResolver(
            assembler=EpisodeAssembler(), run_bindings=bindings,
            run_chain_verified=chain_verified, current_run_id=None)
        host = _CanonicalEventHost(_readonly_event_store(self.data_root))
        counts = {"total": len(episodes), "admitted": 0, "legacy": 0, "refused": 0,
                  "accepted_for_training": 0}
        refusals: list[dict[str, Any]] = []
        legacy_ids: list[str] = []
        accepted_ids: list[str] = []
        for episode in episodes:
            try:
                events = host._load_episode_events(episode)
                decision = resolver.resolve(episode, events)
            except Exception as exc:  # noqa: BLE001 - damaged records are refusals
                counts["refused"] += 1
                refusals.append({
                    "episode_id": episode.episode_id, "scope": "recovery",
                    "reason": ADMISSION_CAUSAL_EVENT_UNAVAILABLE,
                    "detail": f"{type(exc).__name__}: {exc}"})
                decisions[episode.episode_id] = (None, episode)
                continue
            decisions[episode.episode_id] = (decision, episode)
            if decision.decision == "refused":
                counts["refused"] += 1
                refusals.append({
                    "episode_id": episode.episode_id, "scope": decision.scope,
                    "reason": decision.reason})
            elif decision.decision == "legacy":
                counts["legacy"] += 1
                legacy_ids.append(episode.episode_id)
                accepted_ids.append(episode.episode_id)
            else:
                counts["admitted"] += 1
                accepted_ids.append(episode.episode_id)
        counts["accepted_for_training"] = len(accepted_ids)
        refusals.sort(key=lambda item: (item["episode_id"], item["reason"] or ""))
        # Without a verified chain every declared episode is refused by the
        # criterion's own rule; that is one cause, not N damaged episodes, so
        # the integrity classification is suppressed and explained once.
        integrity = ([item for item in refusals
                      if item["reason"] in _ADMISSION_INTEGRITY_REASONS]
                     if chain_verified else [])
        payload.update({
            "run_chain_verified": chain_verified,
            "counts": counts,
            "refusals": refusals,
            "legacy_episode_ids": sorted(legacy_ids),
            "accepted_episode_ids": sorted(accepted_ids),
            "integrity_failures": integrity,
        })
        if not chain_verified:
            blockers.append(
                "admission:run_chain_unverified:declared episodes cannot be bound "
                "to a verified run; run ids not in a verified chain are refused")
        for item in integrity:
            blockers.append(
                f"admission:{item['reason']}:{item['episode_id']}")
        payload["status"] = "passed" if not blockers else "failed_closed"
        return payload, blockers, decisions

    # --------------------------------------------------------- 7.chronology
    def _chronology(
        self, chain_records: Sequence[Any],
        decisions: Mapping[str, tuple[Any, LearningEpisode]],
    ) -> tuple[dict[str, Any], list[str], tuple[LearningEpisode, ...]]:
        """Order the accepted training set by its own evidence, never clocks.

        ``order_episodes`` orders *inside* a session (its own recorded monotonic
        sequence, with the chain-named sessions as the cross-session manifest).
        The run order on top of that comes from the **verified run chain**:
        production writes one fixed session id for every run, so a session label
        -- and any monotonic comparison across runs, which a reboot restarts --
        cannot order runs.  The restart boundary is the same chain fact: which
        run admitted each accepted episode, and where the last contributing run
        begins (see :func:`_verified_run_order`).  Nothing unprovable is guessed:
        an unattributable episode, a run outside the chain, an unverified chain,
        a single contributing run or clock evidence that contradicts the chain
        where the chain proves one clock ran all yield ``restart_boundary=None``
        with a stable reason.
        """
        blockers: list[str] = []
        payload: dict[str, Any] = {
            "status": "failed_closed",
            "episode_count": 0,
            "sessions": [],
            "session_source": None,
            "ordered_episode_ids": [],
            "monotonic_reset_sessions": [],
            **_no_restart_boundary(
                RESTART_BOUNDARY_REASON_NOT_ESTABLISHED).as_record(),
            "error": None,
            "blockers": blockers,
        }
        accepted = tuple(
            episode for episode_id, (decision, episode) in sorted(decisions.items())
            if decision is not None
            and decision.decision in _ADMISSION_ACCEPTED_DECISIONS)
        if not accepted:
            payload.update({
                "status": "passed", "episode_count": 0, "session_source":
                "single_session",
                **_no_restart_boundary(
                    RESTART_BOUNDARY_REASON_NO_ACCEPTED_EPISODES).as_record()})
            return payload, blockers, ()
        try:
            events = {event.event_id: event
                      for event in _readonly_event_store(self.data_root).verify_all()}
        except Exception as exc:  # noqa: BLE001
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"chronology:event_index_unavailable:{payload['error']}")
            return payload, blockers, ()
        sessions = tuple(dict.fromkeys(episode.session_id for episode in accepted))
        chain_sessions = tuple(dict.fromkeys(
            record.start_event.session_id for record in chain_records))
        session_order: tuple[str, ...] | None = None
        if len(sessions) > 1:
            # Several sessions: the order must come from a persisted, verified
            # manifest.  The verified run chain is that manifest; without it
            # ``order_episodes`` refuses (``session_order_missing``) instead of
            # guessing from wall or monotonic clocks.  A chain that names only
            # some of the present sessions is refused by the coverage rule.
            session_order = tuple(
                session for session in chain_sessions if session in set(sessions)) or None
        try:
            chronology = order_episodes(accepted, events, session_order=session_order)
        except EpisodeChronologyError as exc:
            payload["error"] = f"{exc.reason}: {exc.detail}"
            blockers.append(f"chronology:{exc.reason}:{exc.detail}")
            return payload, blockers, ()
        except (TypeError, ValueError) as exc:  # noqa: BLE001
            payload["error"] = f"{type(exc).__name__}: {exc}"
            blockers.append(f"chronology:unavailable:{payload['error']}")
            return payload, blockers, ()
        ordered = tuple(chronology.episodes)
        source = ("single_session" if chronology.session_order_source == "single_session"
                  else "verified_run_chain")
        # ``order_episodes`` has already proven that every ordered episode's four
        # events exist, belong to the episode's own session/environment and
        # rebuild it exactly, so the declaration read here is this episode's own
        # causal evidence -- and the run it names is checked against the same
        # verified chain the admission criterion used.  The run order on top of
        # the within-session order is that chain's own order; a monotonic reading
        # is only ever compared inside one run.
        run_order = _verified_run_order(ordered, events, chain_records)
        ordered = run_order.episodes
        payload.update({
            "status": "passed",
            "episode_count": len(ordered),
            "sessions": list(chronology.session_order),
            "session_source": source,
            "ordered_episode_ids": [episode.episode_id for episode in ordered],
            "ordered_run_ids": list(run_order.run_ids),
            "monotonic_reset_sessions": list(chronology.monotonic_reset_sessions),
            **run_order.boundary.as_record(),
        })
        return payload, blockers, ordered

    # ------------------------------------------------------ 8.human learning
    def _human_learning(
        self,
        ordered: tuple[LearningEpisode, ...],
        decisions: Mapping[str, tuple[Any, LearningEpisode]],
        held_out: tuple[LearningEpisode, ...],
        chronology: Mapping[str, Any],
        chronology_blockers: Sequence[str],
        *,
        admission_clean: bool,
    ) -> tuple[dict[str, Any], list[str]]:
        """Assess the accepted training set against the caller's held-out set.

        A retained-experience claim additionally needs the admission pass to be
        clean: a root whose evidence contains damaged or refused episodes may
        not describe itself as retaining verified experience, even when the
        surviving episodes alone would have supported that reading.
        """
        blockers: list[str] = []
        chronology_passed = chronology["status"] == "passed"
        proven: list[LearningEpisode] = []
        unverified: list[dict[str, str]] = []
        for episode in held_out:
            decision, stored = decisions.get(episode.episode_id, (None, None))
            if stored is None or decision is None:
                unverified.append({
                    "episode_id": episode.episode_id,
                    "reason": "not_persisted_in_this_data_root"})
                continue
            if stored != episode:
                unverified.append({
                    "episode_id": episode.episode_id,
                    "reason": "record_differs_from_the_persisted_episode"})
                continue
            if not (decision.decision == "refused"
                    and decision.reason == ADMISSION_HELDOUT_DECLARED):
                unverified.append({
                    "episode_id": episode.episode_id,
                    "reason": decision.reason or decision.decision})
                continue
            # The durable declaration is the proof that this experience was not
            # updated by training; the persisted record is used, not the copy.
            proven.append(stored)
        proven = tuple(proven)
        training_ids = {episode.episode_id for episode in ordered}
        overlap = sorted(training_ids & {episode.episode_id for episode in proven})

        behavior_evidence = None
        assessment = None
        error = None
        if chronology_passed:
            try:
                behavior_evidence = measure_behavior_evidence(
                    ordered,
                    restart_boundary=(chronology["restart_boundary"]
                                      if isinstance(chronology["restart_boundary"], int)
                                      else None))
                assessment = HumanLearningEvaluator.assess(
                    ordered, held_out=proven, behavior_evidence=behavior_evidence)
            except Exception as exc:  # noqa: BLE001 - an unassessable set is a refusal
                error = f"{type(exc).__name__}: {exc}"
                blockers.append(f"human_learning:unavailable:{error}")

        missing: list[str] = []
        if not chronology_passed:
            missing.append(
                "训练集合未通过已核实时序，无法评估："
                + ";".join(chronology_blockers))
        if not admission_clean:
            missing.append(
                "准入核验未通过（存在受损或被拒绝的准入证据），不能据此声称保留经历")
        held_out_missing: list[str] = []
        if not held_out:
            held_out_missing.append(
                "调用方未提供留出集（held_out）；没有未更新过的留出经历就不能声称"
                "留出情境中的行为改善")
        for item in unverified:
            held_out_missing.append(
                f"留出集条目未被证明为未更新的heldout经历：{item['episode_id']}"
                f"（{item['reason']}）")
        if overlap:
            held_out_missing.append(
                f"留出集与训练经历重叠：{','.join(overlap)}")
        if assessment is not None:
            missing.extend(assessment.missing_evidence)

        experience_retained = bool(
            assessment is not None
            and assessment.status in {"EXPERIENCE_RETAINED", "LEARNED"}
            and chronology_passed
            and admission_clean)
        behavior_improved = bool(
            assessment is not None
            and assessment.status == "LEARNED"
            and chronology_passed
            and admission_clean
            and proven
            and not unverified
            and not overlap)

        experience_missing: list[str] = []
        if not experience_retained:
            if not chronology_passed:
                experience_missing.append("训练集合未通过已核实时序")
            if not admission_clean:
                experience_missing.append(
                    "准入核验未通过（存在受损或被拒绝的准入证据）")
            if not experience_missing:
                if assessment is not None:
                    experience_missing.extend(assessment.missing_evidence)
                else:
                    experience_missing.append(error or "评估不可用")
        behavior_missing = [] if behavior_improved else _dedupe(
            [*held_out_missing, *missing])

        payload: dict[str, Any] = {
            "status": ("established" if behavior_improved
                       else "insufficient_evidence" if assessment is not None
                       else "failed_closed"),
            "training_episode_ids": [episode.episode_id for episode in ordered],
            "training_episode_count": len(ordered),
            "held_out_provided": bool(held_out),
            "held_out_count": len(held_out),
            "held_out_proven_heldout": len(proven),
            "held_out_unverified": unverified,
            "held_out_overlap_with_training": overlap,
            "assessment": assessment.to_dict() if assessment is not None else None,
            "behavior_evidence": (behavior_evidence.to_dict()
                                  if behavior_evidence is not None else None),
            "parameter_evidence_state": (
                assessment.parameter_evidence_state
                if assessment is not None else "not_provided"),
            "restart_boundary": chronology["restart_boundary"],
            "error": error,
            "experience_retained": experience_retained,
            "behavior_improved_on_held_out": behavior_improved,
            "experience_retained_missing": experience_missing,
            "behavior_improved_missing": behavior_missing,
            "blockers": blockers,
        }
        return payload, blockers

    # ------------------------------------------ 9.growth-gate input replay (A)
    def _growth_gate_inputs(self) -> tuple[dict[str, Any], list[str]]:
        """Land the accepted growths' gate inputs and re-derive the acceptance.

        The source is the durable growth-decision event
        (``production_dn_growth``), the same record the growth engine persisted;
        the acceptance product previously did not carry it.  Every accepted
        record's inputs are copied verbatim and a ``recomputed`` block re-derives
        ``gate_kind`` and the accept verdict with the gate's own function from
        landed scalars.  Additive: never returns a blocker, so this appendix
        cannot move the report status.
        """
        payload: dict[str, Any] = {
            "status": "passed",
            "source": GROWTH_DECISION_EVENT_SOURCE,
            "counts": {"decision_events": 0, "accepted": 0,
                       "accepted_with_gate_inputs": 0},
            "entries": [],
            "recompute_mismatches": [],
            "error": None,
            "blockers": [],
        }
        try:
            events = _readonly_event_store(self.data_root).verify_all()
        except Exception as exc:  # noqa: BLE001 - an unreadable store is reported
            payload["error"] = f"{type(exc).__name__}: {exc}"
            payload["status"] = "failed_closed"
            return payload, []
        for event in events:
            if event.source != GROWTH_DECISION_EVENT_SOURCE:
                continue
            record = event.payload if isinstance(event.payload, Mapping) else {}
            payload["counts"]["decision_events"] += 1
            if record.get("status") != GROWTH_DECISION_ACCEPTED_STATUS:
                continue
            payload["counts"]["accepted"] += 1
            landed = {name: record.get(name) for name in GROWTH_GATE_LANDED_FIELDS}
            recomputed = recompute_growth_gate(record)
            fraction = record.get("improved_fraction")
            size = record.get("holdout_size")
            improved_count = (float(fraction) * float(size)
                              if _is_finite_number(fraction)
                              and _is_finite_number(size) else None)
            integral = (improved_count is not None and abs(
                improved_count - round(improved_count)) <= 1e-9)
            consistent = bool(
                recomputed["gate_kind"] is not None
                and recomputed["gate_kind"] == record.get("gate_kind")
                and recomputed["gate_passed"] is True
                and integral)
            if recomputed["gate_kind"] is not None:
                payload["counts"]["accepted_with_gate_inputs"] += 1
            payload["entries"].append({
                "event_id": getattr(event, "event_id", None),
                **landed,
                "recomputed": {
                    "gate_kind": recomputed["gate_kind"],
                    "gate_passed": recomputed["gate_passed"],
                    "paired_dimension": recomputed["paired_dimension"],
                    "error": recomputed["error"],
                    "improved_count_recomputed": improved_count,
                    "improved_count_is_integral": integral,
                },
                "consistent": consistent,
            })
            if not consistent:
                payload["recompute_mismatches"].append({
                    "event_id": getattr(event, "event_id", None),
                    "landed_gate_kind": record.get("gate_kind"),
                    "recomputed_gate_kind": recomputed["gate_kind"],
                    "recomputed_gate_passed": recomputed["gate_passed"],
                    "improved_count_is_integral": integral,
                    "error": recomputed["error"],
                })
        if payload["recompute_mismatches"]:
            payload["status"] = "inconsistent"
        return payload, []

    # ------------------------------------ 10.durable learning provenance (B)
    def _durable_learning_provenance(
        self,
        learning: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Label the durable checkpoint's learning record against the verdict.

        The durable checkpoint embeds ``metadata.human_learning_assessment``,
        which the runtime may write on a path with no BehaviorEvidence and no
        held-out set; that record is a **no-evidence snapshot** and must never
        be read as the authoritative verdict.  This section reports it, labels
        it, and compares the two field-by-field so they are distinguishable.
        Additive: reads the checkpoint payload already in the report and writes
        nothing.
        """
        active = checkpoint.get("active")
        metadata = (active.get("metadata")
                    if isinstance(active, Mapping) else None)
        assessment = (metadata.get("human_learning_assessment")
                      if isinstance(metadata, Mapping) else None)
        verdict = (learning.get("assessment")
                   if isinstance(learning.get("assessment"), Mapping) else None)
        verdict_view = ({name: (verdict.get(name) if verdict else None)
                         for name in _DURABLE_ASSESSMENT_COMPARABLE_FIELDS})
        if not isinstance(assessment, Mapping):
            return {
                "status": "insufficient_evidence",
                "checkpoint_slot": "/".join(SUBJECT_ACTIVE_CHECKPOINT),
                "checkpoint_metadata_field": "human_learning_assessment",
                "assessment_present": False,
                "assessment_provenance": CHECKPOINT_ASSESSMENT_PROVENANCE_ABSENT,
                "assessment_source": None,
                "checkpoint_assessment": None,
                "acceptance_verdict": verdict_view,
                "comparable_fields": list(_DURABLE_ASSESSMENT_COMPARABLE_FIELDS),
                "same_source": False,
                "distinguishable": True,
                "note": (
                    "the durable checkpoint carries no human_learning_assessment; "
                    "the acceptance verdict in this report is the only learning "
                    "verdict for this root"),
            }
        evidence_backed = _assessment_is_evidence_backed(assessment)
        checkpoint_view = {name: assessment.get(name)
                           for name in _DURABLE_ASSESSMENT_COMPARABLE_FIELDS}
        same_source = bool(
            verdict is not None
            and all(checkpoint_view[name] == verdict_view[name]
                    for name in _DURABLE_ASSESSMENT_COMPARABLE_FIELDS))
        if same_source:
            label = DURABLE_LEARNING_SAME_SOURCE
        elif evidence_backed:
            label = DURABLE_LEARNING_DIVERGED
        else:
            label = DURABLE_LEARNING_NO_EVIDENCE_SNAPSHOT
        source = assessment.get(CHECKPOINT_ASSESSMENT_SOURCE_FIELD)
        if source not in {CHECKPOINT_ASSESSMENT_SOURCE_MEASURED,
                          CHECKPOINT_ASSESSMENT_SOURCE_NO_EVIDENCE}:
            source = None
        provenance = (CHECKPOINT_ASSESSMENT_SOURCE_MEASURED if evidence_backed
                      else CHECKPOINT_ASSESSMENT_SOURCE_NO_EVIDENCE)
        if label == DURABLE_LEARNING_SAME_SOURCE:
            note = (
                "the durable checkpoint's learning record matches the acceptance "
                "verdict field-by-field on the comparable fields")
        elif label == DURABLE_LEARNING_NO_EVIDENCE_SNAPSHOT:
            note = (
                "the durable checkpoint's learning record was produced without "
                "BehaviorEvidence and without a held-out set: it is a "
                "no-evidence snapshot, NOT the acceptance verdict; the "
                "authoritative verdict is this report's human_learning.assessment")
        else:
            note = (
                "the durable checkpoint's learning record carries evidence but "
                "differs from the acceptance verdict; do not read it as the "
                "verdict")
        return {
            "status": "passed" if label == DURABLE_LEARNING_SAME_SOURCE
            else "insufficient_evidence",
            "checkpoint_slot": "/".join(SUBJECT_ACTIVE_CHECKPOINT),
            "checkpoint_metadata_field": "human_learning_assessment",
            "assessment_present": True,
            "assessment_provenance": provenance,
            "assessment_source": source,
            "checkpoint_assessment": checkpoint_view,
            "acceptance_verdict": verdict_view,
            "comparable_fields": list(_DURABLE_ASSESSMENT_COMPARABLE_FIELDS),
            "same_source": same_source,
            "distinguishable": True,
            "label": label,
            "note": note,
        }


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        text = str(value)
        if text and text not in seen:
            seen[text] = None
    return list(seen)


def _report_shape_problems(report: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    for name in _REQUIRED_REPORT_FIELDS:
        if name not in report:
            problems.append(f"report:field_missing:{name}")
        elif report[name] is None and name not in _NULLABLE_REPORT_FIELDS:
            problems.append(f"report:field_null:{name}")
    for section, expected in (
            ("entrypoint_identity", {"status", "chain_verified", "runs"}),
            ("provenance", {"status", "runs"}),
            ("recovery", {"status", "ready"}),
            ("full_chain_audit", {"status", "structure_complete"}),
            ("checkpoint", {"status", "active", "best"}),
            ("admission", {"status", "counts", "refusals"}),
            ("chronology", {"status", "session_source"}),
            ("human_learning", {"status", "held_out_proven_heldout"}),
            ("growth_gate_inputs", {"status", "source", "counts", "entries"}),
            ("durable_learning_provenance",
             {"status", "assessment_provenance", "same_source"})):
        block = report.get(section)
        if not isinstance(block, Mapping):
            problems.append(f"report:section_missing:{section}")
            continue
        for key in sorted(expected):
            if key not in block:
                problems.append(f"report:section_field_missing:{section}.{key}")
    return problems


__all__ = [
    "ACCEPTANCE_SCHEMA",
    "ACCEPTANCE_SCOPE",
    "RESTART_BOUNDARY_BASIS_NONE",
    "RESTART_BOUNDARY_BASIS_VERIFIED_RUN_CHAIN",
    "RESTART_BOUNDARY_REASON_ATTRIBUTION_MISSING",
    "RESTART_BOUNDARY_REASON_NO_ACCEPTED_EPISODES",
    "RESTART_BOUNDARY_REASON_NOT_ESTABLISHED",
    "RESTART_BOUNDARY_REASON_ORDER_CONFLICT",
    "RESTART_BOUNDARY_REASON_RUN_CHAIN_UNVERIFIED",
    "RESTART_BOUNDARY_REASON_RUN_NOT_IN_CHAIN",
    "RESTART_BOUNDARY_REASON_SINGLE_RUN",
    "RESTART_BOUNDARY_REASON_VERIFIED_RUN_CHAIN",
    "AcceptanceAuthority",
    "AcceptanceReport",
    "CHECKPOINT_ASSESSMENT_SOURCE_MEASURED",
    "CHECKPOINT_ASSESSMENT_SOURCE_NO_EVIDENCE",
    "DURABLE_LEARNING_NO_EVIDENCE_SNAPSHOT",
    "DURABLE_LEARNING_SAME_SOURCE",
    "GROWTH_DECISION_EVENT_SOURCE",
    "TASK_LEARNING_NOTE",
    "recompute_growth_gate",
]
