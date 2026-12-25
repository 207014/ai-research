"""The one verified-run-chain order and restart-boundary derivation.

This module exists so the *runtime* and the *acceptance authority* state the
same run order and the same restart boundary from the same durable facts: the
verified run-lifecycle chain (``EventStore.verify_run_lifecycle``) and each
accepted episode's own ``learning_admission.run_id`` declaration.  It used to
live only inside ``xiaomeng.runtime.acceptance`` while
``ProductionRuntime.assess_human_learning`` ordered the accepted set by a
single-session ``monotonic_ns`` sort over the one fixed ``production`` session
id -- a second criterion that disagrees with the authority exactly where it
matters (a machine reboot restarts the monotonic clock, so an earlier run's
readings can be larger than a later run's).

Production writes one fixed ``session_id`` for every run, so a session label --
and therefore ``order_episodes``' single-session monotonic sort -- cannot order
*runs*: the run order comes from the verified chain alone (durable, hash-linked
predecessor declarations), and monotonic readings order episodes only
**inside** their own run, the one interval over which a monotonic clock is
guaranteed to be a single clock.  ``order_episodes`` still performs every
per-episode proof (four events present, matching session/environment, exact
rebuild); callers hand its result in and this module regroups it by chain
position.

The boundary is the first episode of the **last contributing run** in chain
order: "after the restart" is exactly that run's accepted episodes.  Nothing is
ever guessed from file order, mtimes, ``session_id`` labels or wall/monotonic
clocks: an unattributable episode, a run outside the chain, an unverified
chain, a single contributing run or clock evidence that contradicts the chain
where the chain's own facts prove one clock ran all yield ``index=None`` with a
stable reason code.  Fail closed is the only fallback; there is no clock-based
degradation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from xiaomeng.episodes.repository import LearningEpisode

# ``restart_boundary_basis`` names the two possible cases -- proven by the
# chain, or no boundary at all -- and ``restart_boundary_reason`` is a stable
# code naming the exact fact behind it (never free text, so a consumer can rely
# on it).
RESTART_BOUNDARY_BASIS_VERIFIED_RUN_CHAIN = "verified_run_chain"
RESTART_BOUNDARY_BASIS_NONE = "none"

# Stable reasons.  ``verified_run_chain_boundary`` is the derived case; every
# other code names why no boundary exists, and no boundary is ever guessed.
RESTART_BOUNDARY_REASON_VERIFIED_RUN_CHAIN = "verified_run_chain_boundary"
RESTART_BOUNDARY_REASON_NO_ACCEPTED_EPISODES = "no_accepted_episodes"
RESTART_BOUNDARY_REASON_RUN_CHAIN_UNVERIFIED = "run_chain_unverified"
RESTART_BOUNDARY_REASON_ATTRIBUTION_MISSING = "episode_run_attribution_missing"
RESTART_BOUNDARY_REASON_RUN_NOT_IN_CHAIN = "run_not_in_verified_chain"
RESTART_BOUNDARY_REASON_SINGLE_RUN = "single_run"
# The clock evidence contradicts the chain where the chain's own boundary facts
# prove one clock was running (see ``_clock_evidence_contradicts_chain``).  A
# reading *below* the earlier run's last reading is not a contradiction: that is
# exactly what a machine reboot leaves behind, and monotonic clocks are
# restarted, not used, across such a boundary.
RESTART_BOUNDARY_REASON_ORDER_CONFLICT = "run_order_conflict"
# The chronology pass did not get far enough to judge the boundary (an
# unreadable event index, or an order that could not be established at all).
RESTART_BOUNDARY_REASON_NOT_ESTABLISHED = "not_established"


@dataclass(frozen=True)
class RestartBoundary:
    """One restart-boundary fact: the index, the run behind it, and its basis.

    ``index`` is the position in the accepted, ordered episode sequence at which
    the last contributing verified run begins -- the same integer
    ``measure_behavior_evidence`` has always been handed.  The other fields are
    the honest provenance of that index, or of its refusal.
    """

    index: int | None
    run_id: str | None
    run_index: int | None
    session_id: str | None
    basis: str
    reason: str

    def as_record(self) -> dict[str, Any]:
        return {
            "restart_boundary": self.index,
            "restart_boundary_run_id": self.run_id,
            "restart_boundary_run_index": self.run_index,
            "restart_boundary_session": self.session_id,
            "restart_boundary_basis": self.basis,
            "restart_boundary_reason": self.reason,
        }


def no_restart_boundary(reason: str) -> RestartBoundary:
    """The one refusals shape: no index, no run, basis ``none``, stable reason."""
    return RestartBoundary(None, None, None, None,
                           RESTART_BOUNDARY_BASIS_NONE, reason)


@dataclass(frozen=True)
class RunAttribution:
    """The verified run behind every accepted episode, or the stable refusal.

    ``positions`` holds the chain position of the run that admitted each episode,
    in input order; ``reason`` is the stable code naming why no run could be
    attributed at all (``None`` when attribution succeeded).
    """

    positions: tuple[int, ...]
    reason: str | None

    @property
    def attributed(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class RunOrderedTrainingSet:
    """The accepted episodes in proven run order, plus the restart-boundary fact.

    ``episodes`` is the one sequence the measurement is handed: runs in verified
    chain order (see :func:`verified_run_order`), and inside one run the order
    its own recorded monotonic sequence supports.  ``boundary`` is the restart
    fact -- the first episode of the last contributing run of the chain, or a
    stable refusal with ``index=None``.
    """

    episodes: tuple[LearningEpisode, ...]
    run_ids: tuple[str, ...]
    boundary: RestartBoundary


def _attribute_episodes_to_runs(
    ordered: Sequence[LearningEpisode],
    events: Mapping[str, Any],
    chain_records: Sequence[Any],
) -> RunAttribution:
    """Attribute every accepted episode to the verified run that admitted it.

    The ``learning_admission`` declaration on the episode's own action *and*
    independent-verification events (read back through the admission criterion's
    own ``_declaration_half`` / ``_declaration_valid``, so the same contract is
    composed, not restated) must be present, valid and identical, must name a
    run the verified chain covers, and that run's chain binding must be exactly
    this episode's session/environment.  Nothing else attributes an episode: an
    episode with no provable run (pre-declaration history), a run outside the
    chain and an unverified chain are refused with their stable reason.
    """
    # Imported here, not at module scope: the one admission criterion lives in
    # ``production``, which imports this module, and the criterion is composed
    # where it is defined so its contract is never restated.
    from xiaomeng.runtime.production import EpisodeAdmissionResolver

    if not chain_records:
        return RunAttribution((), RESTART_BOUNDARY_REASON_RUN_CHAIN_UNVERIFIED)
    run_ids = [str(record.run_id) for record in chain_records]
    if len(set(run_ids)) != len(run_ids):
        # A chain with a repeated run id cannot order the runs at all; the
        # lifecycle verifier refuses one, and nothing is attributed from it.
        return RunAttribution((), RESTART_BOUNDARY_REASON_RUN_CHAIN_UNVERIFIED)
    positions = {run_id: index for index, run_id in enumerate(run_ids)}
    bindings = {run_id: (record.start_event.session_id,
                         record.start_event.environment_id)
                for run_id, record in zip(run_ids, chain_records)}
    attributed: list[int] = []
    for episode in ordered:
        declared: str | None = None
        for event_id in (episode.action_event_id, episode.verification_event_id):
            present, value = EpisodeAdmissionResolver._declaration_half(
                events.get(event_id))
            declaration = (value if present and isinstance(value, Mapping)
                           else None)
            if declaration is None or not \
                    EpisodeAdmissionResolver._declaration_valid(declaration):
                return RunAttribution(
                    (), RESTART_BOUNDARY_REASON_ATTRIBUTION_MISSING)
            if declared is None:
                declared = declaration["run_id"]
            elif declared != declaration["run_id"]:
                return RunAttribution(
                    (), RESTART_BOUNDARY_REASON_ATTRIBUTION_MISSING)
        if declared not in positions or bindings[declared] != (
                episode.session_id, episode.environment_id):
            return RunAttribution((), RESTART_BOUNDARY_REASON_RUN_NOT_IN_CHAIN)
        attributed.append(positions[declared])
    return RunAttribution(tuple(attributed), None)


def _episode_start_monotonic(
    episode: LearningEpisode, events: Mapping[str, Any],
) -> int | None:
    """The reading that places one episode in its run's own clock line."""
    value = getattr(events.get(episode.before_event_id), "monotonic_ns", None)
    return value if type(value) is int else None


def _clock_evidence_contradicts_chain(
    ordered: Sequence[LearningEpisode],
    positions: Sequence[int],
    events: Mapping[str, Any],
    chain_records: Sequence[Any],
) -> bool:
    """Whether the episodes' clocks contradict where the chain proves one clock.

    A monotonic reading may only be compared across runs where the chain's own
    durable boundary facts prove a single clock was running: the earlier run has
    a verified end (its episodes are bounded by that reading) and the later run's
    start reading is at or above it.  Where that holds, no episode of the later
    run may be recorded at or before an episode of the earlier one.  Where it
    does not hold -- an interrupted/unterminated earlier run, or a later start
    reading below the earlier end, exactly the shape a machine reboot leaves
    behind -- the two readings are on different clock lines and prove nothing,
    so nothing is refused: the run order still comes from the chain alone.
    """
    windows: dict[int, tuple[int, int]] = {}
    for episode, position in zip(ordered, positions):
        monotonic = _episode_start_monotonic(episode, events)
        if monotonic is None:
            continue
        low, high = windows.get(position, (monotonic, monotonic))
        windows[position] = (min(low, monotonic), max(high, monotonic))
    contributing = tuple(dict.fromkeys(positions))
    for earlier, later in zip(contributing, contributing[1:]):
        if later != earlier + 1:
            # Only runs the chain itself places next to each other can be
            # compared: an intervening run without a verified end breaks the
            # clock line, so nothing is claimed across it.
            continue
        before = windows.get(earlier)
        after = windows.get(later)
        if before is None or after is None:
            continue
        earlier_end = chain_records[earlier].end_event
        later_start = getattr(chain_records[later].start_event, "monotonic_ns", None)
        if earlier_end is None or type(later_start) is not int:
            # The earlier run left no durable upper reading (it was interrupted
            # or never terminated), so its episodes are not bounded by it.
            continue
        if type(getattr(earlier_end, "monotonic_ns", None)) is not int:
            continue
        if later_start < earlier_end.monotonic_ns:
            # The clock reading went backwards between the two runs: a restart
            # (reboot) boundary, over which monotonic readings are not evidence.
            continue
        if after[0] <= before[1]:
            return True
    return False


def verified_run_order(
    ordered: Sequence[LearningEpisode],
    events: Mapping[str, Any],
    chain_records: Sequence[Any],
) -> RunOrderedTrainingSet:
    """Order the accepted set by the verified run chain and place the boundary.

    ``ordered`` must already be an evidence-verified sequence (``order_episodes``
    has proven every episode's four events, session/environment and rebuild);
    this function regroups it by chain position with a stable sort, so it can
    never move two episodes of one run past each other.

    The boundary is the first episode of the **last contributing run** in chain
    order.  It is refused with a stable reason and ``index=None`` when the chain
    cannot attribute an episode (no provable run, a run outside the chain, an
    unverified chain), when only one run contributed, or when the clock evidence
    contradicts the chain where the chain proves one clock ran
    (:func:`_clock_evidence_contradicts_chain`).  File order, mtimes,
    ``session_id`` labels and wall or monotonic clocks never place a boundary.
    """
    if not ordered:
        return RunOrderedTrainingSet(
            tuple(ordered), (),
            no_restart_boundary(RESTART_BOUNDARY_REASON_NO_ACCEPTED_EPISODES))
    attribution = _attribute_episodes_to_runs(ordered, events, chain_records)
    if not attribution.attributed:
        return RunOrderedTrainingSet(
            tuple(ordered), (),
            no_restart_boundary(attribution.reason))
    order = sorted(range(len(ordered)),
                   key=lambda index: attribution.positions[index])
    sequence = tuple(ordered[index] for index in order)
    positions = tuple(attribution.positions[index] for index in order)
    # The contributing runs in chain order: the first occurrence of each chain
    # position in the now chain-ordered sequence.
    run_ids = tuple(str(chain_records[position].run_id)
                    for position in dict.fromkeys(positions))
    if len(set(positions)) < 2:
        # Only one run holds accepted experience: no restart is expressed by
        # this set, and index 0 is not a boundary inside the sequence.
        return RunOrderedTrainingSet(
            sequence, run_ids,
            no_restart_boundary(RESTART_BOUNDARY_REASON_SINGLE_RUN))
    if _clock_evidence_contradicts_chain(sequence, positions, events,
                                         chain_records):
        # The order evidence and the chain disagree about which run came first
        # while the chain proves one clock ran: the boundary is refused rather
        # than guessed from either one alone.
        return RunOrderedTrainingSet(
            sequence, run_ids,
            no_restart_boundary(RESTART_BOUNDARY_REASON_ORDER_CONFLICT))
    last_position = positions[-1]
    index = positions.index(last_position)
    if not 0 < index < len(sequence):
        return RunOrderedTrainingSet(
            sequence, run_ids,
            no_restart_boundary(RESTART_BOUNDARY_REASON_SINGLE_RUN))
    record = chain_records[last_position]
    return RunOrderedTrainingSet(
        sequence, run_ids,
        RestartBoundary(
            index=index, run_id=str(record.run_id), run_index=last_position,
            session_id=record.start_event.session_id,
            basis=RESTART_BOUNDARY_BASIS_VERIFIED_RUN_CHAIN,
            reason=RESTART_BOUNDARY_REASON_VERIFIED_RUN_CHAIN))


def verified_run_restart_boundary(
    ordered: Sequence[LearningEpisode],
    events: Mapping[str, Any],
    chain_records: Sequence[Any],
) -> RestartBoundary:
    """The restart fact of one accepted sequence under one verified chain.

    ``ordered`` is the accepted sequence an authority ordered
    (:func:`verified_run_order`, exposed in the acceptance report as
    ``chronology.ordered_episode_ids``), and the returned ``index`` indexes the
    sequence in that same proven run order (the input is regrouped by the chain
    first, which is a no-op for an already chain-ordered sequence).  Passing a
    sequence some other producer invented does not create a boundary: the run
    order is re-derived from the chain here, and everything the chain cannot
    attribute is refused with the same stable reasons.
    """
    return verified_run_order(ordered, events, chain_records).boundary


__all__ = [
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
    "RestartBoundary",
    "RunAttribution",
    "RunOrderedTrainingSet",
    "no_restart_boundary",
    "verified_run_order",
    "verified_run_restart_boundary",
]
