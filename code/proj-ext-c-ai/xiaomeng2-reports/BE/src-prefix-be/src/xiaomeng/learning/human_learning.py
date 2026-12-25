"""Human-reference checks for whether an experience became a capability.

This module deliberately does not score a loss, a reward, or the number of
stored memories.  A person has learned when a causal experience changes what
they do later, including after a pause/restart and in a changed situation.
The evaluator therefore treats an episode as evidence, never as proof by
itself, and reports the missing links explicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from xiaomeng.episodes.repository import LearningEpisode
from xiaomeng.learning.behavior_evidence import (
    BehaviorEvidence,
    ParameterPredictionEvidence,
)


@dataclass(frozen=True)
class HumanLearningAssessment:
    """Conservative, explainable assessment of one subject's experience."""

    status: str
    verified_experiences: int
    failed_experiences: int
    distinct_initial_states: int
    distinct_sessions: int
    distinct_environments: int
    delayed_revisits: int
    held_out_verified: int
    behavior_change_observed: bool
    restart_recovered: bool
    missing_evidence: tuple[str, ...]
    # Independent parameter-level evidence channel (optional; defaults are the
    # explicit "not provided" state so older persisted assessments stay valid and
    # are read as **not measured**, never as a passing numeric zero).
    parameter_evidence_state: str = "not_provided"
    parameter_evidence_sufficient: bool = False
    parameter_prediction_error: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class HumanLearningEvaluator:
    """Assess learning using the human causal tests required by the project.

    ``episodes`` are immutable records produced by the complete runtime.  A
    caller may supply held-out episodes and independent evidence that the
    retained subject selected a changed/better action.  Without those two
    observations this class intentionally refuses to say ``LEARNED``.

    ``behavior_evidence`` is the preferred way to supply the behaviour and
    restart observations: it is *measured* from the recorded experience by
    :func:`xiaomeng.learning.behavior_evidence.measure_behavior_evidence`,
    rather than asserted by the caller.  When it is omitted the assessment
    still runs for backward compatibility but records explicitly that the
    behaviour change was never objectively measured.
    """

    @staticmethod
    def assess(
        episodes: Iterable[LearningEpisode],
        *,
        held_out: Iterable[LearningEpisode] = (),
        behavior_change_observed: bool = False,
        restart_recovered: bool = False,
        behavior_evidence: BehaviorEvidence | None = None,
        parameter_evidence: ParameterPredictionEvidence | None = None,
    ) -> HumanLearningAssessment:
        # Measured behaviour evidence, when supplied, is the authority for the
        # behaviour/restart links.  It is never silently overridden by the
        # caller's booleans: a caller that supplies evidence is asserting that
        # it was measured from the real experience.
        if parameter_evidence is not None \
                and not isinstance(parameter_evidence, ParameterPredictionEvidence):
            raise ValueError(
                "parameter_evidence must be a ParameterPredictionEvidence or None")
        behaviour_measured = behavior_evidence is not None
        if behavior_evidence is not None:
            behavior_change_observed = behavior_evidence.behavior_change_observed
            restart_recovered = behavior_evidence.restart_recovered

        # The parameter-level channel is resolved from the explicit object first,
        # then from the measured behaviour evidence, and otherwise stays
        # "not_provided".  It is an **additional** requirement: it can only ever
        # remove a LEARNED claim, never add one, and a non-measured state is never
        # coerced into a passing value.
        if parameter_evidence is not None:
            parameter_state = parameter_evidence.state
            parameter_ok = parameter_evidence.evidence_sufficient
            parameter_error = parameter_evidence.parameter_error
        elif behavior_evidence is not None \
                and behavior_evidence.parameter_evidence_state != "missing":
            parameter_state = behavior_evidence.parameter_evidence_state
            parameter_ok = behavior_evidence.parameter_evidence_sufficient
            parameter_error = behavior_evidence.parameter_prediction_error
        else:
            parameter_state = "not_provided"
            parameter_ok = False
            parameter_error = None
        parameter_required = parameter_state != "not_provided"
        # Episode repositories are append-only, but callers can still pass a
        # manifest more than once.  Counting the same immutable episode twice
        # would manufacture evidence, so collapse by identity and reject an
        # identity collision with different content.
        def unique_records(values: Iterable[LearningEpisode]) -> tuple[LearningEpisode, ...]:
            seen: dict[str, LearningEpisode] = {}
            for episode in values:
                previous = seen.get(episode.episode_id)
                if previous is not None:
                    if previous.content_hash != episode.content_hash:
                        raise ValueError("episode identity collision")
                    continue
                seen[episode.episode_id] = episode
            return tuple(seen.values())

        records = unique_records(episodes)
        holdout = unique_records(held_out)
        training_ids = {e.episode_id for e in records}
        overlapping_holdout = {e.episode_id for e in holdout} & training_ids
        # A training episode cannot also be a held-out test.  Keep the
        # assessment conservative and explain the leakage instead of raising
        # from a long-running production training process.
        if overlapping_holdout:
            holdout = tuple(e for e in holdout if e.episode_id not in overlapping_holdout)
        verified = tuple(e for e in records if e.verification_status == "VERIFIED")
        failed = tuple(e for e in records if e.verification_status == "FAILED")
        states = {e.before_event_id for e in verified}
        sessions = {e.session_id for e in verified}
        environments = {e.environment_id for e in verified}

        # A delayed revisit is a later verified use of the same action after
        # another observed transition.  It is a causal proxy for remembering
        # a relation rather than succeeding only once by chance.
        delayed = 0
        last_by_action: dict[tuple[str, str], int] = {}
        for index, episode in enumerate(records):
            if episode.verification_status != "VERIFIED":
                continue
            key = (episode.environment_id, episode.action_key)
            previous = last_by_action.get(key)
            if previous is not None and index - previous > 1:
                delayed += 1
            last_by_action[key] = index

        heldout_verified = sum(e.verification_status == "VERIFIED" for e in holdout)
        training_states = {e.before_event_id for e in verified}
        heldout_novel_verified = sum(
            e.verification_status == "VERIFIED" and e.before_event_id not in training_states
            for e in holdout
        )
        # Missing links are regenerated here from the booleans above rather
        # than trusting persisted display text, so audit output stays readable
        # even for a checkpoint written by an older build.
        missing: list[str] = []
        if len(verified) < 3:
            missing.append("至少三次独立成功经历")
        if len(states) < 2:
            missing.append("不同初始情境中的成功")
        if delayed < 1:
            missing.append("暂停或间隔后的再次使用")
        if overlapping_holdout:
            missing.append("留出情境与训练经历重叠")
        if not holdout:
            missing.append("未见过的留出情境验证")
        elif heldout_novel_verified < 1:
            missing.append("留出情境中可重复的成功")
        if not behavior_change_observed:
            missing.append("经验改变后续选择或行为的独立证据")
        if not behaviour_measured:
            # The behaviour link was supplied as a caller boolean instead of a
            # measurement; say so instead of implying it was observed.
            missing.append("行为改变未经客观测量（调用方未提供 BehaviorEvidence）")
        if behavior_evidence is not None and not behavior_evidence.evidence_sufficient:
            missing.append("行为测量证据不足")
        if not restart_recovered:
            missing.append("重启后仍能使用该经验")
        if len(environments) < 2:
            missing.append("跨环境迁移证据")
        if parameter_required and not parameter_ok:
            missing.append("参数级预测误差未经独立完整测量")

        complete = (
            len(verified) >= 3 and len(states) >= 2 and delayed >= 1
            and not overlapping_holdout and heldout_novel_verified >= 1
            and behaviour_measured
            and behavior_evidence.evidence_sufficient
            and behavior_change_observed
            and restart_recovered
            and (not parameter_required or parameter_ok)
        )
        status = "LEARNED" if complete else (
            "EXPERIENCE_RETAINED" if verified else "NO_LEARNING_EVIDENCE"
        )
        return HumanLearningAssessment(
            status=status,
            verified_experiences=len(verified),
            failed_experiences=len(failed),
            distinct_initial_states=len(states),
            distinct_sessions=len(sessions),
            distinct_environments=len(environments),
            delayed_revisits=delayed,
            held_out_verified=heldout_verified,
            behavior_change_observed=bool(behavior_change_observed),
            restart_recovered=bool(restart_recovered),
            missing_evidence=tuple(missing),
            parameter_evidence_state=parameter_state,
            parameter_evidence_sufficient=bool(parameter_ok),
            parameter_prediction_error=parameter_error,
        )


__all__ = ["HumanLearningAssessment", "HumanLearningEvaluator"]
