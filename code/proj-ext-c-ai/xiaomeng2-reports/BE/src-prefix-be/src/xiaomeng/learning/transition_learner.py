"""Non-LLM-first transition and skill candidate learner."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Iterable

from xiaomeng.episodes.repository import LearningEpisode
from xiaomeng.learning.behavior_evidence import (
    BehaviorEvidence,
    ParameterPredictionEvidence,
)
from .human_learning import HumanLearningAssessment, HumanLearningEvaluator


@dataclass(frozen=True)
class TransitionEstimate:
    environment_id: str
    action_key: str
    support: int
    verified_successes: int
    failures: int
    inconclusive: int

    @property
    def confidence(self) -> float:
        total = self.verified_successes + self.failures
        return 0.0 if total == 0 else self.verified_successes / total


@dataclass(frozen=True)
class SkillCandidate:
    skill_id: str
    environment_id: str
    action_key: str
    independent_successes: int
    initial_state_count: int
    status: str


class VerifiedTransitionLearner:
    """Derives conservative transition estimates from immutable episode manifests."""

    def __init__(self) -> None:
        self._episodes: dict[str, LearningEpisode] = {}
        self._lock = RLock()

    def ingest(self, episode: LearningEpisode) -> None:
        with self._lock:
            existing = self._episodes.get(episode.episode_id)
            if existing and existing.content_hash != episode.content_hash:
                raise ValueError("episode identity collision")
            self._episodes[episode.episode_id] = episode

    def ingest_all(self, episodes: Iterable[LearningEpisode]) -> None:
        for episode in episodes:
            self.ingest(episode)

    def accepted_episodes(self) -> tuple[LearningEpisode, ...]:
        """Read-only, lock-protected snapshot of the learner's accepted episodes.

        Returns the durable set in insertion order.  The tuple is a snapshot:
        later ingestions do not alter it, and callers cannot use it to mutate
        the learner's state.  This is the set that received learning credit --
        episodes the complete runtime persisted but never admitted (e.g. an
        unchanged observation) are deliberately absent.
        """
        with self._lock:
            return tuple(self._episodes.values())

    def estimates(self) -> tuple[TransitionEstimate, ...]:
        with self._lock:
            grouped: dict[tuple[str, str], list[LearningEpisode]] = defaultdict(list)
            for episode in self._episodes.values():
                grouped[(episode.environment_id, episode.action_key)].append(episode)
            estimates = []
            for (environment_id, action_key), episodes in sorted(grouped.items()):
                statuses = [episode.verification_status for episode in episodes]
                estimates.append(TransitionEstimate(
                    environment_id=environment_id, action_key=action_key, support=len(episodes),
                    verified_successes=statuses.count("VERIFIED"), failures=statuses.count("FAILED"),
                    inconclusive=statuses.count("INCONCLUSIVE"),
                ))
            return tuple(estimates)

    def skill_candidates(self) -> tuple[SkillCandidate, ...]:
        with self._lock:
            candidates = []
            for estimate in self.estimates():
                successes = [episode for episode in self._episodes.values()
                             if episode.environment_id == estimate.environment_id
                             and episode.action_key == estimate.action_key
                             and episode.verification_status == "VERIFIED"]
                initial_states = {episode.before_event_id for episode in successes}
                status = "CANDIDATE" if len(successes) >= 3 and len(initial_states) >= 2 else "INSUFFICIENT_EVIDENCE"
                candidates.append(SkillCandidate(
                    skill_id=f"skill:{estimate.environment_id}:{estimate.action_key}",
                    environment_id=estimate.environment_id, action_key=estimate.action_key,
                    independent_successes=len(successes), initial_state_count=len(initial_states), status=status,
                ))
            return tuple(candidates)

    def human_learning_assessment(
        self,
        *,
        held_out: Iterable[LearningEpisode] = (),
        behavior_change_observed: bool = False,
        restart_recovered: bool = False,
        behavior_evidence: BehaviorEvidence | None = None,
        parameter_evidence: ParameterPredictionEvidence | None = None,
        ordered_episodes: Iterable[LearningEpisode] | None = None,
    ) -> HumanLearningAssessment:
        """Apply the human-reference learning gate to the current evidence.

        The default deliberately reports missing evidence.  Ingesting an
        episode or generating a candidate cannot silently become a claim that
        the subject learned; callers must supply real held-out and recovery
        observations from the complete runtime.

        ``behavior_evidence`` (measured) and ``parameter_evidence`` (independent
        three-state parameter-level prediction error) are forwarded verbatim; a
        non-measured parameter state can only keep the result below ``LEARNED``,
        never raise it.

        ``ordered_episodes`` optionally supplies the *verified* observation
        order for exactly the episodes this learner already holds (for example
        ``EpisodeRepository.load_ordered``).  It must reproduce the stored set
        field for field: a missing, extra, duplicated or altered record is
        rejected, never repaired.  It only selects the order used by the
        evaluator; ``self._episodes`` -- the durable set and its insertion order
        relied on by existing callers -- is never modified.  Without it the
        previous insertion-order behaviour is unchanged.
        """
        with self._lock:
            records = self.accepted_episodes()
            if ordered_episodes is not None:
                requested = tuple(ordered_episodes)
                if any(not isinstance(item, LearningEpisode) for item in requested):
                    raise TypeError(
                        "ordered_episodes must contain LearningEpisode records")
                counts: dict[str, int] = {}
                for item in requested:
                    counts[item.episode_id] = counts.get(item.episode_id, 0) + 1
                missing = sorted(set(self._episodes) - set(counts))
                extra = sorted(set(counts) - set(self._episodes))
                duplicated = sorted(
                    episode_id for episode_id, count in counts.items() if count > 1)
                if missing or extra or duplicated:
                    raise ValueError(
                        "ordered_episodes must name every learner episode exactly "
                        "once; missing="
                        f"{missing} extra={extra} duplicate={duplicated}")
                for item in requested:
                    if item != self._episodes[item.episode_id]:
                        raise ValueError(
                            f"ordered_episodes record {item.episode_id!r} differs "
                            "from the learner's stored episode")
                records = requested
            return HumanLearningEvaluator.assess(
                records, held_out=tuple(held_out),
                behavior_change_observed=behavior_change_observed,
                restart_recovered=restart_recovered,
                behavior_evidence=behavior_evidence,
                parameter_evidence=parameter_evidence,
            )

    def snapshot(self, path: Path, *, assessment: HumanLearningAssessment | None = None) -> None:
        with self._lock:
            if assessment is None and path.exists():
                # Preserve the last explicitly audited result across routine
                # derived-state flushes.  A malformed/old snapshot is ignored
                # and receives a fresh conservative assessment below.
                try:
                    previous = json.loads(path.read_text(encoding="utf-8"))
                    previous_assessment = previous.get("human_learning_assessment")
                    # Preserve only an explicit audit that contains evidence
                    # unavailable to this learner snapshot (holdout, behavior
                    # change, or restart recovery).  A default assessment with
                    # no such evidence must be recomputed after new episodes.
                    explicit = isinstance(previous_assessment, dict) and (
                        int(previous_assessment.get("held_out_verified", 0)) > 0
                        or bool(previous_assessment.get("behavior_change_observed", False))
                        or bool(previous_assessment.get("restart_recovered", False))
                        or bool(previous_assessment.get("parameter_evidence_sufficient", False))
                    )
                    if explicit:
                        assessment = HumanLearningAssessment(
                            status=str(previous_assessment.get("status", "NO_LEARNING_EVIDENCE")),
                            verified_experiences=int(previous_assessment.get("verified_experiences", 0)),
                            failed_experiences=int(previous_assessment.get("failed_experiences", 0)),
                            distinct_initial_states=int(previous_assessment.get("distinct_initial_states", 0)),
                            distinct_sessions=int(previous_assessment.get("distinct_sessions", 0)),
                            distinct_environments=int(previous_assessment.get("distinct_environments", 0)),
                            delayed_revisits=int(previous_assessment.get("delayed_revisits", 0)),
                            held_out_verified=int(previous_assessment.get("held_out_verified", 0)),
                            behavior_change_observed=bool(previous_assessment.get("behavior_change_observed", False)),
                            restart_recovered=bool(previous_assessment.get("restart_recovered", False)),
                            missing_evidence=tuple(str(item) for item in previous_assessment.get("missing_evidence", ())),
                            # Older snapshots have no parameter-level fields; they
                            # are read as the explicit not-provided/unmeasured state
                            # rather than as a measured zero.
                            parameter_evidence_state=str(
                                previous_assessment.get("parameter_evidence_state", "not_provided")),
                            parameter_evidence_sufficient=bool(
                                previous_assessment.get("parameter_evidence_sufficient", False)),
                            parameter_prediction_error=previous_assessment.get(
                                "parameter_prediction_error"),
                        )
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    assessment = None
            if assessment is None:
                assessment = self.human_learning_assessment()
            payload = {
                "episodes": [episode.__dict__ for episode in self._episodes.values()],
                "human_learning_assessment": assessment.to_dict(),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
