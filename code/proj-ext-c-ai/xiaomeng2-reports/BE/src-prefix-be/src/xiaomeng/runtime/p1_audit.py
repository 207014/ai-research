"""Narrow P1 audit bridge that preserves its external-verification boundary."""
from __future__ import annotations

from dataclasses import dataclass

from xiaomeng.core.p1_ledger import OutcomeFact, PredictionLifecycleLedger
from xiaomeng.episodes.repository import LearningEpisode


@dataclass(frozen=True)
class P1AuditReceipt:
    prediction_id: str
    ledger_sequence: int
    settlement_status: str
    note: str


class P1AuditBridge:
    """Writes replayable audit facts without claiming P1 gives real-world credit."""

    def __init__(self, ledger: PredictionLifecycleLedger) -> None:
        self._ledger = ledger

    def record(self, episode: LearningEpisode, observation: tuple[float, ...], action_index: int = 0) -> P1AuditReceipt:
        if episode.prediction_id is None:
            prediction_id = self._ledger.issue_prediction(
                observation, action=action_index, decision="PREDICT",
                command_id=f"episode:{episode.episode_id}:prediction",
            ).entry.prediction_id
        else:
            prediction_id = episode.prediction_id
        status = episode.verification_status if episode.verification_status in {"VERIFIED", "FAILED", "INCONCLUSIVE"} else "INCONCLUSIVE"
        settlement = self._ledger.submit_outcome(
            OutcomeFact(
                raw_status=status, values=observation, source_scope="external", sim_only=False,
                evidence={"episode_id": episode.episode_id, "content_hash": episode.content_hash,
                          "verification_event_id": episode.verification_event_id},
            ),
            prediction_id=prediction_id,
            command_id=f"episode:{episode.episode_id}:outcome",
        )
        return P1AuditReceipt(
            prediction_id=prediction_id,
            ledger_sequence=settlement.ledger_sequence,
            settlement_status=settlement.entry.lifecycle_state.value,
            note="P1 retained this as an external audit fact; it did not grant learning credit.",
        )
