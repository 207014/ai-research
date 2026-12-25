"""Shadow-only cognitive awareness observation for the ONE shared Brain3 F.

Inspired by E-53 in the retired project, but NOT a copy of its ACC signal:
Brain3 measures normalized *actual state transition*, not the latent liquid
drive-versus-state mismatch. It is not calibrated confidence or consciousness.
Never informs the F, logits, optimizer, episodic actions or stop policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import torch


SCHEMA = "brain3/read-only-cognition/v1"
SIGNAL = "relative_state_transition_l2/v1"
# Descriptive SHADOW flag only, NOT a calibrated error detector or stop gate.
SHADOW_THRESHOLD = 0.5


@dataclass(frozen=True)
class CognitiveAssessment:
    schema: str
    signal: str
    observation_event_id: str
    observation_source: str
    modality: str
    event_tick: int
    cognitive_tick: int
    conflict: float
    awareness: bool = False
    awareness_threshold: float = SHADOW_THRESHOLD
    calibration_status: str = "uncalibrated_shadow_only"
    independent_task_correct: None = None

    def to_dict(self) -> dict:
        return asdict(self)


def assess_state_change(before: torch.Tensor, after: torch.Tensor, *,
                        observation_event_id: str, observation_source: str,
                        modality: str, event_tick: int,
                        cognitive_tick: int) -> CognitiveAssessment:
    """Only inspect existing post-step tensors. No new forward, gradient or head.

    Score = ||state_after-state_before|| /
            (||state_after|| + ||state_before||), in [0,1].
    This is a dynamical movement proxy, NOT E-53's original drive mismatch;
    low score cannot prove answer correctness and high score cannot prove error.
    """
    if before.shape != after.shape or before.ndim != 2 or before.shape[0] != 1:
        raise ValueError("single-subject [1, dim] state pair required")
    if not observation_event_id or not observation_source:
        raise ValueError("a real external observation identity/source is required")
    if modality not in ("text", "image", "audio"):
        raise ValueError("unsupported original observation modality")
    if type(event_tick) is not int or type(cognitive_tick) is not int or (
            event_tick <= 0 or cognitive_tick <= 0):
        raise ValueError("positive event/cognitive ticks required")
    with torch.no_grad():
        b = before.detach()
        a = after.detach()
        # Sum of norms bounds the difference by triangle inequality; 0/0
        # means no actual state motion, not certainty.
        denominator = torch.linalg.vector_norm(a.float()) + torch.linalg.vector_norm(b.float())
        numerator = torch.linalg.vector_norm((a-b).float())
        score = float((numerator / denominator.clamp(min=1e-12)).item())
    if not math.isfinite(score) or not 0.0 <= score <= 1.000001:
        raise ValueError("non-finite or out-of-range state movement")
    return CognitiveAssessment(
        schema=SCHEMA, signal=SIGNAL,
        observation_event_id=observation_event_id,
        observation_source=observation_source, modality=modality,
        event_tick=event_tick, cognitive_tick=cognitive_tick,
        conflict=max(0.0, min(1.0, score)),
        awareness=bool(score >= SHADOW_THRESHOLD),
    )


class ReadOnlyAssessmentLog:
    """Explicit append-only audit sidecar, separate from model state/episodes.

    A path must be NEW per collection session. Never modify or overwrite an
    existing audit file, silently synthesize verifier outcomes, or resume a
    log without a declared restoration cursor.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf8") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        self._seen: set[tuple[str, int]] = set()

    def append(self, assessment: CognitiveAssessment) -> None:
        key = (assessment.observation_event_id, assessment.cognitive_tick)
        if key in self._seen:
            raise ValueError("duplicate cognitive assessment event")
        row = assessment.to_dict()
        if row["schema"] != SCHEMA:
            raise ValueError("cognitive assessment schema mismatch")
        payload = json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True)
        with self.path.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._seen.add(key)
