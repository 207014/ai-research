"""Data-driven acoustic unit learning over integrity-checked episodes.

The learner consumes only the mel, F0, and energy frame streams persisted by
:mod:`acoustic_episode_store`.  It has no text, phoneme, speaker embedding, or
external model dependency.  Boundaries are proposals from frame-to-frame
change statistics; units are represented by variable-length summaries and
updated online as observations arrive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from acoustic_episode_store import AcousticEpisode, AcousticEpisodeStore
from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceCandidate, EvidenceLifecycle, EvidenceRecord


@dataclass(frozen=True)
class UnitSpan:
    """One contiguous half-open frame span and its time bounds."""

    episode_id: str
    unit_index: int
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    summary: np.ndarray
    prototype_id: str
    score: float

    def __post_init__(self) -> None:
        summary = np.asarray(self.summary, dtype=np.float64)
        summary.setflags(write=False)
        object.__setattr__(self, "summary", summary)
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("unit span must be a non-empty half-open frame range")
        if self.end_time_s < self.start_time_s:
            raise ValueError("unit time bounds are invalid")

    @property
    def frame_start(self) -> int:
        return self.start_frame

    @property
    def frame_end(self) -> int:
        return self.end_frame

    @property
    def duration_s(self) -> float:
        return self.end_time_s - self.start_time_s


@dataclass(frozen=True)
class AcousticPrototype:
    """Online centroid for a recurring acoustic unit shape."""

    prototype_id: str
    centroid: np.ndarray
    observation_count: int
    lifecycle: LifecycleStatus
    evidence: tuple[EvidenceRecord, ...]

    def __post_init__(self) -> None:
        centroid = np.asarray(self.centroid, dtype=np.float64)
        centroid.setflags(write=False)
        object.__setattr__(self, "centroid", centroid)

    @property
    def count(self) -> int:
        return self.observation_count

    @property
    def status(self) -> LifecycleStatus:
        return self.lifecycle


@dataclass(frozen=True)
class LatticePath:
    """An N-best path.  Every alternative retains the original unit spans."""

    spans: tuple[UnitSpan, ...]
    score: float

    @property
    def units(self) -> tuple[UnitSpan, ...]:
        return self.spans


@dataclass(frozen=True)
class AcousticLearningResult:
    """Result for one verified episode."""

    episode: AcousticEpisode
    features: Mapping[str, np.ndarray]
    change_statistics: np.ndarray
    boundaries: tuple[int, ...]
    spans: tuple[UnitSpan, ...]
    prototypes: tuple[AcousticPrototype, ...]
    paths: tuple[LatticePath, ...]

    @property
    def units(self) -> tuple[UnitSpan, ...]:
        return self.spans

    @property
    def lattice(self) -> tuple[LatticePath, ...]:
        return self.paths

    def __post_init__(self) -> None:
        for value in self.features.values():
            array = np.asarray(value)
            array.setflags(write=False)
        changes = np.asarray(self.change_statistics, dtype=np.float64)
        changes.setflags(write=False)
        object.__setattr__(self, "change_statistics", changes)


# A 10 ms hop is the contract used by speech_features.py.  This is a timing
# conversion only; segmentation itself operates on observed frame changes.
_DEFAULT_HOP_S = 0.010


class AcousticUnitLearner:
    """Learn recurring units from verified acoustic feature episodes.

    ``segment_episode`` performs no identity update.  ``learn_episode`` loads
    and verifies the feature artifact, segments it, updates online centroids,
    and records episode-bound lifecycle evidence for each observation.
    """

    def __init__(
        self,
        episode_store: AcousticEpisodeStore,
        lifecycle: EvidenceLifecycle | None = None,
        *,
        hop_seconds: float = _DEFAULT_HOP_S,
        min_segment_frames: int = 2,
        boundary_z: float = 3.0,
        prototype_distance: float = 0.10,
        n_best: int = 3,
    ) -> None:
        if not isinstance(episode_store, AcousticEpisodeStore):
            raise TypeError("episode_store must be an AcousticEpisodeStore")
        if hop_seconds <= 0 or min_segment_frames < 1 or boundary_z <= 0:
            raise ValueError("invalid segmentation parameters")
        if prototype_distance <= 0 or n_best < 1:
            raise ValueError("invalid prototype/path parameters")
        self.store = episode_store
        self.lifecycle = lifecycle or EvidenceLifecycle()
        self.hop_seconds = float(hop_seconds)
        self.min_segment_frames = int(min_segment_frames)
        self.boundary_z = float(boundary_z)
        self.prototype_distance = float(prototype_distance)
        self.n_best = int(n_best)
        self._prototypes: dict[str, AcousticPrototype] = {}
        self._next_prototype_number = 1

    @property
    def prototypes(self) -> tuple[AcousticPrototype, ...]:
        return tuple(self._prototypes.values())

    def segment_episode(self, episode: AcousticEpisode) -> tuple[UnitSpan, ...]:
        """Verify/load an episode and return spans without changing prototypes."""
        features = self._load_features(episode)
        matrix = self._frame_matrix(features)
        boundaries, changes = self._boundaries(matrix)
        return self._make_spans(episode, matrix, boundaries, changes)

    def learn_episode(self, episode: AcousticEpisode) -> AcousticLearningResult:
        """Learn one stored episode and return its N-best acoustic paths."""
        features = self._load_features(episode)
        matrix = self._frame_matrix(features)
        boundaries, changes = self._boundaries(matrix)
        raw_spans = self._make_spans(episode, matrix, boundaries, changes)
        spans: list[UnitSpan] = []
        for span in raw_spans:
            prototype, distance = self._assign(span.summary, episode, span.unit_index)
            spans.append(
                UnitSpan(
                    episode_id=span.episode_id,
                    unit_index=span.unit_index,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    start_time_s=span.start_time_s,
                    end_time_s=span.end_time_s,
                    summary=span.summary,
                    prototype_id=prototype.prototype_id,
                    score=-float(distance),
                )
            )
        final_spans = tuple(spans)
        paths = self._paths(final_spans)
        return AcousticLearningResult(
            episode=episode,
            features=features,
            change_statistics=changes,
            boundaries=tuple(boundaries),
            spans=final_spans,
            prototypes=self.prototypes,
            paths=paths,
        )

    # Common concise aliases for callers using a pipeline-style API.
    learn = learn_episode
    ingest = learn_episode
    process = learn_episode

    def candidates(self) -> tuple[EvidenceCandidate, ...]:
        return tuple(
            candidate
            for prototype in self._prototypes.values()
            if (candidate := self.lifecycle.get(prototype.prototype_id)) is not None
        )

    def get_prototype(self, prototype_id: str) -> AcousticPrototype | None:
        return self._prototypes.get(prototype_id)

    def _load_features(self, episode: AcousticEpisode) -> dict[str, np.ndarray]:
        # load_features calls verify first, so hash/schema tampering fails closed.
        loaded = self.store.load_features(episode)
        required = ("mel", "f0", "energy")
        if set(loaded) != set(required):
            raise RuntimeError("acoustic feature schema mismatch")
        mel = np.asarray(loaded["mel"], dtype=np.float64)
        f0 = np.asarray(loaded["f0"], dtype=np.float64).reshape(-1)
        energy = np.asarray(loaded["energy"], dtype=np.float64).reshape(-1)
        if mel.ndim != 2 or mel.shape[0] == 0:
            raise RuntimeError("acoustic mel feature stream is invalid")
        if len(f0) != len(mel) or len(energy) != len(mel):
            raise RuntimeError("acoustic feature streams are not frame aligned")
        if not (np.isfinite(mel).all() and np.isfinite(f0).all() and np.isfinite(energy).all()):
            raise RuntimeError("acoustic feature stream contains non-finite values")
        result = {"mel": np.array(mel, copy=True), "f0": np.array(f0, copy=True), "energy": np.array(energy, copy=True)}
        for value in result.values():
            value.setflags(write=False)
        return result

    @staticmethod
    def _frame_matrix(features: Mapping[str, np.ndarray]) -> np.ndarray:
        """Put modalities on comparable physical scales without discarding frames."""
        mel = np.asarray(features["mel"], dtype=np.float64) / 20.0
        f0 = np.asarray(features["f0"], dtype=np.float64).reshape(-1, 1) / 100.0
        energy = np.asarray(features["energy"], dtype=np.float64).reshape(-1, 1) / 20.0
        return np.concatenate((mel, f0, energy), axis=1)

    def _boundaries(self, matrix: np.ndarray) -> tuple[list[int], np.ndarray]:
        frame_count = len(matrix)
        if frame_count <= 1:
            return [0, frame_count], np.zeros(frame_count, dtype=np.float64)
        changes = np.linalg.norm(np.diff(matrix, axis=0), axis=1) / np.sqrt(matrix.shape[1])
        # Median/MAD are robust to a small number of abrupt transitions and do
        # not encode any domain-specific sound or semantic category.
        center = float(np.median(changes))
        mad = float(np.median(np.abs(changes - center)))
        scale = 1.4826 * mad
        if scale <= 1e-12:
            scale = float(np.std(changes))
        threshold = center + self.boundary_z * scale if scale > 1e-12 else center + 1e-12
        candidates = [i + 1 for i, value in enumerate(changes) if value > threshold]
        candidates = [
            boundary
            for boundary in candidates
            if (boundary == 1 or changes[boundary - 1] >= changes[boundary - 2])
            and (boundary == frame_count - 1 or changes[boundary - 1] >= changes[boundary])
        ]
        boundaries = [0]
        for boundary in candidates:
            if boundary - boundaries[-1] < self.min_segment_frames:
                continue
            if frame_count - boundary < self.min_segment_frames:
                continue
            boundaries.append(boundary)
        boundaries.append(frame_count)
        return boundaries, np.concatenate((changes, np.zeros(1, dtype=np.float64)))

    def _make_spans(
        self,
        episode: AcousticEpisode,
        matrix: np.ndarray,
        boundaries: Sequence[int],
        changes: np.ndarray,
    ) -> tuple[UnitSpan, ...]:
        spans: list[UnitSpan] = []
        for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            summary = self._summary(matrix[start:end])
            boundary_score = float(np.max(changes[start:end])) if end > start else 0.0
            spans.append(
                UnitSpan(
                    episode_id=episode.episode_id,
                    unit_index=index,
                    start_frame=int(start),
                    end_frame=int(end),
                    start_time_s=(episode.start_mono_ns / 1e9) + start * self.hop_seconds,
                    end_time_s=(episode.start_mono_ns / 1e9) + end * self.hop_seconds,
                    summary=summary,
                    prototype_id="unassigned",
                    score=boundary_score,
                )
            )
        return tuple(spans)

    @staticmethod
    def _summary(frames: np.ndarray) -> np.ndarray:
        """Fixed-dimensional statistics that remain valid for variable durations."""
        if len(frames) == 1:
            slope = np.zeros(frames.shape[1], dtype=np.float64)
        else:
            x = np.arange(len(frames), dtype=np.float64)
            x -= x.mean()
            denominator = float(np.dot(x, x)) or 1.0
            slope = ((x[:, None] * (frames - frames.mean(axis=0))).sum(axis=0) / denominator)
        summary = np.concatenate(
            (frames.mean(axis=0), frames.std(axis=0), frames.min(axis=0), frames.max(axis=0), slope), axis=0
        )
        return summary.astype(np.float64, copy=False)

    def _assign(
        self, summary: np.ndarray, episode: AcousticEpisode, unit_index: int
    ) -> tuple[AcousticPrototype, float]:
        best: AcousticPrototype | None = None
        best_distance = float("inf")
        for prototype in self._prototypes.values():
            distance = float(np.linalg.norm(summary - prototype.centroid) / np.sqrt(summary.size))
            if distance < best_distance:
                best, best_distance = prototype, distance
        if best is None or best_distance > self.prototype_distance:
            prototype_id = f"acoustic-unit-{self._next_prototype_number:04d}"
            self._next_prototype_number += 1
            record = EvidenceRecord(
                evidence_ref=f"{episode.manifest_ref}#unit-{unit_index}",
                episode_id=episode.episode_id,
                action_id=f"acoustic-unit:{unit_index}",
                modality="acoustic_unit",
                mono_ns=int(episode.start_mono_ns),
            )
            candidate = self.lifecycle.record(prototype_id, record)
            created = AcousticPrototype(prototype_id, summary.copy(), 1, candidate.status, candidate.evidence)
            self._prototypes[prototype_id] = created
            return created, 0.0 if best is None else best_distance

        record = EvidenceRecord(
            evidence_ref=f"{episode.manifest_ref}#unit-{unit_index}",
            episode_id=episode.episode_id,
            action_id=f"acoustic-unit:{unit_index}",
            modality="acoustic_unit",
            mono_ns=int(episode.start_mono_ns),
        )
        candidate = self.lifecycle.record(best.prototype_id, record)
        count = best.observation_count
        centroid = best.centroid + (summary - best.centroid) / float(count + 1)
        updated = AcousticPrototype(best.prototype_id, centroid, count + 1, candidate.status, candidate.evidence)
        self._prototypes[best.prototype_id] = updated
        return updated, best_distance

    def _paths(self, spans: tuple[UnitSpan, ...]) -> tuple[LatticePath, ...]:
        if not spans:
            return (LatticePath((), 0.0),)
        primary = LatticePath(spans, float(sum(span.score for span in spans)))
        paths = [primary]
        # Alternatives replace one assignment with the next closest known
        # prototype, retaining exactly the same temporal spans.
        for index, span in enumerate(spans):
            alternatives: list[tuple[float, str]] = []
            for prototype in self._prototypes.values():
                if prototype.prototype_id == span.prototype_id:
                    continue
                distance = float(np.linalg.norm(span.summary - prototype.centroid) / np.sqrt(span.summary.size))
                alternatives.append((distance, prototype.prototype_id))
            if not alternatives:
                continue
            distance, prototype_id = min(alternatives)
            replacement = UnitSpan(
                episode_id=span.episode_id,
                unit_index=span.unit_index,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                start_time_s=span.start_time_s,
                end_time_s=span.end_time_s,
                summary=span.summary,
                prototype_id=prototype_id,
                score=-distance,
            )
            candidate_spans = list(spans)
            candidate_spans[index] = replacement
            paths.append(LatticePath(tuple(candidate_spans), float(sum(item.score for item in candidate_spans))))
        paths.sort(key=lambda path: path.score, reverse=True)
        return tuple(paths[: self.n_best])


__all__ = [
    "AcousticLearningResult",
    "AcousticPrototype",
    "AcousticUnitLearner",
    "LatticePath",
    "UnitSpan",
]
