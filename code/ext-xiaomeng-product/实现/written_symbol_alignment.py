"""Soft, monotonic alignment between explicit written symbols and acoustic units.

The component deliberately accepts already-observed symbols and already-derived
acoustic units. Associations remain many-to-many and acquire lifecycle status
only through independent episodes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import exp, isfinite, log, tanh
from types import MappingProxyType
from typing import Any

from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle, EvidenceRecord


@dataclass(frozen=True)
class AcousticUnit:
    """An observed acoustic unit ID with a contiguous half-open span."""

    unit_id: Any
    start: float
    end: float
    score: float = 0.0

    def __post_init__(self) -> None:
        try:
            hash(self.unit_id)
        except TypeError as exc:
            raise TypeError("unit_id must be hashable") from exc
        if isinstance(self.start, bool) or isinstance(self.end, bool):
            raise TypeError("unit span bounds must be numeric")
        if not (isfinite(float(self.start)) and isfinite(float(self.end))):
            raise ValueError("unit span bounds must be finite")
        if float(self.end) <= float(self.start):
            raise ValueError("unit span must be non-empty")
        if isinstance(self.score, bool) or not isfinite(float(self.score)):
            raise ValueError("unit score must be finite")
        object.__setattr__(self, "start", float(self.start))
        object.__setattr__(self, "end", float(self.end))
        object.__setattr__(self, "score", float(self.score))


@dataclass(frozen=True)
class SpanPair:
    """One monotonic block joining symbol positions to unit positions and span."""

    symbol_span: tuple[int, int]
    unit_span: tuple[int, int]
    acoustic_span: tuple[float, float]

    def __post_init__(self) -> None:
        symbol_start, symbol_end = self.symbol_span
        unit_start, unit_end = self.unit_span
        acoustic_start, acoustic_end = self.acoustic_span
        if symbol_start < 0 or symbol_end <= symbol_start:
            raise ValueError("symbol span must be a non-empty half-open range")
        if unit_start < 0 or unit_end <= unit_start:
            raise ValueError("unit span must be a non-empty half-open range")
        if not (isfinite(float(acoustic_start)) and isfinite(float(acoustic_end))):
            raise ValueError("acoustic span bounds must be finite")
        if float(acoustic_end) <= float(acoustic_start):
            raise ValueError("acoustic span must be non-empty")


@dataclass(frozen=True)
class AlignmentHypothesis:
    """A complete monotonic explanation retaining uncertainty information."""

    symbol_path: tuple[str, ...]
    unit_path: tuple[Any, ...]
    span_pairs: tuple[SpanPair, ...]
    score: float
    posterior_margin: float
    entropy: float
    context: Mapping[str, Any]
    evidence_refs: tuple[str, ...]
    posterior: float = 0.0


@dataclass(frozen=True)
class AssociationCandidate:
    """A lifecycle-governed, bidirectional soft symbol/unit association."""

    symbol: str
    unit_id: Any
    count: float
    unit_given_symbol: float
    symbol_given_unit: float
    status: LifecycleStatus
    evidence_refs: frozenset[str]
    evidence: tuple[EvidenceRecord, ...]

    @property
    def lifecycle(self) -> LifecycleStatus:
        """Compatibility name for consumers that use lifecycle terminology."""
        return self.status


@dataclass(frozen=True)
class _RawPath:
    score: float
    span_pairs: tuple[SpanPair, ...]


class WrittenSymbolAlignment:
    """Learn soft written-symbol/acoustic-unit associations from episodes.

    A path partitions both input sequences into contiguous non-empty blocks.
    Each block can contain more than one symbol or unit, so no one-to-one
    dictionary is assumed. Dynamic programming retains N-best paths instead
    of committing to one segmentation.
    """

    def __init__(
        self,
        lifecycle: EvidenceLifecycle | None = None,
        *,
        n_best: int = 4,
        max_symbols_per_block: int = 3,
        max_units_per_block: int = 3,
        grouping_penalty: float = 0.15,
        smoothing: float = 1.0,
    ) -> None:
        if n_best < 1:
            raise ValueError("n_best must be positive")
        if max_symbols_per_block < 1 or max_units_per_block < 1:
            raise ValueError("block limits must be positive")
        if grouping_penalty < 0 or smoothing <= 0:
            raise ValueError("grouping_penalty must be non-negative and smoothing positive")
        self.lifecycle = lifecycle or EvidenceLifecycle()
        self.n_best = int(n_best)
        self.max_symbols_per_block = int(max_symbols_per_block)
        self.max_units_per_block = int(max_units_per_block)
        self.grouping_penalty = float(grouping_penalty)
        self.smoothing = float(smoothing)
        self._joint_counts: dict[tuple[str, Any], float] = defaultdict(float)
        self._symbol_totals: dict[str, float] = defaultdict(float)
        self._unit_totals: dict[Any, float] = defaultdict(float)
        self._units_by_symbol: dict[str, set[Any]] = defaultdict(set)
        self._symbols_by_unit: dict[Any, set[str]] = defaultdict(set)

    def align(
        self,
        symbols: str | Sequence[str],
        units: Sequence[Any],
        *,
        episode_id: str | None = None,
        evidence_ref: str | None = None,
        context: Mapping[str, Any] | None = None,
        n_best: int | None = None,
    ) -> tuple[AlignmentHypothesis, ...]:
        """Return N-best monotonic hypotheses without updating learned counts."""
        if (episode_id is None) != (evidence_ref is None):
            raise ValueError("episode_id and evidence_ref must be supplied together")
        if episode_id is not None:
            self._validate_provenance(episode_id, evidence_ref)
        chosen_n_best = self._validate_n_best(n_best)
        symbol_path = self._normalize_symbols(symbols)
        observations = self._normalize_units(units)
        frozen_context = self._freeze_context(context)
        raw_paths = self._dynamic_paths(symbol_path, observations, chosen_n_best)
        return self._hypotheses(
            raw_paths,
            symbol_path,
            observations,
            frozen_context,
            () if evidence_ref is None else (evidence_ref,),
        )

    def learn(
        self,
        symbols: str | Sequence[str],
        units: Sequence[Any],
        *,
        episode_id: str,
        evidence_ref: str,
        context: Mapping[str, Any] | None = None,
        mono_ns: int = 0,
        n_best: int | None = None,
    ) -> tuple[AlignmentHypothesis, ...]:
        """Align an independently identified episode and update soft counts."""
        self._validate_provenance(episode_id, evidence_ref)
        if isinstance(mono_ns, bool) or not isinstance(mono_ns, int) or mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        hypotheses = self.align(
            symbols,
            units,
            episode_id=episode_id,
            evidence_ref=evidence_ref,
            context=context,
            n_best=n_best,
        )
        self._record_hypotheses(hypotheses, episode_id, evidence_ref, mono_ns)
        return hypotheses

    ingest = learn
    process = learn

    def candidates(
        self,
        *,
        symbol: str | None = None,
        unit_id: Any | None = None,
    ) -> tuple[AssociationCandidate, ...]:
        """Return retained associations, optionally filtered in either direction."""
        if symbol is not None and (not isinstance(symbol, str) or not symbol):
            raise ValueError("symbol filter must be a non-empty string")
        if unit_id is not None:
            try:
                hash(unit_id)
            except TypeError as exc:
                raise TypeError("unit_id filter must be hashable") from exc
        results: list[AssociationCandidate] = []
        for (known_symbol, known_unit), count in self._joint_counts.items():
            if symbol is not None and known_symbol != symbol:
                continue
            if unit_id is not None and known_unit != unit_id:
                continue
            lifecycle_candidate = self.lifecycle.get(self._candidate_id(known_symbol, known_unit))
            if lifecycle_candidate is None:
                continue
            results.append(
                AssociationCandidate(
                    symbol=known_symbol,
                    unit_id=known_unit,
                    count=count,
                    unit_given_symbol=count / self._symbol_totals[known_symbol],
                    symbol_given_unit=count / self._unit_totals[known_unit],
                    status=lifecycle_candidate.status,
                    evidence_refs=lifecycle_candidate.evidence_refs,
                    evidence=lifecycle_candidate.evidence,
                )
            )
        return tuple(sorted(results, key=lambda item: (-item.count, item.symbol, self._unit_sort_key(item.unit_id))))

    def status(self, symbol: str, unit_id: Any) -> LifecycleStatus | None:
        """Return the evidence lifecycle state of one association, if observed."""
        candidate = self.lifecycle.get(self._candidate_id(symbol, unit_id))
        return None if candidate is None else candidate.status

    def counts(self) -> dict[str, dict[Any, dict[Any, float]]]:
        """Return independent snapshots of both conditional count tables."""
        unit_given_symbol: dict[str, dict[Any, float]] = {}
        symbol_given_unit: dict[Any, dict[str, float]] = {}
        for (symbol, unit_id), count in self._joint_counts.items():
            unit_given_symbol.setdefault(symbol, {})[unit_id] = count
            symbol_given_unit.setdefault(unit_id, {})[symbol] = count
        return {
            "unit_given_symbol": unit_given_symbol,
            "symbol_given_unit": symbol_given_unit,
        }

    @property
    def unit_given_symbol_counts(self) -> Mapping[str, Mapping[Any, float]]:
        return MappingProxyType(
            {symbol: MappingProxyType(values) for symbol, values in self.counts()["unit_given_symbol"].items()}
        )

    @property
    def symbol_given_unit_counts(self) -> Mapping[Any, Mapping[str, float]]:
        return MappingProxyType(
            {unit_id: MappingProxyType(values) for unit_id, values in self.counts()["symbol_given_unit"].items()}
        )

    def _dynamic_paths(
        self,
        symbols: tuple[str, ...],
        units: tuple[AcousticUnit, ...],
        n_best: int,
    ) -> tuple[_RawPath, ...]:
        rows, columns = len(symbols), len(units)
        paths: list[list[list[_RawPath]]] = [[[] for _ in range(columns + 1)] for _ in range(rows + 1)]
        paths[0][0] = [_RawPath(0.0, ())]
        for symbol_start in range(rows + 1):
            for unit_start in range(columns + 1):
                current = paths[symbol_start][unit_start]
                if not current or (symbol_start == rows and unit_start == columns):
                    continue
                for symbol_size in range(1, min(self.max_symbols_per_block, rows - symbol_start) + 1):
                    for unit_size in range(1, min(self.max_units_per_block, columns - unit_start) + 1):
                        symbol_end = symbol_start + symbol_size
                        unit_end = unit_start + unit_size
                        span_pair = SpanPair(
                            (symbol_start, symbol_end),
                            (unit_start, unit_end),
                            (units[unit_start].start, units[unit_end - 1].end),
                        )
                        transition_score = self._block_score(symbols, units, span_pair)
                        destination = paths[symbol_end][unit_end]
                        destination.extend(
                            _RawPath(path.score + transition_score, path.span_pairs + (span_pair,)) for path in current
                        )
                        destination.sort(key=lambda path: path.score, reverse=True)
                        del destination[n_best:]
        return tuple(paths[rows][columns])

    def _block_score(
        self,
        symbols: tuple[str, ...],
        units: tuple[AcousticUnit, ...],
        span_pair: SpanPair,
    ) -> float:
        symbol_start, symbol_end = span_pair.symbol_span
        unit_start, unit_end = span_pair.unit_span
        association_score = 0.0
        for symbol in symbols[symbol_start:symbol_end]:
            for unit in units[unit_start:unit_end]:
                association_score += self._association_score(symbol, unit)
        pair_count = (symbol_end - symbol_start) * (unit_end - unit_start)
        excess = (symbol_end - symbol_start - 1) + (unit_end - unit_start - 1)
        # Average pair evidence keeps a grouped block comparable with a split
        # block; grouping is then a mild structural preference, not a forced
        # one-to-one decision.
        return association_score / pair_count - self.grouping_penalty * excess

    def _association_score(self, symbol: str, unit: AcousticUnit) -> float:
        pair = (symbol, unit.unit_id)
        count = self._joint_counts.get(pair, 0.0)
        known_units = self._units_by_symbol.get(symbol, set())
        known_symbols = self._symbols_by_unit.get(unit.unit_id, set())
        symbol_options = len(known_units) + (0 if unit.unit_id in known_units else 1)
        unit_options = len(known_symbols) + (0 if symbol in known_symbols else 1)
        unit_given_symbol = (count + self.smoothing) / (
            self._symbol_totals.get(symbol, 0.0) + self.smoothing * max(2, symbol_options)
        )
        symbol_given_unit = (count + self.smoothing) / (
            self._unit_totals.get(unit.unit_id, 0.0) + self.smoothing * max(2, unit_options)
        )
        return 0.5 * (log(unit_given_symbol) + log(symbol_given_unit)) + 0.01 * tanh(unit.score)

    @staticmethod
    def _hypotheses(
        raw_paths: tuple[_RawPath, ...],
        symbols: tuple[str, ...],
        units: tuple[AcousticUnit, ...],
        context: Mapping[str, Any],
        evidence_refs: tuple[str, ...],
    ) -> tuple[AlignmentHypothesis, ...]:
        if not raw_paths:
            raise RuntimeError("no monotonic alignment path exists")
        max_score = raw_paths[0].score
        weights = [exp(path.score - max_score) for path in raw_paths]
        normalizer = sum(weights)
        posteriors = tuple(weight / normalizer for weight in weights)
        entropy = -sum(probability * log(probability) for probability in posteriors if probability > 0.0)
        result: list[AlignmentHypothesis] = []
        for index, path in enumerate(raw_paths):
            other_best = max((value for other_index, value in enumerate(posteriors) if other_index != index), default=0.0)
            result.append(
                AlignmentHypothesis(
                    symbol_path=symbols,
                    unit_path=tuple(unit.unit_id for unit in units),
                    span_pairs=path.span_pairs,
                    score=path.score,
                    posterior_margin=posteriors[index] - other_best,
                    entropy=entropy,
                    context=context,
                    evidence_refs=evidence_refs,
                    posterior=posteriors[index],
                )
            )
        return tuple(result)

    def _record_hypotheses(
        self,
        hypotheses: tuple[AlignmentHypothesis, ...],
        episode_id: str,
        evidence_ref: str,
        mono_ns: int,
    ) -> None:
        weights: dict[tuple[str, Any], float] = defaultdict(float)
        for hypothesis in hypotheses:
            for pair in hypothesis.span_pairs:
                symbol_start, symbol_end = pair.symbol_span
                unit_start, unit_end = pair.unit_span
                pairs_in_block = (symbol_end - symbol_start) * (unit_end - unit_start)
                contribution = hypothesis.posterior / pairs_in_block
                for symbol in hypothesis.symbol_path[symbol_start:symbol_end]:
                    for unit_id in hypothesis.unit_path[unit_start:unit_end]:
                        weights[(symbol, unit_id)] += contribution
        for (symbol, unit_id), weight in weights.items():
            candidate_id = self._candidate_id(symbol, unit_id)
            existing = self.lifecycle.get(candidate_id)
            if existing is not None and any(record.episode_id == episode_id for record in existing.evidence):
                continue
            record = EvidenceRecord(
                evidence_ref=f"{evidence_ref}#association:{candidate_id}",
                episode_id=episode_id,
                action_id=candidate_id,
                modality="written_symbol_acoustic_unit",
                mono_ns=mono_ns,
            )
            candidate = self.lifecycle.record(candidate_id, record)
            if not any(stored.episode_id == episode_id for stored in candidate.evidence):
                continue
            self._joint_counts[(symbol, unit_id)] += weight
            self._symbol_totals[symbol] += weight
            self._unit_totals[unit_id] += weight
            self._units_by_symbol[symbol].add(unit_id)
            self._symbols_by_unit[unit_id].add(symbol)

    @staticmethod
    def _normalize_symbols(symbols: str | Sequence[str]) -> tuple[str, ...]:
        values = tuple(symbols) if isinstance(symbols, str) else tuple(symbols)
        if not values:
            raise ValueError("symbols cannot be empty")
        if any(not isinstance(symbol, str) or not symbol for symbol in values):
            raise ValueError("each symbol must be a non-empty string")
        return values

    @classmethod
    def _normalize_units(cls, units: Sequence[Any]) -> tuple[AcousticUnit, ...]:
        values = tuple(units)
        if not values:
            raise ValueError("units cannot be empty")
        observations = tuple(cls._coerce_unit(value, index) for index, value in enumerate(values))
        for earlier, later in zip(observations, observations[1:]):
            if later.start < earlier.end:
                raise ValueError("unit spans must be monotonic and non-overlapping")
        return observations

    @staticmethod
    def _coerce_unit(value: Any, index: int) -> AcousticUnit:
        if isinstance(value, AcousticUnit):
            return value
        if isinstance(value, Mapping):
            unit_id = value.get("unit_id", value.get("id", value.get("prototype_id")))
            span = value.get("span")
            start = value.get("start", value.get("start_frame", value.get("start_time_s")))
            end = value.get("end", value.get("end_frame", value.get("end_time_s")))
            score = value.get("score", value.get("confidence", value.get("weight", 0.0)))
            if span is not None and (start is None or end is None):
                start, end = WrittenSymbolAlignment._span_values(span)
            if unit_id is None:
                raise ValueError("unit object requires unit_id, id, or prototype_id")
            if start is None or end is None:
                raise ValueError("unit object requires a span")
            return AcousticUnit(unit_id, start, end, score)
        if isinstance(value, (tuple, list)):
            if len(value) in (2, 3) and isinstance(value[1], (tuple, list)):
                start, end = WrittenSymbolAlignment._span_values(value[1])
                return AcousticUnit(value[0], start, end, 0.0 if len(value) == 2 else value[2])
            if len(value) in (3, 4):
                return AcousticUnit(value[0], value[1], value[2], 0.0 if len(value) == 3 else value[3])
        unit_id = getattr(value, "unit_id", getattr(value, "id", getattr(value, "prototype_id", value)))
        start = getattr(value, "start", getattr(value, "start_frame", getattr(value, "start_time_s", None)))
        end = getattr(value, "end", getattr(value, "end_frame", getattr(value, "end_time_s", None)))
        score = getattr(value, "score", getattr(value, "confidence", getattr(value, "weight", 0.0)))
        span = getattr(value, "span", None)
        if span is not None and (start is None or end is None):
            start, end = WrittenSymbolAlignment._span_values(span)
        if start is None or end is None:
            return AcousticUnit(unit_id, index, index + 1, 0.0)
        return AcousticUnit(unit_id, start, end, score)

    @staticmethod
    def _span_values(span: Any) -> tuple[Any, Any]:
        try:
            start, end = span
        except (TypeError, ValueError) as exc:
            raise ValueError("span must contain start and end") from exc
        return start, end

    def _candidate_id(self, symbol: str, unit_id: Any) -> str:
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("symbol must be a non-empty string")
        try:
            hash(unit_id)
        except TypeError as exc:
            raise TypeError("unit_id must be hashable") from exc
        return f"written-symbol-unit:{symbol!r}:{type(unit_id).__module__}.{type(unit_id).__qualname__}:{unit_id!r}"

    def _validate_n_best(self, n_best: int | None) -> int:
        selected = self.n_best if n_best is None else n_best
        if isinstance(selected, bool) or not isinstance(selected, int) or selected < 1:
            raise ValueError("n_best must be a positive integer")
        return selected

    @staticmethod
    def _validate_provenance(episode_id: str, evidence_ref: str | None) -> None:
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a non-empty string")
        if not isinstance(evidence_ref, str) or not evidence_ref:
            raise ValueError("evidence_ref must be a non-empty string")

    @staticmethod
    def _freeze_context(context: Mapping[str, Any] | None) -> Mapping[str, Any]:
        if context is None:
            return MappingProxyType({})
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping")
        return MappingProxyType(dict(context))

    @staticmethod
    def _unit_sort_key(unit_id: Any) -> tuple[str, str]:
        return (f"{type(unit_id).__module__}.{type(unit_id).__qualname__}", repr(unit_id))


WrittenSymbolAcousticUnitAligner = WrittenSymbolAlignment


__all__ = [
    "AcousticUnit",
    "AlignmentHypothesis",
    "AssociationCandidate",
    "SpanPair",
    "WrittenSymbolAcousticUnitAligner",
    "WrittenSymbolAlignment",
]
