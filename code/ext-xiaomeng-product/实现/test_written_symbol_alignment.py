from dataclasses import fields
from math import log

from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle
from written_symbol_alignment import (
    AcousticUnit,
    AlignmentHypothesis,
    AssociationCandidate,
    SpanPair,
    WrittenSymbolAlignment,
)


class _UnitObject:
    def __init__(self, unit_id, span, score):
        self.unit_id = unit_id
        self.span = span
        self.score = score


def _unit(unit_id, start=0, end=1, score=0.0):
    return (unit_id, start, end, score)


def test_same_unit_retains_two_written_symbol_candidates():
    aligner = WrittenSymbolAlignment(n_best=1)

    aligner.learn("甲", [_unit("unit-shared")], episode_id="episode-1", evidence_ref="ref-1")
    aligner.learn("乙", [_unit("unit-shared")], episode_id="episode-2", evidence_ref="ref-2")

    candidates = aligner.candidates(unit_id="unit-shared")
    assert {candidate.symbol for candidate in candidates} == {"甲", "乙"}
    assert all(candidate.symbol_given_unit > 0.0 for candidate in candidates)
    assert set(aligner.symbol_given_unit_counts["unit-shared"]) == {"甲", "乙"}


def test_one_written_symbol_retains_two_acoustic_unit_paths():
    aligner = WrittenSymbolAlignment(n_best=1)

    aligner.learn("行", [_unit("unit-a")], episode_id="episode-1", evidence_ref="ref-1")
    aligner.learn("行", [_unit("unit-b")], episode_id="episode-2", evidence_ref="ref-2")

    candidates = aligner.candidates(symbol="行")
    assert {candidate.unit_id for candidate in candidates} == {"unit-a", "unit-b"}
    assert all(candidate.unit_given_symbol > 0.0 for candidate in candidates)
    assert set(aligner.unit_given_symbol_counts["行"]) == {"unit-a", "unit-b"}


def test_dynamic_alignment_is_monotonic_and_accepts_object_units():
    aligner = WrittenSymbolAlignment(n_best=4, max_symbols_per_block=2, max_units_per_block=2)
    units = [
        {"id": "u1", "span": (0.0, 0.4), "score": 0.2},
        _UnitObject("u2", (0.4, 1.0), 0.8),
        AcousticUnit("u3", 1.0, 1.6, 0.4),
    ]

    hypotheses = aligner.align(
        "甲乙丙",
        units,
        episode_id="episode-align",
        evidence_ref="ref-align",
        context={"source": "teacher"},
    )

    assert hypotheses
    for hypothesis in hypotheses:
        assert hypothesis.symbol_path == ("甲", "乙", "丙")
        assert hypothesis.unit_path == ("u1", "u2", "u3")
        assert hypothesis.context["source"] == "teacher"
        assert hypothesis.evidence_refs == ("ref-align",)
        assert hypothesis.span_pairs[0].symbol_span[0] == 0
        assert hypothesis.span_pairs[0].unit_span[0] == 0
        assert hypothesis.span_pairs[-1].symbol_span[1] == 3
        assert hypothesis.span_pairs[-1].unit_span[1] == 3
        for left, right in zip(hypothesis.span_pairs, hypothesis.span_pairs[1:]):
            assert left.symbol_span[1] == right.symbol_span[0]
            assert left.unit_span[1] == right.unit_span[0]
            assert left.acoustic_span[1] <= right.acoustic_span[0]


def test_same_episode_does_not_promote_and_independent_episodes_do():
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    aligner = WrittenSymbolAlignment(lifecycle, n_best=1)

    first = aligner.learn("字", [_unit("u")], episode_id="episode-1", evidence_ref="ref-1")
    count_after_first = aligner.candidates(symbol="字")[0].count
    aligner.learn("字", [_unit("u")], episode_id="episode-1", evidence_ref="ref-duplicate")
    duplicate = aligner.candidates(symbol="字")[0]

    assert first[0].evidence_refs == ("ref-1",)
    assert duplicate.status is LifecycleStatus.CANDIDATE
    assert len(duplicate.evidence) == 1
    assert duplicate.count == count_after_first

    aligner.learn("字", [_unit("u")], episode_id="episode-2", evidence_ref="ref-2")
    assert aligner.status("字", "u") is LifecycleStatus.SHADOW
    aligner.learn("字", [_unit("u")], episode_id="episode-3", evidence_ref="ref-3")
    verified = aligner.candidates(symbol="字")[0]
    assert verified.status is LifecycleStatus.VERIFIED
    assert {record.episode_id for record in verified.evidence} == {"episode-1", "episode-2", "episode-3"}


def test_low_margin_alternatives_are_retained():
    aligner = WrittenSymbolAlignment(
        n_best=2,
        max_symbols_per_block=2,
        max_units_per_block=2,
        grouping_penalty=log(2) / 2,
    )

    hypotheses = aligner.align("甲乙", [_unit("u1", 0, 1), _unit("u2", 1, 2)])

    assert len(hypotheses) == 2
    assert all(hypothesis.entropy > 0.0 for hypothesis in hypotheses)
    assert max(abs(hypothesis.posterior_margin) for hypothesis in hypotheses) < 0.05
    assert {tuple(pair.symbol_span for pair in hypothesis.span_pairs) for hypothesis in hypotheses} == {
        ((0, 1), (1, 2)),
        ((0, 2),),
    }


def test_public_records_have_no_forbidden_hardcoded_language_fields():
    forbidden = {"asr", "phoneme", "phonemes", "pinyin", "text"}
    records = (AcousticUnit, SpanPair, AlignmentHypothesis, AssociationCandidate)

    assert not set().union(*(set(field.name for field in fields(record)) for record in records)) & forbidden
    assert not hasattr(WrittenSymbolAlignment(), "asr")
    assert not hasattr(WrittenSymbolAlignment(), "phoneme")
    assert not hasattr(WrittenSymbolAlignment(), "pinyin")
