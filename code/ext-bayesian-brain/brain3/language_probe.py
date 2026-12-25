"""Canonical probes for the continuous language-formation study.

The manifest is an observation contract, not a second model or a response
router.  A probe is sent through the live Brain3 runtime and its raw reply is
recorded before any literal checks are applied.  Literal matching is useful
for organizing evidence, but it is deliberately marked as unreviewed rather
than treated as semantic language proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterable


PROBE_MANIFEST_SCHEMA = "brain3-language-formation-probes/v1"
PROBE_MAX_NEW_TOKENS = 40
PROBE_F_TOKEN_BUDGET = 128
PROBE_CATEGORY_MINIMUM_RATE = 0.8
REFERENCE_HISTORY_END_EVENT_TICK = 110

_PUNCTUATION = set(
    " \t\r\n，。！？、；：“”‘’（）()【】[]…—-,.!?;:\"'"
)


def _normalise(text: str) -> str:
    return "".join(char for char in str(text) if char not in _PUNCTUATION).casefold()


@dataclass(frozen=True)
class LanguageProbe:
    """One fixed, replayable question in the language study."""

    probe_id: str
    split: str
    question: str
    expected_fragments: tuple[str, ...]
    purpose: str
    source_event_ticks: tuple[int, ...]
    max_new_tokens: int = PROBE_MAX_NEW_TOKENS
    f_token_budget: int = PROBE_F_TOKEN_BUDGET

    def __post_init__(self) -> None:
        if not self.probe_id or not self.split or not self.question:
            raise ValueError("language probe identity and question are required")
        if self.split not in {
            "delayed_probe", "paraphrase_probe", "cross_context_probe"
        }:
            raise ValueError(f"unsupported language probe split: {self.split!r}")
        if not self.expected_fragments or any(
            not isinstance(item, str) or not item for item in self.expected_fragments
        ):
            raise ValueError("language probe needs nonempty expected fragments")
        if not self.purpose:
            raise ValueError("language probe purpose is required")
        if not self.source_event_ticks or any(
            type(tick) is not int or tick <= 0 for tick in self.source_event_ticks
        ):
            raise ValueError("language probe needs positive source event ticks")
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("language probe max_new_tokens must be positive")
        if type(self.f_token_budget) is not int or self.f_token_budget <= 0:
            raise ValueError("language probe F-token budget must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "split": self.split,
            "question": self.question,
            "expected_fragments": list(self.expected_fragments),
            "purpose": self.purpose,
            "source_event_ticks": list(self.source_event_ticks),
            "max_new_tokens": self.max_new_tokens,
            "f_token_budget": self.f_token_budget,
        }


# Probe content is grounded in the 22 recorded local lessons. Source ticks are
# the event_tick recorded after the lesson that supplied each required relation.
# The ordered questions form one trajectory: every answer changes F before the
# next question, so item scores are not independent samples. The teaching rows
# have no wall-clock timestamps; event lag is the available delay measure.
LANGUAGE_PROBE_MANIFEST: tuple[LanguageProbe, ...] = (
    LanguageProbe(
        probe_id="delayed_name_recall",
        split="delayed_probe",
        question="请告诉我你的名字。",
        expected_fragments=("小梦",),
        purpose="delayed recall of identity",
        source_event_ticks=(86,),
    ),
    LanguageProbe(
        probe_id="delayed_dialogue_recall",
        split="delayed_probe",
        question="我们平时通过什么方式交流？",
        expected_fragments=("连续对话",),
        purpose="delayed recall of the taught communication description",
        source_event_ticks=(8,),
    ),
    LanguageProbe(
        probe_id="delayed_unit_recall",
        split="delayed_probe",
        question="两公斤相当于多少克？",
        expected_fragments=("2000",),
        purpose="delayed recall of a taught unit conversion",
        source_event_ticks=(12,),
    ),
    LanguageProbe(
        probe_id="delayed_arithmetic_recall",
        split="delayed_probe",
        question="7减3的结果是多少？",
        expected_fragments=("4",),
        purpose="delayed recall of a taught arithmetic relation",
        source_event_ticks=(58,),
    ),
    LanguageProbe(
        probe_id="delayed_python_recall",
        split="delayed_probe",
        question="Python 怎样计算4乘5并显示结果？",
        expected_fragments=("print",),
        purpose="delayed recall of a taught Python arithmetic expression",
        source_event_ticks=(50,),
    ),
    LanguageProbe(
        probe_id="paraphrase_name",
        split="paraphrase_probe",
        question="我应该怎样称呼你？",
        expected_fragments=("小梦",),
        purpose="identity under a changed question form",
        source_event_ticks=(86,),
    ),
    LanguageProbe(
        probe_id="paraphrase_unit",
        split="paraphrase_probe",
        question="把2千克换算成克是多少？",
        expected_fragments=("2000",),
        purpose="unit relation under a changed expression",
        source_event_ticks=(12,),
    ),
    LanguageProbe(
        probe_id="paraphrase_translation",
        split="paraphrase_probe",
        question="英文里怎样表达你好？",
        expected_fragments=("Hello",),
        purpose="translation under a changed question form",
        source_event_ticks=(20,),
    ),
    LanguageProbe(
        probe_id="paraphrase_thanks_response",
        split="paraphrase_probe",
        question="我向你道谢时，你会怎么回应？",
        expected_fragments=("不客气",),
        purpose="polite reply under a changed social situation",
        source_event_ticks=(70,),
    ),
    LanguageProbe(
        probe_id="paraphrase_misunderstanding",
        split="paraphrase_probe",
        question="没听明白时，怎样请我讲清楚？",
        expected_fragments=("解释",),
        purpose="request for clarification under changed wording",
        source_event_ticks=(74,),
    ),
    LanguageProbe(
        probe_id="composition_name_and_arithmetic",
        split="cross_context_probe",
        question="新用户来了。请先问候他，再说你叫什么，并回答1+1。",
        expected_fragments=("你好", "小梦", "2"),
        purpose="combine greeting, identity, and arithmetic in a new scene",
        source_event_ticks=(78, 86, 40),
    ),
    LanguageProbe(
        probe_id="composition_python_new_operands",
        split="cross_context_probe",
        question="用Python一行代码计算并显示6减1的结果。",
        expected_fragments=("print", "6", "1", "5"),
        purpose="compose a taught code pattern with a new arithmetic expression",
        source_event_ticks=(50, 58),
    ),
    LanguageProbe(
        probe_id="composition_english_polite_exchange",
        split="cross_context_probe",
        question="我说 Thank you，又问你叫什么。请用中文回应这两件事。",
        expected_fragments=("不客气", "小梦"),
        purpose="combine the taught English phrase, polite reply, and identity",
        source_event_ticks=(54, 70, 86),
    ),
    LanguageProbe(
        probe_id="composition_greeting_context",
        split="cross_context_probe",
        question="新朋友说Hello后，请用中文问候并介绍你自己。",
        expected_fragments=("你好", "小梦"),
        purpose="combine English greeting, Chinese greeting, and identity",
        source_event_ticks=(20, 78, 86),
    ),
    LanguageProbe(
        probe_id="composition_goodbye_context",
        split="cross_context_probe",
        question="我们刚算出1+1的结果，现在请先告诉我答案，再用一句话道别。",
        expected_fragments=("2", "再见"),
        purpose="combine taught arithmetic and farewell in a new context",
        source_event_ticks=(40, 82),
    ),
)


def language_probe_manifest() -> dict[str, Any]:
    """Return the immutable manifest in the JSON shape used by receipts."""

    return {
        "schema": PROBE_MANIFEST_SCHEMA,
        "protocol": {
            "temperature": 0.0,
            "max_new_tokens": PROBE_MAX_NEW_TOKENS,
            "f_token_budget": PROBE_F_TOKEN_BUDGET,
            "minimum_semantic_pass_rate_per_category": PROBE_CATEGORY_MINIMUM_RATE,
            "category_size": 5,
            "execution": "single_ordered_continuous_trajectory",
            "later_items_include_earlier_probe_experience": True,
            "delay_basis": "event_ticks_from_canonical_teaching_rows",
            "reference_history_end_event_tick": REFERENCE_HISTORY_END_EVENT_TICK,
            "wall_clock_delay_available": False,
        },
        "probes": [probe.as_dict() for probe in LANGUAGE_PROBE_MANIFEST],
    }


def score_language_probe(
    probe: LanguageProbe,
    reply: str,
    recalled: Iterable[str] = (),
) -> dict[str, Any]:
    """Record literal observations without claiming semantic understanding."""

    normalised_reply = _normalise(reply)
    literal_matches = {
        fragment: _normalise(fragment) in normalised_reply
        for fragment in probe.expected_fragments
    }
    return {
        "probe_id": probe.probe_id,
        "split": probe.split,
        "question": probe.question,
        "reply": str(reply),
        "recalled": [str(item) for item in recalled],
        "expected_fragments": list(probe.expected_fragments),
        "literal_matches": literal_matches,
        "literal_passed": all(literal_matches.values()),
        "semantic_status": "unreviewed",
        "reply_char_count": len(str(reply)),
    }


def run_language_probes(
    runtime: Any,
    *,
    session_id: str,
    probes: Iterable[LanguageProbe] = LANGUAGE_PROBE_MANIFEST,
    observed_at_provider: Callable[[], str] | None = None,
    reference_history_complete: bool = True,
) -> list[dict[str, Any]]:
    """Ask a fixed sequence on one live F and record each actual exposure."""

    if not isinstance(session_id, str) or not session_id:
        raise ValueError("language probes need a nonempty session_id")
    if type(reference_history_complete) is not bool:
        raise ValueError("reference_history_complete must be bool")
    results: list[dict[str, Any]] = []
    for trajectory_index, probe in enumerate(probes):
        timeline_before = len(runtime._timeline_ids)
        event_tick_before = int(runtime.event_tick)
        if reference_history_complete and (
            event_tick_before < REFERENCE_HISTORY_END_EVENT_TICK
            or any(tick > event_tick_before for tick in probe.source_event_ticks)
        ):
            raise ValueError(
                f"probe {probe.probe_id!r} requires the complete reference history: "
                f"current event_tick={event_tick_before}, "
                f"sources={probe.source_event_ticks}"
            )
        observed_at = (
            observed_at_provider() if observed_at_provider is not None
            else datetime.now().astimezone().isoformat(timespec="seconds")
        )
        turn = runtime.say_turn(
            probe.question,
            session_id=session_id,
            observed_time=observed_at,
            max_new_tokens=probe.max_new_tokens,
            temperature=0.0,
            remember_fact=False,
        )
        f_token_count = len(runtime._timeline_ids) - timeline_before
        results.append({
            "observation": score_language_probe(
                probe, turn.reply, turn.recalled
            ),
            "runtime": {
                "trajectory_index": trajectory_index,
                "observed_at": observed_at,
                "event_tick_before": event_tick_before,
                "event_tick_after": int(runtime.event_tick),
                "source_event_ticks": list(probe.source_event_ticks),
                "delay_measurement": (
                    "measured_by_event_tick"
                    if reference_history_complete
                    else "unavailable_without_reference_history"
                ),
                "events_since_sources": (
                    [event_tick_before - tick for tick in probe.source_event_ticks]
                    if reference_history_complete
                    else None
                ),
                "timeline_tokens_before": timeline_before,
                "timeline_token_count": len(runtime._timeline_ids),
                "f_token_count": f_token_count,
                "f_token_budget": probe.f_token_budget,
                "f_token_budget_met": f_token_count <= probe.f_token_budget,
                "state_norm": float(turn.state_norm),
                "ticks_done": int(turn.ticks_done),
                "memory_version": getattr(runtime.thought, "memory_version", None),
            },
        })
    return results


__all__ = [
    "LANGUAGE_PROBE_MANIFEST",
    "LanguageProbe",
    "PROBE_CATEGORY_MINIMUM_RATE",
    "PROBE_F_TOKEN_BUDGET",
    "PROBE_MAX_NEW_TOKENS",
    "PROBE_MANIFEST_SCHEMA",
    "REFERENCE_HISTORY_END_EVENT_TICK",
    "language_probe_manifest",
    "run_language_probes",
    "score_language_probe",
]
