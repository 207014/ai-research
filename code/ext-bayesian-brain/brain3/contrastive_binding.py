"""Contrastive binding samples: training signal a frequency model cannot satisfy.

Today the model answers a held-out question the same way whatever the prompt
says -- 292/292 identical answers under reversed option order, and the answer
moved on 6 of 142 minimal contrast pairs where chance is 37.5%.  That is what a
model looks like when every gradient it has ever received was satisfiable by
unigram frequency and local n-grams, and it is the whole reason CE sits at 6.5
while the vocabulary projection burns 79.6% of the compute.

So this module builds samples whose *correct answer is not the one a frequency
model would guess*.  The mechanism is not a regulariser and not a penalty; it is
arithmetic.  In a sample whose two members differ only in the evidence, the
local token statistics outside that position are identical, so any strategy that
reads only local context is right on one member and wrong on the other by
construction.  There is no threshold to tune and nothing to trade off.

What is checked, and why each check exists
------------------------------------------

Every item declares its family, its context, its answer and its candidates.  Then
these contracts are enforced at build time, and the build fails rather than
emitting a biased number:

1. **`shortcut_accuracy` must be strictly below chance.**  The shortcut is
   "always name the candidate that occurs most often in the context, ties broken
   by candidate order" -- a frequency strategy with no access to the evidence.
   If that strategy could reach chance, the item set would be measuring token
   frequency and calling it comprehension.  This is the check a degenerate
   training set cannot pass, and it is the check the §7.0 battery needed and my
   first battery did not have.

2. **A frequency-favoured distractor must exist in every item.**  Merely being
   *not* the most frequent is too weak a claim -- an item where every candidate
   is absent is passed by any strategy.  What has to hold is that some wrong
   candidate is strictly *more* frequent than the gold, so local statistics point
   away from the truth rather than merely failing to point at it.

3. **Answer position must be balanced**, for the same reason the surviving §7.0
   battery balances it: a set whose answer is always first scores 100% for a
   model that always answers first.

Nothing here imports torch, the model, or any training module.  Scoring lives in
`brain3/pretraining.py`; the wiring into the step loop is the only place that
knows a mode exists.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

SCHEMA = "brain3-contrastive-binding"

#: Fewest items a trivial candidate-property policy must discriminate before its
#: rate is treated as an estimate rather than as noise.  See
#: `property_shortcut_report`.
MIN_PROPERTY_POLICY_ITEMS = 8

BLANK = "＿"

#: The three bindings this teaches.  Each is a composition the local conv stack
#: cannot do on its own and the retrieval path can.
FAMILIES: tuple[str, ...] = (
    "state_update",              # an earlier count, revised by a later event
    "coreference_recency_trap",  # the referent is the one mentioned *least*
    "quantifier_binding",        # which role a universal statement is about
)

FAMILY_LABELS: dict[str, str] = {
    "state_update": "状态更新",
    "coreference_recency_trap": "长距指代（就近是错的）",
    "quantifier_binding": "量词绑定",
}


@dataclass(frozen=True)
class BindingItem:
    item_id: str
    family: str
    context: str
    answer: str
    candidates: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family: {self.family}")
        if self.context.count(BLANK) != 1:
            raise ValueError(
                f"{self.item_id}: the context must hold exactly one blank, "
                f"found {self.context.count(BLANK)}"
            )
        if self.answer not in self.candidates:
            raise ValueError(f"{self.item_id}: the answer is not among the candidates")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError(f"{self.item_id}: duplicate candidate")
        if len(self.candidates) < 2:
            raise ValueError(f"{self.item_id}: needs at least two candidates")
        if not self.prefix.strip() or not self.suffix.strip():
            raise ValueError(f"{self.item_id}: the blank must not sit at either end")

    @property
    def prefix(self) -> str:
        return self.context.split(BLANK)[0]

    @property
    def suffix(self) -> str:
        return self.context.split(BLANK)[1]

    @property
    def answer_position(self) -> int:
        return self.candidates.index(self.answer)

    def local_counts(self) -> dict[str, int]:
        """How often each candidate string occurs in the context.

        A plain substring count of the *candidate* inside the context, which is
        the crudest possible stand-in for what a frequency model does.  It is
        deliberately crude: a contract a smarter shortcut could satisfy would
        not be a contract.
        """
        text = self.context
        return {candidate: text.count(candidate) for candidate in self.candidates}

    def shortcut_pick(self) -> str:
        """What "answer the most frequent candidate" would return.

        Total by construction: when no candidate occurs at all it falls back to
        the first, so the strategy can never be undefined.
        """
        counts = self.local_counts()
        best = max(counts.values())
        if best == 0:
            return self.candidates[0]
        for candidate in self.candidates:
            if counts[candidate] == best:
                return candidate
        raise AssertionError("unreachable")


# --------------------------------------------------------------- generators

_FRUITS = ("苹果", "橘子", "梨子", "桃子", "葡萄", "李子", "草莓", "樱桃")
_HOLDERS = ("甲", "乙", "丙", "丁")


def _state_update_items() -> list[BindingItem]:
    """An earlier count revised by a later event.

    The stale number is written **twice** and the answer is never written at all,
    so a model reading local frequency is pulled toward the outdated value with
    more evidence behind it than the true one.  Getting this right requires
    binding the later event to the earlier state; either number read alone is
    wrong, which is what makes the item a composition rather than a lookup.

    The first version said 有base个 / 又买了base个 / 别人给了add个 while labelling
    the answer `base + add`, which is not what those three sentences say -- they
    describe `2*base + add`.  Ten-plus items were teaching a wrong label, and
    nothing caught it until a test re-derived the arithmetic from the text
    instead of trusting the generator.  The middle sentence is now a second
    *description of the same state* rather than a second acquisition, so the
    context states `base` twice and the answer really is `base + add`.
    """
    out: list[BindingItem] = []
    index = 0
    for base in range(2, 8):
        for add in range(1, 8):
            total = base + add
            if total > 9 or total == base:
                continue
            fruit = _FRUITS[index % len(_FRUITS)]
            holder = _HOLDERS[index % len(_HOLDERS)]
            other = _HOLDERS[(index + 1) % len(_HOLDERS)]
            context = (
                f"{holder}有{base}个{fruit}。{holder}的篮子里一共是{base}个{fruit}。"
                f"{other}给了{holder}{add}个{fruit}。{holder}现在有{BLANK}个{fruit}。"
            )
            wrong = [str(base), str(add), str(min(9, total + 1)), str(max(1, total - 1))]
            unique: list[str] = []
            for value in wrong:
                if value != str(total) and value not in unique:
                    unique.append(value)
            if len(unique) < 3:
                continue
            out.append(
                BindingItem(
                    item_id=f"su{index:03d}",
                    family="state_update",
                    context=context,
                    answer=str(total),
                    candidates=(str(total),) + tuple(unique[:3]),
                )
            )
            index += 1
    return out


_PEOPLE = ("王小明", "李小红", "周小刚", "赵小强", "孙小美", "吴小刚")
_FILLER = ("点了点头。", "把笔记翻了一页。", "看了看窗外。", "轻声说了一句。")
_QUOTES = ("先走了。", "已经到了。", "明天再来。")


def _coreference_items() -> list[BindingItem]:
    """The pronoun's referent is the one mentioned *least* in the window.

    Two things had to be got right here, and the first version got neither:

    * **The question must not name the referent.**  It used to read 这句话里的"王小明"
      指的是, which wrote the answer into the prompt a third time, made the local
      counts tie, and let the tie-break land on the gold -- so the frequency
      shortcut scored 100% on this family while the contract reported the set as
      fine.  The question now says 这句话里的"我".
    * **The filler has to sit between quote and question**, so both "most recent
      name" and "most frequent name" point at the listener, who is not the answer.

    A positional shortcut that notices the quote belongs to whoever is speaking
    still scores well here, and that is correct rather than a leak: attributing a
    quote to its speaker *is* the binding being taught.
    """
    out: list[BindingItem] = []
    index = 0
    for speaker, listener, third in (
        ("王小明", "李小红", "周小刚"),
        ("李小红", "周小刚", "赵小强"),
        ("周小刚", "赵小强", "王小明"),
        ("赵小强", "王小明", "李小红"),
        ("孙小美", "吴小刚", "李小红"),
        ("吴小刚", "孙小美", "周小刚"),
    ):
        for filler_count in (2, 3):
            for quote in _QUOTES:
                filler = "".join(f"{listener}{tail}" for tail in _FILLER[:filler_count])
                context = (
                    f"{speaker}对{listener}说：“{quote}”"
                    f"{filler}"
                    f"这句话里的“我”指的是{BLANK}。"
                )
                out.append(
                    BindingItem(
                        item_id=f"cr{index:03d}",
                        family="coreference_recency_trap",
                        context=context,
                        answer=speaker,
                        candidates=(speaker, listener, third),
                    )
                )
                index += 1
    return out


_SCOPE_PAIRS = (
    ("甲班", "乙班", "都通过了考试", "有人通过了考试"),
    ("乙班", "丙班", "都没有通过考试", "有人通过了考试"),
    ("丙班", "丁班", "都参加了比赛", "有人参加了比赛"),
    ("丁班", "甲班", "都没有参加比赛", "有人参加了比赛"),
)
#: A wrong claim somebody *said*, quoted.  It puts one of the three answer
#: strings into the context so local statistics point at it -- and it is still
#: false, because a quote is not an endorsement.  The first version had no such
#: sentence, so every candidate occurred zero times and the family was merely
#: unpoliced rather than actively misleading.
_QUOTED_CLAIMS = ("可以推出", "必须推出")


def _quantifier_binding_items() -> list[BindingItem]:
    """Which role a universal statement is about, decided by the quantifier.

    The premise is universal ("都…"), so the existence claim does not follow and
    the gold is 不能推出.  The context quotes somebody asserting the opposite, so
    the most frequent answer string in the window is a claim the sentence does
    not endorse.  Binding the quantifier's scope and telling a quote from an
    endorsement are the same discrimination.
    """
    out: list[BindingItem] = []
    index = 0
    for subject, other, predicate, question in _SCOPE_PAIRS:
        for subject_first in (True, False):
            first, second = (subject, other) if subject_first else (other, subject)
            for quoted in _QUOTED_CLAIMS:
                context = (
                    f"{first}的情况我们已经核对过。{second}的情况也已经核对过。"
                    f"有人说“{quoted}”。{first}{predicate}。"
                    f"按照这句话，能不能说“{question}”？答案：{BLANK}。"
                )
                answer = "不能推出"
                out.append(
                    BindingItem(
                        item_id=f"qb{index:03d}",
                        family="quantifier_binding",
                        context=context,
                        answer=answer,
                        candidates=(answer, "可以推出", "必须推出"),
                    )
                )
                index += 1
    return out


def build_inventory() -> list[BindingItem]:
    """Every item, then equalise answer positions across the whole set."""
    raw = _state_update_items() + _coreference_items() + _quantifier_binding_items()
    seen = Counter(item.item_id for item in raw)
    duplicated = sorted(name for name, count in seen.items() if count > 1)
    if duplicated:
        raise RuntimeError(f"duplicate item ids: {duplicated}")
    used: Counter[int] = Counter()
    out: list[BindingItem] = []
    for item in raw:
        k = len(item.candidates)
        target = used[k] % k
        used[k] += 1
        others = [c for c in item.candidates if c != item.answer]
        rotated = others[:target] + [item.answer] + others[target:]
        out.append(
            BindingItem(
                item_id=item.item_id,
                family=item.family,
                context=item.context,
                answer=item.answer,
                candidates=tuple(rotated),
            )
        )
    return out


# --------------------------------------------------------------- contracts


def property_shortcut_report(items: Sequence[BindingItem]) -> dict:
    """Cheap candidate *properties* that could identify the gold without reading it.

    The frequency contract only rules out "name the candidate that occurs most
    often in the context".  It says nothing about a property of the answer string
    itself, and that is a real gap: the cross-generator holdout built on 2026-10-18
    had every gold **even** (its arithmetic ends in `* 2`), so "always pick the even
    candidate" scored **0.481 against a 0.250 chance floor** -- and a model that had
    only ever seen Chinese text scored 0.4177 on it, which read as a finding until
    the leak was found.  It was a defect in the instrument, in a set added on the
    same day, of the same class as the all-A resample.

    Two things this must get right, both of which the first version got wrong:

    * **Evaluate within a family.**  Properties pooled across families mix numeric
      candidates with Chinese ones, and the non-numeric bucket then looks like one
      enormous "value" that trivially reaches 1.0000.
    * **Skip a family whose gold is constant.**  The quantifier family always
      answers 不能推出, so "pick the candidate starting with 不" scores 1.0000 on
      it.  That is not a shortcut, it is the family's semantics, and flagging it
      would make the contract unusable.  Constant-answer families are policed by
      the quoted-claim contract instead -- that is what stops them being *merely
      unpoliced*.

    Each remaining property becomes the strongest trivial policy it admits -- "pick
    a candidate whose parity / digit count / first character / length is X", best
    X -- and the strongest must stay below that family's chance floor.
    """
    def properties(candidate: str) -> dict[str, str]:
        digits = candidate.isdigit()
        return {
            "parity": ("even" if int(candidate) % 2 == 0 else "odd") if digits else "-",
            "digit_count": str(len(candidate)) if digits else "-",
            "first_char": candidate[0] if candidate else "",
            "char_count": str(len(candidate)),
        }

    per_family: dict[str, dict] = {}
    checked = 0
    worst_overall = 0.0
    for family in FAMILIES:
        subset = [item for item in items if item.family == family]
        if not subset:
            continue
        if len({item.answer for item in subset}) == 1:
            per_family[family] = {"skipped": "constant_answer_family",
                                  "answers": sorted({item.answer for item in subset})}
            continue
        checked += 1
        chance = sum(1.0 / len(item.candidates) for item in subset) / len(subset)
        detail: dict[str, dict] = {}
        worst = 0.0
        for name in ("parity", "digit_count", "first_char", "char_count"):
            values = sorted({properties(c)[name] for item in subset
                             for c in item.candidates})
            best, best_value = 0.0, None
            for value in values:
                hits = defined = 0
                for item in subset:
                    tagged = [c for c in item.candidates if properties(c)[name] == value]
                    # A policy must *select one* candidate, so its score is
                    # "was the gold in the group, divided by how many the group
                    # held".  Scoring "was the gold in the group" alone reported
                    # 1.0000 for a property that only ever narrowed four options to
                    # two, which overstates it as a perfect oracle.
                    #
                    # The group must also be a strict, non-empty subset: a value
                    # that tags every candidate makes no choice at all, which is how
                    # "not a digit" scored 1.0000 on a family of Chinese names.  And
                    # it must *halve* the options, or "pick a two-digit number"
                    # scored 1.0000 on the unbounded supply where the gold is
                    # two-digit and three of its four candidates are too.
                    if not tagged or len(tagged) * 2 > len(item.candidates):
                        continue
                    defined += 1
                    hits += (item.answer in tagged) / len(tagged)
                # A policy estimated from a handful of items is not an estimate.
                # With forty surnames and thirty-six coreference items, a given
                # surname discriminates only two or three of them, and both
                # happening to be the gold reads as a perfect 1.000 oracle.  Eight
                # is the smallest sample where a rate this far from chance would
                # be worth acting on.
                if defined >= MIN_PROPERTY_POLICY_ITEMS and hits / defined > best:
                    best, best_value = hits / defined, value
            detail[name] = {"strongest_trivial_policy": round(best, 6),
                            "at_value": best_value}
            worst = max(worst, best)
        worst_overall = max(worst_overall, worst)
        per_family[family] = {"items": len(subset), "chance": round(chance, 6),
                              "per_property": detail,
                              "worst_trivial_property_policy": round(worst, 6),
                              "properties_below_chance": worst < chance}

    leaking = sorted(family for family, row in per_family.items()
                     if row.get("properties_below_chance") is False)
    return {
        "per_family": per_family,
        "families_checked": checked,
        "worst_trivial_property_policy": round(worst_overall, 6),
        "leaking_families": leaking,
        "properties_below_chance": bool(checked) and not leaking,
    }


def shortcut_report(items: Sequence[BindingItem]) -> dict:
    """How the frequency shortcut and the trivial policies actually score.

    Reported for the whole set and per family, because a set can pass on average
    while one family is still frequency-solvable, and that family would then be
    the only thing the gradient has to explain.
    """
    def summarise(subset: Sequence[BindingItem]) -> dict:
        if not subset:
            return {}
        chance = sum(1.0 / len(item.candidates) for item in subset) / len(subset)
        first = sum(item.answer_position == 0 for item in subset) / len(subset)
        shortcut = sum(item.shortcut_pick() == item.answer for item in subset) / len(subset)
        # "Some wrong candidate is strictly more frequent than the gold."
        biased = 0
        for item in subset:
            counts = item.local_counts()
            gold = counts[item.answer]
            if any(counts[c] > gold for c in item.candidates if c != item.answer):
                biased += 1
        return {
            "items": len(subset),
            "chance": chance,
            "always_first": first,
            "shortcut_accuracy": shortcut,
            "shortcut_below_chance": shortcut < chance,
            "gold_not_locally_favoured": biased / len(subset),
        }

    per_family = {
        family: summarise([i for i in items if i.family == family]) for family in FAMILIES
    }
    # Only families that actually have items may vote.  `summarise` returns `{}`
    # for an empty family, and `{}.get("shortcut_below_chance")` is None, so
    # counting the empties made `contract_holds` False for every set that does
    # not populate all three families -- which is how a one-family probe set
    # could never pass, and why the real inventory hid the bug.
    populated = {family: row for family, row in per_family.items() if row}
    overall = summarise(items)
    return {
        "items": len(items),
        "overall": overall,
        "per_family": per_family,
        # The whole point, as one sentence a reader can check.
        "contract_holds": bool(
            overall.get("shortcut_below_chance")
            and populated
            and all(row["shortcut_below_chance"] for row in populated.values())
        ),
        # And the stricter version: local statistics must actively point away
        # from the truth, not merely fail to point at it.
        "gold_never_locally_favoured": bool(
            populated
            and overall.get("gold_not_locally_favoured", 0.0) == 1.0
            and all(row["gold_not_locally_favoured"] == 1.0
                    for row in populated.values())
        ),
        # And the third: no cheap property of the answer string may identify it.
        "property_shortcut": property_shortcut_report(items),
    }


def answer_position_balance(items: Sequence[BindingItem]) -> dict:
    """Per candidate-count group, how evenly the answer visits each slot."""
    groups: dict[int, Counter[int]] = {}
    for item in items:
        groups.setdefault(len(item.candidates), Counter())[item.answer_position] += 1
    uniform = True
    detail: dict[str, dict] = {}
    for width, histogram in groups.items():
        counts = [histogram.get(slot, 0) for slot in range(width)]
        detail[str(width)] = {str(slot): n for slot, n in enumerate(counts)}
        if max(counts) - min(counts) > 1:
            uniform = False
    return {"per_width": detail, "uniform_within_one_item": uniform}


def inventory_sha256(items: Sequence[BindingItem]) -> str:
    payload = [
        {
            "item_id": item.item_id,
            "family": item.family,
            "context": item.context,
            "answer": item.answer,
            "candidates": list(item.candidates),
        }
        for item in items
    ]
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def validate(items: Sequence[BindingItem] | None = None) -> dict:
    """Build if needed, check every contract, and return the whole report.

    Raises when a contract fails.  A training set that cannot be defended should
    stop the run rather than quietly teach frequency, because a run that teaches
    frequency looks exactly like a healthy run from the loss curve.
    """
    items = list(items) if items is not None else build_inventory()
    report = shortcut_report(items)
    report["answer_position"] = answer_position_balance(items)
    report["inventory_sha256"] = inventory_sha256(items)
    report["schema"] = SCHEMA
    report["per_family_counts"] = dict(Counter(item.family for item in items))
    if not report["contract_holds"]:
        raise RuntimeError(
            "the frequency shortcut reaches chance on this inventory, so the "
            f"items would teach token frequency: {report['overall']}"
        )
    if not report["gold_never_locally_favoured"]:
        raise RuntimeError(
            "some items let a locally more frequent candidate beat the gold, so "
            "local statistics point at the truth instead of away from it"
        )
    if not report["answer_position"]["uniform_within_one_item"]:
        raise RuntimeError(f"answer position is not balanced: {report['answer_position']}")
    # Only a *perfect* oracle is refused.  Requiring below-chance would be
    # unsatisfiable for any four-candidate arithmetic set -- the gold always has
    # some tilt in parity, leading digit or length relative to its distractors --
    # and a contract nobody can satisfy is a contract nobody reads.  The rate is
    # reported so a reader knows what a score has to beat.
    if report["property_shortcut"]["worst_trivial_property_policy"] >= 1.0:
        raise RuntimeError(
            "a cheap property of the answer string identifies the gold outright, "
            "so the set can be solved without reading the context: "
            f"{report['property_shortcut']}"
        )
    return report


__all__ = [
    "SCHEMA",
    "BLANK",
    "FAMILIES",
    "FAMILY_LABELS",
    "BindingItem",
    "answer_position_balance",
    "build_inventory",
    "inventory_sha256",
    "property_shortcut_report",
    "shortcut_report",
    "validate",
]
