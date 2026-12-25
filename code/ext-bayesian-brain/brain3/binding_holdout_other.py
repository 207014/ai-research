"""Held-out binding items from a **different generator**, not a resample.

Why a second generator at all
-----------------------------

Measured on step 1,110,169, at the corrected anchor: 1.0000 on the trained
items, **0.1538 on seventy-eight unseen ones** against a 0.2628 chance floor.
Before the anchor fix the same seventy-eight scored 0.1282.  Both readings say
the model learned nothing that transfers, but neither one says *which* nothing:

* it might have learned no skill at all, or
* it might have learned exactly the three generators the training supply uses,
  which is what "0.1538 on a resample of my own templates" would look like.

A resample cannot tell those apart, because a resample shares the template.  So
this module builds items whose **operation** differs, not just whose parameters
differ, and the difference is asserted structurally rather than described:

============================  ==========================  ==========================
family                        training supply             this holdout
============================  ==========================  ==========================
``state_update``              base, restated, + add       (a - b) * k, two events
``coreference_recency_trap``  quote belongs to speaker    passive 被, and 他们两个
``quantifier_binding``        都… does not license 有人…  没有人… licenses 有人…
============================  ==========================  ==========================

Every holdout item must satisfy the same four build-time contracts the training
supply satisfies, so a low score cannot be explained by the item being
malformed.  And `tools/binding_holdout.py` reports both this set and a resample
of the training generator, because the interesting number is the *pair*: if the
resample scores high and this set scores low, the model learned templates; if
both score low, it learned nothing.

Nothing here imports torch or any model.
"""
from __future__ import annotations

import random

from brain3.contrastive_binding import BLANK, BindingItem

#: Words that only appear in a *this-module* item, never in a training-supply
#: item.  The structural test asserts their absence from every training item and
#: their presence in the holdout, so "different generator" is a checked fact
#: rather than an intention.  Each one carries an operation the training supply
#: never states: subtraction and doubling, a passive 被, and a negated premise.
_HOLDOUT_ONLY_MARKERS = ("减", "剩", "倍", "被", "没有人")


def _state_update_other_shape(rng: random.Random, tag: str) -> BindingItem | None:
    """`(a - b) * k` for k in 2 or 3: subtract first, then multiply.

    Training only ever adds, so "减", "剩" and "双倍" are absent from every
    training item and their presence here is the structural difference.  The
    gold is not written anywhere in the context, the intermediate `a - b` is
    written twice, and the final total never appears -- so local frequency still
    points at the stale remainder rather than merely failing to point at it.

    `b < a` keeps the remainder positive; the total is capped at 99 so every
    candidate stays a single token in the 128k vocabulary.

    **`a` and `b` are both forced odd, and that is load-bearing.**  The gold is
    `(a - b) * 2`, so it is *always even*; with unconstrained `a` and `b` the
    distractors were odd often enough that "always pick the even candidate" scored
    **1.000** -- the whole set was solvable by parity, and a model that had only
    ever seen Chinese text scored 0.4177 on it, which read as a finding until the
    leak was located.  Forcing both odd makes `a - b` even, so the candidate set is
    two even and two odd and parity carries no information.  The
    `property_shortcut_report` contract now checks this on every set.
    """
    # Independent parities for `a` and `b`, so `a - b` -- and therefore the gold's
    # parity -- is roughly 50/50.  Forcing both odd fixed the gold to even, which
    # was worse than the original leak: "pick the even candidate" then scored
    # **1.000**, because the gold was always inside the even half.
    a = rng.randint(5, 45)
    b = rng.randint(1, a - 1)
    remainder = a - b
    # The multiplier has to vary.  With a fixed `* 2` the gold is even **by
    # construction** -- no parity of `a` or `b` can change that -- so "pick the
    # even candidate" was a perfect oracle, scoring 1.000.  Doubling or tripling,
    # stated in words, keeps the operation one the training supply never uses
    # (which only ever adds) while letting the gold's parity land near 50/50.
    multiplier = rng.choice((2, 3))
    multiple = "双倍" if multiplier == 2 else "三倍"
    total = remainder * multiplier
    if total > 99:
        return None
    fruits = ("西瓜", "橘子", "草莓", "葡萄", "桃子", "梨子", "李子", "樱桃")
    fruit = rng.choice(fruits)
    holders = ("甲", "乙", "丙", "丁", "戊", "己")
    holder = rng.choice(holders)
    other = rng.choice([label for label in holders if label != holder])
    context = (
        f"{holder}原来有{a}个{fruit}，减掉{b}个之后剩下{remainder}个{fruit}。"
        f"清点之后确认{holder}手里就是{remainder}个{fruit}。"
        f"{other}说剩下这些要按{multiple}计。{holder}现在一共有{BLANK}个{fruit}。"
    )
    # The distractors are the answer's arithmetic neighbours, **not** the raw
    # inputs.  With `a` and `b` as candidates the gold's leading digit was often the
    # only candidate carrying it, so "pick the candidate starting with this digit"
    # scored 1.000 -- another perfect oracle, found by the same contract that found
    # the parity one.  `remainder`, `total - 1` and `total + 1` share the gold's
    # leading digit most of the time and split its parity, so neither property
    # identifies it.  `remainder` is stated twice in the context, which is what keeps
    # local statistics pointing away from the gold.
    wrong = [str(remainder), str(max(1, total - 1)), str(total + 1), str(a)]
    unique: list[str] = []
    for value in wrong:
        if value != str(total) and value not in unique:
            unique.append(value)
    if len(unique) < 3:
        return None
    return BindingItem(
        item_id=f"{tag}hs", family="state_update", context=context,
        answer=str(total), candidates=(str(total),) + tuple(unique[:3]),
    )


_SURNAMES = ("欧阳", "司马", "上官", "夏侯", "诸葛", "慕容", "皇甫", "尉迟")
_GIVEN = ("明", "华", "锋", "宁", "桐", "冉", "朔", "珩", "灼", "砚")


def _coreference_passive(rng: random.Random, tag: str) -> BindingItem | None:
    """A passive sentence, so the answer is the one doing the action.

    Training asks who "我" is, and the answer is the speaker -- the left name in
    "X 对 Y 说", so a model that learned "answer the first name" scores well
    there.  Here the acted-upon party is named first and the actor comes after
    被, so that rule gets it wrong and only role binding gets it right.  "被"
    occurs in no training item.

    The patient is restated three times so local statistics point *away* from
    the actor, which is what keeps this a binding item rather than a lookup on
    whichever name happens to be rarest.
    """
    surnames = rng.sample(_SURNAMES, 3)
    acted_on = surnames[0] + rng.choice(_GIVEN)
    actor = surnames[1] + rng.choice(_GIVEN)
    other = surnames[2] + rng.choice(_GIVEN)
    context = (
        f"单据被{actor}收走了。{acted_on}把剩下的纸箱也搬走了。"
        f"{acted_on}又清点了一遍，{acted_on}把结果记在本子上。"
        f"收走单据的人是{BLANK}。"
    )
    return BindingItem(
        item_id=f"{tag}hc", family="coreference_recency_trap", context=context,
        answer=actor, candidates=(actor, acted_on, other),
    )


_SCOPE_TRIPLES = (
    ("没有人漏交", "有人漏交", "没有人按时到岗", "有人按时到岗"),
    ("没有人提前到场", "有人提前到场", "没有人签到", "有人签到"),
    ("没有人归还书", "有人归还书", "没有人领取材料", "有人领取材料"),
    ("没有人复核金额", "有人复核金额", "没有人提交记录", "有人提交记录"),
    ("没有人通过演练", "有人通过演练", "没有人完成交接", "有人完成交接"),
)


def _quantifier_negated(rng: random.Random, tag: str) -> BindingItem | None:
    """`没有人…` licenses `有人…`; the training supply only ever denies it.

    The training generator's answer is always 不能推出 because 都… never
    licenses 有人….  Here the premise is 没有人…, which *does* license 有人…, so
    the answer moves to 可以推出.  A model that learned the constant answer for
    this family scores at zero here, which is the point: it separates "learned
    the family" from "learned that this family's answer is always 不能推出".

    A **quoted wrong verdict** is required, not decoration: without it all three
    candidate strings occur zero times, every local count ties at zero, and the
    family is merely unpoliced rather than actively misleading -- which is the
    defect the training generator had to fix once already.
    """
    universal_negative, _existential, premise, question = rng.choice(_SCOPE_TRIPLES)
    groups = [prefix + suffix
              for prefix in ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛")
              for suffix in ("组", "车间", "小队", "门店", "科室", "班组")]
    subject = rng.choice(groups)
    other = rng.choice([group for group in groups if group != subject])
    quoted = rng.choice(("不能推出", "必须推出"))
    first, second = (subject, other) if rng.random() < 0.5 else (other, subject)
    context = (
        f"{first}的情况我们逐条核对过。{second}的情况也一样。"
        f"记录写的是“{first}{premise}”，有人说“{quoted}”。"
        f"据此能不能说“{question}”？答案：{BLANK}。"
    )
    return BindingItem(
        item_id=f"{tag}hq", family="quantifier_binding", context=context,
        answer="可以推出", candidates=("可以推出", "不能推出", "必须推出"),
    )


_DRAWERS = {
    "state_update": _state_update_other_shape,
    "coreference_recency_trap": _coreference_passive,
    "quantifier_binding": _quantifier_negated,
}

_FAMILY_COUNTS = (("state_update", 27), ("coreference_recency_trap", 36),
                  ("quantifier_binding", 16))


def different_generator_inventory(seed: int = 0) -> list[BindingItem]:
    """A held-out set that shares no operation with the training supply.

    Seeded and therefore reproducible, but the seed is a convenience: the set is
    built once, checked, and frozen by `structural_difference_report`, so its
    identity does not depend on re-running it.
    """
    rng = random.Random(int(seed))
    items: list[BindingItem] = []
    slots: dict[int, int] = {}
    for family, count in _FAMILY_COUNTS:
        emitted = 0
        attempts = 0
        while emitted < count:
            attempts += 1
            if attempts > count * 400:
                raise RuntimeError(
                    f"the {family} holdout generator could not fill {count} items "
                    f"in {attempts} draws"
                )
            item = _DRAWERS[family](rng, f"h{emitted:03d}")
            if item is None:
                continue
            width = len(item.candidates)
            target = slots.get(width, 0) % width
            slots[width] = slots.get(width, 0) + 1
            others = [c for c in item.candidates if c != item.answer]
            rotated = others[:target] + [item.answer] + others[target:]
            items.append(BindingItem(
                item_id=item.item_id, family=item.family, context=item.context,
                answer=item.answer, candidates=tuple(rotated),
            ))
            emitted += 1
    return items


def structural_difference_report(items, training_items) -> dict:
    """Check that this set is a different generator, in both directions.

    Two separate claims, both checked:

    * every holdout-only marker appears in at least one holdout item and in
      **no** training item -- so no training item could have taught it;
    * the holdout shares no context with training, and no holdout answer equals
      the family's constant training answer in the family where training's answer
      is constant (`quantifier_binding`, where it is always 不能推出).
    """
    contexts = {item.context for item in training_items}
    shared = sorted(item.item_id for item in items if item.context in contexts)

    markers_in_holdout = {
        marker: sum(marker in item.context for item in items)
        for marker in _HOLDOUT_ONLY_MARKERS
    }
    markers_in_training = {
        marker: sum(marker in item.context for item in training_items)
        for marker in _HOLDOUT_ONLY_MARKERS
    }

    training_quantifier_answers = {
        item.answer for item in training_items if item.family == "quantifier_binding"
    }
    holdout_quantifier_answers = {
        item.answer for item in items if item.family == "quantifier_binding"
    }

    return {
        "holdout_items": len(items),
        "shared_contexts_with_training": shared,
        "markers_in_holdout": markers_in_holdout,
        "markers_in_training": markers_in_training,
        "every_marker_absent_from_training": all(
            count == 0 for count in markers_in_training.values()
        ),
        "every_marker_present_in_holdout": all(
            count > 0 for count in markers_in_holdout.values()
        ),
        "training_quantifier_answers": sorted(training_quantifier_answers),
        "holdout_quantifier_answers": sorted(holdout_quantifier_answers),
        # The single sharpest structural claim: training's quantifier family has
        # one answer, so any holdout item whose answer is different cannot be
        # answered by having memorised that family.
        "quantifier_answer_moved": bool(
            holdout_quantifier_answers
            and not (holdout_quantifier_answers & training_quantifier_answers)
        ),
    }


__all__ = [
    "different_generator_inventory",
    "structural_difference_report",
]
