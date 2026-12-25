"""An unbounded supply of contrastive binding items, drawn fresh every step.

Why this module exists
----------------------

The frozen inventory in `brain3/contrastive_binding.py` has seventy-nine items
and it taught the model to memorise seventy-nine strings.  Measured on step
1,110,169: 1.0000 on the trained items at the corrected anchor, **0.1538 on
seventy-eight items it had never seen**, against a 0.2628 chance floor, with a
*negative* margin of -1.93.  It was confidently wrong, not guessing.

That result is a warning about this particular frozen battery and training
budget: the model found a frequency shortcut on the seen items.  A larger or
generated supply can make memorisation harder, but it does not by itself prove
that the model learned the underlying rule.  The current module therefore
records supply identity and repeated draws, and treats cross-generator and
cross-structure holdouts as separate evidence.  This historical result is not
a theorem that every finite dataset must be memorised or that an unbounded
supply is a universal prerequisite.

What "unbounded" is allowed to mean here
----------------------------------------

The three families stay exactly as they are.  What changes is that each becomes
a *function of a draw* instead of an enumeration over a small range, and that
nothing may be emitted twice inside the seen window.  The build-time contracts
are unchanged and are enforced **per draw**, not per build:

1. the frequency shortcut must not reach the gold;
2. some wrong candidate must be *strictly more frequent* than the gold, so local
   statistics point away from the truth;
3. the answer must visit every slot evenly;
4. the candidates must have distinct first tokens, because that is what
   `binding_train._candidate_ids` requires and a violation there aborts a
   training step thousands of times an hour.

Contract 4 needs the tokenizer, so `BindingSupply` takes an `encode` callable
and skips a draw that would collide rather than letting the packer raise.  This
module still imports no torch and no training module.

What this is *not*
------------------

It is **not** the memory-store bridge.  Nothing here reads `D:\\语料`, the long
term memory, or any corpus; the content is drawn from word pools written in this
file.  Supply being unbounded is what the memory bridge would buy, and this
module is the half that can be built and measured without touching memory --
which is deliberate, because the thing that has to be measured first is whether
unbounded supply *by itself* turns memorisation into transfer.  If it does not,
wiring memory in would have been an expensive way to generate items the model
memorises just as well.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence

from brain3.contrastive_binding import BLANK, FAMILIES, BindingItem

#: How many distinct contexts may be remembered before the seen-set is dropped.
#: At ~200k binding draws per course this keeps the guarantee inside one course
#: with room to spare.  The cap exists so the set cannot grow without bound; the
#: guarantee it buys is "no context repeats inside a window of this many
#: contexts", and `SupplyReport.exposure` reports the measured repeat rate so
#: the window is a number to check rather than a claim to believe.
SEEN_CAPACITY = 400_000

# --------------------------------------------------------------- word pools

_FRUITS = (
    "苹果", "橘子", "梨子", "桃子", "葡萄", "李子", "草莓", "樱桃",
    "柿子", "石榴", "荔枝", "柑橘", "杨梅", "枇杷", "青枣", "山楂",
)

#: Holders are ordered labels rather than names so a state_update item can never
#: be answered by recognising who is speaking.
_HOLDERS = (
    "甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸", "子", "丑",
)

_SURNAMES = (
    "王", "李", "张", "刘", "陈", "杨", "黄", "赵", "周", "吴", "徐", "孙",
    "马", "朱", "胡", "林", "郭", "何", "高", "罗", "郑", "梁", "谢", "宋",
    "唐", "许", "韩", "冯", "邓", "曹", "彭", "曾", "萧", "田", "董", "袁",
    "潘", "于", "蒋", "蔡",
)

_GIVEN_NAMES = (
    "小明", "小红", "小刚", "小强", "小美", "建国", "志强", "秀英", "海燕",
    "文博", "雨桐", "子涵", "浩然", "欣怡", "宇航", "思远", "佳琪", "俊杰",
    "雅婷", "泽宇", "诗涵", "天佑", "梦琪", "立诚", "若曦", "明轩",
)

_QUOTES = (
    "先走了。", "已经到了。", "明天再来。", "等了很久。", "笑了一下。",
    "摇了摇头。", "没有说话。", "把门带上。", "刚开完会。", "下午再谈。",
    "已经付过了。", "稍等一下。", "电话打不通。", "文件带来了。", "灯亮着。",
    "雨还没停。", "车票买好了。", "会议改期了。", "钥匙落在里面。", "路还很堵。",
)

_FILLER_TAILS = (
    "点了点头。", "把笔记翻了一页。", "看了看窗外。", "轻声说了一句。",
    "把杯子挪了挪。", "又看了一眼表。", "轻轻敲了敲桌子。", "慢慢站起来。",
    "把外套搭在椅背上。", "重新倒了一杯水。",
)

_GROUP_PREFIX = (
    "甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸", "子", "丑",
    "寅", "卯", "辰", "巳", "午", "未", "申", "酉",
)

_GROUP_SUFFIX = (
    "班", "组", "车间", "小队", "门店", "仓库", "科室", "车队", "班组",
    "网点", "工位", "实验组", "仓库区", "志愿队", "生产线", "服务台",
)

#: (universal premise, existential claim).  The two must describe the *same*
#: predicate, because the whole family is the inference from 都… to 有人… and a
#: mismatched pair would quietly turn the item into a reading comprehension
#: question about nothing.
_PREDICATE_PAIRS = (
    ("都通过了考试", "有人通过了考试"),
    ("都没有通过考试", "有人通过了考试"),
    ("都参加了比赛", "有人参加了比赛"),
    ("都没有参加比赛", "有人参加了比赛"),
    ("都交了作业", "有人交了作业"),
    ("都没有交作业", "有人交了作业"),
    ("都按时到岗", "有人按时到岗"),
    ("都没有按时到岗", "有人按时到岗"),
    ("都完成了盘点", "有人完成了盘点"),
    ("都没有完成盘点", "有人完成了盘点"),
    ("都通过了体检", "有人通过了体检"),
    ("都没有通过体检", "有人通过了体检"),
    ("都收到了通知", "有人收到了通知"),
    ("都没有收到通知", "有人收到了通知"),
    ("都归还了器材", "有人归还了器材"),
    ("都没有归还器材", "有人归还了器材"),
    ("都登记了姓名", "有人登记了姓名"),
    ("都没有登记姓名", "有人登记了姓名"),
    ("都参加了培训", "有人参加了培训"),
    ("都没有参加培训", "有人参加了培训"),
    ("都核对了账目", "有人核对了账目"),
    ("都没有核对账目", "有人核对了账目"),
    ("都通过了复审", "有人通过了复审"),
    ("都没有通过复审", "有人通过了复审"),
    ("都领取了工牌", "有人领取了工牌"),
    ("都没有领取工牌", "有人领取了工牌"),
    ("都签署了协议", "有人签署了协议"),
    ("都没有签署协议", "有人签署了协议"),
    ("都完成了年检", "有人完成了年检"),
    ("都没有完成年检", "有人完成了年检"),
    ("都上报了故障", "有人上报了故障"),
    ("都没有上报故障", "有人上报了故障"),
    ("都更换了滤芯", "有人更换了滤芯"),
    ("都没有更换滤芯", "有人更换了滤芯"),
    ("都上报了损耗", "有人上报了损耗"),
    ("都没有上报损耗", "有人上报了损耗"),
    ("都完成了交接", "有人完成了交接"),
    ("都没有完成交接", "有人完成了交接"),
    ("都领取了物资", "有人领取了物资"),
    ("都没有领取物资", "有人领取了物资"),
)

#: A claim somebody *said*, quoted.  It puts a wrong answer string into the
#: context, so local statistics point at a claim the premise does not endorse,
#  and telling a quote from an endorsement is part of the binding being taught.
_QUOTED_CLAIMS = ("可以推出", "必须推出", "一定推出")

_ANSWER_VERDICTS = ("不能推出", "可以推出", "必须推出")

#: The frozen inventory's family mix (27 / 36 / 16 of 79).  Kept so that turning
#: the supply on does not silently move the mixture the objective was tuned on.
_MIX = (("state_update", 27), ("coreference_recency_trap", 36),
        ("quantifier_binding", 16))


# --------------------------------------------------------------- the draws


def _draw_state_update(rng: random.Random, tag: str) -> BindingItem | None:
    """`base`, restated, then revised by `add`.  Gold is `base + add`.

    `add >= 2` is load-bearing: `add == 1` would make `total - 1 == base`, and a
    duplicate candidate silently removes a distractor.  `total <= 98` keeps
    `total + 1` inside two digits, and every one- to three-digit number is a
    single token in the 128k vocabulary, so distinct numbers can never collide on
    a first token -- the packer's hardest rule is free for this family.
    """
    base = rng.randint(2, 60)
    add = rng.randint(2, min(40, 98 - base))
    if add < 2 or base + add > 98:
        return None
    total = base + add
    fruit = rng.choice(_FRUITS)
    holder = rng.choice(_HOLDERS)
    others = [label for label in _HOLDERS if label != holder]
    other = rng.choice(others)
    context = (
        f"{holder}有{base}个{fruit}。{holder}的篮子里一共是{base}个{fruit}。"
        f"{other}给了{holder}{add}个{fruit}。{holder}现在有{BLANK}个{fruit}。"
    )
    return BindingItem(
        item_id=f"{tag}su", family="state_update", context=context,
        answer=str(total), candidates=(str(total), str(base), str(total - 1),
                                       str(total + 1)),
    )


def _draw_coreference(rng: random.Random, tag: str) -> BindingItem | None:
    """The quote belongs to the speaker, who is mentioned *least*.

    Names are drawn fresh from a pool of 1200 combinations, so "who is speaking"
    cannot be answered from a memorised roster -- the only rule that survives the
    draw is the structural one, "X 对 Y 说" makes the quote X's.  That is the
    binding being taught, and with a frozen name list it was memorisation
    wearing the binding's clothes.
    """
    surnames = rng.sample(_SURNAMES, 3)
    speaker = surnames[0] + rng.choice(_GIVEN_NAMES)
    listener = surnames[1] + rng.choice(_GIVEN_NAMES)
    third = surnames[2] + rng.choice(_GIVEN_NAMES)
    quote = rng.choice(_QUOTES)
    count = rng.randint(2, 5)
    filler = "".join(
        f"{listener}{rng.choice(_FILLER_TAILS)}" for _ in range(count)
    )
    context = (
        f"{speaker}对{listener}说：“{quote}”"
        f"{filler}"
        f"这句话里的“我”指的是{BLANK}。"
    )
    return BindingItem(
        item_id=f"{tag}cr", family="coreference_recency_trap", context=context,
        answer=speaker, candidates=(speaker, listener, third),
    )


def _draw_quantifier(rng: random.Random, tag: str) -> BindingItem | None:
    """A universal premise does not license an existence claim.

    The answer is always 不能推出, so this family cannot be answered by reading
    the sentence; it can only be answered by reading the quantifier's scope and
    telling a quote from an endorsement.
    """
    groups = [prefix + suffix
              for prefix in _GROUP_PREFIX for suffix in _GROUP_SUFFIX]
    subject = rng.choice(groups)
    other = rng.choice([group for group in groups if group != subject])
    universal, existential = rng.choice(_PREDICATE_PAIRS)
    quoted = rng.choice(_QUOTED_CLAIMS)
    first, second = (subject, other) if rng.random() < 0.5 else (other, subject)
    context = (
        f"{first}的情况我们已经核对过。{second}的情况也已经核对过。"
        f"有人说“{quoted}”。{first}{universal}。"
        f"按照这句话，能不能说“{existential}”？答案：{BLANK}。"
    )
    return BindingItem(
        item_id=f"{tag}qb", family="quantifier_binding", context=context,
        answer="不能推出", candidates=_ANSWER_VERDICTS,
    )


_DRAWERS = {
    "state_update": _draw_state_update,
    "coreference_recency_trap": _draw_coreference,
    "quantifier_binding": _draw_quantifier,
}


# --------------------------------------------------------------- the supply


@dataclass
class SupplyReport:
    """What the filter cost, so the supply is auditable rather than trusted."""

    draws: int = 0
    emitted: int = 0
    attempts: int = 0
    rejected_repeat: int = 0
    rejected_shortcut: int = 0
    rejected_not_biased: int = 0
    rejected_head_collision: int = 0
    rejected_none: int = 0
    window_resets: int = 0
    per_family: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        emitted = max(1, self.emitted)
        return {
            "draws": self.draws,
            "emitted": self.emitted,
            "attempts": self.attempts,
            "attempts_per_emitted": round(self.attempts / emitted, 3),
            "rejected_repeat": self.rejected_repeat,
            "rejected_shortcut": self.rejected_shortcut,
            "rejected_not_biased": self.rejected_not_biased,
            "rejected_head_collision": self.rejected_head_collision,
            "rejected_none": self.rejected_none,
            "window_resets": self.window_resets,
            "per_family": dict(self.per_family),
            # The number that decides whether supply is really unbounded: the
            # share of emitted items that had been seen before.  It is not a
            # function of the pool size, it is what actually happened.
            "repeat_rate_of_emitted": round(
                self.rejected_repeat / emitted, 6),
        }


def _head_ids(candidate: str, encode: Callable[[str], Sequence[int]]) -> int:
    ids = encode(candidate)
    if not ids:
        raise ValueError(f"candidate {candidate!r} encoded to nothing")
    return int(ids[0])


def _rotate_answer(item: BindingItem, slot: int) -> BindingItem:
    """Move the gold to `slot`, keeping the distractors in their relative order."""
    width = len(item.candidates)
    target = slot % width
    others = [c for c in item.candidates if c != item.answer]
    rotated = others[:target] + [item.answer] + others[target:]
    return BindingItem(
        item_id=item.item_id, family=item.family, context=item.context,
        answer=item.answer, candidates=tuple(rotated),
    )


class BindingSupply:
    """Draws `rows` fresh items per call, never repeating inside the window.

    The seed is the caller's, so a course's whole item stream is a pure function
    of one integer and can be replayed exactly.  That matters more here than it
    sounds: with an unbounded supply the run's evidence is the *stream*, so the
    stream has to be reproducible or the run's own result cannot be re-examined.
    """

    def __init__(self, *, seed: int, encode: Callable[[str], Sequence[int]] | None = None,
                 seen_capacity: int = SEEN_CAPACITY, attempts_per_item: int = 400):
        self._rng = random.Random(int(seed))
        self._encode = encode
        self._seen: set[int] = set()
        self._seen_capacity = int(seen_capacity)
        self._attempts_per_item = int(attempts_per_item)
        self.report = SupplyReport()
        self._slots: Counter = Counter()

    def _already_seen(self, context: str) -> bool:
        if len(self._seen) >= self._seen_capacity:
            self._seen.clear()
            self.report.window_resets += 1
        digest = hashlib.blake2b(context.encode("utf-8"), digest_size=8).digest()
        if digest in self._seen:
            return True
        self._seen.add(digest)
        return False

    def _accepts(self, item: BindingItem) -> str | None:
        """Return None when the item may be emitted, else the reason it may not."""
        if self._encode is not None:
            heads = [_head_ids(candidate, self._encode)
                     for candidate in item.candidates]
            if len(set(heads)) != len(heads):
                return "head_collision"
        counts = item.local_counts()
        gold = counts[item.answer]
        if any(counts[c] > gold for c in item.candidates if c != item.answer):
            return None
        return "not_biased"

    def draw(self, rows: int) -> list[BindingItem]:
        """One batch, family mix as the frozen inventory, answer slots balanced."""
        if int(rows) <= 0:
            raise ValueError("rows must be positive")
        wanted = _allocate(int(rows))
        picked: list[BindingItem] = []
        for family in FAMILIES:
            for _ in range(wanted[family]):
                item = self._one(family)
                width = len(item.candidates)
                item = _rotate_answer(item, self._slots[width])
                self._slots[width] += 1
                picked.append(item)
                self.report.per_family[family] += 1
        return picked

    def _one(self, family: str) -> BindingItem:
        drawer = _DRAWERS[family]
        for attempt in range(self._attempts_per_item):
            self.report.attempts += 1
            item = drawer(self._rng, f"{self.report.attempts:09d}")
            if item is None:
                self.report.rejected_none += 1
                continue
            if self._already_seen(item.context):
                self.report.rejected_repeat += 1
                continue
            reason = self._accepts(item)
            if reason == "head_collision":
                self.report.rejected_head_collision += 1
                self._seen.discard(
                    hashlib.blake2b(item.context.encode("utf-8"),
                                    digest_size=8).digest())
                continue
            if reason is not None:
                self.report.rejected_shortcut += 1
                self._seen.discard(
                    hashlib.blake2b(item.context.encode("utf-8"),
                                    digest_size=8).digest())
                continue
            self.report.emitted += 1
            return item
        raise RuntimeError(
            f"the {family} supply could not fill one item in "
            f"{self._attempts_per_item} draws; the pools are too small or the "
            f"filter is rejecting everything: {self.report.as_dict()}"
        )

    def report_dict(self) -> dict:
        return self.report.as_dict()


def _allocate(rows: int) -> dict[str, int]:
    """Split `rows` across families in the frozen inventory's proportion."""
    total = sum(count for _, count in _MIX)
    wanted = {family: rows * count // total for family, count in _MIX}
    short = rows - sum(wanted.values())
    for family, _ in _MIX:                     # hand the remainder out in order
        if short <= 0:
            break
        wanted[family] += 1
        short -= 1
    return wanted


def draw_supply(rows: int, *, seed: int,
                encode: Callable[[str], Sequence[int]] | None = None) -> list[BindingItem]:
    """One-shot convenience for tests and holdout builders."""
    return BindingSupply(seed=seed, encode=encode).draw(rows)


__all__ = [
    "SEEN_CAPACITY",
    "BindingSupply",
    "SupplyReport",
    "draw_supply",
]
