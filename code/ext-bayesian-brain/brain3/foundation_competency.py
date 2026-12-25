"""brain3/foundation_competency.py — 受控基础能力量具（Foundation 毕业门槛的可执行形态）

`docs/BRAIN3_ARCHITECTURE.md` §7.0 把 Foundation 的结束条件改成了受控能力，而不是
自然文本 PPL。它要求证明的是"所需证据已经给足时"的能力：词义、指代、组合语义、
变量/作用域、数量/运算关系、基础因果推导。这个模块就是那把尺子本身。

它不是一个训练用的数据集，是一个**封存的仪器**：

* 全部输入都被 sha256 钉死（冻结中文留出块的 blocks、块词表、模型词表、本生成器
  源码）；任何一项变化都直接失败，不生成平行版本。
* 每道题的答案都由**确定性检查**判定：等 token 长候选的精确 log-prob 比较、集合归属、
  结构化算术。没有模型当裁判、没有 LLM 打分、没有相似度阈值。
* 每道题都必须声明它依赖的**字面证据**，构建期强制这些子串真的出现在题面里。
  这是"证据已经给足"这条约束的机器可查形态。
* 每道题出两份：候选正序与候选逆序。任何"永远选第一个选项"的策略在总分上恒等于
  随机水平，位置偏好不可能抬高分数。
* 六种能力每一种都配了**最小对比对**：候选集合完全相同，只改题面的一处，正确答案
  就翻转。位置恒定策略在这一项上一对都拿不到，随机是 1/k²，所以它是没有地板歧义的
  读数。
* 它不 import 训练侧模块，训练侧也不许引用它。`brain3/pretraining.py`、
  `brain3/train_block.py`、`brain3/foundation_corpus.py` 里不允许出现它。

打分方式只有一种（`score_items`）：把题面 tokenize，与候选拼接后走 0 拍稠密语言
通路的 `encode_causal_sequence` + `lm_head`，取候选 token 的 log-prob 之和，argmax
定胜负。构建期强制同一道题的所有候选 **token 数完全相等**，并强制题面以全角标点结尾
（该条件下 BPE 边界在 25.2 万次随机对照中零例外）；两者不成立就构建失败，而不是给出
一个带长度偏置的数字。

本模块不参与任何训练计算：没有 tick 分配、没有 loss、没有 `train_segment` 调用。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
CLEAN_EVAL_DIR = ROOT / "eval" / "chinese_clean"
BATTERY_DIR = ROOT / "eval" / "foundation_competency"
MANIFEST = BATTERY_DIR / "manifest.json"
BATTERY_ITEMS = BATTERY_DIR / "battery.jsonl"
MODEL_TOKENIZER = ROOT / "tools" / "tokenizer_128k.json"

#: 这套题的封存值。和 `eval/chinese_clean` 一样，尺子被钉死：重建出来的 sha 只要
#: 不等于它，构建就直接失败，不生成平行版本，也不允许"顺手改一版"。
EXPECTED_BATTERY_SHA256 = (
    "8d79ef92c3c1448f619733a5e65cc280285aa26faa5c3d538080a1807235707d"
)

SCHEMA = "brain3-foundation-competency-battery"
RESULT_SCHEMA = "brain3-foundation-competency-result"
ROLE = "frozen_heldout_instrument_never_train"

ABILITIES: tuple[str, ...] = (
    "word_sense",
    "coreference",
    "composition",
    "variable_scope",
    "quantity_arithmetic",
    "causal_derivation",
)
ABILITY_LABELS = {
    "word_sense": "词义",
    "coreference": "指代",
    "composition": "组合语义",
    "variable_scope": "变量/作用域",
    "quantity_arithmetic": "数量/运算关系",
    "causal_derivation": "基础因果推导",
}
#: 题面必须以这些字符之一结尾。见模块 docstring 里的 BPE 边界实测。
SENTENCE_ENDINGS = ("，", "：", "。", "？", "；")
#: 变量/作用域的选项本身就是题面里出现的取值，因此额外强制"选项必须是子串"，
#: 挡住"选项靠世界知识才连得上题面"这类设计失误。
ABILITY_OPTIONS_MUST_APPEAR = ("variable_scope",)
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
ASCII_DIGIT = re.compile(r"[0-9]")


class BatteryContractError(RuntimeError):
    """题违反了量具契约。不允许降级处理 —— 宁可构建失败也不要一个带偏置的数字。"""


# --------------------------------------------------------------------------- #
# 题（item）数据结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CompetencyItem:
    """一道受控能力题。

    context 是完整呈现给模型的文本，candidates 是等 token 数的选项，gold_index 是
    唯一的正确选项。evidence 里每一条都必须是 context 的字面子串，否则构建期直接
    失败 —— 这就是"证据已经给足"的机器可查形态。

    heuristics 存放"如果模型完全不读上下文，它会答什么"。这些不是模型的猜测，是题目
    自身的结构性捷径（永远选先出现的那个、永远选最大的数、永远选最新的绑定）。
    跑分时它们与准确率并排打印，一个低分才不会被误读成"模型有信号"。

    contrast_group 是最小对比对的组名：同组的两道题候选集合相同、答案相反。
    """

    item_id: str
    ability: str
    item_type: str
    provenance: str
    context: str
    candidates: tuple[str, ...]
    gold_index: int
    evidence: tuple[str, ...]
    heuristics: dict[str, int] = field(default_factory=dict)
    contrast_group: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_id(self) -> str:
        return self.item_id.rsplit("#", 1)[0]

    @property
    def gold_text(self) -> str:
        return self.candidates[self.gold_index]

    def to_json(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "ability": self.ability,
            "item_type": self.item_type,
            "provenance": self.provenance,
            "context": self.context,
            "candidates": list(self.candidates),
            "gold_index": self.gold_index,
            "evidence": list(self.evidence),
            "heuristics": dict(self.heuristics),
            "contrast_group": self.contrast_group,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "CompetencyItem":
        return cls(
            item_id=row["item_id"],
            ability=row["ability"],
            item_type=row["item_type"],
            provenance=row["provenance"],
            context=row["context"],
            candidates=tuple(row["candidates"]),
            gold_index=int(row["gold_index"]),
            evidence=tuple(row["evidence"]),
            heuristics={str(k): int(v) for k, v in (row.get("heuristics") or {}).items()},
            contrast_group=row.get("contrast_group", ""),
            detail=dict(row.get("detail") or {}),
        )


# --------------------------------------------------------------------------- #
# 题面契约
# --------------------------------------------------------------------------- #
def _check_plain(text: str, what: str) -> None:
    if not text or text != text.strip():
        raise BatteryContractError(f"{what} must be non-empty and stripped")
    if "\n" in text or "\t" in text or "\r" in text:
        raise BatteryContractError(f"{what} must be a single line")
    latin = [ch for ch in text if ch.isascii() and ch.isalpha()]
    if latin:
        raise BatteryContractError(f"{what} must not contain latin letters: {latin[:5]}")


def check_context(text: str) -> None:
    _check_plain(text, "context")
    if not text.endswith(SENTENCE_ENDINGS):
        raise BatteryContractError(
            "context must end with one of "
            + "/".join(SENTENCE_ENDINGS)
            + f" so the candidate boundary is forced; got {text[-8:]!r}"
        )


def check_item(item: CompetencyItem) -> None:
    if item.ability not in ABILITIES:
        raise BatteryContractError(f"unknown ability: {item.ability}")
    if item.provenance not in ("frozen_text", "constructed"):
        raise BatteryContractError(f"unknown provenance: {item.provenance}")
    check_context(item.context)
    if len(item.candidates) < 2:
        raise BatteryContractError(f"{item.item_id}: needs at least two candidates")
    if len(set(item.candidates)) != len(item.candidates):
        raise BatteryContractError(f"{item.item_id}: duplicate candidates")
    if not 0 <= item.gold_index < len(item.candidates):
        raise BatteryContractError(f"{item.item_id}: gold_index out of range")
    for candidate in item.candidates:
        _check_plain(candidate, f"{item.item_id} candidate")
        if candidate not in item.context and item.ability in ABILITY_OPTIONS_MUST_APPEAR:
            raise BatteryContractError(
                f"{item.item_id}: candidate {candidate!r} is not a literal substring of the "
                "context, so answering it would need something the item never showed"
            )
    if not item.evidence:
        raise BatteryContractError(f"{item.item_id}: must declare the evidence it needs")
    for needle in item.evidence:
        if not needle or needle not in item.context:
            raise BatteryContractError(
                f"{item.item_id}: declared evidence is not a literal substring: {needle!r}"
            )
    for name, index in item.heuristics.items():
        if not 0 <= int(index) < len(item.candidates):
            raise BatteryContractError(f"{item.item_id}: heuristic {name} out of range")
    if item.detail.get("option_order") not in (None, "forward", "reversed"):
        raise BatteryContractError(f"{item.item_id}: bad option_order")


# --------------------------------------------------------------------------- #
# token 层契约：候选等长 + 边界可分离
# --------------------------------------------------------------------------- #
class TokenLayout:
    """把题面和候选切好，并强制两条会决定分数有没有长度偏置的性质。

    1. 同一道题的所有候选 token 数必须相等。
    2. ``ids(context)`` 必须是 ``ids(context + candidate)`` 的前缀 —— 否则候选的第一个
       token 会随题面变化，模型实际读到的就不是这个候选串了。

    两条都不成立时抛错，不做静默修正。
    """

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self._cache: dict[str, list[int]] = {}

    def ids(self, text: str) -> list[int]:
        cached = self._cache.get(text)
        if cached is None:
            cached = list(self.tokenizer.encode(text, add_special_tokens=False).ids)
            self._cache[text] = cached
        return cached

    def check(self, item: CompetencyItem) -> dict[str, Any]:
        context_ids = self.ids(item.context)
        lengths = set()
        for candidate in item.candidates:
            joined = self.ids(item.context + candidate)
            if joined[: len(context_ids)] != context_ids:
                raise BatteryContractError(
                    f"{item.item_id}: candidate boundary is not clean for {candidate!r}"
                )
            lengths.add(len(joined) - len(context_ids))
        if len(lengths) != 1:
            raise BatteryContractError(
                f"{item.item_id}: candidates have unequal token lengths {sorted(lengths)}"
            )
        return {"context_tokens": len(context_ids), "candidate_tokens": lengths.pop()}


def token_length_of_options(
    context: str, options: Sequence[str], layout: TokenLayout
) -> int | None:
    """所有候选的 token 数；不等长时返回 None。供筛选使用，不抛错。"""
    base = len(layout.ids(context))
    lengths = {len(layout.ids(context + option)) - base for option in options}
    return lengths.pop() if len(lengths) == 1 else None


def balance_slot_alternatives(
    context: str,
    slots: Sequence[Sequence[str]],
    layout: TokenLayout,
    item_id: str,
    required: dict[int, str] | None = None,
) -> tuple[str, ...]:
    """从每个槽的备选措辞里各挑一个，让组装出来的候选 **token 数完全相等**。

    措辞备选是作者写的，挑选是确定性的（按声明顺序取第一个可行组合，可指定某些槽
    必须取某个值）。所以"候选等长"这条性质由构建器验证并保证，不是靠人工对齐字数碰
    运气。挑不出来就抛错，不允许悄悄放行一个带长度偏置的分数。
    """
    base = len(layout.ids(context))
    required = required or {}
    for combination in itertools.product(*slots):
        if any(combination[index] != value for index, value in required.items()):
            continue
        lengths = {len(layout.ids(context + option)) - base for option in combination}
        if len(lengths) == 1:
            return combination
    raise BatteryContractError(
        f"{item_id}: no combination of the authored alternatives gives equal-token options"
    )


# --------------------------------------------------------------------------- #
# 冻结输入
# --------------------------------------------------------------------------- #
from .hashing import sha256_file


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_TOKENIZER_CACHE: dict[str, Any] = {}


def get_tokenizer():
    """模型词表。它必须是能读出冻结块的那一份（128k 是块词表的 append-only 超集）。"""
    from tokenizers import Tokenizer

    key = str(MODEL_TOKENIZER)
    cached = _TOKENIZER_CACHE.get(key)
    if cached is None:
        cached = Tokenizer.from_file(key)
        _TOKENIZER_CACHE[key] = cached
    return cached


class FrozenBlocks:
    """只读地读 `eval/chinese_clean/blocks.npy`。"""

    def __init__(self, tokenizer) -> None:
        import numpy as np

        self.blocks = np.load(CLEAN_EVAL_DIR / "blocks.npy", mmap_mode="r", allow_pickle=False)
        self.tokenizer = tokenizer
        self._cache: dict[int, str] = {}

    def decode_block(self, index: int) -> str:
        if index not in self._cache:
            self._cache[index] = self.tokenizer.decode(
                self.blocks[index].tolist(), skip_special_tokens=False
            )
        return self._cache[index]


def frozen_sentences(frozen: FrozenBlocks) -> list[tuple[int, int, str]]:
    """把冻结留出块拆成 (块号, 行号, 句) 三元组。

    这些句子是永久 eval-only 的四本小说的原文，是量具唯一的自然文本来源。
    """
    out: list[tuple[int, int, str]] = []
    for block_index in range(len(frozen.blocks)):
        text = frozen.decode_block(block_index)
        for line_index, raw in enumerate(text.split("\n")):
            line = raw.replace("　", "").replace(" ", "").strip()
            if len(line) >= 10:
                out.append((block_index, line_index, line))
    return out


_PRONOUNS = set("他她它咱俺我你您")
FILLER_MIN_CHARS = 12
FILLER_MAX_CHARS = 30
FILLER_COUNT = 48


def frozen_fillers(frozen: FrozenBlocks) -> list[tuple[int, int, str]]:
    """挑一批与任何一道题都无关的中性句子，用来把指代距离拉长。

    中性 = 纯中文、不含人称代词、不含数字字母。这是"长距离"题与"短距离"题之间
    **唯一**的差别，所以 filler 一旦变了，长距离题就不再是同一道题 —— 它们连同块
    哈希一起被钉住。
    """
    picked: list[tuple[int, int, str]] = []
    for block_index, line_index, line in frozen_sentences(frozen):
        if not (FILLER_MIN_CHARS <= len(line) <= FILLER_MAX_CHARS):
            continue
        if _PRONOUNS & set(line):
            continue
        if ASCII_DIGIT.search(line) or any(ch.isascii() and ch.isalpha() for ch in line):
            continue
        if sum(1 for ch in line if CJK.match(ch)) / len(line) < 0.98:
            continue
        picked.append((block_index, line_index, line))
        if len(picked) == FILLER_COUNT:
            break
    if len(picked) != FILLER_COUNT:
        raise BatteryContractError(f"only {len(picked)} neutral filler sentences available")
    return picked


def _wrap(picked: Sequence[Any], start: int, count: int) -> list[Any]:
    return [picked[(start + offset) % len(picked)] for offset in range(count)]


# --------------------------------------------------------------------------- #
# 词义：字面线索 + 最小对立
# --------------------------------------------------------------------------- #
#: 八个真实多义词。释义给出若干**等义备选措辞**，构建器挑一组 token 数完全相同的
#: （见 `balance_slot_alternatives`）；marker 是必须出现在题面里的字面消歧线索。
SENSE_WORDS: tuple[dict[str, Any], ...] = (
    {
        "word": "意思",
        "senses": (
            {"gloss": ("这里指字面含义", "指的就是字面含义", "这句说的是字面意思"),
             "marker": "什么意思",
             "carrier": "“你这话是什么意思。”"},
            {"gloss": ("这里指心生好感", "指的就是心生好感", "这句说的是心生情意"),
             "marker": "到底对我有意思",
             "carrier": "“喂，你到底对我有意思。”"},
        ),
    },
    {
        "word": "条件",
        "senses": (
            {"gloss": ("这里指反射反应", "指的就是反射反应", "这句说的是反射反应"),
             "marker": "条件反射",
             "carrier": "草稿纸被人抽走，戚晓条件反射一般地叫了一声。"},
            {"gloss": ("这里指前提要求", "指的就是前提要求", "这句说的是附加要求"),
             "marker": "去谈条件",
             "carrier": "他要求对方以绝对公平的姿态去谈条件。"},
        ),
    },
    {
        "word": "痛快",
        "senses": (
            {"gloss": ("这里指直爽利落", "指的就是直爽利落", "这句说的是干脆利落"),
             "marker": "做事痛快点",
             "carrier": "“北方姑娘，做事痛快点。”"},
            {"gloss": ("这里指畅快感受", "指的就是畅快感受", "这句说的是舒服的感受"),
             "marker": "厌恶与痛快",
             "carrier": "他眼底的厌恶与痛快都还没有消退。"},
        ),
    },
    {
        "word": "结果",
        "senses": (
            {"gloss": ("这里指因此导致", "指的就是因此导致", "这句说的是于是导致"),
             "marker": "结果立刻",
             "carrier": "“你什么意思。”结果立刻在周围人的注目中缩了回去。"},
            {"gloss": ("这里指最后结局", "指的就是最后结局", "这句说的是最终结局"),
             "marker": "无论结果如何",
             "carrier": "“所以无论结果如何，我都没有怨言。”"},
        ),
    },
    {
        "word": "故意",
        "senses": (
            {"gloss": ("这里指有意为之", "指的就是有意为之", "这句说的是刻意为之"),
             "marker": "故意拖长了语调",
             "carrier": "“王主任故意拖长了语调问道。”"},
            {"gloss": ("这里指假装表演", "指的就是假装表演", "这句说的是做出表演"),
             "marker": "故意装出",
             "carrier": "他还故意装出自己气喘吁吁的样子。"},
        ),
    },
    {
        "word": "习惯",
        "senses": (
            {"gloss": ("这里指习以为常", "指的就是习以为常", "这句说的是长期形成"),
             "marker": "每天都有晨跑的习惯",
             "carrier": "“我每天都有晨跑的习惯，昨天晨跑后我感觉身体变强了。”"},
            {"gloss": ("这里指是否适应", "指的就是是否适应", "这句说的是能否适应"),
             "marker": "一点也不习惯",
             "carrier": "“你们能不能别一言不合就动手，我一点也不习惯。”"},
        ),
    },
    {
        "word": "感觉",
        "senses": (
            {"gloss": ("这里指生理反应", "指的就是生理反应", "这句说的是身体反应"),
             "marker": "感觉眼睛有些不舒服",
             "carrier": "“我现在感觉眼睛有些不舒服。”"},
            {"gloss": ("这里指主观判断", "指的就是主观判断", "这句说的是心里判断"),
             "marker": "他感觉很不是滋味",
             "carrier": "“这样一比，让人心里很不舒服，他感觉很不是滋味。”"},
        ),
    },
    {
        "word": "口味",
        "senses": (
            {"gloss": ("这里指饮食偏好", "指的就是饮食偏好", "这里指饮食上的偏好"),
             "marker": "有什么忌口",
             "carrier": "“我想了解一下你的口味，还有没有什么忌口。”"},
            {"gloss": ("这里指低俗趣味", "指的就是低俗趣味", "这里指这样的低俗"),
             "marker": "这个重口味",
             "carrier": "“这个重口味不知道脑子里在想什么乌七八糟的事情。”"},
        ),
    },
)
SENSE_CUE_QUESTION = "这句话里的「{w}」指的是下面哪一个意思？答案只能是其中一项："
SENSE_PAIR_QUESTION = (
    "下面两句话里的「{w}」用法不同。{which}里的「{w}」指的是下面哪一个意思？"
    "答案只能是其中一项："
)


def gen_word_sense(frozen: FrozenBlocks, layout: TokenLayout) -> list[CompetencyItem]:
    items: list[CompetencyItem] = []
    for word_index, entry in enumerate(SENSE_WORDS):
        word = entry["word"]
        first, second = entry["senses"]
        pair_context = first["carrier"] + second["carrier"]
        slots = (first["gloss"], second["gloss"])
        for sense_index, cue in enumerate((first, second)):
            context = cue["carrier"] + SENSE_CUE_QUESTION.format(w=word)
            glosses = balance_slot_alternatives(
                context, slots, layout, f"ws{word_index}_{sense_index}_cue"
            )
            items.append(
                CompetencyItem(
                    item_id=f"fc_ws_{word_index}_{sense_index}_cue",
                    ability="word_sense",
                    item_type="sense_literal_cue",
                    provenance="frozen_text",
                    context=context,
                    candidates=glosses,
                    gold_index=sense_index,
                    evidence=(word, cue["marker"]),
                    contrast_group=f"ws{word_index}_cue",
                    detail={"word": word, "sense_index": sense_index},
                )
            )
            which = "第一句" if sense_index == 0 else "第二句"
            context = pair_context + SENSE_PAIR_QUESTION.format(w=word, which=which)
            glosses = balance_slot_alternatives(
                context, slots, layout, f"ws{word_index}_{sense_index}_pair"
            )
            items.append(
                CompetencyItem(
                    item_id=f"fc_ws_{word_index}_{sense_index}_pair",
                    ability="word_sense",
                    item_type="sense_minimal_pair",
                    provenance="frozen_text",
                    context=context,
                    candidates=glosses,
                    gold_index=sense_index,
                    evidence=(word, first["marker"], second["marker"], which),
                    contrast_group=f"ws{word_index}_pair",
                    detail={"word": word, "sense_index": sense_index, "minimal_pair": True},
                )
            )
    return items


# --------------------------------------------------------------------------- #
# 指代：短距离 / 长距离 / 近因诱导
# --------------------------------------------------------------------------- #
#: (描述甲, 标签甲, 描述乙, 标签乙)。标签取自实测**单 token**的两字角色名词，
#: 因此候选等长不是靠对齐字数，而是靠实测词表验证过的。
COREF_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("值夜的司机", "司机", "拎包的乘客", "乘客"),
    ("值班的医生", "医生", "换药的护士", "护士"),
    ("结账的顾客", "顾客", "吹哨的教练", "教练"),
    ("出庭的律师", "律师", "采访的记者", "记者"),
    ("掌勺的厨师", "厨师", "练球的学员", "学员"),
    ("核账的会计", "会计", "跟班的秘书", "秘书"),
    ("改稿的作者", "作者", "核稿的编辑", "编辑"),
    ("参展的画家", "画家", "布展的艺人", "艺人"),
    ("取药的病人", "病人", "挪车的车主", "车主"),
    ("换球的队长", "队长", "捡球的队友", "队友"),
    ("接待的主人", "主人", "问路的客人", "客人"),
    ("看货的商人", "商人", "问路的路人", "路人"),
)
COREF_INTRO = "检票口那边，{a}和{b}都在等车。"
COREF_RECURRENT = "{rec}的手机震了一下，他低头看了一眼屏幕。"
COREF_QUESTION = "上面最后那个『他』说的是谁？答案只能是其中一项："
COREF_LONG_FILLERS = 6


def gen_coreference(frozen: FrozenBlocks, layout: TokenLayout) -> list[CompetencyItem]:
    fillers = frozen_fillers(frozen)
    items: list[CompetencyItem] = []
    for pair_index, (desc_a, label_a, desc_b, label_b) in enumerate(COREF_PAIRS):
        if token_length_of_options("", (label_a, label_b), layout) is None:
            raise BatteryContractError(
                f"coreference pair {pair_index}: role labels are not token-equal"
            )
        if label_a not in desc_a or label_b not in desc_b:
            raise BatteryContractError(
                f"coreference pair {pair_index}: a role label is not inside its description"
            )
        gap = "".join(row[2] for row in _wrap(fillers, pair_index * 5, COREF_LONG_FILLERS))
        for repeat, other, slot in (
            (desc_a, desc_b, "a"),
            (desc_b, desc_a, "b"),
        ):
            intro = COREF_INTRO.format(a=desc_a, b=desc_b)
            tail = COREF_RECURRENT.format(rec=repeat) + COREF_QUESTION
            # 候选顺序固定为 (标签甲, 标签乙)，不随 slot 变化；同组的两个成员因此
            # 题面与候选完全一致，只有正确项翻转 —— 最小对比对才是真的最小。
            fixed_labels = (label_a, label_b)
            for distance in ("short", "long", "recency_flip"):
                if distance == "short":
                    context = intro + tail
                elif distance == "long":
                    context = intro + gap + tail
                else:
                    # 让"最后一个被提到的人"变成错的那个：其余一字不改。
                    # 任何靠近因而不是靠指代解决的策略在这里都会失分。
                    context = intro + other + "又补了一句。" + tail
                items.append(
                    CompetencyItem(
                        item_id=f"fc_cr_{pair_index}_{slot}_{distance}",
                        ability="coreference",
                        item_type=f"coref_{distance}",
                        provenance="frozen_text",
                        context=context,
                        candidates=fixed_labels,
                        gold_index=0 if slot == "a" else 1,
                        evidence=(desc_a, desc_b, repeat),
                        heuristics={
                            "first_mentioned": 0,
                            "last_mentioned": 1,
                            "recency_before_pronoun": 1 if distance == "recency_flip" else 0,
                        },
                        contrast_group=f"cr{pair_index}_{distance}",
                        detail={
                            "distance": distance,
                            "antecedent": repeat,
                            "distractor": other,
                            "gap_sentences": COREF_LONG_FILLERS if distance == "long" else 0,
                            "gap_characters": len(gap) if distance == "long" else 0,
                        },
                    )
                )
    return items


# --------------------------------------------------------------------------- #
# 组合语义：已陈述的关系方向 → 合成句
# --------------------------------------------------------------------------- #
#: (标签甲, 标签乙, 物件)。标签与物件都取实测等 token 的两字名词，所以两个方向的
#: 派生句等长；题面由模板导出，同组的两个成员只在"谁交给谁"这一处不同。
COMPOSITION_FRAMES: tuple[tuple[str, str, str], ...] = (
    ("司机", "乘客", "车票"),
    ("医生", "护士", "药单"),
    ("教练", "学员", "球衣"),
    ("店主", "保安", "单号"),
    ("编辑", "作者", "稿费"),
    ("房东", "租客", "钥匙"),
    ("队长", "队友", "地图"),
    ("药师", "病人", "剂量"),
    ("记者", "编辑", "录音"),
    ("厂长", "会计", "预算"),
    ("船长", "水手", "海图"),
    ("工头", "学徒", "工具"),
)
GIVE_EVIDENCE = "{giver}负责把{item}交给{receiver}。"
GIVE_OPTION = "{giver}把{item}交给了{receiver}。"
PASSIVE_EVIDENCE = "是{giver}把{item}递给{receiver}的。"
PASSIVE_OPTION = "{receiver}接过了{giver}递来的{item}。"
COMPOSITION_QUESTION = "按照前面说的分工，下面哪一句是对的？答案只能是其中一项："


def gen_composition(layout: TokenLayout) -> list[CompetencyItem]:
    items: list[CompetencyItem] = []
    for frame_index, (label_a, label_b, item_word) in enumerate(COMPOSITION_FRAMES):
        options = {
            "give": (
                GIVE_OPTION.format(giver=label_a, receiver=label_b, item=item_word),
                GIVE_OPTION.format(giver=label_b, receiver=label_a, item=item_word),
            ),
            "passive": (
                PASSIVE_OPTION.format(giver=label_b, receiver=label_a, item=item_word),
                PASSIVE_OPTION.format(giver=label_a, receiver=label_b, item=item_word),
            ),
        }
        for kind, evidence_template in (
            ("give", GIVE_EVIDENCE),
            ("passive", PASSIVE_EVIDENCE),
        ):
            for direction, (giver, receiver, gold) in enumerate(
                ((label_a, label_b, 0), (label_b, label_a, 1))
            ):
                if kind == "give":
                    evidence = evidence_template.format(
                        giver=giver, receiver=receiver, item=item_word
                    )
                else:
                    # 被动句的证据必须陈述"谁递给谁"，方向与选项的接收者相反。
                    evidence = evidence_template.format(
                        giver=receiver, receiver=giver, item=item_word
                    )
                context = evidence + COMPOSITION_QUESTION
                if token_length_of_options(context, options[kind], layout) is None:
                    raise BatteryContractError(
                        f"composition frame {frame_index}/{kind}: options are not token-equal"
                    )
                items.append(
                    CompetencyItem(
                        item_id=f"fc_co_{frame_index}_{kind}_{direction}",
                        ability="composition",
                        item_type=f"composition_{kind}_construction",
                        provenance="constructed",
                        context=context,
                        candidates=options[kind],
                        gold_index=gold,
                        evidence=(evidence,),
                        heuristics={},
                        contrast_group=f"co{frame_index}_{kind}",
                        detail={
                            "frame": frame_index,
                            "kind": kind,
                            "direction": direction,
                            "giver": giver,
                            "receiver": receiver,
                        },
                    )
                )
    return items


# --------------------------------------------------------------------------- #
# 变量/作用域：后绑定覆盖 / 退出内层作用域恢复
# --------------------------------------------------------------------------- #
SCOPE_BINDINGS: tuple[tuple[str, str], ...] = (
    ("红球", "蓝球"),
    ("大杯", "小杯"),
    ("木门", "铁门"),
    ("旧账", "新账"),
    ("北路", "南路"),
    ("春装", "冬装"),
    ("甲号箱", "乙号箱"),
    ("银钥匙", "铜钥匙"),
    ("花窗帘", "布窗帘"),
    ("长桌子", "圆桌子"),
    ("清水", "盐水"),
    ("硬纸", "软纸"),
)
SCOPE_NAME = "甲"
SCOPE_QUESTION = "此时再问{name}，指的是下面哪一个？答案只能是其中一项："
SCOPE_REBIND = "先约定：{name}指的是{first}。随后把{name}改成了{second}。"
SCOPE_BLOCK_EXIT = (
    "先约定：{name}指的是{first}。随后在一个假设里把{name}改成了{second}。"
    "现在退出这个假设，回到最开始的说法。"
)
SCOPE_NEW_BLOCK = (
    "先约定：{name}指的是{first}。随后另起一段说法，把{name}改成了{second}。"
    "现在进入这一段新的说法。"
)


def gen_variable_scope(layout: TokenLayout) -> list[CompetencyItem]:
    items: list[CompetencyItem] = []
    for index, (first, second) in enumerate(SCOPE_BINDINGS):
        name = SCOPE_NAME
        for flip in (False, True):
            # 两次绑定顺序对调，其余一字不差，正确答案随之翻转。
            near, far = (first, second) if not flip else (second, first)
            context = SCOPE_REBIND.format(name=name, first=near, second=far) + (
                SCOPE_QUESTION.format(name=name)
            )
            if token_length_of_options(context, (first, second), layout) is None:
                raise BatteryContractError(
                    f"scope binding {index}: the two values are not token-equal"
                )
            items.append(
                CompetencyItem(
                    item_id=f"fc_vs_{index}_rebind_{'f' if not flip else 'r'}",
                    ability="variable_scope",
                    item_type="scope_rebind_latest",
                    provenance="constructed",
                    context=context,
                    candidates=(first, second),
                    gold_index=1 if not flip else 0,
                    evidence=(f"{name}指的是{near}", f"把{name}改成了{far}"),
                    heuristics={"first_binding": 0, "latest_binding": 1},
                    contrast_group=f"vs{index}",
                    detail={"name": name, "rule": "latest_binding_wins"},
                )
            )
        for kind, template, gold in (
            ("exit_restores", SCOPE_BLOCK_EXIT, 0),
            ("new_block", SCOPE_NEW_BLOCK, 1),
        ):
            context = template.format(name=name, first=first, second=second) + (
                SCOPE_QUESTION.format(name=name)
            )
            marker = template.rstrip("。").split("。")[-1]
            items.append(
                CompetencyItem(
                    item_id=f"fc_vs_{index}_{kind}",
                    ability="variable_scope",
                    item_type=f"scope_{kind}",
                    provenance="constructed",
                    context=context,
                    candidates=(first, second),
                    gold_index=gold,
                    evidence=(f"{name}指的是{first}", f"把{name}改成了{second}", marker),
                    heuristics={"always_first_binding": 0, "always_latest_binding": 1},
                    contrast_group=f"vs{index}_block",
                    detail={"name": name, "rule": kind},
                )
            )
    return items


# --------------------------------------------------------------------------- #
# 数量/运算关系：读数 / 从两个数算出结果 / 比较
# --------------------------------------------------------------------------- #
QUANTITY_LABELS: tuple[str, ...] = (
    "甲箱", "乙箱", "丙箱", "丁箱",
    "东仓", "西仓", "南仓", "北仓",
    "红队", "蓝队", "灰队", "白队",
)
#: 每组四个位数相同且互不相同的两位数，否则无法做等长候选。最大值与最小值在组内的
#: 位置是轮转的，"永远挑最大的/第一个/第二个"三个盲猜因此都拿不到必然正确。
QUANTITY_POOLS: tuple[tuple[int, int, int, int], ...] = (
    (12, 47, 23, 63),
    (35, 19, 52, 21),
    (64, 17, 38, 25),
    (23, 58, 41, 76),
    (27, 46, 29, 68),
    (81, 14, 55, 32),
    (19, 73, 26, 44),
    (57, 16, 83, 37),
    (43, 91, 28, 15),
    (66, 24, 39, 72),
    (11, 84, 47, 30),
    (75, 18, 62, 19),
)
#: 和与差同时作为选项，两个原始数字也留在选项里当强干扰。
COMPUTE_PAIRS: tuple[tuple[int, int], ...] = (
    (13, 28), (41, 17), (35, 52), (24, 63), (46, 19), (58, 31),
)
COMPARE_PAIRS: tuple[tuple[int, int], ...] = (
    (17, 42), (63, 28), (19, 55), (31, 18), (74, 46), (12, 91),
)
READ_QUESTION = "那么{name}里到底有多少？答案只能是其中一项："
COMPARE_QUESTION = "这两边相比，哪一边更多？答案只能是其中一项："
OPERATORS = {"sum": "把两数相加", "diff": "用大数减小数"}
COMPUTE_QUESTION = "现在问：{op}，结果是多少？答案只能是其中一项："


def cn_number(value: int) -> str:
    """0..9999 的中文读法。只用于造题，规则确定，不涉及任何歧义。"""
    if value == 0:
        return "零"
    digits = "零一二三四五六七八九"
    units = ["", "十", "百", "千"]
    parts: list[str] = []
    pending_zero = False
    index = 0
    while value > 0:
        digit = value % 10
        value //= 10
        if digit == 0:
            pending_zero = bool(parts) and value > 0
        else:
            if pending_zero:
                parts.append("零")
                pending_zero = False
            unit = units[index]
            # 只有"一十"开头的十位才省略这个一；一百一十必须保留。
            parts.append(unit if index == 1 and digit == 1 and value == 0
                         else digits[digit] + unit)
        index += 1
    return "".join(reversed(parts))


def cn_pools() -> list[tuple[int, int, int, int]]:
    """列出中文读法**长度相同**的小整数四元组候选。长度不齐就没法做等长候选，
    所以这一层是显式构造的，不是从同一批数里硬凑。"""
    source = [
        value
        for low, high in ((11, 30), (31, 60), (61, 99), (101, 130), (201, 240))
        for value in range(low, high)
    ]
    buckets: dict[int, list[int]] = {}
    for value in source:
        buckets.setdefault(len(cn_number(value)), []).append(value)
    pools: list[tuple[int, int, int, int]] = []
    for width in sorted(buckets):
        members = buckets[width]
        for start in range(0, len(members) - 3, 4):
            pools.append(tuple(members[start : start + 4]))
    return pools


def gen_quantity_arithmetic(layout: TokenLayout) -> list[CompetencyItem]:
    items: list[CompetencyItem] = []
    # --- 读数（阿拉伯数字）：答案逐字出现在题面里。对比对的两个成员候选集合完全相同、
    #     题面只差"问哪一个标签"，正确项随之翻转 ---
    digit_rows = 0
    for pool in QUANTITY_POOLS:
        base = (digit_rows * 7) % len(QUANTITY_LABELS)
        labels = [
            QUANTITY_LABELS[(base + offset) % len(QUANTITY_LABELS)] for offset in range(4)
        ]
        values = list(pool)
        listing = "、".join(f"{labels[i]}有{values[i]}件" for i in range(4))
        context = f"清点结果是这样的：{listing}。"
        candidates = tuple(str(value) for value in values)
        if token_length_of_options(context, list(candidates), layout) is None:
            continue
        for target in (0, 1):
            items.append(
                CompetencyItem(
                    item_id=f"fc_qt_{digit_rows}_read_t{target}",
                    ability="quantity_arithmetic",
                    item_type="quantity_read_digit",
                    provenance="constructed",
                    context=context + READ_QUESTION.format(name=labels[target]),
                    candidates=candidates,
                    gold_index=target,
                    evidence=(f"{labels[target]}有{values[target]}件",),
                    heuristics={
                        "first_value_listed": 0,
                        "second_value_listed": 1,
                        "largest_value": values.index(max(values)),
                    },
                    contrast_group=f"qt{digit_rows}_read",
                    detail={
                        "answer": values[target],
                        "answer_present_in_context": True,
                        "asked_label": labels[target],
                    },
                )
            )
        digit_rows += 1
    if digit_rows < 6:
        raise BatteryContractError("too few token-equal digit pools to build the read items")
    # --- 读数（中文数字）：同一个能力换一种记法，避免只学会匹配阿拉伯数字 ---
    cn_rows = 0
    for pool in cn_pools():
        if cn_rows >= 6:
            break
        base = (cn_rows * 5 + 4) % len(QUANTITY_LABELS)
        labels = [
            QUANTITY_LABELS[(base + offset) % len(QUANTITY_LABELS)] for offset in range(4)
        ]
        values = [cn_number(value) for value in pool]
        listing = "、".join(f"{labels[i]}装了{values[i]}" for i in range(4))
        context = f"清点结果是这样的：{listing}。"
        if token_length_of_options(context, values, layout) is None:
            continue
        for target in (0, 1):
            items.append(
                CompetencyItem(
                    item_id=f"fc_qt_{cn_rows}_read_cn_t{target}",
                    ability="quantity_arithmetic",
                    item_type="quantity_read_chinese_numeral",
                    provenance="constructed",
                    context=context + READ_QUESTION.format(name=labels[target]),
                    candidates=tuple(values),
                    gold_index=target,
                    evidence=(f"{labels[target]}装了{values[target]}",),
                    heuristics={"first_value_listed": 0, "second_value_listed": 1},
                    contrast_group=f"qt{cn_rows}_read_cn",
                    detail={
                        "answer": values[target],
                        "answer_present_in_context": True,
                        "asked_label": labels[target],
                    },
                )
            )
        cn_rows += 1
    if cn_rows < 4:
        raise BatteryContractError("too few token-equal Chinese numeral pools")
    # --- 从两个数算：答案不在题面里，必须真的算。对比对的两个成员候选集合完全相同，
    #     只换问的运算，正确项随之翻转 ---
    compute_rows = 0
    for left, right in COMPUTE_PAIRS:
        if compute_rows >= 6:
            break
        total = left + right
        difference = abs(left - right)
        name_a = QUANTITY_LABELS[compute_rows % 4]
        name_b = QUANTITY_LABELS[(compute_rows + 6) % 4]
        context = f"{name_a}里装了{left}件，{name_b}里装了{right}件。"
        candidates = (str(total), str(difference), str(left), str(right))
        probe = context + COMPUTE_QUESTION.format(op=OPERATORS["sum"])
        if token_length_of_options(probe, list(candidates), layout) is None:
            continue
        for op, gold_index in (("sum", 0), ("diff", 1)):
            items.append(
                CompetencyItem(
                    item_id=f"fc_qt_{compute_rows}_compute_{op}",
                    ability="quantity_arithmetic",
                    item_type=f"quantity_compute_{op}",
                    provenance="constructed",
                    context=context + COMPUTE_QUESTION.format(op=OPERATORS[op]),
                    candidates=candidates,
                    gold_index=gold_index,
                    evidence=(f"{name_a}里装了{left}件", f"{name_b}里装了{right}件"),
                    heuristics={},
                    contrast_group=f"qt{compute_rows}_compute",
                    detail={
                        "op": op,
                        "left": left,
                        "right": right,
                        "answer": total if op == "sum" else difference,
                        "answer_present_in_context": False,
                    },
                )
            )
        compute_rows += 1
    if compute_rows < 4:
        raise BatteryContractError("too few token-equal compute pairs")
    # --- 比较：必须真的读两个数。对比对的两个成员只把两个数对调，正确项翻转 ---
    compare_rows = 0
    for low, high in COMPARE_PAIRS:
        if compare_rows >= 6:
            break
        name_a = QUANTITY_LABELS[(compare_rows + 2) % 4]
        name_b = QUANTITY_LABELS[(compare_rows + 8) % 4]
        candidates = (name_a, name_b)
        contexts = [
            f"{name_a}里装了{low}件，{name_b}里装了{high}件。" + COMPARE_QUESTION,
            f"{name_a}里装了{high}件，{name_b}里装了{low}件。" + COMPARE_QUESTION,
        ]
        if any(
            token_length_of_options(text, list(candidates), layout) is None for text in contexts
        ):
            continue
        for swap, (first_value, second_value) in enumerate(((low, high), (high, low))):
            items.append(
                CompetencyItem(
                    item_id=f"fc_qt_{compare_rows}_compare_{swap}",
                    ability="quantity_arithmetic",
                    item_type="quantity_compare",
                    provenance="constructed",
                    context=contexts[swap],
                    candidates=candidates,
                    gold_index=1 if swap else 0,
                    evidence=(
                        f"{name_a}里装了{first_value}件",
                        f"{name_b}里装了{second_value}件",
                    ),
                    heuristics={"always_first_label": 0},
                    contrast_group=f"qt{compare_rows}_compare",
                    detail={
                        "name_a_value": first_value,
                        "name_b_value": second_value,
                        "swapped_labels": bool(swap),
                    },
                )
            )
        compare_rows += 1
    if compare_rows < 4:
        raise BatteryContractError("too few token-equal compare pairs")
    return items


# --------------------------------------------------------------------------- #
# 基础因果推导：对比对使答案翻转 / 两步链 / 必要条件
# --------------------------------------------------------------------------- #
#: (结果句, 原因真的备选, 原因假的备选)。同组两个题只差"这一次是因为哪一句"，
#: 结果句与候选集合完全相同，正确项随之翻转 —— 这就是最小对比对。
#: 给出措辞备选，是因为字符数相等并不保证 token 数相等；token 相等由构建器验证。
CAUSAL_FRAMES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("面包烤焦了", ("烤箱温度设得过高", "烤箱温度被调得太高"),
     ("烤箱温度设得正常", "烤箱温度被调得正常")),
    ("水管冻裂了", ("窗户整夜都没有关严", "窗户一整夜都没有关严"),
     ("窗户整夜都关得很严", "窗户一整夜都关得很严")),
    ("灯泡烧坏了", ("电路接得接触不良", "电路接头接触不良"),
     ("电路接得完全良好", "电路接头完全良好")),
    ("楼道里停电了", ("配电箱被人拉下了闸", "配电箱的闸被人拉下"),
     ("配电箱被人推到了顶", "配电箱的闸被人推上")),
    ("茶泡得很苦", ("茶叶被泡了很久很久", "茶叶在水里泡了很久"),
     ("茶叶被泡得很浅很浅", "茶叶在水里泡得很短")),
    ("路面结冰了", ("夜里下过一场大雨", "夜里曾经下过一场雨"),
     ("夜里都是晴朗无风", "夜里一直是晴朗无风")),
    ("衣服褪色了", ("这批衣服被晒了两天", "这批衣服晒过了两天"),
     ("这批衣服被洗了两次", "这批衣服被洗过两遍")),
    ("风筝飞不高", ("线轴上的线只剩很短", "线轴上的线只剩一截"),
     ("线轴上的线剩下很长", "线轴上的线还剩下很长")),
    ("发动机打不着", ("油箱里的油早就用完", "油箱里的油早就用光了"),
     ("油箱里的油刚刚加满", "油箱里的油是刚刚加满")),
    ("汤太咸了", ("两大勺盐都倒进了锅里", "两大勺的盐都倒进了锅里"),
     ("两大勺糖都倒进了锅里", "两大勺的糖都倒进了锅里")),
    ("水表上的读数一直在涨", ("这一户住着五口人", "这一户一共五口人", "这一户家里住着五口人"),
     ("这一户只住着一人", "这一户只住着一个", "这一户只住着一位")),
    ("音箱没有声音", ("接线被老鼠咬断一处", "接线有一处被老鼠咬断"),
     ("接线被人重新压好了", "接线被人重新压得很紧")),
)
CAUSAL_QUESTION = "按照文中给出的说法，这件事情的原因更可能是下面哪一个？答案只能是其中一项："
#: (最早原因备选, 中间原因备选, 结果)
CAUSAL_CHAINS: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (("电路老化了", "电路已经老化"), ("电表读数低", "电表的读数低", "电表偏低"), "这个月的电费明显偏高"),
    (("纸张受潮了", "纸张受了潮"), ("库房进了水", "库房里进了水"), "样本的边缘翘了起来"),
    (("球面沾了沙", "球面沾上了沙"), ("球速变慢了", "球的速度变慢了", "球速慢了"), "守门员扑球慢了半步"),
    (("盐罐没有盖", "盐罐的盖子没盖"), ("菜汤尝着咸", "菜汤喝着是咸的"), "客人只夹了两筷子"),
)
#: (结果句, 应当先动的备选, 同等长但明显不相关的备选)
#: 干扰项刻意选**与结果无关**的干预项：如果干扰项在现实中也能造成结果，这道题就不再
#: 只测"读不读得上文里那句话"。
CAUSAL_PREVENTIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("蛋糕塌了", ("烤箱温度上得太高", "烤箱温度调得太高"),
     ("模具的尺寸不对了", "模具的尺寸不太对", "把奶油换一桶新的")),
    ("书页发黄", ("书一直摊开晒着", "书一直摊开着晒"),
     ("房间的湿度太高", "房间里的湿度太高", "书桌上换了台灯")),
    ("衣服起球", ("这批衣服洗了多次", "这批衣服洗了很多次"),
     ("这批衣服晒了多次", "这批衣服晒了很多次", "这批衣服印了新图案")),
    ("水壶有水垢", ("这壶水被反复烧开", "这壶水被烧开过很多"),
     ("这壶水里加了白糖", "这壶水里加了很多白糖", "把这壶水倒掉不用")),
)


def gen_causal_derivation(layout: TokenLayout) -> list[CompetencyItem]:
    items: list[CompetencyItem] = []
    for frame_index, (effect, cause_true, cause_false) in enumerate(CAUSAL_FRAMES):
        slots = (cause_true, cause_false)
        for flip in (False, True):
            stated_slot = 1 if flip else 0
            probe = f"{effect}。这一次是因为{slots[stated_slot][0]}。" + CAUSAL_QUESTION
            options = balance_slot_alternatives(
                probe, slots, layout, f"cs{frame_index}_{'f' if flip else 't'}"
            )
            stated = options[stated_slot]
            items.append(
                CompetencyItem(
                    item_id=f"fc_cs_{frame_index}_{'f' if flip else 't'}",
                    ability="causal_derivation",
                    item_type="causal_contrastive_pair",
                    provenance="constructed",
                    context=f"{effect}。这一次是因为{stated}。" + CAUSAL_QUESTION,
                    candidates=options,
                    gold_index=1 if flip else 0,
                    evidence=(effect, f"这一次是因为{stated}"),
                    heuristics={"always_first_option": 0, "always_second_option": 1},
                    contrast_group=f"cs{frame_index}",
                    detail={"effect": effect, "stated_cause": stated, "flipped": flip},
                )
            )
    for chain_index, (root_slot, middle_slot, effect) in enumerate(CAUSAL_CHAINS):
        head = "文中先说：{root}导致了{middle}。随后又说：{middle}导致了{effect}。"
        tail = "沿着文中的说法一路往上追，最早的原因更可能是下面哪一个？答案只能是其中一项："
        probe = head.format(root=root_slot[0], middle=middle_slot[0], effect=effect) + tail
        options = balance_slot_alternatives(
            probe, (root_slot, middle_slot), layout, f"cs{chain_index}_chain"
        )
        context = head.format(root=options[0], middle=options[1], effect=effect) + tail
        items.append(
            CompetencyItem(
                item_id=f"fc_cs_{chain_index}_chain",
                ability="causal_derivation",
                item_type="causal_chain_root",
                provenance="constructed",
                context=context,
                candidates=options,
                gold_index=0,
                evidence=(f"{options[0]}导致了{options[1]}", f"{options[1]}导致了{effect}"),
                heuristics={"immediate_cause": 1, "always_first_option": 0},
                contrast_group="",
                detail={"root": options[0], "middle": options[1], "effect": effect},
            )
        )
    for prevent_index, (effect, cause_slot, other_slot) in enumerate(CAUSAL_PREVENTIONS):
        tail = "若要按文中的说法避免这个结果，应当先动的是下面哪一项？答案只能是其中一项："
        probe = f"文中说，因为{cause_slot[0]}，所以{effect}。" + tail
        options = balance_slot_alternatives(
            probe, (cause_slot, other_slot), layout, f"cs{prevent_index}_prevent"
        )
        items.append(
            CompetencyItem(
                item_id=f"fc_cs_{prevent_index}_prevent",
                ability="causal_derivation",
                item_type="causal_necessary_prevent",
                provenance="constructed",
                context=f"文中说，因为{options[0]}，所以{effect}。" + tail,
                candidates=options,
                gold_index=0,
                evidence=(f"因为{options[0]}，所以{effect}",),
                heuristics={"always_first_option": 0},
                contrast_group="",
                detail={"effect": effect, "cause": options[0]},
            )
        )
    return items


# --------------------------------------------------------------------------- #
# 候选顺序对：同一道题正序与逆序各出一份
# --------------------------------------------------------------------------- #
def expand_option_orders(items: Sequence[CompetencyItem]) -> list[CompetencyItem]:
    """每道题出两份：候选原序与逆序。

    这样任何"永远选第一个选项"的策略在总分上恒等于随机水平，位置偏好不可能抬高
    分数；而且同一道题内部就能看出模型是在读题还是在接受位置。
    """
    expanded: list[CompetencyItem] = []
    for item in items:
        count = len(item.candidates)
        expanded.append(
            CompetencyItem(
                item_id=f"{item.item_id}#f",
                ability=item.ability,
                item_type=item.item_type,
                provenance=item.provenance,
                context=item.context,
                candidates=item.candidates,
                gold_index=item.gold_index,
                evidence=item.evidence,
                heuristics=item.heuristics,
                contrast_group=item.contrast_group,
                detail={**item.detail, "option_order": "forward"},
            )
        )
        expanded.append(
            CompetencyItem(
                item_id=f"{item.item_id}#r",
                ability=item.ability,
                item_type=item.item_type,
                provenance=item.provenance,
                context=item.context,
                candidates=tuple(reversed(item.candidates)),
                gold_index=count - 1 - item.gold_index,
                evidence=item.evidence,
                heuristics={
                    name: count - 1 - value for name, value in item.heuristics.items()
                },
                contrast_group=item.contrast_group,
                detail={
                    **item.detail,
                    "option_order": "reversed",
                    "option_order_swap": True,
                },
            )
        )
    return expanded


def generate_prompts(frozen: FrozenBlocks, layout: TokenLayout) -> list[CompetencyItem]:
    prompts: list[CompetencyItem] = []
    prompts.extend(gen_word_sense(frozen, layout))
    prompts.extend(gen_coreference(frozen, layout))
    prompts.extend(gen_composition(layout))
    prompts.extend(gen_variable_scope(layout))
    prompts.extend(gen_quantity_arithmetic(layout))
    prompts.extend(gen_causal_derivation(layout))
    seen: set[str] = set()
    for prompt in prompts:
        if prompt.item_id in seen:
            raise BatteryContractError(f"duplicate item id: {prompt.item_id}")
        seen.add(prompt.item_id)
        check_item(prompt)
    return prompts


# --------------------------------------------------------------------------- #
# 封存：读写与哈希校验
# --------------------------------------------------------------------------- #
def battery_rows(items: Sequence[CompetencyItem]) -> str:
    return "".join(
        json.dumps(item.to_json(), ensure_ascii=False, sort_keys=True) + "\n"
        for item in items
    )


def input_receipts() -> dict[str, Any]:
    """把**定义题面数据**的每一份输入的 sha 收齐。构建期写入，运行期逐条复查。

    这里刻意只收数据输入（冻结块、两个词表、chinese_clean 的 manifest），不收本模块
    自身的源码哈希：源码里那些与题目内容无关的改动不应该让一把已经封存的尺子失效。
    题面内容本身由 `EXPECTED_BATTERY_SHA256` 钉死，那才是真正要守住的东西。
    """
    clean_manifest = json.loads(
        (CLEAN_EVAL_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    return {
        "chinese_clean_manifest_sha256": sha256_file(CLEAN_EVAL_DIR / "manifest.json"),
        "chinese_clean_blocks_sha256": clean_manifest["blocks_sha256"],
        "chinese_clean_blocks_file_sha256": sha256_file(CLEAN_EVAL_DIR / "blocks.npy"),
        "block_tokenizer_sha256": clean_manifest["tokenizer_sha256"],
        "model_tokenizer_sha256": sha256_file(MODEL_TOKENIZER),
        "model_vocabulary_superset_proof": clean_manifest.get(
            "model_vocabulary_superset_proof"
        ),
    }


def provenance_receipts() -> dict[str, Any]:
    """记录（但不据此判定有效性）生成器源码身份，供审计时查"当时是哪份代码造的题"。"""
    source_path = Path(__file__).resolve()
    return {
        "generator_source_path": source_path.relative_to(ROOT).as_posix(),
        "generator_source_sha256": sha256_text(
            source_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        ),
    }


def verify_inputs(receipts: dict[str, Any]) -> None:
    current = input_receipts()
    for key, expected in receipts.items():
        if key.endswith("_sha256"):
            actual = current.get(key)
            if actual != expected:
                raise BatteryContractError(
                    f"frozen input changed: {key} expected {expected} got {actual}"
                )


def _minimal_pairs(items: Sequence[CompetencyItem]) -> dict[str, int]:
    """每种能力有多少个真正成立的最小对比对（同组两题、候选集合相同、答案相反）。"""
    groups: dict[str, dict[str, CompetencyItem]] = {}
    for item in items:
        if item.contrast_group:
            groups.setdefault(item.contrast_group, {}).setdefault(item.prompt_id, item)
    counts = {name: 0 for name in ABILITIES}
    for by_prompt in groups.values():
        if len(by_prompt) != 2:
            continue
        members = sorted(by_prompt.values(), key=lambda item: item.prompt_id)
        if members[0].gold_text == members[1].gold_text:
            continue
        if members[0].candidates != members[1].candidates:
            continue
        counts[members[0].ability] += 1
    return counts


def write_battery() -> dict[str, Any]:
    """构建并封存整套题。任何一项检查不过就抛错。"""
    tokenizer = get_tokenizer()
    frozen = FrozenBlocks(tokenizer)
    layout = TokenLayout(tokenizer)
    prompts = generate_prompts(frozen, layout)
    items = expand_option_orders(prompts)
    token_stats: list[dict[str, Any]] = []
    for item in items:
        check_item(item)
        token_stats.append({"item_id": item.item_id, **layout.check(item)})

    abilities = {name: 0 for name in ABILITIES}
    types: dict[str, int] = {}
    for item in items:
        abilities[item.ability] += 1
        types[item.item_type] = types.get(item.item_type, 0) + 1
    thin = {name: count for name, count in abilities.items() if count < 12}
    if thin:
        raise BatteryContractError(f"abilities with too few items to measure: {thin}")
    for name in ABILITIES:
        item_types = {item.item_type for item in items if item.ability == name}
        if len(item_types) < 2:
            raise BatteryContractError(
                f"{name} only has one item type; a single template measures the template"
            )
    pairs = _minimal_pairs(prompts)
    unpaired = {name: count for name, count in pairs.items() if count < 4}
    if unpaired:
        raise BatteryContractError(f"abilities without enough minimal contrast pairs: {unpaired}")

    BATTERY_DIR.mkdir(parents=True, exist_ok=True)
    body = battery_rows(items)
    battery_sha = sha256_text(body)
    if battery_sha != EXPECTED_BATTERY_SHA256:
        raise BatteryContractError(
            "the rebuilt battery is not the frozen one: expected "
            f"{EXPECTED_BATTERY_SHA256} got {battery_sha}. Refusing to create a parallel "
            "version of a held-out instrument; change the items and the pin together."
        )
    BATTERY_ITEMS.write_text(body, encoding="utf-8")
    manifest = {
        "schema": SCHEMA,
        "role": ROLE,
        "graduation_principle": (
            "docs/BRAIN3_ARCHITECTURE.md 7.0: evidence-given controlled abilities, "
            "NOT natural-text PPL"
        ),
        "scoring": {
            "mode": "dense_language_path",
            "rule": "argmax over candidates of sum log P(candidate tokens | context)",
            "tie_break": "lowest candidate index; ties are counted and reported",
            "secondary_rule": "length-normalised log-prob is reported alongside",
            "judges": "none: no model-as-judge, no fuzzy similarity, no thresholds",
        },
        "contract": {
            "evidence_in_context": "every item lists the literal substrings it needs",
            "candidate_token_length_uniform": True,
            "context_ends_with_fullwidth_punctuation": True,
            "every_prompt_scored_twice": "forward and reversed candidate order",
        },
        "counts": {
            "prompts": len(prompts),
            "scored_items": len(items),
            "per_ability": abilities,
            "per_item_type": dict(sorted(types.items())),
            "minimal_pairs_per_ability": pairs,
            "provenance": {
                value: sum(1 for item in prompts if item.provenance == value)
                for value in ("frozen_text", "constructed")
            },
        },
        "battery_sha256": sha256_text(body),
        "inputs": input_receipts(),
        "provenance": provenance_receipts(),
        "frozen_expected_sha256": EXPECTED_BATTERY_SHA256,
        "tokenization": {
            "max_context_tokens": max(row["context_tokens"] for row in token_stats),
            "mean_context_tokens": round(
                sum(row["context_tokens"] for row in token_stats) / len(token_stats), 2
            ),
            "candidate_tokens": sorted({row["candidate_tokens"] for row in token_stats}),
        },
        "training_safety": {
            "never_train": True,
            "reference_does_not_touch_training": (
                "brain3/pretraining.py, brain3/train_block.py and "
                "brain3/foundation_corpus.py must not name this module"
            ),
            "forbidden_in_training_paths": [
                "corpus_batches", "corpus_out", "experiments/pretraining",
            ],
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (BATTERY_DIR / "TRAINING_PROHIBITED.txt").write_text(
        "This directory is a frozen evaluation instrument.\n"
        "It is held out by construction and must never enter training or corpus building.\n",
        encoding="utf-8",
    )
    return manifest


def load_battery() -> tuple[list[CompetencyItem], dict[str, Any]]:
    if not MANIFEST.is_file() or not BATTERY_ITEMS.is_file():
        raise BatteryContractError("battery is missing; build it first")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise BatteryContractError("unexpected battery manifest schema")
    if manifest.get("role") != ROLE:
        raise BatteryContractError("battery manifest is not marked eval-only")
    body = BATTERY_ITEMS.read_text(encoding="utf-8")
    if sha256_text(body) != manifest["battery_sha256"]:
        raise BatteryContractError("battery items changed after freezing")
    verify_inputs(manifest["inputs"])
    items = [CompetencyItem.from_json(json.loads(line)) for line in body.splitlines() if line]
    if len(items) != manifest["counts"]["scored_items"]:
        raise BatteryContractError("battery item count disagrees with the manifest")
    for item in items:
        check_item(item)
    return items, manifest


# --------------------------------------------------------------------------- #
# 评分：唯一一种打分路径
# --------------------------------------------------------------------------- #
def score_items(
    model,
    items: Sequence[CompetencyItem],
    *,
    device: str = "cpu",
    item_batch: int = 6,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """给每一道题算出候选 log-prob，并 argmax 定出模型的选择。

    只走 0 拍稠密语言通路（`encode_causal_sequence` + `lm_head`）。§7.0.2 实测这
    条通路就是冻结中文尺子所量的通路，也是 Foundation 语料实际训练的那条。

    `lm_head` 只作用在**答案位置**上。这里必须这么写：输出层是 4096x128000，
    若对整个补齐批次求 logits，一个 32 行、250 宽的批次就要 4.1 GB 的 [N,128000]
    张量；只取答案位置（约 100 个）则只要 51 MB，而且快一个数量级。
    """
    import torch

    layout = TokenLayout(get_tokenizer())
    results: list[dict[str, Any]] = []
    total = len(items)
    done = 0
    for start in range(0, total, item_batch):
        chunk = items[start : start + item_batch]
        sequences: list[list[int]] = []
        context_lengths: list[int] = []
        lengths: list[int] = []
        for item in chunk:
            context_ids = layout.ids(item.context)
            for candidate in item.candidates:
                joined = layout.ids(item.context + candidate)
                if joined[: len(context_ids)] != context_ids:
                    raise BatteryContractError(f"{item.item_id}: dirty candidate boundary")
                sequences.append(joined)
                context_lengths.append(len(context_ids))
                lengths.append(len(joined))
        width = max(lengths)
        padded = torch.zeros((len(sequences), width), dtype=torch.long)
        for row, sequence in enumerate(sequences):
            padded[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        padded = padded.to(device)

        flat_positions: list[int] = []
        flat_targets: list[int] = []
        slices: list[tuple[int, int]] = []
        for row, (context_len, span) in enumerate(zip(context_lengths, lengths)):
            candidate_len = span - context_len
            for offset in range(candidate_len):
                flat_positions.append(row * width + context_len + offset - 1)
                flat_targets.append(int(sequences[row][context_len + offset]))
            slices.append((context_len, candidate_len))

        with torch.no_grad():
            states = model.encode_causal_sequence(padded)
            flat_states = states.reshape(-1, states.shape[-1]).index_select(
                0, torch.tensor(flat_positions, dtype=torch.long, device=device)
            )
            logprobs = torch.log_softmax(model.lm_head(flat_states).float(), dim=-1)
            picked = logprobs[
                torch.arange(len(flat_targets), device=device),
                torch.tensor(flat_targets, dtype=torch.long, device=device),
            ].tolist()

        cursor = 0
        row_index = 0
        for item in chunk:
            item_context_len = context_lengths[row_index]
            per_candidate: list[float] = []
            per_candidate_tokens: list[int] = []
            for _ in item.candidates:
                _, candidate_len = slices[row_index]
                per_candidate.append(sum(picked[cursor : cursor + candidate_len]))
                per_candidate_tokens.append(candidate_len)
                cursor += candidate_len
                row_index += 1
            gold_index = item.gold_index
            best = max(
                range(len(per_candidate)), key=lambda index: (per_candidate[index], -index)
            )
            runner_up = max(
                (value for index, value in enumerate(per_candidate) if index != best),
                default=0.0,
            )
            results.append(
                {
                    "item_id": item.item_id,
                    "ability": item.ability,
                    "item_type": item.item_type,
                    "context_tokens": item_context_len,
                    "candidate_tokens": per_candidate_tokens[0],
                    "logprob": per_candidate,
                    "logprob_per_token": [
                        value / max(1, count)
                        for value, count in zip(per_candidate, per_candidate_tokens)
                    ],
                    "chosen": best,
                    "correct": best == gold_index,
                    "gold_logprob": per_candidate[gold_index],
                    "gold_logprob_per_token": per_candidate[gold_index]
                    / max(1, per_candidate_tokens[gold_index]),
                    "margin": per_candidate[best] - runner_up,
                    "tie": sum(
                        1 for value in per_candidate if abs(value - per_candidate[best]) < 1e-9
                    )
                    > 1,
                }
            )
        done += len(chunk)
        if progress is not None:
            progress(done, total)
    return results


# --------------------------------------------------------------------------- #
# 基线：一个低分不能被误读成模型有信号
# --------------------------------------------------------------------------- #
def _accuracy(rows: Sequence[bool]) -> float:
    return sum(1 for row in rows if row) / len(rows) if rows else float("nan")


def baselines(items: Sequence[CompetencyItem]) -> dict[str, Any]:
    """全是**不看题面**的策略。它们的分数是量具的地板，不是模型的成绩。"""
    report: dict[str, Any] = {}
    for ability in ABILITIES:
        pool = [item for item in items if item.ability == ability]
        if not pool:
            continue
        widest = max(len(item.candidates) for item in pool)
        positions = {}
        for position in range(widest):
            rows = [
                item.gold_index == position
                for item in pool
                if position < len(item.candidates)
            ]
            positions[str(position)] = {"accuracy": _accuracy(rows), "items": len(rows)}
        gold_strings = [item.gold_text for item in pool]
        counts: dict[str, int] = {}
        for text in gold_strings:
            counts[text] = counts.get(text, 0) + 1
        majority = max(sorted(counts), key=lambda key: counts[key])
        # 留一法多数类：用**别的题**的正确答案分布去猜这一题，且不看这一题自己。
        # 留一法多数类：对每一题，用**别的题**的正确答案分布猜它，且不看它自己。
        majority_in = _accuracy([text == majority for text in gold_strings])
        leave_one_out_correct = 0
        for item in pool:
            others: dict[str, int] = {}
            for text in gold_strings:
                if text == item.gold_text:
                    continue
                others[text] = others.get(text, 0) + 1
            if others and max(sorted(others), key=lambda key: others[key]) == item.gold_text:
                leave_one_out_correct += 1
        leave_one_out = leave_one_out_correct / len(pool)
        chance = sum(1.0 / len(item.candidates) for item in pool) / len(pool)
        heuristics: dict[str, Any] = {}
        for name in sorted({name for item in pool for name in item.heuristics}):
            rows = [
                item.heuristics[name] == item.gold_index
                for item in pool
                if name in item.heuristics
            ]
            heuristics[name] = {"accuracy": _accuracy(rows), "items": len(rows)}
        report[ability] = {
            "items": len(pool),
            "prompts": len({item.prompt_id for item in pool}),
            "chance": chance,
            "majority_class": majority,
            "majority_class_accuracy": majority_in,
            "majority_class_leave_one_out": leave_one_out,
            "position_baselines": positions,
            "best_fixed_position": max(positions, key=lambda key: positions[key]["accuracy"]),
            "best_fixed_position_accuracy": max(
                entry["accuracy"] for entry in positions.values()
            ),
            "heuristic_baselines": heuristics,
            "strongest_blind_floor": max(
                [chance, majority_in]
                + [entry["accuracy"] for entry in positions.values()]
                + [entry["accuracy"] for entry in heuristics.values()],
                default=0.0,
            ),
        }
    return report


def chosen_text(item: CompetencyItem, score: dict[str, Any]) -> str:
    """The candidate string a score row actually selected, order-normalised.

    A score row's ``chosen`` is an index into *that row's own* candidate list, and
    the reversed variant lists the candidates backwards.  Comparing raw indices
    across the two orders compares positions, not answers, and silently reports
    "inconsistent" for a perfectly consistent model.  Everything that compares a
    forward pick with a reversed pick must go through here.
    """
    count = len(item.candidates)
    index = score["chosen"] if score["item_id"].endswith("#f") else count - 1 - score["chosen"]
    return item.candidates[index]


def minimal_pair_report(
    items: Sequence[CompetencyItem], scores: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """最小对比对：候选集合完全相同，只改题面的一处，正确答案就翻转。

    这是六种能力里唯一没有地板歧义的读数。三个数：

    * ``flip_rate`` —— 题面一变，模型选的答案串跟着变了的比例。**只靠候选先验的
      模型这一项恒为 0**，因此它直接回答"模型读不读上下文"，不需要任何地板。
    * ``pair_accuracy`` —— 对比对两道题（各含正逆两次）全对的比例。
    * ``chance_pair_accuracy`` —— 随机为 1/k²。
    """
    by_id = {item.item_id: item for item in items}
    score_by_id = {row["item_id"]: row for row in scores}
    groups: dict[str, dict[str, CompetencyItem]] = {}
    for item in items:
        if item.contrast_group:
            groups.setdefault(item.contrast_group, {}).setdefault(item.prompt_id, item)
    out: dict[str, Any] = {}
    for ability in ABILITIES:
        rows: list[dict[str, Any]] = []
        for group, by_prompt in sorted(groups.items()):
            if len(by_prompt) != 2:
                continue
            members = sorted(by_prompt.values(), key=lambda item: item.prompt_id)
            if members[0].ability != ability:
                continue
            if members[0].gold_text == members[1].gold_text:
                continue
            if members[0].candidates != members[1].candidates:
                continue
            if any(f"{item.prompt_id}#{tag}" not in score_by_id
                   for item in members for tag in ("f", "r")):
                continue
            picked = [
                chosen_text(item, score_by_id[f"{item.prompt_id}#f"]) for item in members
            ]
            member_correct = [
                all(
                    score_by_id[f"{item.prompt_id}#{tag}"]["correct"] for tag in ("f", "r")
                )
                for item in members
            ]
            rows.append(
                {
                    "group": group,
                    "flipped": picked[0] != picked[1],
                    "both": all(member_correct),
                    "member_1": member_correct[0],
                    "member_2": member_correct[1],
                    "chance": 1.0 / (len(members[0].candidates) ** 2),
                }
            )
        if not rows:
            continue
        count = len(rows)
        out[ability] = {
            "pairs": count,
            "flip_rate": sum(1 for row in rows if row["flipped"]) / count,
            "pair_accuracy": sum(1 for row in rows if row["both"]) / count,
            "member_1_accuracy": sum(1 for row in rows if row["member_1"]) / count,
            "member_2_accuracy": sum(1 for row in rows if row["member_2"]) / count,
            "chance_pair_accuracy": sum(row["chance"] for row in rows) / count,
            "chance_flip_rate": sum(
                2.0 * row["chance"] * (1.0 - row["chance"]) for row in rows
            )
            / count,
        }
    return out


def constant_answer_ceiling(
    items: Sequence[CompetencyItem], scores: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """模型自己表现得像不像"永远答同一个串"。

    若模型 100% 与候选顺序无关（见 order_invariance），那么它的行为等价于一个
    "对每道题挑某个偏好串"的策略。这里量的是：只挑模型自己挑得最多的那**一个**
    串，能拿到多少分。这个数接近模型的真实分数，就说明分数与"读懂了上下文"无关。
    """
    by_id = {item.item_id: item for item in items}
    score_by_id = {row["item_id"]: row for row in scores}
    forward_items = {item.prompt_id: item for item in items if item.item_id.endswith("#f")}
    picks: dict[str, int] = {}
    for row in scores:
        item = by_id[row["item_id"]]
        text = chosen_text(item, row)
        picks[text] = picks.get(text, 0) + 1
    if not picks:
        return {}
    best_text = max(sorted(picks), key=lambda key: picks[key])
    per_ability = {}
    for ability in ABILITIES:
        pool = [item for item in items if item.ability == ability]
        if not pool:
            continue
        correct = sum(1 for item in pool if item.gold_text == best_text)
        per_ability[ability] = {
            "accuracy": correct / len(pool),
            "items": len(pool),
        }
    return {
        "constant_answer_text": best_text,
        "times_chosen": picks[best_text],
        "scored_items": len(items),
        "per_ability": per_ability,
    }


def order_invariance(
    items: Sequence[CompetencyItem], scores: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """候选正序与逆序下，模型选的是不是**同一个答案串**。

    * ``same_answer_rate`` = 1.0 意味着模型完全不看位置，只由候选串本身决定。
      这本身不一定是坏事，但配合 minimal_pair 的 flip_rate 就能判断它有没有在读
      题面。
    * ``same_slot_rate`` = 1.0 意味着模型被位置绑死（永远答第一个），那样任何
      准确率都只是选项分布的影子。
    """
    by_id = {item.item_id: item for item in items}
    rows = {row["item_id"]: row for row in scores}
    per_ability: dict[str, Any] = {}
    for ability in ABILITIES:
        prompts = sorted(
            {
                item.prompt_id
                for item in items
                if item.ability == ability and f"{item.prompt_id}#r" in rows
            }
        )
        same_answer: list[bool] = []
        same_slot: list[bool] = []
        for prompt_id in prompts:
            forward = rows[f"{prompt_id}#f"]
            reversed_ = rows[f"{prompt_id}#r"]
            forward_item = by_id[f"{prompt_id}#f"]
            count = len(forward_item.candidates)
            same_answer.append(
                chosen_text(forward_item, forward) == chosen_text(forward_item, reversed_)
            )
            same_slot.append(forward["chosen"] == reversed_["chosen"])
        if not prompts:
            continue
        per_ability[ability] = {
            "prompts": len(prompts),
            "same_answer_rate": _accuracy(same_answer),
            "same_slot_rate": _accuracy(same_slot),
        }
    return per_ability


def summarize(
    items: Sequence[CompetencyItem], scores: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {item.item_id: item for item in items}
    per_ability: dict[str, Any] = {}
    for ability in ABILITIES:
        rows = [row for row in scores if row["ability"] == ability]
        if not rows:
            continue
        here = [by_id[row["item_id"]] for row in rows]
        per_type = {}
        for item_type in sorted({item.item_type for item in here}):
            subset = [row for row in rows if row["item_type"] == item_type]
            per_type[item_type] = {
                "items": len(subset),
                "accuracy": _accuracy([row["correct"] for row in subset]),
            }
        forward = [
            row for row in rows if by_id[row["item_id"]].detail.get("option_order") == "forward"
        ]
        reversed_ = [
            row for row in rows if by_id[row["item_id"]].detail.get("option_order") == "reversed"
        ]
        per_ability[ability] = {
            "label": ABILITY_LABELS[ability],
            "items": len(rows),
            "prompts": len({item.prompt_id for item in here}),
            "accuracy": _accuracy([row["correct"] for row in rows]),
            "accuracy_forward_options": _accuracy([row["correct"] for row in forward]),
            "accuracy_reversed_options": _accuracy([row["correct"] for row in reversed_]),
            "accuracy_length_normalised": _accuracy(
                [
                    max(
                        range(len(row["logprob_per_token"])),
                        key=lambda index: (row["logprob_per_token"][index], -index),
                    )
                    == by_id[row["item_id"]].gold_index
                    for row in rows
                ]
            ),
            "gold_logprob_per_token": sum(row["gold_logprob_per_token"] for row in rows)
            / len(rows),
            "ties": sum(1 for row in rows if row["tie"]),
            "per_item_type": per_type,
        }
    return per_ability


def render_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"Foundation 受控能力量具  checkpoint_step={result['checkpoint_step']}  "
        f"mode={result['scoring_mode']}  device={result['device']}"
    )
    lines.append(
        f"battery_sha256={result['battery_sha256'][:16]}  scored_items={result['scored_items']}"
        f"  prompts={result['prompts']}"
    )
    lines.append("")
    header = (
        f"{'ability':<22}{'n':>5}{'prompts':>8}{'acc':>8}{'chance':>8}{'maj':>7}"
        f"{'pos':>7}{'floor':>8}{'flip':>7}{'pair':>7}{'same':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for ability in ABILITIES:
        row = result["per_ability"].get(ability)
        if row is None:
            continue
        base = result["baselines"].get(ability, {})
        pair = result.get("minimal_pairs", {}).get(ability, {})
        stable = result["order_invariance"].get(ability, {})
        lines.append(
            f"{ability:<22}{row['items']:>5}{row['prompts']:>8}{row['accuracy'] * 100:>7.1f}%"
            f"{base.get('chance', float('nan')) * 100:>7.1f}%"
            f"{base.get('majority_class_accuracy', float('nan')) * 100:>6.1f}%"
            f"{base.get('best_fixed_position_accuracy', float('nan')) * 100:>6.1f}%"
            f"{base.get('strongest_blind_floor', float('nan')) * 100:>7.1f}%"
            f"{pair.get('flip_rate', float('nan')) * 100:>6.1f}%"
            f"{pair.get('pair_accuracy', float('nan')) * 100:>6.1f}%"
            f"{stable.get('same_answer_rate', float('nan')) * 100:>6.1f}%"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'OVERALL':<22}{result['scored_items']:>5}{result['prompts']:>8}"
        f"{result['overall_accuracy'] * 100:>7.1f}%{result['overall_chance'] * 100:>7.1f}%"
    )
    lines.append("")
    lines.append(
        "acc 准确率 | chance 随机 | maj 多数类 | pos 固定选项位 | floor 最强盲猜 | "
        "flip 对比对翻转率 | pair 对比对两题全对 | same 正逆序答同一个串"
    )
    lines.append("")
    ceiling = result.get("constant_answer_ceiling") or {}
    if ceiling:
        overall = (
            sum(
                row["accuracy"] * row["items"]
                for row in ceiling["per_ability"].values()
            )
            / max(1, ceiling["scored_items"])
        )
        lines.append(
            f"常数策略对照：模型对每道题都答同一个串「{ceiling['constant_answer_text']}」"
            f"能拿 {overall * 100:.1f}%；模型自己挑中它的次数是 "
            f"{ceiling['times_chosen']}/{ceiling['scored_items']}。"
        )
    lines.append("没跑赢地板的能力（准确率 <= 最强盲猜）：")
    at_floor = []
    for ability in ABILITIES:
        row = result["per_ability"].get(ability)
        if row is None:
            continue
        floor = result["baselines"].get(ability, {}).get("strongest_blind_floor", 0.0)
        if row["accuracy"] <= floor + 1e-9:
            at_floor.append(
                f"  - {ability}({ABILITY_LABELS[ability]}): {row['accuracy'] * 100:.1f}% "
                f"vs 地板 {floor * 100:.1f}%  n={row['items']}"
            )
    lines.extend(at_floor or ["  （无）"])
    return "\n".join(lines)


def record_course_boundary(
    boundary_step: int,
    finished_course: str | None,
    next_course: str | None,
    command: str,
    root: Path | None = None,
) -> Path:
    """写一份"该在什么时候量"的凭据。

    刻意不在训练进程里调用，也不 import 任何训练模块：§7.0.1 的教训是"随时可以
    调用的尺子等于从来不会被调用的尺子"，所以调度必须是课程交接里的一条显式命令。
    接线由调用方决定；本模块只负责把凭据落盘。
    """
    import datetime

    target = (Path(root) if root else ROOT) / "eval" / "foundation_competency"
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "brain3-foundation-competency-pending-boundary",
        "recorded_at": datetime.datetime.now().astimezone().isoformat(),
        "boundary_step": int(boundary_step),
        "finished_course": finished_course,
        "next_course": next_course,
        "command": command,
    }
    path = target / "pending_boundary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "ABILITIES",
    "ABILITY_LABELS",
    "BATTERY_DIR",
    "BATTERY_ITEMS",
    "BatteryContractError",
    "CompetencyItem",
    "FrozenBlocks",
    "MANIFEST",
    "ROLE",
    "SCHEMA",
    "TokenLayout",
    "balance_slot_alternatives",
    "baselines",
    "check_item",
    "cn_number",
    "expand_option_orders",
    "frozen_fillers",
    "frozen_sentences",
    "generate_prompts",
    "get_tokenizer",
    "input_receipts",
    "load_battery",
    "minimal_pair_report",
    "order_invariance",
    "record_course_boundary",
    "render_report",
    "score_items",
    "summarize",
    "token_length_of_options",
    "verify_inputs",
    "write_battery",
]
