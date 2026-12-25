# -*- coding: utf-8 -*-
"""
language_engine.py — V8 语言引擎（M13：会听、会说、会思考）

施工手册引用：
  第 12 章：语言引擎（M13）
  12.2：文法（概率上下文无关文法 PCFG，千级可枚举规则库）
  12.3：构式库（形义配对：形式模式 + 语义模板）
  12.4：理解流程（词法→构式匹配→谓词-论元→图式实例化）
  12.5：生成流程（意图→图式实例→构式检索→线性化→词汇化）
  12.6：内部语言（离线 verbalize → 再解析，反思回路）
  12.7：词汇学习（新词 = 新概念图式标签）
  12.8：中英双语支持（一套概念图+双标签，两套构式库）
  25.5 Step 5：接线 J34（解析出的图式实例→图式库）、J35（意图/信念→语言生成）、J36（文本→TTS）
  附录 B: class LanguageEngine

接线：
  IN:  J38（词/构式序列来自听觉通路）、J35（意图/信念摘要来自规划器）
  OUT: J34（SchemaInstance → 图式库）、J36（文本 → TTS/工具总线）

验收标准：
  B4：中英文双语各 10 条指令解析正确
  12.4：歧义消解取自由能最低解析树
  12.6：内心独白 -> 再解析双向可逆
  快路径 <5ms，慢路径 <50ms
"""

import math
import time
import re
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

FAST_PATH_MAX_EDIT_DIST = 2     # 快路径最大编辑距离
FAST_PATH_MIN_CONFIDENCE = 0.8  # 快路径最低置信度
SLOW_PATH_MAX_TIME_MS = 50.0    # 慢路径预算
FAST_PATH_MAX_TIME_MS = 5.0     # 快路径预算
NEW_CONSTRUCTION_THRESHOLD = 3  # 新构式固化次数
BILINGUAL_SWITCH_WINDOW = 3     # 切换检测窗口：最近 3 句


# =====================================================================
# 语言代码枚举
# =====================================================================

class Language(Enum):
    ZH = "zh"
    EN = "en"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class PredicateArgument:
    """
    谓词-论元语义中间表示（12.3，语言无关）

    Fields:
        predicate: 谓词名（MOVE, COMPARE, FORBID, ...）
        arguments: {角色名: 值}
    """
    predicate: str
    arguments: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        args_str = ", ".join(f"{k}={v}" for k, v in self.arguments.items())
        return f"{self.predicate}({args_str})"

    def to_dict(self) -> dict:
        return {
            "predicate": self.predicate,
            "arguments": dict(self.arguments),
        }


@dataclass
class Construction:
    """
    构式（12.3 形义配对）

    Fields:
        name: 构式名
        pattern: 形式模式（如 "把 X 放到 Y"）
        semantic_template: 语义模板 PredicateArgument
        language: 所属语言
        confidence: 构式置信度
        use_count: 使用次数（≥3 固化）
        slot_names: 槽位名列表 [X, Y, ...]
    """
    name: str
    pattern: str
    semantic_template: PredicateArgument
    language: Language
    confidence: float = 0.5
    use_count: int = 0
    slot_names: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pattern": self.pattern,
            "semantic": repr(self.semantic_template),
            "language": self.language.value,
            "confidence": self.confidence,
            "use_count": self.use_count,
            "slots": list(self.slot_names),
        }


@dataclass
class GrammarRule:
    """
    PCFG 规则（12.2）

    Fields:
        lhs: 左部（非终结符）
        rhs: 右部（符号序列）
        probability: 规则概率
        is_imperative: 是否祈使句规则
    """
    lhs: str
    rhs: list
    probability: float
    is_imperative: bool = False

    def to_dict(self) -> dict:
        return {
            "lhs": self.lhs,
            "rhs": list(self.rhs),
            "probability": self.probability,
        }


@dataclass
class ParseTree:
    """
    解析树节点（12.4 理解流程）

    Fields:
        symbol: 符号（非终结符或词）
        children: 子节点列表
        probability: 该解析路径的概率
    """
    symbol: str
    children: list = field(default_factory=list)
    probability: float = 1.0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "children": [c.to_dict() if isinstance(c, ParseTree) else c for c in self.children],
            "probability": self.probability,
        }


# =====================================================================
# 词汇表（词典 = 概念图式名录，12.4）
# =====================================================================

class Lexicon:
    """
    词汇表（词典 = 概念图式的名录）

    每个词条挂多语言标签和词性。
    """

    def __init__(self):
        # {word: {languages: [Language], pos: str, schema_ref: str}}
        self.entries: dict = {}
        # 索引：{language: {pos: [word_list]}}
        self.lang_index: dict = {lang.value: {} for lang in Language}

    def add_word(self, word: str, lang: Language, pos: str = "noun",
                 schema_ref: str = ""):
        """添加词条"""
        if word not in self.entries:
            self.entries[word] = {
                "languages": [],
                "pos": pos,
                "schema_ref": schema_ref,
            }
        if lang not in self.entries[word]["languages"]:
            self.entries[word]["languages"].append(lang)

        # 更新语言索引
        lang_key = lang.value
        if pos not in self.lang_index[lang_key]:
            self.lang_index[lang_key][pos] = []
        if word not in self.lang_index[lang_key][pos]:
            self.lang_index[lang_key][pos].append(word)

    def get_pos(self, word: str) -> Optional[str]:
        """获取词性"""
        entry = self.entries.get(word)
        return entry["pos"] if entry else None

    def get_languages(self, word: str) -> list:
        """获取词所属语言"""
        entry = self.entries.get(word)
        return list(entry["languages"]) if entry else []

    def get_schema_ref(self, word: str) -> str:
        """获取词关联的图式引用"""
        entry = self.entries.get(word)
        return entry["schema_ref"] if entry else ""

    def detect_language(self, words: list[str]) -> Language:
        """检测词序列的主导语言（按词数统计）"""
        counts = {lang.value: 0 for lang in Language}
        for w in words:
            entry = self.entries.get(w)
            if entry:
                for lang in entry["languages"]:
                    counts[lang.value] = counts.get(lang.value, 0) + 1
            else:
                # 未登录词：根据字符范围猜测
                if any('\u4e00' <= c <= '\u9fff' for c in w):
                    counts[Language.ZH.value] = counts.get(Language.ZH.value, 0) + 1
                elif any('a' <= c.lower() <= 'z' for c in w):
                    counts[Language.EN.value] = counts.get(Language.EN.value, 0) + 1

        if counts[Language.ZH.value] > counts[Language.EN.value]:
            return Language.ZH
        elif counts[Language.EN.value] > counts[Language.ZH.value]:
            return Language.EN
        return Language.ZH  # 默认中文

    def tokenize(self, text: str, lang: Optional[Language] = None) -> list[str]:
        """
        词法切分。

        中文：单字切分 + 词典合并
        英文：空格/标点切分
        """
        if lang is None:
            lang = self.detect_language([text])

        if lang == Language.ZH:
            # 中文：简单词典最大匹配
            tokens = []
            i = 0
            while i < len(text):
                # 跳过空格和标点
                if text[i] in ' \t，。！？、；：""''（）':
                    i += 1
                    continue
                # 最长匹配
                matched = False
                for j in range(min(len(text), i + 6), i, -1):
                    word = text[i:j]
                    if word in self.entries:
                        tokens.append(word)
                        i = j
                        matched = True
                        break
                if not matched:
                    tokens.append(text[i])
                    i += 1
            return tokens
        else:
            # 英文：空格/标点切分
            import re
            tokens = re.findall(r"[a-zA-Z'-]+|[.,!?;]", text.lower())
            return tokens

    def to_dict(self) -> dict:
        return {
            "entries": {k: dict(v) for k, v in self.entries.items()},
            "vocab_size": len(self.entries),
        }


# =====================================================================
# 概率上下文无关文法（12.2）
# =====================================================================

class PCFGGrammar:
    """
    概率上下文无关文法（PCFG，12.2）

    规则库（千级规模，可枚举）：
      S → NP VP    [p=0.6]
      S → VP       [p=0.3, 祈使]
      VP → V NP PP [p=...]
      PP → P NP
      ...

    规则概率从语料统计学习（规则计数归一化）。
    """

    def __init__(self):
        self.rules: list[GrammarRule] = []
        self.nonterminals: set = set()
        self.terminals: set = set()
        # 按 lhs 索引
        self.by_lhs: dict[str, list[GrammarRule]] = {}

    def add_rule(self, lhs: str, rhs: list, probability: float,
                 is_imperative: bool = False):
        """添加 PCFG 规则"""
        rule = GrammarRule(
            lhs=lhs,
            rhs=list(rhs),
            probability=probability,
            is_imperative=is_imperative,
        )
        self.rules.append(rule)
        self.nonterminals.add(lhs)
        for sym in rhs:
            if sym.isupper() and sym != lhs:
                self.nonterminals.add(sym)
            else:
                self.terminals.add(sym)

        if lhs not in self.by_lhs:
            self.by_lhs[lhs] = []
        self.by_lhs[lhs].append(rule)

    def get_rules(self, lhs: str) -> list[GrammarRule]:
        """获取某非终结符的所有规则"""
        return self.by_lhs.get(lhs, [])

    def parse(self, tokens: list[str], start: str = "S") -> list[ParseTree]:
        """
        CYK 解析（简化版）

        返回所有可能的解析树（按概率降序）。
        """
        n = len(tokens)
        if n == 0:
            return []

        # 使用 CYK 算法构建解析表
        # table[i][j] = list of (symbol, probability, children)
        table = [[[] for _ in range(n + 1)] for _ in range(n)]

        # 填充终结符（长度为 1 的子串）
        for i in range(n):
            token = tokens[i]
            # 终结符匹配
            for rule in self.rules:
                if len(rule.rhs) == 1 and rule.rhs[0].lower() == token.lower():
                    tree = ParseTree(symbol=rule.lhs, children=[token],
                                     probability=rule.probability)
                    table[i][i + 1].append((rule.lhs, rule.probability, [token]))

        # 填充非终结符（长度递增）
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length
                for k in range(i + 1, j):
                    for lhs_sym, lhs_prob, lhs_children in table[i][k]:
                        for rhs_sym, rhs_prob, rhs_children in table[k][j]:
                            # 查找可合并的规则
                            for rule in self.rules:
                                if (len(rule.rhs) == 2 and
                                    rule.rhs[0] == lhs_sym and
                                    rule.rhs[1] == rhs_sym):
                                    prob = rule.probability * lhs_prob * rhs_prob
                                    tree = ParseTree(
                                        symbol=rule.lhs,
                                        children=[
                                            ParseTree(lhs_sym, lhs_children, lhs_prob),
                                            ParseTree(rhs_sym, rhs_children, rhs_prob),
                                        ],
                                        probability=prob,
                                    )
                                    table[i][j].append((rule.lhs, prob, tree))

        # 提取起始符号的解析树
        trees = []
        for sym, prob, children in table[0][n]:
            if sym == start:
                if isinstance(children, ParseTree):
                    trees.append(children)
                else:
                    trees.append(ParseTree(start, children, prob))

        # 按概率降序
        trees.sort(key=lambda t: -t.probability)
        return trees

    def to_dict(self) -> dict:
        return {
            "rules": [r.to_dict() for r in self.rules],
            "nonterminals": list(self.nonterminals),
            "rule_count": len(self.rules),
        }


# =====================================================================
# 构式库（12.3 形义配对）
# =====================================================================

class ConstructionLibrary:
    """
    构式库（形义配对）

    构式 = 形式模式 + 语义模板

    快路径模式 = 高频意图的直接构式映射。
    快路径走规则+图式匹配 <5ms。
    """

    def __init__(self):
        self.constructions: list[Construction] = []
        self.fast_patterns: dict = {}  # {模式关键词: Construction}
        self.lang_index: dict = {}     # {language: [Construction]}

        # ---- 内置构式 ----
        self._init_builtin()

    def _init_builtin(self):
        """初始化内置构式（12.3 示例）"""

        # 中文构式
        zh_constructions = [
            ("把X放到Y", "MOVE", ["agent=SELF", "theme=X", "goal=ON(Y)"], ["X", "Y"]),
            ("X比Y更Z", "COMPARE", ["x=X", "y=Y", "dim=Z", "rel=GT"], ["X", "Y", "Z"]),
            ("不要V", "FORBID", ["action=V"], ["V"]),
            ("你好", "GREET", [], []),
            ("是", "AFFIRM", [], []),
            ("不是", "NEGATE", [], []),
            ("这是什么", "QUERY_ID", ["target=?entity"], []),
            ("去X", "GO_TO", ["target=X"], ["X"]),
            ("拿X", "TAKE", ["theme=X"], ["X"]),
        ]

        # 英文构式
        en_constructions = [
            ("put X on Y", "MOVE", ["agent=SELF", "theme=X", "goal=ON(Y)"], ["X", "Y"]),
            ("X is more Z than Y", "COMPARE", ["x=X", "y=Y", "dim=Z", "rel=GT"], ["X", "Y", "Z"]),
            ("don't V", "FORBID", ["action=V"], ["V"]),
            ("hello", "GREET", [], []),
            ("yes", "AFFIRM", [], []),
            ("no", "NEGATE", [], []),
            ("what is this", "QUERY_ID", ["target=?entity"], []),
            ("go to X", "GO_TO", ["target=X"], ["X"]),
            ("take X", "TAKE", ["theme=X"], ["X"]),
        ]

        for pattern, pred, args, slots in zh_constructions:
            pa = PredicateArgument(predicate=pred)
            for a in args:
                if "=" in a:
                    k, v = a.split("=", 1)
                    pa.arguments[k.strip()] = v.strip()
            cons = Construction(
                name=f"zh_{pred.lower()}",
                pattern=pattern,
                semantic_template=pa,
                language=Language.ZH,
                confidence=0.9,
                use_count=10,
                slot_names=slots,
            )
            self._add_construction(cons)

        for pattern, pred, args, slots in en_constructions:
            pa = PredicateArgument(predicate=pred)
            for a in args:
                if "=" in a:
                    k, v = a.split("=", 1)
                    pa.arguments[k.strip()] = v.strip()
            cons = Construction(
                name=f"en_{pred.lower()}",
                pattern=pattern,
                semantic_template=pa,
                language=Language.EN,
                confidence=0.9,
                use_count=10,
                slot_names=slots,
            )
            self._add_construction(cons)

        # ---- 构建快路径索引 ----
        self._rebuild_fast_index()

    def _add_construction(self, cons: Construction):
        """内部添加构式到索引"""
        self.constructions.append(cons)
        lang_key = cons.language.value
        if lang_key not in self.lang_index:
            self.lang_index[lang_key] = []
        self.lang_index[lang_key].append(cons)

    def _rebuild_fast_index(self):
        """重建快路径索引（关键词 → 构式）"""
        self.fast_patterns = {}
        for cons in self.constructions:
            # 提取模式中的关键词作为快路径索引
            # 中文：取第一个词
            # 英文：取动词
            if cons.language == Language.ZH:
                key = cons.pattern[0] if cons.pattern else ""
            else:
                key = cons.pattern.split()[0] if cons.pattern else ""
            if key:
                self.fast_patterns[key] = cons

    def add_construction(self, cons: Construction):
        """添加新构式（12.3 新构式归纳）"""
        self._add_construction(cons)
        self._rebuild_fast_index()

    def get_by_language(self, lang: Language) -> list[Construction]:
        """获取某语言的所有构式"""
        return self.lang_index.get(lang.value, [])

    def fast_match(self, tokens: list[str], lang: Language) -> Optional[Construction]:
        """
        快路径匹配（12.4 快路径，<5ms）

        通过关键词直接映射构式。
        """
        if not tokens:
            return None

        # 尝试关键词匹配
        first = tokens[0]
        cons = self.fast_patterns.get(first)
        if cons and cons.language == lang:
            return cons

        # 尝试完整模式匹配
        text = "".join(tokens) if lang == Language.ZH else " ".join(tokens)
        for cons in self.constructions:
            if cons.language != lang:
                continue
            if cons.pattern.replace(" ", "") == text.replace(" ", ""):
                return cons

        return None

    def slow_match(self, tokens: list[str], lang: Language,
                   lexicon: Lexicon) -> list[tuple[Construction, float]]:
        """
        慢路径匹配（完整解析，50ms+）

        自顶向下 + 自底向上双向约束传播（12.4）
        """
        results = []
        text = " ".join(tokens) if lang == Language.EN else "".join(tokens)

        for cons in self.constructions:
            if cons.language != lang:
                continue

            # 计算模式匹配得分（基于编辑距离）
            pattern_clean = cons.pattern.replace(" ", "")
            text_clean = text.replace(" ", "")

            # 编辑距离匹配（简化）
            score = self._pattern_match_score(pattern_clean, text_clean, cons.slot_names)
            if score > 0.3:
                results.append((cons, score))

        results.sort(key=lambda x: -x[1])
        return results

    def _pattern_match_score(self, pattern: str, text: str,
                              slots: list[str]) -> float:
        """计算模式匹配得分"""
        # 完全匹配
        if pattern == text:
            return 1.0

        # 替换槽位后的匹配
        if slots:
            # 用通配符替换槽位进行比较
            p_clean = pattern
            for s in slots:
                p_clean = p_clean.replace(s, "?")
            t_clean = text

            # 如果槽位替换后匹配
            if self._wildcard_match(p_clean, t_clean):
                return 0.9

        # 编辑距离匹配
        dist = self._edit_distance(pattern, text)
        max_len = max(len(pattern), len(text))
        if max_len == 0:
            return 0.0
        return 1.0 - (dist / max_len)

    def _wildcard_match(self, pattern: str, text: str) -> bool:
        """通配符匹配（? = 任意单个词/字）"""
        pi, ti = 0, 0
        while pi < len(pattern) and ti < len(text):
            if pattern[pi] == "?":
                pi += 1
                ti += 1  # 匹配一个字符
            elif pattern[pi] == text[ti]:
                pi += 1
                ti += 1
            else:
                return False
        return pi == len(pattern) and ti == len(text)

    @staticmethod
    def _edit_distance(s1: str, s2: str) -> int:
        """编辑距离计算"""
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )
        return dp[m][n]

    def count_use(self, cons_name: str):
        """增加构式使用计数（≥3 次固化）"""
        for cons in self.constructions:
            if cons.name == cons_name:
                cons.use_count += 1
                if cons.use_count >= NEW_CONSTRUCTION_THRESHOLD:
                    cons.confidence = min(1.0, cons.confidence + 0.1)
                break

    def retrieve_by_semantic(self, predicate: str, lang: Language) -> list[Construction]:
        """
        按语义谓词检索构式（12.5 生成流程）

        Args:
            predicate: 谓词名
            lang: 目标语言

        Returns:
            list[Construction]: 匹配的构式
        """
        results = []
        for cons in self.constructions:
            if (cons.language == lang and
                cons.semantic_template.predicate == predicate):
                results.append(cons)
        return results

    def to_dict(self) -> dict:
        return {
            "constructions": [c.to_dict() for c in self.constructions],
            "fast_patterns": list(self.fast_patterns.keys()),
            "construction_count": len(self.constructions),
        }


# =====================================================================
# 语义解析器（12.4.1 空间语义 + 谓词-论元提取）
# =====================================================================

class SemanticParser:
    """
    语义解析器

    职责：
      - 从构式匹配结果提取谓词-论元结构
      - 空间语义解析：对接 EnvAdapter state_representation()
      - 槽位绑定当前信念中的实体
    """

    def __init__(self, lexicon: Lexicon,
                 construction_lib: ConstructionLibrary):
        self.lexicon = lexicon
        self.construction_lib = construction_lib

    def extract_predicate_argument(self, text: str, tokens: list[str],
                                    construction: Construction,
                                    lang: Language) -> PredicateArgument:
        """
        从匹配的构式提取谓词-论元结构

        将构式模板中的槽位替换为实际文本。
        """
        pa = PredicateArgument(
            predicate=construction.semantic_template.predicate,
            arguments=dict(construction.semantic_template.arguments),
        )

        # 从文本提取槽位值
        for slot in construction.slot_names:
            # 在模式中定位槽位
            pattern = construction.pattern
            slot_idx = pattern.find(slot)
            if slot_idx >= 0:
                # 从对应位置提取实际值
                if lang == Language.ZH:
                    text_clean = text.replace(" ", "")
                    pattern_clean = pattern.replace(" ", "")
                    # 找到槽位前后的边界
                    before = pattern_clean[:slot_idx]
                    after = pattern_clean[slot_idx + len(slot):]
                    # 从文本中提取槽位值
                    start = len(before) if not before or before in text_clean else 0
                    remaining = text_clean[len(before):] if before in text_clean else text_clean
                    end = remaining.find(after) if after else len(remaining)
                    if end > 0:
                        slot_value = remaining[:end]
                    else:
                        slot_value = remaining
                else:
                    words = text.split()
                    pattern_words = pattern.split()
                    if slot in pattern_words:
                        si = pattern_words.index(slot)
                        if si < len(words):
                            slot_value = words[si]
                        else:
                            slot_value = slot
                    else:
                        slot_value = slot

                pa.arguments[slot] = slot_value.strip()

        return pa

    def resolve_anaphora(self, pa: PredicateArgument,
                          belief_context: dict) -> PredicateArgument:
        """
        指代消解：将代词（X, Y, 它, it）绑定当前信念实体

        Args:
            pa: 谓词-论元结构
            belief_context: 当前信念上下文 {entity_id: desc}

        Returns:
            PredicateArgument: 绑定后的结构
        """
        resolved = PredicateArgument(
            predicate=pa.predicate,
            arguments=dict(pa.arguments),
        )

        for role, value in pa.arguments.items():
            # 检查是否代词/未绑定
            is_pro = str(value) in ["X", "Y", "Z", "它", "他", "她", "it", "this", "that"]
            if is_pro and belief_context:
                # 取最近的主要实体
                entities = list(belief_context.keys())
                if entities:
                    resolved.arguments[role] = entities[0]

        return resolved


# =====================================================================
# 话语类型判定（12.4）
# =====================================================================

class UtteranceType(Enum):
    DECLARATIVE = "declarative"      # 陈述句 → 更新世界模型
    IMPERATIVE = "imperative"        # 祈使句 → 转化为目标
    INTERROGATIVE = "interrogative"  # 疑问句 → 信息增益查询


def classify_utterance(pa: PredicateArgument, parse_trees: list[ParseTree],
                       is_fast_path: bool) -> UtteranceType:
    """
    话语类型判定（12.4）

    Args:
        pa: 谓词-论元结构
        parse_trees: 解析树列表
        is_fast_path: 是否快路径

    Returns:
        UtteranceType
    """
    # 根据谓词判断
    pred = pa.predicate
    if pred in ("QUERY_ID", "QUERY"):
        return UtteranceType.INTERROGATIVE
    if pred in ("MOVE", "GO_TO", "TAKE", "PUT", "FORBID"):
        return UtteranceType.IMPERATIVE
    if pred in ("GREET", "AFFIRM", "NEGATE"):
        return UtteranceType.DECLARATIVE

    # 根据解析树结构判断
    if parse_trees:
        best = parse_trees[0]
        if best.symbol == "S":
            # 检查子节点结构
            for child in best.children:
                if isinstance(child, ParseTree):
                    if child.symbol == "VP" and hasattr(child, 'is_imperative'):
                        return UtteranceType.IMPERATIVE

    return UtteranceType.DECLARATIVE


# =====================================================================
# 语言引擎（主线类）
# =====================================================================

class LanguageEngine:
    """
    语言引擎（V8 M13，第 12 章）

    能力：会听、会说、会思考（内心独白）
    架构：符号系统，非 LLM

    接线：
      J38（词/构式输入） → parse() → J34（SchemaInstance）
      J35（意图/信念） → generate() → J36（文本）
      think_aloud() → 反思回路

    用法：
        engine = LanguageEngine()
        result = engine.parse("把杯子放到桌上", belief)
        text = engine.generate(intent)
        reflection = engine.think_aloud(thought)
    """

    def __init__(self, schema_lib=None):
        # ---- 语法与构式 ----
        self.lexicon = Lexicon()
        self.grammar_zh = PCFGGrammar()
        self.grammar_en = PCFGGrammar()
        self.constructions = ConstructionLibrary()

        # ---- 语义解析 ----
        self.semantic_parser = SemanticParser(self.lexicon, self.constructions)

        # ---- J34 图式库注入（2026-08-23 修复：language_engine → schema_lib 半接） ----
        # 可选注入；None 时行为与旧版完全一致（不落地图式，不报错）。
        self.schema_lib = schema_lib

        # ---- 双语状态 ----
        self.current_language: Language = Language.ZH
        self.recent_languages: list[Language] = []  # 最近 N 句的语言

        # ---- 路径统计 ----
        self.fast_path_count = 0
        self.slow_path_count = 0

        # ---- 空间语义解析（EnvAdapter 路由） ----
        self.spatial_context: Optional[dict] = None

        # ---- 初始化内置词汇 ----
        self._init_lexicon()

    def attach_schema_lib(self, schema_lib) -> None:
        """J34：运行期注入 schema_lib（不重建引擎，幂等）。"""
        self.schema_lib = schema_lib

    def _learn_construction_schema(self, predicate: str, slots: list[str],
                                   lang: Language) -> None:
        """
        J34：把慢路径命中的谓词-构式落地 schema_lib（图式入库）。

        只写不读、失败静默（图式库不可用不是语言理解的失败条件）。
        schema_id = "lang:{predicate}"，slots = 构式槽位，与既有图式命名空间不冲突。
        """
        if self.schema_lib is None:
            return
        try:
            from schema_lib import Schema, DOMAIN_UNVERIFIED
            sid = f"lang:{predicate}"
            if self.schema_lib.get_schema(sid) is not None:
                return  # 已入库（幂等）
            labels = {"zh": predicate, "en": predicate}
            schema = Schema(
                schema_id=sid,
                slots={s: "any" for s in slots} if slots else {},
                relations=[],
                domain=DOMAIN_UNVERIFIED,
                labels=labels,
                timestamp=time.time(),
            )
            self.schema_lib.add_schema(schema)
        except Exception:
            # 图式库注入点失败不阻断语言理解（J34 降级安全）
            pass

    def _init_lexicon(self):
        """初始化基础词汇表"""
        # 中文词汇
        zh_words = [
            ("把", "prep"), ("放到", "verb"), ("杯子", "noun", "schema:cup"),
            ("桌子", "noun", "schema:table"), ("比", "prep"), ("更", "adv"),
            ("不要", "aux"), ("去", "verb"), ("拿", "verb"), ("是", "verb"),
            ("不是", "verb"), ("什么", "pron"), ("这", "pron"), ("那", "pron"),
            ("你好", "interj"), ("谢谢", "interj"), ("好的", "interj"),
            ("我", "pron"), ("你", "pron"), ("它", "pron"), ("的", "part"),
            ("在", "prep"), ("上", "prep"), ("下", "prep"), ("里", "prep"),
        ]
        for w in zh_words:
            word = w[0]
            pos = w[1]
            schema_ref = w[2] if len(w) > 2 else ""
            self.lexicon.add_word(word, Language.ZH, pos, schema_ref)

        # 英文词汇
        en_words = [
            ("put", "verb"), ("on", "prep"), ("cup", "noun", "schema:cup"),
            ("table", "noun", "schema:table"), ("more", "adv"), ("than", "prep"),
            ("don't", "aux"), ("go", "verb"), ("take", "verb"), ("is", "verb"),
            ("what", "pron"), ("this", "pron"), ("that", "pron"),
            ("hello", "interj"), ("thank", "verb"), ("yes", "interj"),
            ("no", "interj"), ("i", "pron"), ("you", "pron"), ("it", "pron"),
            ("to", "prep"), ("the", "det"), ("a", "det"), ("in", "prep"),
        ]
        for w in en_words:
            word = w[0]
            pos = w[1]
            schema_ref = w[2] if len(w) > 2 else ""
            self.lexicon.add_word(word, Language.EN, pos, schema_ref)

        # ---- 初始化 PCFG 文法 ----
        self._init_grammars()

    def _init_grammars(self):
        """初始化 PCFG 文法规则（中英文各一套）"""
        # 中文文法
        zh_rules = [
            ("S", ["NP", "VP"], 0.5),
            ("S", ["VP"], 0.3, True),  # 祈使句
            ("S", ["NP"], 0.2),
            ("NP", ["N"], 0.5),
            ("NP", ["Det", "N"], 0.3),
            ("NP", ["Pron"], 0.2),
            ("VP", ["V", "NP"], 0.4),
            ("VP", ["V", "NP", "PP"], 0.3),
            ("VP", ["Aux", "VP"], 0.2),
            ("VP", ["V"], 0.1),
            ("PP", ["P", "NP"], 1.0),
        ]
        for rule in zh_rules:
            lhs, rhs, prob = rule[0], rule[1], rule[2]
            is_imp = rule[3] if len(rule) > 3 else False
            self.grammar_zh.add_rule(lhs, rhs, prob, is_imp)

        # 英文文法
        en_rules = [
            ("S", ["NP", "VP"], 0.6),
            ("S", ["VP"], 0.3, True),  # imperative
            ("S", ["NP"], 0.1),
            ("NP", ["Det", "N"], 0.5),
            ("NP", ["Pron"], 0.3),
            ("NP", ["N"], 0.2),
            ("VP", ["V", "NP"], 0.4),
            ("VP", ["V", "NP", "PP"], 0.3),
            ("VP", ["Aux", "VP"], 0.2),
            ("VP", ["V"], 0.1),
            ("PP", ["P", "NP"], 1.0),
        ]
        for rule in en_rules:
            lhs, rhs, prob = rule[0], rule[1], rule[2]
            is_imp = rule[3] if len(rule) > 3 else False
            self.grammar_en.add_rule(lhs, rhs, prob, is_imp)

    # =================================================================
    # 语言切换（12.8 ③）
    # =================================================================

    def _update_language(self, tokens: list[str]):
        """更新会话语言（最近 3 句统计）"""
        detected = self.lexicon.detect_language(tokens)
        self.recent_languages.append(detected)
        if len(self.recent_languages) > BILINGUAL_SWITCH_WINDOW:
            self.recent_languages.pop(0)

        if self.recent_languages:
            # 主导语言统计
            counts = {lang.value: 0 for lang in Language}
            for lang in self.recent_languages:
                counts[lang.value] = counts.get(lang.value, 0) + 1
            max_count = max(counts.values())
            # 并列时取最近一句的语言（切换跟随 ≤2 句）
            ties = [k for k, v in counts.items() if v == max_count]
            if len(ties) == 1:
                dominant = ties[0]
            else:
                dominant = self.recent_languages[-1].value
            self.current_language = Language(dominant)

    # =================================================================
    # 理解流程（12.4 听/读）
    # =================================================================

    def parse(self, utterance: str, belief: Optional[dict] = None
              ) -> dict:
        """
        语言理解（J38 接线点）

        流程：词法切分 → 快慢路径分流 → 构式匹配
              → 谓词-论元结构 → 图式实例化 → 话语类型判定

        Args:
            utterance: 输入文本
            belief: 当前信念上下文（图式实例绑定用）

        Returns:
            dict: {
                "schema_instance": SchemaInstance 或 None,
                "predicate_argument": PredicateArgument,
                "utterance_type": UtteranceType,
                "language": Language,
                "parse_trees": list[ParseTree],
                "path": "fast" | "slow",
                "confidence": float,
            }
        """
        # ---- 词法切分 ----
        tokens = self.lexicon.tokenize(utterance)
        self._update_language(tokens)
        lang = self.current_language

        # ---- 快慢路径分流（12.4） ----
        fast_construction = self.constructions.fast_match(tokens, lang)

        if fast_construction and fast_construction.confidence >= FAST_PATH_MIN_CONFIDENCE:
            # 快路径
            self.fast_path_count += 1
            pa = self.semantic_parser.extract_predicate_argument(
                utterance, tokens, fast_construction, lang
            )
            parse_trees = []
            path = "fast"
            confidence = fast_construction.confidence
            self.constructions.count_use(fast_construction.name)
        else:
            # 慢路径
            self.slow_path_count += 1
            slow_results = self.constructions.slow_match(tokens, lang, self.lexicon)

            if slow_results:
                best_cons, score = slow_results[0]
                pa = self.semantic_parser.extract_predicate_argument(
                    utterance, tokens, best_cons, lang
                )
                # PCFG 解析
                grammar = self.grammar_zh if lang == Language.ZH else self.grammar_en
                parse_trees = grammar.parse(tokens)
                path = "slow"
                confidence = score
                self.constructions.count_use(best_cons.name)
                # J34：慢路径命中新构式 → 图式入库（schema_lib 注入时生效）
                self._learn_construction_schema(pa.predicate, best_cons.slot_names, lang)
            else:
                pa = PredicateArgument(predicate="UNKNOWN")
                parse_trees = []
                path = "slow"
                confidence = 0.0

        # ---- 指代消解 ----
        if belief:
            pa = self.semantic_parser.resolve_anaphora(pa, belief)

        # ---- 话语类型判定 ----
        utt_type = classify_utterance(pa, parse_trees, path == "fast")

        # ---- 构建结果 ----
        result = {
            "predicate_argument": pa,
            "utterance_type": utt_type,
            "language": lang,
            "tokens": tokens,
            "parse_trees": parse_trees,
            "path": path,
            "confidence": confidence,
        }

        return result

    # =================================================================
    # 生成流程（12.5 说）
    # =================================================================

    def generate(self, intent: dict, lang: Optional[Language] = None) -> str:
        """
        语言生成（J35 接线点）

        流程：意图 → 选择图式实例 → 构式检索(语义→形式)
              → 线性化为词序列(文法约束) → 词汇化(槽位→具体词)

        Args:
            intent: 意图/信念摘要 dict
                {"predicate": str, "arguments": dict, ...}
            lang: 目标语言（默认当前语言）

        Returns:
            str: 生成的文本
        """
        target_lang = lang or self.current_language

        # ---- 提取谓词 ----
        predicate = intent.get("predicate", "UNKNOWN")
        arguments = intent.get("arguments", {})

        # ---- 构式检索（语义→形式） ----
        cons_list = self.constructions.retrieve_by_semantic(predicate, target_lang)

        if not cons_list:
            # 无匹配构式 → 默认输出
            if predicate == "GREET":
                return "你好" if target_lang == Language.ZH else "hello"
            return f"[{predicate}: {arguments}]"

        # 取最高置信度构式
        best_cons = cons_list[0]

        # ---- 线性化：槽位填入 ----
        text = best_cons.pattern
        for slot in best_cons.slot_names:
            slot_value = arguments.get(slot, slot)
            text = text.replace(slot, str(slot_value), 1)

        return text

    # =================================================================
    # 内部语言（12.6 思考的载体）
    # =================================================================

    def think_aloud(self, thought: dict) -> dict:
        """
        内心独白（12.6 反思回路）

        离线模式：把中间状态 verbalize → 再解析回图式

        Args:
            thought: 中间状态 dict（信念/困惑/候选）

        Returns:
            dict: {
                "verbalized": str,
                "reparsed": dict（解析结果）,
                "reflection": str（反思文本）
            }
        """
        # ---- Verbalize：将状态转为语言 ----
        content = thought.get("content", "")
        mode = thought.get("mode", "observe")

        if mode == "confusion":
            verbalized = f"我不确定{content}"
        elif mode == "discovery":
            verbalized = f"我发现{content}"
        elif mode == "plan":
            verbalized = f"我可以{content}"
        else:
            verbalized = str(content)

        # ---- 再解析回图式 ----
        reparsed = self.parse(verbalized, belief=thought.get("belief"))

        # ---- 反思文本 ----
        reflection = f"[内省] {verbalized}"

        return {
            "verbalized": verbalized,
            "reparsed": reparsed,
            "reflection": reflection,
        }

    # =================================================================
    # 空间语义解析（12.4.1）
    # =================================================================

    def set_spatial_context(self, state_repr: dict):
        """
        设置空间上下文（来自 EnvAdapter state_representation()）

        Args:
            state_repr: {
                "rep_type": str,
                "payload": dict,
                "self_pose": dict,
            }
        """
        self.spatial_context = state_repr

    def resolve_spatial_reference(self, pa: PredicateArgument) -> PredicateArgument:
        """
        空间指代解析（对接空间语义）

        将 "ON(Y)", "IN(Z)" 等空间关系映射到 EnvAdapter
        的 state_representation() 中的实际位置。
        """
        if self.spatial_context is None:
            return pa

        resolved = PredicateArgument(
            predicate=pa.predicate,
            arguments=dict(pa.arguments),
        )

        for role, value in pa.arguments.items():
            value_str = str(value)
            # 检测空间关系模板：ON(X), IN(X), UNDER(X) 等
            if value_str.startswith("ON(") or value_str.startswith("IN(") or \
               value_str.startswith("UNDER(") or value_str.startswith("BESIDE("):
                # 提取目标实体
                target = value_str[value_str.index("(")+1:value_str.index(")")]
                spatial_repr = {
                    "relation": value_str[:value_str.index("(")],
                    "target": target,
                }
                resolved.arguments[role] = spatial_repr

        return resolved

    # =================================================================
    # 系统操作
    # =================================================================

    def get_stats(self) -> dict:
        """返回语言引擎统计"""
        return {
            "vocabulary_size": len(self.lexicon.entries),
            "constructions": len(self.constructions.constructions),
            "grammar_rules_zh": len(self.grammar_zh.rules),
            "grammar_rules_en": len(self.grammar_en.rules),
            "current_language": self.current_language.value,
            "fast_path_count": self.fast_path_count,
            "slow_path_count": self.slow_path_count,
        }

    def to_dict(self) -> dict:
        """序列化（用于检查点）"""
        return {
            "lexicon": self.lexicon.to_dict(),
            "grammar_zh": self.grammar_zh.to_dict(),
            "grammar_en": self.grammar_en.to_dict(),
            "constructions": self.constructions.to_dict(),
            "current_language": self.current_language.value,
            "stats": self.get_stats(),
        }


# =====================================================================
# 快捷函数
# =====================================================================

def create_language_engine(schema_lib=None) -> LanguageEngine:
    """创建标准配置的语言引擎（可选注入 schema_lib，J34）"""
    return LanguageEngine(schema_lib=schema_lib)