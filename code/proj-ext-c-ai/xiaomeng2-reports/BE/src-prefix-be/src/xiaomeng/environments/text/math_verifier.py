# -*- coding: utf-8 -*-
"""环境侧的**独立数学验证器**：主体产出一串符号，由它判定对错。

这正是今天屏幕身体的像素验证器所扮演的角色，只不过语义换成了算术：

- **验证规则完全在本模块**（环境侧）。主体核心只收到一个结论
  （``VERIFIED`` / ``FAILED`` / ``INCONCLUSIVE`` + 理由），永远不知道规则，
  也**不能自证**——主体侧没有任何算式解析、模板或词表；
- 它自己**做算术**：从原始码位流里认出"当前这道题"，算出规范答案，再和主体
  产出到汇聚处的符号序列逐符号比较；
- **错误产出绝不成为成功**：产出序列一旦不可能等于规范答案（不是它的前缀），
  判定就是 ``FAILED``；没有产出或仍是前缀时是 ``INCONCLUSIVE``（尚未完成），
  绝不算成功。

**它认识什么**（全部是环境中立词汇，不含任务/数据集特化）

- 语句 = 源流里一段**极大**的"算式字符"序列，其内容恰好是
  ``<整数><运算符><整数>``。算式字符 = 十进制数字 + 显式声明的运算符 + 数字
  字面量的延续字符（小数点 ``.``）。因此被 JSON 标点、引号、空格、换行、其它
  文字包围的完整算式都能被识别（例如 ``{"x": 7+5,``），而**不完整**的碎片不会
  被识别：``2026-08``（前导零）、``6-2-1``（两个运算符）、``1.5+0.3``（小数
  字面量整体被拒绝）、``1e-5``、``+7``、``7+`` 都不构成语句。这是纯语法规则：
  没有词表、没有答案表，也不解释任何词的含义；
- 运算符集合显式声明（默认 ``+ - *``），操作数位数上限显式声明；
- 规范答案是十进制字符串（无前导零；负号原样保留）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "DEFAULT_OPERATORS",
    "DEFAULT_OPERAND_DIGIT_LIMIT",
    "MathIndependentVerifier",
    "MathProblem",
    "MATH_VERIFIER_ID",
]

MATH_VERIFIER_ID = "xiaomeng.environments.text.math_verifier.MathIndependentVerifier"
DEFAULT_OPERATORS: tuple[str, ...] = ("+", "-", "*")
DEFAULT_OPERAND_DIGIT_LIMIT = 9

_DIGITS = frozenset("0123456789")
_WHITESPACE = frozenset(" \t\r\n\v\f")
# 数字字面量的延续字符：它们可以出现在一个数内部，因此**不能**充当算式段的
# 边界。把它们算进"算式字符"，像 ``1.5+0.3`` 这样的十进制表达式就会成为一个
# 整体段并因"操作数不是规范十进制整数"被拒绝，而不会被切出 ``5+0`` 这种由
# 碎片拼出来的假语句。（这仍然只是语法，不涉及任何词表或语义。）
_NUMERIC_CONTINUATION = frozenset(".")


@dataclass(frozen=True)
class MathProblem:
    """一道从原始流里识别出的题（环境侧语义；身份可复算）。"""

    problem_index: int
    left: int
    operator: str
    right: int
    source_position: int

    @property
    def problem_id(self) -> str:
        digest = hashlib.sha256(
            f"math-problem-v1|{self.problem_index}|{self.left}|{self.operator}|"
            f"{self.right}".encode("utf-8")).hexdigest()
        return f"math-problem:{self.problem_index}:{digest[:16]}"

    @property
    def statement(self) -> str:
        return f"{self.left}{self.operator}{self.right}"


class MathIndependentVerifier:
    """环境自己的算术 + 判定规则（纯函数式；不写任何文件、不改任何状态）。"""

    def __init__(self, *, operators: Sequence[str] = DEFAULT_OPERATORS,
                 operand_digit_limit: int = DEFAULT_OPERAND_DIGIT_LIMIT) -> None:
        operator_set = tuple(str(item) for item in operators)
        if not operator_set or any(len(item) != 1 or item in _DIGITS | _WHITESPACE
                                   for item in operator_set):
            raise ValueError(
                "operators must be non-empty single-character operator tokens")
        if len(set(operator_set)) != len(operator_set):
            raise ValueError("operators cannot contain duplicates")
        if isinstance(operand_digit_limit, bool) or not isinstance(
                operand_digit_limit, int) or operand_digit_limit < 1:
            raise ValueError("operand_digit_limit must be a positive integer")
        self.operators = operator_set
        self.operand_digit_limit = int(operand_digit_limit)

    # -- 环境侧语义：从原始码位流识别语句 -----------------------------------
    @property
    def token_carry_limit(self) -> int:
        """一个语句**段**可能的最大长度（由声明的位数上限推导）。

        语句段形如 ``<整数><运算符><整数>``：两侧操作数各不超过
        ``operand_digit_limit`` 位、运算符一位。比这更长的算式字符段不可能是本
        验证器认识的语句（没有任何切分能把它变成一条完整语句），因此跨越解码
        分段时只需要保留这么长的尾部。
        """
        return 2 * int(self.operand_digit_limit) + 2

    def split_complete_prefix(self, text: str) -> tuple[str, str]:
        """``(complete, carry)``：可安全扫描的前缀 + 结尾未完成的**算式段**。

        解码按块进行，一个语句段可能正好被块的边界切开（``"7+"`` / ``"5"``）。
        两个半段各自都不成语句，如果把它们当作两段独立文字扫描，这道题就被**无声
        丢掉**。本方法把"未完成的尾部算式段"显式交还给调用方，让它与下一段拼接后
        再扫描：段的边界规则只在本验证器里有一份，调用方不重新实现它。

        尾部保留的是**算式字符**（数字 / 运算符 / 数字延续字符）的极大后缀，而
        不是"最后一个空白之后的一切"：后者在一条没有空白的 JSON 片段里会把整段
        都当成未完成记号，从而让其中已经完整的语句被推迟甚至按长度上限丢弃。
        """
        if not isinstance(text, str):
            raise TypeError("split_complete_prefix requires raw text")
        alphabet = _DIGITS | _NUMERIC_CONTINUATION | frozenset(self.operators)
        cursor = len(text)
        while cursor > 0 and text[cursor - 1] in alphabet:
            cursor -= 1
        return text[:cursor], text[cursor:]

    def problems_in(self, text: str, *, start_index: int = 0,
                    position_offset: int = 0) -> tuple[MathProblem, ...]:
        """把一段原始文字扫成语句序列（环境自己的规则，主体不认识它）。

        一段"算式字符"（数字 + 声明运算符 + 数字延续字符，见
        :data:`_NUMERIC_CONTINUATION`）构成一个**极大段**；只有当整段恰好是
        ``<整数><运算符><整数>`` 时它才是一道语句。段边界由任何其它字符构成
        （JSON 标点、引号、空白、换行、其它文字），因此算式被标记包围时照样
        识别，而段的**内部**绝不被切开：小数、日期、多运算符表达式不是语句，
        也绝不会被切出碎片冒充语句。
        """
        if not isinstance(text, str):
            raise TypeError("math scanner requires raw text")
        alphabet = _DIGITS | _NUMERIC_CONTINUATION | frozenset(self.operators)
        problems: list[MathProblem] = []
        index = start_index
        cursor = 0
        length = len(text)
        while cursor < length:
            while cursor < length and text[cursor] not in alphabet:
                cursor += 1
            start = cursor
            while cursor < length and text[cursor] in alphabet:
                cursor += 1
            if cursor == start:
                break
            token = text[start:cursor]
            parsed = self._parse_token(token)
            if parsed is not None:
                left, operator, right = parsed
                problems.append(MathProblem(
                    problem_index=index, left=left, operator=operator, right=right,
                    source_position=position_offset + start))
                index += 1
        return tuple(problems)

    def parse_statement_token(self, token: str) -> tuple[int, str, int] | None:
        """把一个**整段**解析成 ``(左, 运算符, 右)``；不构成语句就返回 ``None``。

        这是 :meth:`_parse_token` 的公开入口（同一份实现，不复制规则）：链式题的
        环境侧扫描器要用**同一个**语句解析规则拆出第一道语句，绝不自带第二份
        语法。它不改变任何既有判定语义，只是把既有私有规则显式声明出来。
        """
        if not isinstance(token, str):
            raise TypeError("parse_statement_token requires raw text")
        return self._parse_token(token)

    def _parse_token(self, token: str) -> tuple[int, str, int] | None:
        """把一个**整段**解析成 (左, 运算符, 右)；不构成语句就返回 None。

        运算符必须是段内唯一的分割点，且左右两侧都是该段自身的全部内容——这
        正是"整段就是一个完整算式"的形式化：任何多余字符（第二个运算符、小数点、
        前导零、超长操作数）都会让整段被拒绝，绝不从段里截取子串。
        """
        for position, char in enumerate(token):
            if char not in self.operators or position == 0 or position == len(token) - 1:
                continue
            head, tail = token[:position], token[position + 1:]
            left = self._operand(head)
            right = self._operand(tail)
            if left is None or right is None:
                continue
            return left, char, right
        return None

    def _operand(self, token: str) -> int | None:
        if not token or len(token) > self.operand_digit_limit:
            return None
        if any(char not in _DIGITS for char in token):
            return None
        if len(token) > 1 and token[0] == "0":
            return None  # 前导零不是规范十进制写法（声明的规则）
        return int(token)

    # -- 独立算术 -------------------------------------------------------------
    def canonical_answer(self, problem: MathProblem) -> str:
        """验证器**自己**算出的规范答案（十进制字符串，无前导零）。"""
        if not isinstance(problem, MathProblem):
            raise TypeError("canonical_answer requires a MathProblem")
        if problem.operator == "+":
            value = problem.left + problem.right
        elif problem.operator == "-":
            value = problem.left - problem.right
        elif problem.operator == "*":
            value = problem.left * problem.right
        else:  # pragma: no cover - 构造时已限制
            raise ValueError(
                f"operator {problem.operator!r} is outside the declared set "
                f"{self.operators!r}")
        return str(value)

    # -- 独立判定 -------------------------------------------------------------
    def judge(self, problem: MathProblem,
              produced: Iterable[int]) -> tuple[str, str]:
        """判定主体产出的一串符号： ``(status, reason)``。

        - 产出为空 → ``INCONCLUSIVE``（还没有产出）；
        - 产出 == 规范答案 → ``VERIFIED``；
        - 产出是规范答案的严格前缀 → ``INCONCLUSIVE``（尚未答完）；
        - 其它 → ``FAILED``（**错误产出绝不是成功**）。
        """
        if not isinstance(problem, MathProblem):
            raise TypeError("judge requires a MathProblem")
        symbols = tuple(produced)
        answer = self.canonical_answer(problem)
        if not symbols:
            return "INCONCLUSIVE", (
                f"no symbol has been produced for the current statement "
                f"{problem.statement!r}; nothing can be judged yet")
        text = "".join(chr(int(code_point)) for code_point in symbols)
        if text == answer:
            return "VERIFIED", (
                f"produced symbols {text!r} equal the independently computed "
                f"result {answer!r} of {problem.statement!r}")
        if answer.startswith(text):
            return "INCONCLUSIVE", (
                f"produced symbols {text!r} are a strict prefix of the "
                f"independently computed result {answer!r}; the answer is not "
                "complete yet")
        return "FAILED", (
            f"produced symbols {text!r} diverge from the independently computed "
            f"result {answer!r} of {problem.statement!r}; a wrong production is "
            "never counted as success")


def verifier_declaration(*, operators: Sequence[str] = DEFAULT_OPERATORS,
                         operand_digit_limit: int = DEFAULT_OPERAND_DIGIT_LIMIT,
                         ) -> dict[str, object]:
    """验证器身份的只读声明（写进描述符 metadata 与验证证据）。"""
    return {
        "verifier_id": MATH_VERIFIER_ID,
        "operators": list(operators),
        "operand_digit_limit": int(operand_digit_limit),
        "answer_form": "canonical decimal string (no leading zeros)",
        "statuses": ["VERIFIED", "FAILED", "INCONCLUSIVE"],
        "task_credit": False,
        "note": ("the verifier computes the answer itself and judges the subject's "
                 "produced symbol sequence; the subject side contains no equation "
                 "parsing, template or vocabulary"),
    }
