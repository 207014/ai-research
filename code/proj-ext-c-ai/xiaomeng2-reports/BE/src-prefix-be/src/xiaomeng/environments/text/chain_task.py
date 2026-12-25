# -*- coding: utf-8 -*-
"""环境侧的**两步链式题**：同一窗口里连续两道语句，第二道依赖第一道的结果。

这是"推理路线"第二阶段的**任务侧**形态（不是主体规则）：环境声明一种新的题形，
它**只**由环境自己验证，主体侧不认识它——就像主体不认识算式一样。

**链的写法**（分隔符与"上一个结果"记号都是**环境声明**的，主体侧不许硬编码）

    <第一道语句><分隔><上一个结果记号><第二步运算符><第二步右操作数>

例如分隔 ``";"``、记号 ``"?"`` 时，``3+4;?-2`` 是：

- 第一步：``3+4``，规范答案 ``A = 7``（环境自己算）；
- 第二步：``A - 2``，规范答案 ``B = 5``（环境自己算，**左操作数取自环境自己的
  ``A``，绝不是主体写出来的任何符号**）；
- 主体的产出序列：先写 ``7``，再写 ``5``（``A`` 与 ``B`` 都是环境算出来的十进制
  字符串，一位数答案时各占一个符号）。

**判定规则**（与既有"严格前缀"语义同源，只是答案串换成了两步的规范答案串
``A`` + ``B``）

- 产出 == ``A`` + ``B`` → ``VERIFIED``（两步都对且顺序正确）；
- 产出是 ``A`` + ``B`` 的**严格前缀** → ``INCONCLUSIVE``：其中"产出恰好 == ``A``"
  就是声明的情形"第一步对、第二步尚未写完"——**只有第一步对绝不算成功**；
- 其它 → ``FAILED``（第一步错、或第二步写错，理由里逐字写清是哪一步）。

**红线**（本模块只做两件事，且都不许越界）

1. 环境**绝不把第一步的答案印出来、也绝不替主体算出中间结果**：链文本里只有
   记号 ``?``，没有 ``A`` 的十进制写法；``A`` 只在环境侧由第一道语句自己算出，
   主体侧的观察里没有任何地方出现它；
2. 第二道题的规范答案**只用环境自己的** ``A`` 计算（:meth:`ChainTaskScanner.tasks_in`
   是 (文本, 验证器, 声明) 的纯函数，**读不到汇聚处、读不到主体的产出**），因此
   "主体写了什么"在结构上不可能进入第二步的算术。

**失败闭合**：链的记号、分隔符、运算结果不成立（例如第一步答案为负、第二步右
操作数不是规范十进制整数）时，那一段文字**不是**一道链式题——它被如实跳过，绝
不猜一个近似解；声明本身不合法（缺项、与运算符/数字冲突）时**拒绝启动**。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from xiaomeng.environments.text.math_verifier import (
    MathIndependentVerifier,
    MathProblem,
)

__all__ = [
    "CHAIN_TASK_MECHANISM_ID",
    "DECLARED_CHAIN_TASKS",
    "DEFAULT_CHAIN_SEPARATOR",
    "DEFAULT_CHAIN_PREVIOUS_RESULT_TOKEN",
    "ChainTaskError",
    "ChainTaskDeclaration",
    "MathChainTask",
    "ChainTaskScanner",
    "chain_task_declaration",
    "task_index",
]

# 本环境**已声明**的两步链式题机制 id（唯一一个；未知取值一律失败闭合）。
CHAIN_TASK_MECHANISM_ID = "math-chain-two-step-v1"
DECLARED_CHAIN_TASKS: tuple[str, ...] = (CHAIN_TASK_MECHANISM_ID,)

# 声明记号与分隔符的缺省值（两者都必须在显式声明里给出，这里只是缺省常量）。
DEFAULT_CHAIN_SEPARATOR = ";"
DEFAULT_CHAIN_PREVIOUS_RESULT_TOKEN = "?"

_DIGITS = frozenset("0123456789")
_WHITESPACE = frozenset(" \t\r\n\v\f")
# 数字字面量的延续字符（与基础验证器同一份声明）。
_NUMERIC_CONTINUATION = frozenset(".")


class ChainTaskError(ValueError):
    """链式题声明不成立：拒绝启动，绝不猜一个能跑的写法。"""


@dataclass(frozen=True)
class ChainTaskDeclaration:
    """一次运行里**声明**的链式题写法（纯数据；主体核心从不读取它的字段）。"""

    mechanism: str
    separator: str
    previous_result_token: str
    operators: tuple[str, ...]
    operand_digit_limit: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "separator": self.separator,
            "previous_result_token": self.previous_result_token,
            "rendered_form": (
                "<first statement><separator><previous result token>"
                "<second operator><second right operand>"),
            "operators": list(self.operators),
            "operand_digit_limit": int(self.operand_digit_limit),
            "canonical_answer_form": (
                "concat(canonical answer of the first statement, canonical answer "
                "of the second statement), both canonical decimal strings"),
            "second_left_operand": "the environment's own canonical answer of the "
                                   "first statement (never the subject's production)",
            "statuses": ["VERIFIED", "FAILED", "INCONCLUSIVE"],
            "first_step_alone": "never VERIFIED (a strict prefix is INCONCLUSIVE)",
            "task_credit": False,
            "declared_by": "text-environment-body",
            "note": ("the environment recognises and verifies both steps itself; the "
                     "subject side contains no chain parsing, no separator constant "
                     "and no vocabulary, and the first step's answer is never "
                     "printed in the stream"),
        }


def _validate_marker(value: Any, *, name: str, operators: Sequence[str]) -> str:
    """校验一个**记号的声明**：单字符、不属于数字/运算符/空白/小数点。"""
    if not isinstance(value, str) or len(value) != 1:
        raise ChainTaskError(
            f"{name} must be exactly one character (got {value!r}); a declared "
            "marker is never silently dropped or trimmed")
    reserved = _DIGITS | _WHITESPACE | _NUMERIC_CONTINUATION | frozenset(operators)
    if value in reserved:
        raise ChainTaskError(
            f"{name} must not collide with digits, whitespace, the numeric "
            f"continuation '.' or the declared operators (got {value!r}); a marker "
            "that can appear inside a statement would make the token boundaries "
            "ambiguous")
    return value


def _resolve_declaration(
    *, mechanism: Any, separator: Any, previous_result_token: Any,
    operators: Sequence[str], operand_digit_limit: int,
) -> ChainTaskDeclaration:
    if mechanism not in DECLARED_CHAIN_TASKS:
        raise ChainTaskError(
            f"chain task mechanism must be one of {list(DECLARED_CHAIN_TASKS)} "
            f"(got {mechanism!r}); an unknown mechanism never falls back to another "
            "task form")
    if separator is None or previous_result_token is None:
        raise ChainTaskError(
            "declaring the chain task mechanism requires both 'separator' and "
            "'previous_result_token' (a half declaration is refused instead of "
            "being completed with a default)")
    resolved_separator = _validate_marker(
        separator, name="separator", operators=operators)
    resolved_token = _validate_marker(
        previous_result_token, name="previous_result_token", operators=operators)
    if resolved_separator == resolved_token:
        raise ChainTaskError(
            "separator and previous_result_token must differ "
            f"(both are {resolved_separator!r})")
    return ChainTaskDeclaration(
        mechanism=str(mechanism), separator=resolved_separator,
        previous_result_token=resolved_token,
        operators=tuple(str(item) for item in operators),
        operand_digit_limit=int(operand_digit_limit))


@dataclass(frozen=True)
class MathChainTask:
    """一道从原始流里识别出的**两步链式题**（环境侧语义；身份可复算）。

    ``second_operands`` 是 ``(A, op2, c)``：``A`` 是环境自己算出的第一步答案。
    """

    chain_index: int
    first: MathProblem
    second_operands: tuple[int, str, int]
    source_position: int
    separator: str
    previous_result_token: str

    @property
    def second_statement(self) -> str:
        left, operator, right = self.second_operands
        return f"{left}{operator}{right}"

    @property
    def rendered(self) -> str:
        """流里**印出来的**链文本：第二步的左操作数是记号，不是答案。"""
        left, operator, right = self.second_operands
        return (f"{self.first.statement}{self.separator}"
                f"{self.previous_result_token}{operator}{right}")

    @property
    def statement(self) -> str:
        """链在观察里的语句文本（与 ``rendered`` 同一串；只有记号、没有答案）。"""
        return self.rendered

    @property
    def chain_id(self) -> str:
        left, operator, right = self.second_operands
        digest = hashlib.sha256(
            f"math-chain-v1|{self.chain_index}|{self.first.statement}|"
            f"{left}|{operator}|{right}".encode("utf-8")).hexdigest()
        return f"math-chain:{self.chain_index}:{digest[:16]}"

    @property
    def problem_id(self) -> str:
        """链式题的身份（与 ``chain_id`` 同一份；证据/审计里的题身份）。"""
        return self.chain_id


@dataclass(frozen=True)
class _ChainStepOutcome:
    status: str
    reason: str


class ChainTaskScanner:
    """链式题的识别（纯函数）+ 两步判定（纯函数）。

    识别与判定都**只**用 (原始文字, 验证器, 声明)：没有汇聚处、没有产出、没有
    任何主体侧状态，因此"第二步用主体写出来的东西算"在结构上不可能发生。
    """

    def __init__(self, verifier: MathIndependentVerifier,
                 declaration: ChainTaskDeclaration) -> None:
        if not isinstance(verifier, MathIndependentVerifier):
            raise TypeError("chain scanner requires a MathIndependentVerifier")
        if not isinstance(declaration, ChainTaskDeclaration):
            raise TypeError("chain scanner requires a ChainTaskDeclaration")
        self.verifier = verifier
        self.declaration = declaration
        base = verifier.token_carry_limit
        # 一段链式记号 = 第一道语句 + 分隔 + 第二道语句（其左操作数是记号）。
        # 上界由基础验证器自己的语句记号上界推导，不另写一份长度规则。
        self.token_carry_limit = 2 * base + 2

    # -- 记号边界（与基础验证器同一份规则，字母表多了声明的两个记号） ---------
    @property
    def alphabet(self) -> frozenset[str]:
        return (_DIGITS | _NUMERIC_CONTINUATION
                | frozenset(self.declaration.operators)
                | {self.declaration.separator,
                   self.declaration.previous_result_token})

    def split_complete_prefix(self, text: str) -> tuple[str, str]:
        """``(complete, carry)``：可安全扫描的前缀 + 结尾未完成的**算式段**。

        规则与基础验证器逐字相同（保留结尾的极大"算式字符"后缀），只是这里属于
        算式段的字符多了链的**分隔符**与"上一个结果"记号——否则 ``3+4;?`` 会被
        当作已完成的前缀，链被无声切成两半。
        """
        if not isinstance(text, str):
            raise TypeError("split_complete_prefix requires raw text")
        alphabet = self.alphabet
        cursor = len(text)
        while cursor > 0 and text[cursor - 1] in alphabet:
            cursor -= 1
        return text[:cursor], text[cursor:]

    # -- 识别：从原始文字扫出链式题 -----------------------------------------
    def tasks_in(self, text: str, *, start_index: int = 0,
                 position_offset: int = 0) -> tuple[MathChainTask, ...]:
        """把一段原始文字扫成链式题序列（环境自己的规则，主体不认识它）。

        一段"链式字符"（数字 + 声明运算符 + 数字延续字符 + 分隔符 + 记号）构成一个
        **极大段**；只有整段的形状恰好是 ``<语句><分隔><记号><运算符><右操作数>``
        时它才是一道链式题。任何其它形状（包括第一步答案为负、右操作数带前导零、
        两段分开写而非同一个记号段）都不是链式题，如实跳过。
        """
        if not isinstance(text, str):
            raise TypeError("chain scanner requires raw text")
        alphabet = self.alphabet
        tasks: list[MathChainTask] = []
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
            task = self._parse_chain_token(
                token, index=index, source_position=position_offset + start)
            if task is not None:
                tasks.append(task)
                index = task.chain_index + 1
        return tuple(tasks)

    def _parse_chain_token(self, token: str, *, index: int,
                           source_position: int) -> MathChainTask | None:
        separator = self.declaration.separator
        if token.count(separator) != 1:
            return None
        head, tail = token.split(separator)
        first_operands = self.verifier.parse_statement_token(head)
        if first_operands is None:
            return None
        second_operands = self._parse_relative_token(tail)
        if second_operands is None:
            return None
        first = MathProblem(
            problem_index=2 * int(index), left=first_operands[0],
            operator=first_operands[1], right=first_operands[2],
            source_position=int(source_position))
        # 第一步的规范答案由**环境自己的验证器**算出：这就是第二步的左操作数。
        canonical_first = self.verifier.canonical_answer(first)
        if canonical_first.startswith("-"):
            # 中间结果为负：记号代表不了它（产出域里负号要占一个符号），因此这段
            # 文字不是一道链式题——绝不把负数硬塞进第二步。
            return None
        left = int(canonical_first)
        operator, right = second_operands
        return MathChainTask(
            chain_index=int(index), first=first,
            second_operands=(left, operator, right),
            source_position=int(source_position),
            separator=separator,
            previous_result_token=self.declaration.previous_result_token)

    def _parse_relative_token(self, token: str) -> tuple[str, int] | None:
        """把一个记号段解析成 ``(运算符, 右操作数)``；左操作数**必须**是声明的记号。

        形状由声明唯一确定：``<记号><一个声明的运算符><规范十进制右操作数>``。
        记号与运算符之间、运算符与操作数之间都不许出现别的东西（``?7-2``、
        ``?-2-3``、``?--2``、``?2`` 都不是本记号形状），右操作数必须是规范十进制
        写法（无前导零、位数在声明上限内）。任何不符一律返回 ``None``：绝不从
        记号段里截取一个近似解。
        """
        marker = self.declaration.previous_result_token
        if not token.startswith(marker):
            return None
        body = token[len(marker):]
        if len(body) < 2:
            return None
        operator, tail = body[0], body[1:]
        if operator not in self.declaration.operators:
            return None
        right = self._canonical_operand(tail)
        if right is None:
            return None
        return operator, right

    def _canonical_operand(self, token: str) -> int | None:
        limit = self.declaration.operand_digit_limit
        if not token or len(token) > limit:
            return None
        if any(char not in _DIGITS for char in token):
            return None
        if len(token) > 1 and token[0] == "0":
            return None  # 前导零不是规范十进制写法（与基础验证器同一条规则）
        return int(token)

    # -- 环境自己的两步算术 ---------------------------------------------------
    def second_problem(self, task: MathChainTask) -> MathProblem:
        """第二步的题：左操作数是环境自己算出的第一步答案（可复算）。"""
        left, operator, right = task.second_operands
        return MathProblem(
            problem_index=2 * int(task.chain_index) + 1, left=int(left),
            operator=str(operator), right=int(right),
            source_position=int(task.source_position))

    def first_answer(self, task: MathChainTask) -> str:
        return self.verifier.canonical_answer(task.first)

    def second_answer(self, task: MathChainTask) -> str:
        return self.verifier.canonical_answer(self.second_problem(task))

    def combined_answer(self, task: MathChainTask) -> str:
        """两步规范答案的拼接：判定用的唯一答案串（顺序即步骤顺序）。"""
        return f"{self.first_answer(task)}{self.second_answer(task)}"

    # -- 判定（连同每一步的理由与状态） ---------------------------------------
    def judge(self, task: MathChainTask, produced: Iterable[int]
              ) -> tuple[str, str, dict[str, Any]]:
        """判定主体产出的符号串：``(status, reason, steps)``。

        规则（声明、可复算）：把两步的规范答案按顺序拼成一个答案串，复用既有
        "严格前缀"语义——相等 = ``VERIFIED``；严格前缀 = ``INCONCLUSIVE``
        （其中"恰好写完第一步"就是"第一步对、第二步尚未写完"）；其它 = ``FAILED``。
        """
        if not isinstance(task, MathChainTask):
            raise TypeError("judge requires a MathChainTask")
        symbols = tuple(produced)
        text = "".join(chr(int(code_point)) for code_point in symbols)
        first = self.first_answer(task)
        second = self.second_answer(task)
        combined = f"{first}{second}"
        step1_produced, step2_produced = self._split_production(text, len(first))
        if text == combined:
            status = "VERIFIED"
            reason = (
                f"chain {task.rendered!r}: the produced symbols {text!r} equal the "
                f"two independently computed results {first!r} then {second!r} in "
                f"that order; the second result is computed from the environment's "
                f"own first result, not from the subject's production")
            step1_status = step2_status = "VERIFIED"
            step1_reason = (
                f"the produced first step {step1_produced!r} equals the "
                f"independently computed result {first!r} of "
                f"{task.first.statement!r}")
            step2_reason = (
                f"the produced second step {step2_produced!r} equals the "
                f"independently computed result {second!r} of the second statement "
                f"{task.rendered[len(task.first.statement):]!r}, whose left "
                f"operand is the environment's own first result {first!r}")
        elif combined.startswith(text):
            status = "INCONCLUSIVE"
            if len(text) < len(first):
                step1_status, step2_status = "INCOMPLETE", "NOT_WRITTEN"
                reason = (
                    f"chain {task.rendered!r}: the produced symbols {text!r} are a "
                    f"strict prefix of the independently computed first result "
                    f"{first!r}; the first step is not complete yet")
                step1_reason = (
                    f"the produced symbols {text!r} are a strict prefix of the "
                    f"independently computed first result {first!r}: the first "
                    f"step is not complete yet")
                step2_reason = (
                    f"the second step ({second!r}) has not been written yet; "
                    f"nothing can be judged for it")
            else:
                step1_status, step2_status = "VERIFIED", "NOT_WRITTEN"
                reason = (
                    f"chain {task.rendered!r}: the produced symbols {step1_produced!r} "
                    f"equal the independently computed first result {first!r}, but "
                    f"the second step ({second!r}) has not been written yet; a "
                    f"correct first step alone is never counted as success")
                step1_reason = (
                    f"the produced first step {step1_produced!r} equals the "
                    f"independently computed result {first!r} of "
                    f"{task.first.statement!r}")
                step2_reason = (
                    f"the second step ({second!r}) has not been written yet; a "
                    f"correct first step alone is never counted as success")
        else:
            status = "FAILED"
            if step1_produced != first:
                step1_status, step2_status = "FAILED", "MEANINGLESS"
                reason = (
                    f"chain {task.rendered!r}: produced symbols {text!r} diverge "
                    f"from the independently computed first result {first!r}; the "
                    f"first step is wrong, so the second step is meaningless, and a "
                    f"wrong production is never counted as success")
                step1_reason = (
                    f"the produced first step {step1_produced!r} diverges from the "
                    f"independently computed result {first!r} of "
                    f"{task.first.statement!r}: the first step is wrong")
                step2_reason = (
                    f"the first step is wrong, so the second step is meaningless; a "
                    f"wrong production is never counted as success")
            else:
                step1_status, step2_status = "VERIFIED", "FAILED"
                reason = (
                    f"chain {task.rendered!r}: the first step {step1_produced!r} is "
                    f"correct ({first!r}), but {step2_produced!r} diverges from the "
                    f"independently computed second result {second!r} of the second "
                    f"statement {task.rendered[len(task.first.statement):]!r}")
                step1_reason = (
                    f"the produced first step {step1_produced!r} equals the "
                    f"independently computed result {first!r} of "
                    f"{task.first.statement!r}")
                step2_reason = (
                    f"the produced second step {step2_produced!r} diverges from the "
                    f"independently computed result {second!r} of the second "
                    f"statement {task.rendered[len(task.first.statement):]!r}, "
                    f"whose left operand is the environment's own first result "
                    f"{first!r}")
        steps = {
            "step1": {
                "statement": task.first.statement,
                "problem_id": task.first.problem_id,
                "canonical_answer": first,
                "expected_symbols": len(first),
                "produced": step1_produced,
                "status": step1_status,
                "reason": step1_reason,
            },
            "step2": {
                "rendered_statement": task.rendered[len(task.first.statement):],
                "operator": task.second_operands[1],
                "right_operand": task.second_operands[2],
                "left_operand": task.second_operands[0],
                "left_operand_basis": (
                    "environment-canonical-answer-of-step-1"),
                "canonical_answer": second,
                "expected_symbols": len(second),
                "produced": step2_produced,
                "status": step2_status,
                "reason": step2_reason,
            },
            "combined_canonical_answer": combined,
            "produced_symbols": text,
        }
        return status, reason, steps

    @staticmethod
    def _split_production(text: str, first_length: int) -> tuple[str, str]:
        return text[:first_length], text[first_length:]


def chain_task_declaration(
    *, mechanism: str, separator: str, previous_result_token: str,
    operators: Sequence[str], operand_digit_limit: int,
) -> dict[str, Any]:
    """链式题声明的只读记录（写进描述符 metadata、身体事实与验证证据）。"""
    declaration = _resolve_declaration(
        mechanism=mechanism, separator=separator,
        previous_result_token=previous_result_token, operators=operators,
        operand_digit_limit=operand_digit_limit)
    return declaration.to_dict()


def resolve_chain_declaration(
    *, mechanism: str, separator: str | None, previous_result_token: str | None,
    operators: Sequence[str], operand_digit_limit: int,
) -> ChainTaskDeclaration:
    """把一次运行的声明解析成 :class:`ChainTaskDeclaration`（失败闭合）。"""
    return _resolve_declaration(
        mechanism=mechanism, separator=separator,
        previous_result_token=previous_result_token, operators=operators,
        operand_digit_limit=operand_digit_limit)


def task_index(task: Any) -> int:
    """一道题在源流里的**扫描序号**（``MathProblem`` 与 ``MathChainTask`` 同一口径）。

    环境侧用同一个游标扫描两类题形（普通语句 / 两步链），因此"下一条题从几号
    开始"必须由同一份函数回答：``MathProblem.problem_index`` 与
    ``MathChainTask.chain_index`` 是同一个声明的序号轴。任何别的对象都拒绝
    （绝不用 ``getattr`` 的缺省值猜一个序号）。
    """
    index = getattr(task, "chain_index", None)
    if index is None:
        index = getattr(task, "problem_index", None)
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError(
            "task_index requires a MathProblem or MathChainTask (got "
            f"{type(task).__name__})")
    return int(index)
