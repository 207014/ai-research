# -*- coding: utf-8 -*-
"""声明的探索分层与轮转（唯一实现；缺省关闭）。

**为什么需要这条机制（来自真机只读诊断，不是猜测）**：文字通道的真实根
（``data/readout-affine-1``、``data/goal-match-1``）里，选择轨迹上的逐候选分数显示：

* 一旦某个动作身份**试过一次且零 VERIFIED**，它就被既有那条"试过但无验证后果"的
  持续负偏好（``DriveSelector._consequence_fatigue_floor`` 的上限）压成**精确同一个
  分数** ``0.5 * w_gap / 3`` —— 它自己的证据缺口 / 误差 / 分歧差异全部被压平；
* 整盘因此经常**精确同分**（真机 199 个周期里 7 个周期全部 11 个候选同分、1 个周期
  10 个同分），随后由内容哈希恒定裁决：谁的身份哈希最小谁永远赢；
* 唯一打破这个平局的是"某个身份碰巧产出了一条 VERIFIED"——它从此不受上限约束，
  永久领先，其余身份**没有任何回到探索的通道**（负偏好只在那一条身份自己拿到
  VERIFIED 时才消失，而拿到 VERIFIED 又要求先选中它）。
  真机上这就是产出符号 94.47% 同一个符号、目标维在数据里几乎常数、逆向匹配不可
  辨识的直接来源。

这条机制只做一件被证据指到的事：**在声明的周期上，给一条"探索回合"**——按**记录
事实**分层（未试过 → 试过零 VERIFIED → 有正信息），取第一个非空层，层内按**声明
次序**（身体自己给出的候选次序）做**可复算的轮转**（轮转序号由本驱动器自己的
选择序数算出，不取随机源、不取内容哈希）。于是：

* "未试过严格排在试过零 VERIFIED 之前"是声明次序的第一条（严格不等号）；
* 层内的赢家**非恒定**：每过一个探索回合轮转一位，且序列写进轨迹可逐帧复算；
* 打分算术**一行未改**：权重、误差 EMA 衰减、疲劳增长与上限、后果上限、判定语义
  全部不动；探索回合只是在**已经算出的候选**里换一个可以行动（分 > 0）的候选。

**缺省关闭**：不声明这条机制时 Drive 的构造函数一个分支都不走，轨迹的键集合、事件
载荷与打分表达式与改动前**逐位相同**。
"""
from __future__ import annotations

from typing import Any, Mapping

__all__ = [
    "DECLARED_EXPLORATION_MECHANISMS",
    "EXPLORATION_ROTATION_MECHANISM",
    "EXPLORATION_ROTATION_SCHEMA",
    "EXPLORATION_TIER_ORDER",
    "ExplorationDeclaration",
    "TIER_NEVER_TRIED",
    "TIER_POSITIVE_INFORMATION",
    "TIER_TRIED_NO_INFORMATION",
    "exploration_declaration",
    "exploration_rotation_index",
    "is_exploration_turn",
    "recorded_tier",
    "require_declared_exploration_mechanism",
    "require_declared_exploration_interval",
]

# 声明的机制 id（一次只声明一条；未来新增机制在这里并列登记）。
EXPLORATION_ROTATION_MECHANISM = "layer-ordered-exploration-rotation-v1"
# 机制记录 / 事件载荷用的结构身份（变化即新结构，旧根不得混用）。
EXPLORATION_ROTATION_SCHEMA = "declared-exploration-rotation-v1"
DECLARED_EXPLORATION_MECHANISMS: tuple[str, ...] = (EXPLORATION_ROTATION_MECHANISM,)

# 三层：名字是**声明**，取值由记录事实（证据池的条数与 VERIFIED 条数）唯一决定。
TIER_NEVER_TRIED = "never-tried"
TIER_TRIED_NO_INFORMATION = "tried-no-information"
TIER_POSITIVE_INFORMATION = "has-positive-information"
# 探索回合取层的次序（第一个非空层）：未试过 → 试过零 VERIFIED → 有正信息。
# 前两层之间的严格次序就是验收判据里那条不变量；第三层只在没有前两层时使用，
# 保证"探索回合"永远不会因为盘面全是已验证身份而变成空转。
EXPLORATION_TIER_ORDER: tuple[str, ...] = (
    TIER_NEVER_TRIED, TIER_TRIED_NO_INFORMATION, TIER_POSITIVE_INFORMATION)


def require_declared_exploration_mechanism(mechanism: Any) -> str:
    """声明的机制 id 必须是一条**已声明**的机制（未知取值失败闭合）。"""
    if not isinstance(mechanism, str) or not mechanism.strip():
        raise ValueError(
            "a declared exploration mechanism must be a non-empty declared id")
    if mechanism not in DECLARED_EXPLORATION_MECHANISMS:
        raise ValueError(
            f"unknown exploration mechanism {mechanism!r}; the declared "
            f"mechanisms are {list(DECLARED_EXPLORATION_MECHANISMS)}")
    return mechanism


def require_declared_exploration_interval(interval: Any) -> int:
    """声明的探索周期必须是**正整数**（越界/非整一律拒绝，绝不静默夹取）。"""
    if isinstance(interval, bool) or not isinstance(interval, int):
        raise ValueError(
            "the declared exploration interval must be an integer number of "
            f"selections (got {interval!r})")
    if interval < 1:
        raise ValueError(
            "the declared exploration interval must be at least 1 selection "
            f"(got {interval!r})")
    return int(interval)


class ExplorationDeclaration:
    """一次运行声明的探索机制（机制 id + 周期），逐字写进轨迹与结算事件。"""

    __slots__ = ("mechanism", "interval")

    def __init__(self, mechanism: Any, interval: Any) -> None:
        self.mechanism = require_declared_exploration_mechanism(mechanism)
        self.interval = require_declared_exploration_interval(interval)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": EXPLORATION_ROTATION_SCHEMA,
            "mechanism": self.mechanism,
            "interval_selections": int(self.interval),
            "tier_order": list(EXPLORATION_TIER_ORDER),
            "tier_rule": (
                "the tier of one candidate is read from the durable evidence "
                "pool by that exact action identity: 0 recorded transitions = "
                f"{TIER_NEVER_TRIED!r}; 1+ recorded with 0 VERIFIED = "
                f"{TIER_TRIED_NO_INFORMATION!r}; 1+ VERIFIED = "
                f"{TIER_POSITIVE_INFORMATION!r}"),
            "rotation_rule": (
                "an exploration turn happens on selection ordinal s when "
                "(s - 1) % interval == 0; the turn number is "
                "t = (s - 1) // interval; inside the chosen tier the members "
                "keep the body's declared candidate order and the winner is "
                "members[t % len(members)] -- a recomputable rotation, never a "
                "random source and never the content hash"),
            "changes_any_weight": False,
            "changes_any_verdict": False,
            "task_credit": False,
        }


def exploration_declaration(
    mechanism: Any | None, interval: Any | None,
) -> ExplorationDeclaration | None:
    """把入口给的声明变成一份已校验的声明（两份都给或都不给，失败闭合）。

    - 两个都不给 ⇒ ``None``（未声明：旧路径逐位不变）；
    - 只给一个 ⇒ ``ValueError``（半份声明是拒绝的，绝不静默使用缺省周期）；
    - 两个都给 ⇒ 逐字段校验后返回声明对象。
    """
    if mechanism is None and interval is None:
        return None
    if mechanism is None:
        raise ValueError(
            "a declared exploration interval without a declared mechanism is "
            "refused instead of being ignored")
    if interval is None:
        raise ValueError(
            "a declared exploration mechanism must declare its interval "
            "explicitly; there is no default")
    return ExplorationDeclaration(mechanism, interval)


def recorded_tier(entries: int, verified: int) -> str:
    """一个候选的声明层，**只**由记录事实决定（条数 / VERIFIED 条数）。"""
    if isinstance(entries, bool) or not isinstance(entries, int) or entries < 0:
        raise ValueError("recorded entries must be a non-negative integer")
    if isinstance(verified, bool) or not isinstance(verified, int) or verified < 0:
        raise ValueError("recorded verified entries must be a non-negative integer")
    if verified > entries:
        raise ValueError(
            "verified entries cannot exceed the recorded entries of one identity")
    if entries == 0:
        return TIER_NEVER_TRIED
    if verified == 0:
        return TIER_TRIED_NO_INFORMATION
    return TIER_POSITIVE_INFORMATION


def is_exploration_turn(selection_ordinal: int, interval: int) -> bool:
    """本选择是不是一个探索回合（选择序数从 1 开始）。"""
    require_declared_exploration_interval(interval)
    if isinstance(selection_ordinal, bool) or not isinstance(selection_ordinal, int) \
            or selection_ordinal < 1:
        raise ValueError("the selection ordinal must be a positive integer")
    return (selection_ordinal - 1) % interval == 0


def exploration_rotation_index(
    selection_ordinal: int, interval: int, member_count: int,
) -> int:
    """该层成员表里的下标：``t % len(members)``（t = 该回合的序号，从 0 起）。"""
    if not is_exploration_turn(selection_ordinal, interval):
        raise ValueError("this selection is not an exploration turn")
    if isinstance(member_count, bool) or not isinstance(member_count, int) \
            or member_count < 1:
        raise ValueError("an exploration layer must have at least one member")
    turn_number = (selection_ordinal - 1) // interval
    return int(turn_number % member_count)


def exploration_rotation_record(
    *, declaration: Mapping[str, Any], selection_ordinal: int,
    is_turn: bool, layer: str | None, members: tuple[str, ...],
    index: int | None, chosen_action_id: str | None, top_action_id: str | None,
    top_score: float | None, top_score_tied: bool,
    top_score_tied_action_ids: tuple[str, ...], replaced_top_score: bool,
    reason: str | None, tiers: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """一次选择的探索记录（每一帧都写；不是探索回合时也如实写"不是"）。

    记录里写全：机制与周期、本选择的选择序数、是不是探索回合、该回合的序号、取到
    的层、该层按**身体声明次序**排列的成员身份、轮转下标、选中的身份、普通打分下的
    最高分身份与分数、是否替换了它、以及每条候选的层。于是"为什么这一帧选了它"
    可以从轨迹**逐字复算**，而且**不依赖任何隐藏状态**（选择序数本身由驱动器自己
    持久化的 visits 之和给出）。
    """
    interval = int(declaration["interval_selections"])
    if int(selection_ordinal) < 1:
        raise ValueError("the selection ordinal must be a positive integer")
    if bool(is_turn) != is_exploration_turn(int(selection_ordinal), interval):
        raise ValueError(
            "the exploration record must agree with the declared cadence")
    return {
        **dict(declaration),
        "selection_ordinal": int(selection_ordinal),
        "turn": bool(is_turn),
        "turn_number": (
            int((int(selection_ordinal) - 1) // interval) if is_turn else None),
        "layer": layer,
        "layer_members": list(members),
        "rotation_index": index,
        "chosen_action_id": chosen_action_id,
        "top_score_action_id": top_action_id,
        "top_score": (None if top_score is None else float(top_score)),
        "top_score_tied": bool(top_score_tied),
        "top_score_tied_action_ids": list(top_score_tied_action_ids),
        "replaced_top_score": bool(replaced_top_score),
        "reason": reason,
        "candidate_tiers": [
            {"action_id": action_id, "tier": tier} for action_id, tier in tiers],
    }
