"""Explicit runtime entrypoints for doctor and controlled local teaching."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .capabilities import probe_capabilities
from .configuration import (
    DesktopPolicy,
    ExplicitActionGrant,
    InvalidActionGrant,
    RuntimeConfig,
)
from xiaomeng.neural.action_parameters import (
    ACTION_ENCODING_CONTENT_HASH,
    ACTION_ENCODING_MODES,
)
from xiaomeng.neural.compute_subgraph import (
    OUTPUT_READOUT_MODES,
    READOUT_CLAMPED_BASIS,
)

# The two environments the operator can select on ``live``.  These are the
# *keys* the adapter registry is asked for; the runtime resolves them into
# whatever the adapter declares (the entrypoint carries no environment rule).
SCREEN_ENVIRONMENT_ID = "screen-teaching"
TEXT_ENVIRONMENT_ID = "text-stream"
# Screen target flags: an explicitly bound capture target is what the screen
# environment needs and what the text environment must not be given (it has no
# capture surface at all).
SCREEN_TARGET_FLAGS = (
    ("--window-title", "window_title"), ("--process", "process"),
    ("--process-id", "process_id"), ("--hwnd", "hwnd"),
    ("--region", "region"), ("--display-id", "display_id"),
)
# The declared provenance of an externally supplied text source.  There is no
# default: the declaration is evidence, so the operator must state it.
TEXT_PROVENANCE_CHOICES = ("external", "synthetic")


def _candidate_fairness_from_args(args: argparse.Namespace):
    """Build the explicit DN candidate-fairness policy from CLI flags.

    Default is ``None`` (the pre-fix scheduler), so existing invocations are
    unchanged.  The policy is a versioned, explicit object owned by the graph's
    scheduler contract, not a bare mapping.
    """
    if not getattr(args, "dn_candidate_fairness", False):
        return None
    from xiaomeng.neural.growth import CandidateFairnessPolicy

    return CandidateFairnessPolicy(
        starvation_cycles=int(args.dn_fairness_starvation_cycles),
        reserved_hidden_slots=int(args.dn_fairness_reserved_slots),
    )


def _add_candidate_fairness_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dn-candidate-fairness", action="store_true",
        help=("explicitly enable the generic DN candidate-fairness scheduler: "
              "once the hidden readout pathway has been starved of the accept "
              "budget for the declared number of cycles, a bounded slot is "
              "reserved for it inside the SAME total budget. It never adds a "
              "manual action edge, raises the budget, or relaxes a gate; the "
              "policy is recorded in the durable control state and a restart "
              "with an unknown/conflicting policy fails closed. Off by default"))
    parser.add_argument(
        "--dn-fairness-starvation-cycles", type=int, default=1,
        help="hidden-starved cycles before a slot is reserved (default 1)")
    parser.add_argument(
        "--dn-fairness-reserved-slots", type=int, default=1,
        help="accept slots reserved for the hidden pathway when triggered (default 1)")


def _drive_exploration_from_args(args: argparse.Namespace):
    """Resolve the explicitly declared Drive exploration rotation (or None).

    ``None`` (the default: neither flag given) keeps the Drive's behavior
    bit-for-bit.  A half declaration, an unknown mechanism id or a
    non-positive interval is refused here, before anything starts; the Drive
    and the runtime re-validate the same declaration independently.
    """
    mechanism = getattr(args, "drive_exploration_rotation", None)
    interval = getattr(args, "drive_exploration_interval", None)
    if mechanism is None and interval is None:
        return None, None
    if mechanism is None:
        raise SystemExit(
            "--drive-exploration-interval requires "
            "--drive-exploration-rotation; a declaration that is silently "
            "dropped is refused instead")
    if interval is None:
        raise SystemExit(
            "--drive-exploration-rotation requires an explicit "
            "--drive-exploration-interval; there is no default")
    if not str(mechanism).strip():
        raise SystemExit(
            "--drive-exploration-rotation must be a non-empty declared "
            "mechanism id")
    if int(interval) < 1:
        raise SystemExit(
            "--drive-exploration-interval must be at least 1 selection")
    return str(mechanism), int(interval)


def _joint_policies_from_args(args: argparse.Namespace):
    """Build the explicit DN joint readout + joint-candidate fairness policies.

    ``None`` (the default) keeps the pre-fix behavior bit-for-bit.  Enabling the
    joint readout family without the fairness scheduler keeps the pre-fix
    selection order (joint only wins the unified ranking); the turn-taking
    scheduler is only used when ``--dn-joint-candidate-fairness`` is passed.
    Both policies are versioned objects owned by the graph's scheduler contract,
    never bare mappings, and require ``--dn-candidate-fairness``.
    """
    if not getattr(args, "dn_joint_readout", False):
        return None, None
    from xiaomeng.neural.growth import JointCandidateFairnessPolicy, JointReadoutPolicy

    joint_policy = JointReadoutPolicy()
    if not getattr(args, "dn_joint_candidate_fairness", False):
        return joint_policy, None
    fairness_policy = JointCandidateFairnessPolicy(
        turn_period=int(args.dn_joint_turn_period),
        joint_turn_offset=int(args.dn_joint_turn_offset),
        max_joint_attempts_per_cycle=int(args.dn_joint_max_attempts))
    return joint_policy, fairness_policy


def _add_joint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dn-joint-readout", action="store_true",
        help=("explicitly enable the versioned multi-coordinate joint readout "
              "candidate family (one observation coordinate + one action-code "
              "coordinate). It requires --dn-candidate-fairness, never adds a "
              "manual action edge, never raises the budget, and is recorded in "
              "the durable control state; a restart with an unknown/conflicting "
              "policy fails closed. Off by default"))
    parser.add_argument(
        "--dn-joint-candidate-fairness", action="store_true",
        help=("explicitly enable the versioned joint-candidate turn-taking "
              "scheduler: inside the SAME total candidate/accept budget, a joint "
              "candidate that passed the same real-forward reconciliation is "
              "given a deterministic, bounded attempt turn. It never raises the "
              "budget, relaxes a gate, forces acceptance, or scores joint "
              "candidates higher. Off by default"))
    parser.add_argument(
        "--dn-joint-turn-period", type=int, default=2,
        help="joint-priority turn every N hidden opportunities (default 2)")
    parser.add_argument(
        "--dn-joint-turn-offset", type=int, default=1,
        help="phase of the joint turn in [0, turn-period) (default 1)")
    parser.add_argument(
        "--dn-joint-max-attempts", type=int, default=1,
        help=("joint candidates that may occupy the turn per cycle (default 1; "
              "hard-capped by the existing hidden-candidate limit, so it can "
              "never raise the budget)"))


def _action_coupled_priority_from_args(args: argparse.Namespace):
    """Build the explicit action-coupled readout priority policy (or ``None``).

    ``None`` (the default: flag not given) keeps the hidden candidate order
    bit-for-bit.  The policy has no tunable parameters: the priority is decided
    by support-only evidence (does an action-code coordinate explain the
    dimension's observed outcome better than any observation coordinate).
    """
    if not getattr(args, "dn_action_coupled_priority", False):
        return None
    from xiaomeng.neural.growth import ActionCoupledPriorityPolicy

    return ActionCoupledPriorityPolicy()


def _add_action_coupled_priority_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dn-action-coupled-priority", action="store_true",
        help=("explicitly enable the versioned action-coupled readout priority: "
              "inside the SAME hidden preview/accept budget, candidates whose "
              "readout coordinate is an action-code coordinate AND whose "
              "dimension is explained better by the action code than by any "
              "observation coordinate (support-only evidence) are tried first. "
              "It never raises the budget, relaxes a gate, or forces acceptance, "
              "and it is recorded in the durable control state; a restart with "
              "an unknown/conflicting policy fails closed. Off by default"))


def _preview_clone_policy_from_args(args: argparse.Namespace):
    """§H2/S2：预览轻克隆声明（默认 ``None`` = 关闭，逐位不变）。

    只影响**只读预览**用的克隆：声明后按引用共享冻结对象、复用内容摘要、跳过重复
    拓扑校验（预览克隆禁止落盘）。判定输入、门、预算、事件 schema 一行不动。
    """
    value = getattr(args, "dn_preview_clone", "off")
    if value in (None, "off"):
        return None
    from xiaomeng.neural.graph import PREVIEW_CLONE_POLICY

    if value != PREVIEW_CLONE_POLICY:
        raise SystemExit(
            f"unknown --dn-preview-clone {value!r}; the only declared value is "
            f"{PREVIEW_CLONE_POLICY!r} (or 'off')")
    return PREVIEW_CLONE_POLICY


def _growth_lock_scope_from_args(args: argparse.Namespace) -> str:
    """§H2/S3：图锁作用域声明（默认 ``whole-cycle`` = 逐位不变）。"""
    from xiaomeng.neural.growth import DEFAULT_GROWTH_LOCK_SCOPE, GROWTH_LOCK_SCOPES

    value = str(getattr(args, "dn_growth_lock_scope", DEFAULT_GROWTH_LOCK_SCOPE))
    if value not in GROWTH_LOCK_SCOPES:
        raise SystemExit(
            f"unknown --dn-growth-lock-scope {value!r}; declared values are "
            f"{GROWTH_LOCK_SCOPES}")
    return value


def _add_growth_lock_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dn-preview-clone", choices=("off", "preview-clone-no-rehash-v1"),
        default="off",
        help=("§H2/S2: declared preview-clone policy. 'off' (default) keeps the "
              "existing preview path bit-for-bit (snapshot()+from_snapshot(): one "
              "content digest + one full topology check per preview). "
              "'preview-clone-no-rehash-v1' reuses the source graph's digest, "
              "skips the duplicate verification and inherits the verified objects; "
              "the clone is read-only, never persisted (save() fails closed) and "
              "never becomes a rollback target. Recorded in the durable control "
              "state; a restart with an unknown/conflicting policy fails closed"))
    parser.add_argument(
        "--dn-growth-lock-scope", choices=("whole-cycle", "preview-outside-lock"),
        default="whole-cycle",
        help=("§H2/S3: declared graph-lock scope for one growth cycle. "
              "'whole-cycle' (default) keeps today's behavior bit-for-bit: the "
              "background growth thread holds the graph lock for the whole cycle. "
              "'preview-outside-lock' holds the same lock only around each graph "
              "mutation/transaction, so proposals, previews and forwards run "
              "outside it (same order, same gates, same budgets). Recorded in the "
              "durable control state; a restart with an unknown/conflicting "
              "declaration fails closed"))


def _projection_readout_from_args(args: argparse.Namespace):
    """Build the explicit bounded projection readout policy (or ``None``).

    ``None`` (the default: flag not given) keeps the candidate families
    bit-for-bit.  The policy carries its own declared L2/L1 bounds; there are no
    tunable knobs on the command line, so an experiment cannot silently widen
    the bounds it reports.
    """
    if not getattr(args, "dn_projection_readout", False):
        return None
    from xiaomeng.neural.growth import ProjectionReadoutPolicy

    return ProjectionReadoutPolicy()


def _gated_readout_from_args(args: argparse.Namespace):
    """M1+M3（R2）：显式声明的**门控分层读出**策略（未声明时为 ``None``，逐位不变）。

    规格 = **恰好一个**声明的观察维名（例如语句框架合同的运算符槽位 ``stmt_sym_01``）。
    **入口不认识任何维名或环境**：它只做形状解析（非空、去空白、恰好一个名字），
    "这个维名是不是本通道自己声明的观察维"由生长模块按**与误差口径同一个分桶实现**
    解析——解析不出来在**构造时**失败闭合，绝不静默丢掉一份声明。承载分支信号的
    必须是一个**已声明的观察坐标**（本工作项不新增任何环境声明）。
    """
    raw = getattr(args, "dn_gated_readout", None)
    if raw is None:
        return None
    name = str(raw).strip()
    if not name:
        raise SystemExit(
            "--dn-gated-readout must be exactly one declared observation dimension "
            "name; an empty declaration is refused instead of being read as 'off'")
    if "," in name:
        raise SystemExit(
            "--dn-gated-readout declares exactly one context dimension (the branch "
            "signal); a list is refused instead of silently using a subset of it")
    from xiaomeng.neural.growth import GatedReadoutPolicy

    return GatedReadoutPolicy(context_dimension=name)


def _verdict_supervision_from_args(args: argparse.Namespace):
    """K1（§K）：显式声明的判定监督策略（未声明时为 ``None``，逐位不变）。

    规格 = 逗号分隔的 ``观察维名:判定 token`` 对，例如
    ``self_verdict_verified:VERIFIED,self_verdict_failed:FAILED``。**入口不认识任何
    维名或环境**：它只做形状解析（非空、成对、token 去掉空白），"这个维名是不是本
    通道声明的观察维、这个 token 是不是一条已声明的判定"由运行时与生长模块按各自的
    声明回答——任何不符在**构造时**失败闭合，绝不静默丢掉一份声明。
    """
    raw = getattr(args, "dn_verdict_supervision", None)
    if raw is None:
        return None
    if not str(raw).strip():
        raise SystemExit(
            "--dn-verdict-supervision must be a non-empty list of "
            "'<dimension name>:<verdict token>' pairs")
    from xiaomeng.neural.growth import VerdictSupervisionPolicy

    targets: list[tuple[str, str]] = []
    for item in str(raw).split(","):
        piece = item.strip()
        if not piece:
            raise SystemExit(
                "--dn-verdict-supervision contains an empty entry; every entry "
                "must be '<dimension name>:<verdict token>'")
        name, separator, token = piece.partition(":")
        if not separator or not name.strip() or not token.strip():
            raise SystemExit(
                f"--dn-verdict-supervision entry {piece!r} is not a "
                "'<dimension name>:<verdict token>' pair")
        targets.append((name.strip(), token.strip()))
    return VerdictSupervisionPolicy(targets=tuple(targets))


def _projection_preview_priority_from_args(args: argparse.Namespace):
    """§L：显式声明的**投影候选预览/尝试优先级**（未声明时为 ``None``，逐位不变）。

    规格 = 逗号分隔的**观察维名**（有序）：这些维就是"声明的答案/判定维"这一侧——
    读出坐标里含它们的候选先拿预览名额（tier 0），同时读观察区与动作码区的候选其次
    （tier 1）。**入口不认识任何维名或环境**：它只做形状解析（非空、去空白），
    "这个维名是不是本通道声明的观察维"由生长模块按**同一份分桶实现**解析——解析不
    出来在**构造时**失败闭合，绝不静默丢掉一份声明。
    """
    raw = getattr(args, "dn_projection_preview_priority", None)
    if raw is None:
        return None
    if not str(raw).strip():
        raise SystemExit(
            "--dn-projection-preview-priority must be a non-empty list of "
            "declared observation dimension names")
    if not getattr(args, "dn_projection_readout", False):
        raise SystemExit(
            "--dn-projection-preview-priority requires --dn-projection-readout: "
            "without the projection candidate family the declared priority would "
            "order nothing, and a silently inert declaration is refused")
    from xiaomeng.neural.growth import ProjectionPreviewPriorityPolicy

    names: list[str] = []
    for item in str(raw).split(","):
        piece = item.strip()
        if not piece:
            raise SystemExit(
                "--dn-projection-preview-priority contains an empty entry; every "
                "entry must be a declared observation dimension name")
        names.append(piece)
    return ProjectionPreviewPriorityPolicy(priority_dimensions=tuple(names))


def _gated_attempt_priority_from_args(args: argparse.Namespace):
    """R2e：显式声明的**门控候选尝试优先级**（未声明时为 ``None``，逐位不变）。

    规格 = 一个开关（**没有可调数值**）：门控族候选拿声明的 tier 0、其余候选拿 tier 1。
    两个 tier 是策略的声明字段（进控制态、恢复时逐字对账），不是散落的常数；本入口
    刻意**不**暴露任何数值入口，因此这条声明不可能被当成"权重旋钮"来试。
    "门控候选从哪来"由生长模块按候选自己带的标志（``gated``）回答——入口不认识任何
    候选族、维名或环境。
    """
    if not bool(getattr(args, "dn_gated_attempt_priority", False)):
        return None
    if not getattr(args, "dn_gated_readout", None):
        raise SystemExit(
            "--dn-gated-attempt-priority requires --dn-gated-readout: without the "
            "gated candidate family the declared attempt order would order nothing, "
            "and a silently inert declaration is refused")
    from xiaomeng.neural.growth import GatedAttemptPriorityPolicy

    return GatedAttemptPriorityPolicy()


def _supervised_dimension_coverage_from_args(args: argparse.Namespace):
    """§Q：显式声明的**被监督维覆盖**（未声明时为 ``None``，扫描顺序逐位不变）。

    规格 = 一个开关（**没有可调数值、没有第二份维名表**）：被覆盖的维就是同一条
    运行里 `--dn-verdict-supervision` 声明的那些目标维（同一条解析、同一个分桶
    实现）。因此不存在"覆盖了一个没被监督的维"或"两份名单不一致"的可能；没有那份
    声明时本开关**必然是空转**的，入口直接拒绝（失败闭合），绝不静默丢掉一份声明。
    选 (a) 维优先（扫描/尝试顺序的优先前缀）而不是 (b) 保留 k 个候选位的理由：
    (b) 要新造一个可调名额 k，而本工作项**一个数都不改**。
    """
    if not bool(getattr(args, "dn_supervised_dimension_coverage", False)):
        return None
    if not getattr(args, "dn_verdict_supervision", None):
        raise SystemExit(
            "--dn-supervised-dimension-coverage requires --dn-verdict-supervision: "
            "the covered dimensions are exactly the declared supervised target "
            "dimensions, and without that declaration the switch would order "
            "nothing (a silently inert declaration is refused)")
    from xiaomeng.neural.growth import SupervisedDimensionCoveragePolicy

    return SupervisedDimensionCoveragePolicy()


def _task_frame_binding_from_args(args: argparse.Namespace):
    """§V：显式声明的**任务目标输入帧对齐**（未声明时为 ``None``，证据构造逐位不变）。

    规格 = 一个**有界闭集取值**（``transition-before`` / ``settled-observation``），
    **没有可调数值**。默认 ``transition-before`` = 现状（输入帧 = 本条转移自己的
    before 帧）。``settled-observation`` = 用**判定证据自己绑定的那一帧**
    （``judged_problem_binding.observation_frame``，即上一条转移的 after 帧）作为任务
    目标（答案/判定）的输入帧。入口只做取值解析；帧身份与配对自检由运行时从**环境自己
    落账的事实**逐条抄录——入口不认识任何维名、题面、答案或环境。
    """
    raw = getattr(args, "dn_task_frame_binding", None)
    if raw is None:
        return None
    from xiaomeng.neural.growth import TaskFrameBindingPolicy

    mode = str(raw).strip()
    if not mode:
        raise SystemExit(
            "--dn-task-frame-binding must name a declared mode; an empty "
            "declaration is refused instead of being read as 'off'")
    return TaskFrameBindingPolicy(mode=mode)


def _timeline_from_args(args: argparse.Namespace):
    """§AD：显式声明的**时间线存储**（未声明时为 ``None``，判定口径与回读逐位不变）。

    规格 = 一个开关（**没有可调数值**）：回读上界**复用**已声明的
    ``MAX_EVIDENCE_WINDOW``（64），因此这条声明不新增任何可被当旋钮拧的数。声明后
    判定**只走时间线**（按 ``time_index`` 位置读），帧里的判定维降级为只读事实。

    **§AH：与判定监督的依赖已解耦**（原依赖已删，**不是放宽任何门/判据/权重/预算**）。
    这条声明有三件事，只有第 ③ 件需要判定监督：

      ① 每条被接纳的转移在**既有**池条目里多一个 ``timeline_facts`` 块
         （``dn-timeline-fact-v1``，**0 新 I/O**；位置事实 + 判定 + 对象令牌的
         **耐久载体**）—— 无监督时**照样执行**；
      ② 两个**只读**回读 API + 逐轮对齐自检（``verdict_alignment_ok`` /
         ``frame_verdict_lag`` 直方图）—— 无监督时**照样执行**（**只记账**）；
      ③ "判定只走时间线"（替换**判定监督**的目标口径）—— 只有声明了监督时才有
         一个"目标口径"可替换；无监督时这一件**按条件不适用**（没有可替换的目标），
         不是"被静默丢掉"。

    因此"没有监督 ⇒ 整条声明空转"是**不成立**的：①②仍然在场，而且 §Z §2.5 把
    **E1c 定为 E1（资格痕迹）/E1b（对象身份）的硬前提**（tag 要可复算就必须能从耐久
    事实重建），E2（教学通道）又与判定监督**互斥** —— 若这条依赖保留，**E1c/E1b 就
    永远不可能与 E2 同时在场**（§AG 实测到的正是这个结构矛盾）。旧检查（"无监督 ⇒
    拒绝"）拒绝的因此是一条**非空转**的声明，是**过严的接线依赖**，本工作项按
    §AH 派发单把它删掉；③的条件性逐字写在这里，不假装它执行了。
    入口不认识任何环境、维名、题面或答案。
    """
    if not bool(getattr(args, "dn_timeline", False)):
        return None
    from xiaomeng.neural.growth import TimelinePolicy

    return TimelinePolicy()


def _object_identity_from_args(args: argparse.Namespace):
    """§AE：显式声明的**对象身份 + 范围声明**（未声明时为 ``None``，逐位不变）。

    规格 = 一个开关（**没有可调数值**）：块来源与对象长度来源都是**闭集**（v1 各只有
    一个成员），令牌由声明公式给出、逐位比较、**不引入任何容差**，因此这条声明不新增
    任何可被当旋钮拧的数。它要求同一条运行里已经声明了：①时间线（令牌的逐轮落账搭在
    池条目的 `timeline_facts` 块里——那正是"§AD 的 object_token 字段"）；②帧对齐
    （身份必须挂在**决策帧**上，与 §V 同一个解析）；③带**对象长度行**的帧合同
    （`--text-encoding-contract …-statement-frame-timeline-object-extent-v1`）。缺任何
    一条时这条声明必然是空转的 ⇒ 入口直接拒绝（失败闭合），绝不静默丢掉一份声明。
    入口不认识任何环境、维名、题面或答案。
    """
    if not bool(getattr(args, "dn_object_identity", False)):
        return None
    if not bool(getattr(args, "dn_timeline", False)):
        raise SystemExit(
            "--dn-object-identity requires --dn-timeline: the object token is "
            "booked inside the existing timeline fact block, and without that "
            "declaration there is no place for it to be recorded (a silently "
            "inert declaration is refused)")
    if not getattr(args, "dn_task_frame_binding", None):
        raise SystemExit(
            "--dn-object-identity requires --dn-task-frame-binding: the token is "
            "a function of the DECISION frame, and without the declared frame "
            "alignment there is no declared decision frame (a silently inert "
            "declaration is refused)")
    contract = getattr(args, "text_encoding_contract", None)
    if contract != "text-code-point-squashed-statement-frame-timeline-object-extent-v1":
        raise SystemExit(
            "--dn-object-identity requires --text-encoding-contract "
            "text-code-point-squashed-statement-frame-timeline-object-extent-v1: "
            "the declared object extent is a POSITION fact of that frame contract, "
            "and without that contract there is no declared object length to read "
            "(a silently inert declaration is refused)")
    from xiaomeng.neural.growth import ObjectIdentityPolicy

    return ObjectIdentityPolicy()


def _eligibility_tag_from_args(args: argparse.Namespace):
    """§AF：显式声明的**资格痕迹（tag）**（未声明时为 ``None``，逐位不变）。

    规格 = 一个开关 + 一个**第二段的布尔开关**（**没有可调数值**）：``mode`` 是闭集
    （v1 只有一个成员），``tag_columns_only`` 默认 ``False`` = **第一段只读记录**
    （一个候选都不改）。它要求同一条运行里已经声明了**帧对齐**（``settled-observation``）
    —— tag 比的是**决策帧 vs 上一个决策帧**，没有那条声明时"决策帧是谁"没有已声明的
    答案 ⇒ 这条声明必然是空转的，入口直接拒绝（失败闭合），绝不静默丢掉一份声明。
    入口不认识任何环境、维名、题面或答案。
    """
    declared = bool(getattr(args, "dn_eligibility_tag", False))
    columns_only = bool(getattr(args, "dn_eligibility_tag_columns_only", False))
    if not declared:
        if columns_only:
            raise SystemExit(
                "--dn-eligibility-tag-columns-only requires --dn-eligibility-tag: "
                "the column filter is the SECOND stage of the declared tag, and "
                "without the declaration there is no tag to filter by (a silently "
                "inert declaration is refused)")
        return None
    binding = getattr(args, "dn_task_frame_binding", None)
    if binding != "settled-observation":
        raise SystemExit(
            "--dn-eligibility-tag requires --dn-task-frame-binding "
            "settled-observation: the tag compares the DECISION frame with the "
            "PREVIOUS decision frame, and without that declared frame alignment "
            "there is no declared decision frame (a silently inert declaration is "
            "refused)")
    from xiaomeng.neural.growth import EligibilityTagPolicy

    return EligibilityTagPolicy(tag_columns_only=columns_only)


def _teaching_modulator_from_args(args: argparse.Namespace):
    """§AG：显式声明的**教学通道（E2）**（未声明时为 ``None``，逐位不变）。

    规格 = 一个**闭集**取值（映射）+ **没有可调数值**：``gate`` 的取值域只有
    ``{open, withhold}`` 两个字符串（没有符号、没有幅度），判定的**任何数值形式**都
    不进任何目标/设计矩阵/权重。它要求同一条运行里已经声明了：①**资格痕迹**
    （``--dn-eligibility-tag``）—— 写规则 = "``c ∈ tag(t)`` ∧ ``gate(t) = open``"，
    没有 tag 时"在哪写"那一半没有已声明的答案；②**不声明**判定监督
    （``--dn-verdict-supervision``）—— 同一份判定不能既当门又当目标，两者同开 ⇒
    **拒绝启动**（失败闭合）。入口不认识任何环境、维名、题面或答案。
    """
    mapping = getattr(args, "dn_teaching_modulator", None)
    if mapping is None:
        return None
    from xiaomeng.neural.growth import (
        TEACHING_MODULATOR_MAPPINGS, TeachingModulatorPolicy)

    if mapping not in TEACHING_MODULATOR_MAPPINGS:
        raise SystemExit(
            f"--dn-teaching-modulator must be one of "
            f"{list(TEACHING_MODULATOR_MAPPINGS)}; got {mapping!r} (the mapping is a "
            "CLOSED SET: an undeclared mapping is refused, never read as a default)")
    if not bool(getattr(args, "dn_eligibility_tag", False)):
        raise SystemExit(
            "--dn-teaching-modulator requires --dn-eligibility-tag: the declared "
            "write rule is 'c in tag(t) AND gate(t) = open', and without the declared "
            "tag there is no answer to 'where may this be written' (a silently inert "
            "declaration is refused)")
    if getattr(args, "dn_verdict_supervision", None):
        raise SystemExit(
            "--dn-teaching-modulator cannot be combined with --dn-verdict-supervision: "
            "the same verdict would be both a GATE (E2) and a TARGET (K1) - exactly "
            "the coupling this organ exists to break; refusing to start instead of "
            "silently using one verdict for two jobs")
    return TeachingModulatorPolicy(mapping=mapping)


def _credit_target_from_args(args: argparse.Namespace):
    """§AI：显式声明的**信用目标（credit target）**（未声明时为 ``None``，逐位不变）。

    规格 = 一个**闭集**取值（模式）+ **没有可调数值**：目标维 = 她自己产出的符号维
    （自观察通道 `self_produced_symbol_identity`，**不是**判定指示维），目标值 = 她
    **那一次实际产出的符号的已声明取值**（从她自己的观察帧读，**不注入任何外部量**），
    门 = E2 的 `gate`，列 = E1 的 `tag`。它要求同一条运行里已经声明了：

    ① **教学通道**（``--dn-teaching-modulator``）—— 门**只有这一个来源**；没有它时
       "什么时候记学分"没有已声明的答案（这条声明必然是空转/失控的），失败闭合；
    ② **不声明判定监督**（``--dn-verdict-supervision``）—— 与 E2 互斥（同一份判定不能
       既当门又当目标），而信用目标的门就是那份判定 ⇒ 三者不可能同时在场，显式拒绝。

    入口不认识任何环境、维名、题面或答案；维号由**这条通道自己声明的观察维序**解析，
    解析不出来即拒绝构造（失败闭合）。
    """
    mode = getattr(args, "dn_credit_target", None)
    if mode is None:
        return None
    from xiaomeng.neural.growth import CREDIT_TARGET_MODES, CreditTargetPolicy

    if mode not in CREDIT_TARGET_MODES:
        raise SystemExit(
            f"--dn-credit-target must be one of {list(CREDIT_TARGET_MODES)}; got "
            f"{mode!r} (the mode is a CLOSED SET: an undeclared mode is refused, "
            "never read as a default)")
    if not getattr(args, "dn_teaching_modulator", None):
        raise SystemExit(
            "--dn-credit-target requires --dn-teaching-modulator: the declared target "
            "is replaced only on gate = open, and the gate has exactly one declared "
            "source (E2); without that declaration there is no answer to 'when is this "
            "production credited' (a silently inert declaration is refused)")
    if getattr(args, "dn_verdict_supervision", None):
        raise SystemExit(
            "--dn-credit-target cannot be combined with --dn-verdict-supervision: the "
            "credit target's gate is E2's gate, and the same verdict cannot be both a "
            "GATE (E2) and a TARGET (K1); refusing to start instead of silently using "
            "one verdict for two jobs")
    return CreditTargetPolicy(mode=mode)


def _gated_decision_frame_columns_from_args(args: argparse.Namespace):
    """§V2：显式声明的"**候选集合限为决策帧上非退化的列**"（未声明时为 ``None``）。

    规格 = 一个开关（**没有可调数值**）：判据复用**已声明的**
    ``GatedReadoutPolicy.min_distinct_values``，不引入任何新阈值，也不改任何门/判据/
    权重。没有门控族时这条声明是空转的，入口直接拒绝（失败闭合）。
    """
    if not bool(getattr(args, "dn_gated_decision_frame_columns", False)):
        return None
    if not getattr(args, "dn_gated_readout", None):
        raise SystemExit(
            "--dn-gated-decision-frame-columns requires --dn-gated-readout: without "
            "the gated candidate family the declared column restriction would "
            "restrict nothing, and a silently inert declaration is refused")
    return True


def _gated_support_items_from_args(args: argparse.Namespace):
    """§Y：显式声明的"**一轮提议用多少条 support**"（未声明时为 ``None``）。

    规格 = **一个整数上界**（条数），它只改**输入几何**：`_split_geometry` 取"前 80%
    里最近的这么多条"当 support，80/20 的分界点与 holdout 一个字不改。缺省（不声明）
    = 模块声明的 `MAX_SUPPORT_ITEMS`（16，逐位不变）。门/判据/权重/预算一个不改。
    形状检查只在这里做（正整数、不接受布尔/小数）；**语义**上界（>= 2、<= 已声明的
    证据窗口 `MAX_EVIDENCE_WINDOW`）由策略构造时失败闭合。没有门控族（字段的宿主）
    时这条声明是空转的 ⇒ 入口直接拒绝。
    """
    raw = getattr(args, "dn_gated_support_items", None)
    if raw is None:
        return None
    if not getattr(args, "dn_gated_readout", None):
        raise SystemExit(
            "--dn-gated-support-items requires --dn-gated-readout: the declared "
            "support bound is a field of that policy, and a silently inert "
            "declaration is refused")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise SystemExit(
            "--dn-gated-support-items must be a positive integer number of "
            "transitions; a non-integer declaration is refused instead of being "
            "rounded or clamped")
    return int(raw)


def _gated_normalized_direction_solve_from_args(args: argparse.Namespace):
    """§U T1：显式声明的**方向求解尺度口径**（未声明时为 ``None``，逐位不变）。

    规格 = 一个开关（**没有可调数值**）：门控层方向那一跳改在**每列各自归一化**的
    坐标上解（仿射 ``z = (x − m)/s``，解完按同一比例回代），条件数读数因此取在归一化
    Gram 上——语义仍是**已声明的** `max_condition_number` 上界，那个数一个未改。
    实现早已在 `growth.py` 里（§U 交付，默认 ``False``）；本入口**只做接线**：
    形状解析 + 未声明时不多传；没有门控族（字段的宿主）时这条声明是空转的 ⇒ 拒绝。
    """
    if not bool(getattr(args, "dn_gated_normalized_direction_solve", False)):
        return None
    if not getattr(args, "dn_gated_readout", None):
        raise SystemExit(
            "--dn-gated-normalized-direction-solve requires --dn-gated-readout: "
            "the declared switch is a field of that policy, and a silently inert "
            "declaration is refused")
    return True


def _gated_guard_prefix_search_from_args(args: argparse.Namespace):
    """§U T2：显式声明的**守卫前缀搜索**（未声明时为 ``None``，逐位不变）。

    规格 = 一个开关（**没有可调数值**）：层构造改成"**首个满足既有符号/门控守卫的
    坐标前缀**"（逐列加、每加一列把**同一份**守卫跑一次，通过即停；列数上限仍是
    ``max_coordinates``）。它只改**搜索顺序**，不改守卫判据、不改任何阈值/预算。
    实现早已在 `growth.py` 里（§U 交付，默认 ``False``）；本入口**只做接线**：
    形状解析 + 未声明时不多传；没有门控族时这条声明是空转的 ⇒ 拒绝。
    """
    if not bool(getattr(args, "dn_gated_guard_prefix_search", False)):
        return None
    if not getattr(args, "dn_gated_readout", None):
        raise SystemExit(
            "--dn-gated-guard-prefix-search requires --dn-gated-readout: the "
            "declared switch is a field of that policy, and a silently inert "
            "declaration is refused")
    return True


def _acceptance_effect_from_args(args: argparse.Namespace):
    """Build the explicit minimum-effect-size declaration (or ``None``).


    ``None`` (the default) keeps the acceptance criterion bit-for-bit.  When
    declared, the criterion *adds* ``paired_gain >= min_effect_size`` on top of
    the paired-dimension gate (never relaxes it).  ``--dn-min-effect-size-value``
    without the enabling flag is refused instead of silently dropped.
    """
    enabled = bool(getattr(args, "dn_min_effect_size", False))
    value = getattr(args, "dn_min_effect_size_value", None)
    if not enabled and value is None:
        return None
    if not enabled:
        raise SystemExit(
            "--dn-min-effect-size-value requires --dn-min-effect-size; a "
            "declaration that is silently dropped is refused instead")
    from xiaomeng.neural.growth import (
        MIN_PAIRED_EFFECT_SIZE,
        AcceptanceEffectPolicy,
    )

    return AcceptanceEffectPolicy(
        min_effect_size=(MIN_PAIRED_EFFECT_SIZE if value is None else float(value)))


def _verified_binding_from_args(args: argparse.Namespace) -> bool:
    """Is the declared "one verified exposure binds" path switched on?

    ``False`` (the default: flag not given) keeps the drive's expression
    bit-for-bit.  The path reads the body-declared problem identity and adds one
    bounded preference term; it replaces nothing and changes no gate.  It is
    meaningful only where the body declares a current statement, so declaring it
    outside the text channel is refused instead of silently doing nothing.
    """
    declared = bool(getattr(args, "drive_verified_binding", False))
    if not declared:
        return False
    environment = getattr(args, "environment", SCREEN_ENVIRONMENT_ID)
    if environment != TEXT_ENVIRONMENT_ID:
        raise SystemExit(
            "--drive-verified-binding reads the body-declared current-statement "
            f"identity and is refused outside --environment {TEXT_ENVIRONMENT_ID} "
            "(a declaration that is silently dropped is refused instead)")
    # §F/F2：绑定键 = **判定落进的那道题**。只有会在**选择那一刻**把这道题钉住的
    # 规则才让这个键存在（缺省 "current-at-dispatch" 判的是派发那一刻的当前题，
    # 选择侧无从而知；"goal-segment-problem" 没有声明目标段时同样钉不住，真机上
    # 那正是被证伪的混杂臂）。选不出一条能钉住的规则 ⇒ 绑定会**静默失效**，因此
    # 在这里失败闭合（拒绝在构造任何运行时之前），绝不发一条注定不起作用的声明。
    # §F/F2 的**声明层面**失败闭合（绑定键 = 判定落进的那道题，只有能在**选择那
    # 一刻**把这道题钉住的规则才让它存在）由身体自己的声明回答、在
    # `ProductionRuntime.create_drive` 里拒绝——入口不认识任何具体环境的规则，
    # 因此这里不复制那份清单（同一件事一份实现；主体层不 import 文字环境）。
    return True


def _object_production_binding_from_args(args: argparse.Namespace) -> str | None:
    """§AK：这条对象级绑定声明的**已声明观察维名**，或 ``None``（未声明）。

    它是**一条字符串声明**（维名），不是开关：维名本身必须在本通道**声明的观察维序**
    里——那份维序只有在运行时构造身体之后才存在，因此这里只做"入口"能做的两件事：
    ① 拒绝在文字通道之外声明它（那条维名只在文字通道的编码合同里存在，在别处声明
    必然是空转的）；② 拒绝空白维名。维序核对在 `ProductionRuntime` 构造里做（同一件
    事一处实现，入口不认识任何具体环境的维名）。
    """
    declared = getattr(args, "drive_object_production_binding", None)
    if declared is None:
        return None
    if not isinstance(declared, str) or not declared.strip():
        raise SystemExit(
            "--drive-object-production-binding needs the declared observation "
            "dimension name that carries her produced symbol; an empty name is "
            "refused instead of being silently dropped")
    environment = getattr(args, "environment", SCREEN_ENVIRONMENT_ID)
    if environment != TEXT_ENVIRONMENT_ID:
        raise SystemExit(
            "--drive-object-production-binding reads the body-declared produced "
            f"symbol and is refused outside --environment {TEXT_ENVIRONMENT_ID} "
            "(a declaration that is silently dropped is refused instead)")
    return declared.strip()


def _add_projection_readout_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dn-projection-readout", action="store_true",
        help=("explicitly enable the versioned bounded projection readout "
              "candidate family: the hidden readout is fitted by least squares "
              "over ALL input coordinates under declared L2/L1 bounds, instead "
              "of a single coordinate. It never adds an accept slot, raises the "
              "budget, or relaxes a gate (same real-forward reconciliation, same "
              "holdout/paired/health gates, same atomic commit and degeneracy "
              "rejection), and it is recorded in the durable control state; a "
              "restart with an unknown/conflicting policy fails closed. Off by "
              "default"))
    parser.add_argument(
        "--dn-gated-readout", default=None, metavar="DIM",
        help=("(R2/M1+M3) explicitly enable the versioned gated layered readout "
              "candidate family: candidates are layered by the DECLARED context "
              "observation dimension (arg = that dimension name, e.g. the statement "
              "frame's operator slot 'stmt_sym_01'), and each layer is fitted on its "
              "own rows with the existing bounded-projection + orthogonal "
              "least-squares machine; the gate coefficient is closed form. It reads "
              "only an already-declared observation coordinate (no new environment "
              "declaration), adds no accept slot, raises no budget and relaxes no gate "
              "(same real-forward reconciliation, same holdout/paired/health gates, "
              "same minimum effect size). It is recorded in the durable control "
              "state; a restart with an unknown/conflicting policy fails closed, and "
              "a dimension name outside this channel's declared observation "
              "dimensions is refused when the growth module is constructed. Off by "
              "default"))
    parser.add_argument(
        "--dn-min-effect-size", action="store_true",
        help=("explicitly add the declared MINIMUM EFFECT SIZE to the acceptance "
              "criterion (paired gain >= min_effect_size in prediction units; the "
              "observation range is the declared unit interval). It is an "
              "additional, stricter condition on top of the paired-dimension "
              "gate and requires it; off by default"))
    parser.add_argument(
        "--dn-min-effect-size-value", type=float, default=None,
        help=("override the declared minimum effect size (default = the module "
              "declaration MIN_PAIRED_EFFECT_SIZE); refused without "
              "--dn-min-effect-size"))
    parser.add_argument(
        "--dn-verdict-supervision", default=None, metavar="DIM:TOKEN,...",
        help=("(K1) explicitly enable the declared verdict supervision: the "
              "transition evidence carries what the environment judged this "
              "production to be, and growth fits that pairing on the DECLARED "
              "target dimensions (each entry names one observation dimension of "
              "this channel and the verdict token it indicates, e.g. "
              "'self_verdict_verified:VERIFIED'). It uses the same closed-form "
              "residual pathway and the same gates (holdout, paired-dimension, "
              "structural health, minimum effect size): no new gate, no relaxed "
              "gate, no weight changed. Off by default; a dimension name or "
              "verdict token outside the declared sets is refused when the "
              "runtime/growth module is constructed"))

    parser.add_argument(
        "--dn-supervised-dimension-coverage", action="store_true",
        help=("(Q) explicitly enable the declared supervised-dimension coverage: the "
              "dimensions declared by --dn-verdict-supervision occupy the priority "
              "prefix of the candidate dimension scan (the gated family's per-dimension "
              "scan, the projection family's preview slots and the unified hidden "
              "candidate sort key), so the candidates are actually offered on the "
              "supervised dimensions instead of only on the ones with the largest "
              "error. It is a pure ORDER declaration: no preview slot, no "
              "candidate/attempt budget, no gate, no criterion, no weight and no "
              "minimum effect size is changed, and a candidate ordered first still has "
              "to pass every gate. The covered dimensions have ONE source (the declared "
              "verdict supervision targets) - this switch carries no dimension list of "
              "its own. Off by default (bit-for-bit identical order); requires "
              "--dn-verdict-supervision"))
    parser.add_argument(
        "--dn-task-frame-binding", default=None,
        choices=("transition-before", "settled-observation"),
        help=("(V1) explicitly declare WHICH FRAME the task target (answer/verdict) "
              "is paired with. 'transition-before' (the default when the flag is "
              "absent) is the pre-existing pairing: the input frame is this "
              "transition's own before frame. 'settled-observation' uses the frame "
              "the judged-problem evidence ITSELF bound "
              "(judged_problem_binding.observation_frame, i.e. the previous "
              "transition's after observation) as the input frame of the task "
              "target - that is the frame the judged problem actually lives in "
              "(measured: statement match 318/319 and per-row arithmetic 317/317 "
              "under that pairing vs 20/319 and 35/317 under the before pairing). "
              "It changes no gate, no criterion, no weight and no bound; the input "
              "frame identity and a pairing self-check (statement match / answer "
              "match) are recorded per item, and an unresolvable frame is refused "
              "instead of being substituted. Off by default (bit-for-bit identical "
              "evidence construction)"))
    parser.add_argument(
        "--dn-timeline", action="store_true",
        help=("(AD / Z-5.1+5.2) explicitly declare the TIMELINE STORE: the "
              "environment verifier's own three-valued verdict is keyed by the "
              "transition's POSITION (time_index) and read back BY POSITION. It "
              "adds (1) an optional declared fact block 'timeline_facts' (schema "
              "dn-timeline-fact-v1) inside the EXISTING evidence pool entry - no "
              "new file, no new I/O; (2) two READ-ONLY readbacks: 'what was the "
              "last verdict' (the most recent entry with time_index strictly less "
              "than t) and 'what happened N steps ago' (the [t-N, t) window, N "
              "bounded by the ALREADY DECLARED MAX_EVIDENCE_WINDOW - no new "
              "number); (3) the verdict is read from the timeline only: the "
              "supervised target's verdict comes from the timeline by position, "
              "and the frame's verdict indicator dimensions are demoted to "
              "read-only facts. Failure closed: t not in the timeline / window "
              "shorter than N / no declared verdict ⇒ 'no checkable fact', never a "
              "substitute, and that item enters no gate and is not booked as "
              "aligned. It changes no gate, no criterion, no weight, no budget and "
              "no threshold. Requires --dn-verdict-supervision and the timeline "
              "frame contract (--text-encoding-contract "
              "text-code-point-squashed-statement-frame-timeline-v1) for the frame "
              "self-reported position facts; a new contract id means a NEW DATA "
              "ROOT (an existing root is never migrated silently)"))
    parser.add_argument(
        "--dn-object-identity", action="store_true",
        help=("(AE / Z-4.1+4.2) explicitly declare the OBJECT IDENTITY + EXTENT: the "
              "object a frame carries gets an identity TOKEN that is a pure function "
              "of the frame's OWN declared coordinates - the frame contract's "
              "declared content block (declared dimension names + slot indices) "
              "restricted to the DECLARED OBJECT EXTENT (a POSITION fact the frame "
              "contract states, produced by this environment's own verifier: how "
              "many statement-frame slots belong to the object). Block values are "
              "compared BITWISE (float64 bit pattern), with no tolerance, and the "
              "token never depends on time, frame ordinal, window offset or history, "
              "so the same object seen twice gets the same token and different "
              "objects never collide. It fills the timeline fact block's "
              "object_token / object_block_size / object_extent fields inside the "
              "EXISTING pool entry (no new file, no new I/O) and keeps read-only "
              "ledgers of the three criteria (identity / separability / no drift); "
              "anything unreadable is FAILURE CLOSED (token null + a stable reason "
              "code, never substituted). No numeric knob, no threshold, no "
              "tolerance, no budget: it changes no gate, no criterion, no weight "
              "and no bound. Requires --dn-timeline, --dn-task-frame-binding and "
              "the object-extent frame contract (--text-encoding-contract "
              "text-code-point-squashed-statement-frame-timeline-object-extent-v1); "
              "a new contract id means a NEW DATA ROOT (an existing root is never "
              "migrated silently)"))
    parser.add_argument(
        "--dn-eligibility-tag", action="store_true",
        help=("(AF / Z-3.1+3.3) explicitly declare the ELIGIBILITY TAG: which of the "
              "DECLARED task-content coordinates were LIVE at the moment the decision "
              "was made. tag(t) = Live(decision frame vs PREVIOUS decision frame) ∩ "
              "declared task-content block, compared BITWISE with NO tolerance; the "
              "fed vector is the SAME projection the readout uses (dn_input_vector ⊕ "
              "action code). It is a DERIVED fact: it adds no key to the evidence pool "
              "(no new I/O), it changes no gate, no criterion, no weight, no budget "
              "and no threshold, and it is computed in the GROWTH thread only - the "
              "decision path (cycle.*) is untouched. A bounded read-only per-round "
              "block (7 fixed tag-size buckets / refusal codes / which columns the "
              "candidates really used and which of those fall outside the tag) is "
              "attached to the growth events; anything unreadable is FAILURE CLOSED "
              "with a stable reason code, never substituted. Requires "
              "--dn-task-frame-binding settled-observation (the decision frames) and "
              "a frame contract that declares the task-content dimensions"))
    parser.add_argument(
        "--dn-eligibility-tag-columns-only", action="store_true",
        help=("(AF / Z-3.4, SECOND STAGE) turn the declared tag into a declared COLUMN "
              "FILTER: the gated family's candidate columns must be a subset of the "
              "union of the tag over that round's row set. An empty filtered column "
              "set refuses the candidate with 'tag-support-too-small' - the "
              "declaration is never silently ignored and never falls back to all "
              "columns. Off by default (the first stage only RECORDS: it changes no "
              "candidate). Requires --dn-eligibility-tag"))
    parser.add_argument(
        "--dn-teaching-modulator", default=None, metavar="MAPPING",
        choices=None,
        help=("(AG / Z-6.2+6.3) explicitly declare the TEACHING CHANNEL (E2): the "
              "environment verifier's own three-valued verdict is turned into a "
              "BINARY GATE by the DECLARED mapping - gate(t) in {open, withhold} "
              "ONLY (no sign, no magnitude, no third state) - and the declared write "
              "rule is 'write(t, c) is allowed iff c in tag(t) (E1: where) AND "
              "gate(t) = open (E2: whether this experience is written into the "
              "structure)'. The verdict's NUMERIC forms (1.0/0.0, tokens, answers, "
              "expressions) enter NO target, NO design matrix and NO weight: this "
              "declaration is mutually exclusive with verdict supervision (the same "
              "verdict cannot be both a gate and a target), and the verdict is read "
              "from the transition's own field only (never from the frame's lagging "
              "indicator dimensions). The fit row sets become (complete-case rows) "
              "AND (gate-open rows); rows below the ALREADY DECLARED "
              "min_support_items / MIN_GATED_LAYER_ITEMS fail closed (no threshold "
              "is changed). It changes no gate, no criterion, no weight and no "
              "budget, carries no content, and has no numeric knob. Requires "
              "--dn-eligibility-tag; a new declaration means a NEW DATA ROOT"))
    parser.add_argument(
        "--dn-credit-target", default=None, metavar="MODE",
        help=("(AI) explicitly declare the CREDIT TARGET: when the gate is open, take "
              "the symbol SHE HERSELF PRODUCED - read from HER OWN self-observation "
              "channel of the transition's own frame, i.e. the DECLARED value of the "
              "symbol she actually produced - as the target of the PRODUCTION "
              "dimension. No external quantity is injected: no answer, no arithmetic "
              "rule, no template, no lookup, no retrieval; the verdict is not read as "
              "a value (only as the gate). Target dimension = the declared "
              "self-observation dimension 'self_produced_symbol_identity' of THIS "
              "channel's own declared observation order (resolved with the same "
              "bucketing rule the error uses; unresolvable means refuse to construct); "
              "gate = E2's gate (VERIFIED/FAILED -> open, INCONCLUSIVE/undeclared -> "
              "withhold); columns = E1's tag (unchanged). The declared dimension is "
              "put FIRST in the EXISTING priority prefix (scan order + unified sort "
              "key) because 'which dimension is written' is otherwise decided by error "
              "magnitude and the declaration would be structurally inert - it orders "
              "candidates only and changes no gate, no criterion, no weight, no budget "
              "and no threshold. Requires --dn-teaching-modulator (the gate has exactly "
              "one declared source) and is mutually exclusive with "
              "--dn-verdict-supervision (the same verdict cannot be both a gate and a "
              "target). No numeric knob; a new declaration means a NEW DATA ROOT"))
    parser.add_argument(
        "--dn-gated-decision-frame-columns", action="store_true",
        help=("(V2) explicitly restrict the gated family's candidate columns to the "
              "columns that are NON-DEGENERATE ON THE DECISION FRAME: a column whose "
              "number of distinct values on a layer's rows is below the ALREADY "
              "DECLARED min_distinct_values carries no identifiable variation on that "
              "layer, so it is kept out of that layer's least-squares design matrix "
              "(its contribution is the existing known constant), and if the declared "
              "max_condition_number is still hit the least-varying column is dropped "
              "first (deterministic). It adds no new threshold, no budget, no gate, "
              "no weight and changes no acceptance criterion; the reason codes are "
              "unchanged and a layer that cannot be fitted still fails closed with "
              "the same code. Off by default (bit-for-bit identical construction); "
              "requires --dn-gated-readout"))
    parser.add_argument(
        "--dn-gated-support-items", type=int, default=None, metavar="N",
        help=("(Y) explicitly declare the SUPPORT BOUND of one proposal cycle: how "
              "many of the most recent transitions (within the declared 80%% support "
              "side of the evidence window) the proposal geometry uses. It changes "
              "the input geometry only - the 80/20 split point and the holdout stay "
              "exactly as they are, no gate, criterion, weight, budget or bound is "
              "touched, and the value is bounded by the ALREADY DECLARED evidence "
              "window (raising that window is a different contract). Undeclared (the "
              "default) keeps the module declaration MAX_SUPPORT_ITEMS = 16 "
              "bit-for-bit; requires --dn-gated-readout (the declaration lives on "
              "that policy and is reconciled in the durable control state)"))
    parser.add_argument(
        "--dn-gated-normalized-direction-solve", action="store_true",
        help=("(U/T1) explicitly declare the SCALE CONVENTION of the gated layer's "
              "direction solve: the direction step is solved on per-column "
              "normalized coordinates (affine z = (x - m)/s, mapped back by the same "
              "ratio) and the condition number is therefore read on the normalized "
              "Gram matrix. The semantics stay the ALREADY DECLARED "
              "max_condition_number bound - that number is not changed - because the "
              "raw-coordinate reading confuses a UNIT difference (observation scale "
              "1e-2..1e0 next to the constant 1.0) with collinearity. It changes no "
              "gate, criterion, weight, budget or bound; off by default (bit-for-bit "
              "identical construction); requires --dn-gated-readout"))
    parser.add_argument(
        "--dn-gated-guard-prefix-search", action="store_true",
        help=("(U/T2) explicitly declare the SEARCH ORDER of the gated layer "
              "construction: instead of fitting the greedy's full coordinate prefix "
              "and only then running the sign/gate guard, the construction walks the "
              "prefixes (1 column, then 2, ...) and stops at the FIRST prefix that "
              "passes the SAME guard, with the SAME max_coordinates bound. It "
              "changes no guard criterion, no threshold, no budget, no gate, no "
              "weight; off by default (bit-for-bit identical construction); requires "
              "--dn-gated-readout"))
    parser.add_argument(
        "--dn-projection-preview-priority", default=None, metavar="DIM,...",
        help=("(L) explicitly enable the declared projection preview/attempt "
              "priority: the candidates whose readout coordinates include a "
              "DECLARED answer/verdict dimension (tier 0) or read both an "
              "observation and an action-code coordinate (tier 1) are offered the "
              "same preview slots and the same hidden attempt slot first. It adds "
              "no slot, no budget, no gate and changes no weight or criterion: "
              "the candidate pool, every gate and the acceptance criterion "
              "(including the minimum effect size) are untouched, and a candidate "
              "that is ordered first still has to pass all of them. Off by "
              "default (bit-for-bit identical records and order); requires "
              "--dn-projection-readout, and a dimension name outside the "
              "channel's declared observation dimensions is refused when the "
              "growth module is constructed"))
    parser.add_argument(
        "--dn-gated-attempt-priority", action="store_true",
        help=("(R2e) explicitly enable the declared gated-candidate attempt order: "
              "candidates built by the gated layered family take the declared tier "
              "0 and every other hidden candidate keeps tier 1, so the SAME batch of "
              "candidates, the SAME budgets and the SAME gates only change WHO is "
              "tried first (deterministic tie-break = the pre-existing key, so "
              "non-gated candidates do not change places among themselves). This is "
              "the same single implementation as (L)'s projection preview priority "
              "(_preview_priority_prefix / _hidden_priority_sort_key). It adds no "
              "preview slot, no candidate/attempt budget, no gate, and no weight; a "
              "candidate that is ordered first still has to pass every gate. Off by "
              "default (bit-for-bit identical order); requires --dn-gated-readout"))

    parser.add_argument(
        "--drive-verified-binding", action="store_true",
        help=("(" + TEXT_ENVIRONMENT_ID + ") explicitly enable the declared "
              "'one verified exposure binds' path: the durable pool's "
              "closed-form fact (declared problem identity, exact action "
              "identity) -> VERIFIED is read as one added, bounded preference "
              "term (one VERIFIED exposure binds, one recorded FAILED on the "
              "same pair withdraws it). It replaces no statistical growth, "
              "changes no gate/weight/verdict/credit of any existing path, and "
              "is recorded (with the evidence refs and the rollback plan) in "
              "the selection trace. Off by default"))
    parser.add_argument(
        "--drive-internal-value", default=None, metavar="MODE",
        help=("declare the internal value channel out of its declared closed set: a "
              "BOUNDED scoring term built ONLY from body-anchored, unforgeable facts "
              "(capture continuity, real dispatch/observation, body contract, rate "
              "limit, whether the world actually changed). It is neither a gate nor a "
              "target and changes no weight/criterion/budget; a value with no anchor "
              "available adds nothing (fails closed). Off by default (bit-for-bit "
              "identical)"))
    parser.add_argument(
        "--drive-object-production-binding", default=None, metavar="DIM",
        help=("(" + TEXT_ENVIRONMENT_ID + ") lift the declared 'one verified "
              "exposure binds' path from the ACTION-IDENTITY level to the "
              "OBJECT-IDENTITY level and bind the PRODUCTION: the key becomes "
              "the declared object identity (the token the object-identity "
              "declaration already records) and the value becomes the declared "
              "identity value of the symbol SHE produced (read from her own "
              "self-observation dimension DIM), established on a gate-open "
              "VERIFIED row and withdrawn by a gate-open FAILED on the same "
              "(object, produced value); bindings further than the already "
              "declared evidence window behind the newest settled row expire. "
              "It replaces the key and the value of the ONE existing binding "
              "term (no new scoring term, no changed weight/gate/criterion/"
              "budget) and enables that term itself; it requires the declared "
              "object identity and the declared teaching modulator (the gate "
              "has one source). Off by default (bit-for-bit identical)"))
    parser.add_argument(
        "--drive-candidate-telemetry", action="store_true",
        help=("(AO) explicitly declare the PER-CANDIDATE DURABLE TELEMETRY: every "
              "candidate's already-computed selection-time signals (error_signal, "
              "error_signal_raw, disagreement, score), the consequence-gate facts "
              "that tell 'multiplied to zero by the gate' apart from 'no error "
              "measured yet' (consequence_factor / evidence_entries / "
              "verified_entries), the disagreement comparability record (band, "
              "per-member mean_abs/ratio, participating/excluded) and THAT "
              "candidate's own DN prediction on the declared dimensions "
              "(self_produced_symbol_identity and self_verdict_verified) are "
              "written into the EXISTING settlement event and the EXISTING durable "
              "evidence entry. It only RECORDS values the selection has already "
              "computed: no score, gate, weight, budget or threshold changes; the "
              "record is bounded by (candidates scored x fixed field count) and is "
              "independent of run length and pool size. Both declared prediction "
              "dimensions must be part of this channel's own declared observation "
              "order (otherwise the run is refused instead of silently recording "
              "nulls). Off by default (the event and the pool entry are "
              "byte-for-byte identical)"))


def _production(args: argparse.Namespace) -> int:
    """Reject the retired policy entry without constructing a body."""
    if args.headless:
        raise SystemExit("formal training refuses headless/sandbox execution; use live on the real machine")
    region = tuple(args.region) if args.region else None
    _require_bound_target(args, region)
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1")
    if args.explore:
        raise SystemExit("--explore no longer selects fixed game directions; use live for the subject drive")
    if args.compile_manual:
        raise SystemExit("--compile-manual is a historical compiler, not a screen policy admission protocol")
    raise SystemExit("production/train are retired; use live with an explicit target and permission scope")


def _doctor(config: RuntimeConfig) -> int:
    config.create_layout()
    for report in probe_capabilities(config):
        print(f"{report.name}: {report.status.value} - {report.detail}")
    return 0


def _controlled_desktop(args: argparse.Namespace) -> int:
    if args.capture_scope == "window" and not args.window_title and not args.process and args.process_id is None and args.hwnd is None:
        raise SystemExit("controlled-desktop requires a window title, process, process id, or hwnd")
    region = tuple(args.region) if args.region else None
    if not args.connect:
        print("controlled-desktop: CONFIGURED (not connected; pass --connect to bind the actual foreground window)")
        print(f"data_root: {args.data_root}")
        print(f"capture_scope: {args.capture_scope}")
        print(f"window_title: {args.window_title or '<process-bound>'}")
        print(f"process: {args.process or '<title-bound>'}")
        print(f"display_id: {args.display_id or '<all-displays>'}")
        print(f"region: {region or '<window-bounded>'}")
        return 0
    from xiaomeng.environments.screen.production_body import build_body

    body = build_body(
        data_root=args.data_root,
        window_title=args.window_title or "",
        process=args.process,
        region=region,
        process_id=args.process_id,
        hwnd=args.hwnd,
        capture_scope=args.capture_scope,
        display_id=args.display_id,
        enable_input=False,
    )
    try:
        body.start()
        frame = body.capture()
        print("controlled-desktop: CONNECTED (observation only; input disabled)")
        print(f"data_root: {args.data_root}")
        print(f"frame_id: {frame.frame_id}")
        print(f"frame_evidence_ref: {frame.evidence_ref}")
        print("training_body: real screen; this probe does not establish learning")
    finally:
        body.close()
    return 0


def _load_action_grant(path: Path | None) -> ExplicitActionGrant | None:
    """Load the operator's explicit action grant from one declared file.

    The CLI accepts **only** an explicit file path.  There is no inline
    declaration, no ``--allow-all``, no default grant and no implicit
    ``LOW``/``reversible``: a missing, unreadable, malformed or refused
    declaration aborts the command before any body or runtime is constructed.
    The file's digest identifies its content and is not an authentication of
    the source; the operator is the source.
    """
    if path is None:
        return None
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"--action-grant could not be read: {type(exc).__name__}: {exc}") from exc
    try:
        declaration = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--action-grant is not valid JSON: {exc}") from exc
    try:
        return ExplicitActionGrant.from_declaration(declaration)
    except InvalidActionGrant as exc:
        raise SystemExit(f"--action-grant declaration is refused: {exc}") from exc


def _live_max_cycles(args: argparse.Namespace) -> int | None:
    """Resolve the run bound from ``--steps`` / ``--max-cycles``.

    ``None`` means the subject runs until it is stopped by the operator.
    """
    steps, cycles = args.steps, args.max_cycles
    if steps is not None and cycles is not None and steps != cycles:
        raise SystemExit("--steps and --max-cycles disagree; pass only one of them")
    value = steps if steps is not None else cycles
    if value is not None and value < 1:
        raise SystemExit("--steps/--max-cycles must be at least 1")
    return value


def _require_bound_target(
    args: argparse.Namespace, region: tuple[int, int, int, int] | None,
) -> None:
    """Fail closed unless the operator named a real capture target.

    The continuous subject dispatches real input, so it never starts from an
    implicit or full-desktop source: a window title, process, process id,
    hwnd, display id, or region must be declared explicitly.
    """
    if args.capture_scope == "window" and not (
        args.window_title or args.process
        or args.process_id is not None or args.hwnd is not None
    ):
        raise SystemExit(
            "live requires an explicit target: --window-title, --process, "
            "--process-id, or --hwnd")
    if args.capture_scope == "display" and not args.display_id:
        raise SystemExit("live requires --display-id for display capture")
    if args.capture_scope == "region" and region is None:
        raise SystemExit("live requires --region X Y W H for region capture")
    if args.capture_scope == "desktop" and not getattr(args, "allow_full_desktop_input", False):
        raise SystemExit(
            "live refuses unbound full-desktop capture; bind --window-title, "
            "--process, --process-id, --hwnd, --display-id, or --region "
            "(controlled-desktop --capture-scope desktop --connect remains the "
            "single-frame probe path)")


def _accept(args: argparse.Namespace) -> int:
    """Run the one read-only acceptance authority over a durable data root.

    The pass itself writes nothing; ``--output`` is the operator's explicit
    decision to store the canonical report at a chosen path.  The exit code is
    ``0`` only when the structural acceptance passed, so a caller cannot read a
    partial result as success.
    """
    from .acceptance import AcceptanceAuthority

    authority = AcceptanceAuthority(args.data_root, namespace=args.namespace)
    held_out = authority.declared_held_out() if args.held_out == "declared" else ()
    report = authority.evaluate(held_out=held_out)
    text = report.to_json()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"acceptance_report: {args.output}")
    body = report.to_dict()
    print(f"acceptance: {body['status']}")
    print(f"data_root: {body['data_root']}")
    print(f"held_out_episodes: {len(held_out)}")
    print(f"structure_complete: {body['structure_complete']}")
    print(f"experience_retained: {body['experience_retained']}")
    print(f"behavior_improved_on_held_out: {body['behavior_improved_on_held_out']}")
    print(f"task_learning_verified: {body['task_learning_verified']}")
    for blocker in body["blockers"]:
        print(f"blocker: {blocker}")
    print("report_json: " + text.strip())
    return 0 if report.passed else 1


def _text_environment_config(args: argparse.Namespace) -> dict:
    """Resolve the text environment's declaration, or fail closed.

    The operator names one real, readable source path and states its
    provenance explicitly.  A missing/undeclared path, an unreadable path, a
    directory, a path inside this run's own data root, a sink that *is* the
    source, or a screen target flag next to the text environment is refused
    here, before any runtime or body is constructed.  Nothing is defaulted and
    nothing is guessed: a run that cannot state where its observations come
    from does not start.
    """
    source = args.text_source
    if not source:
        raise SystemExit(
            "--environment text-stream requires --text-source PATH: the real "
            "external text source to observe must be declared explicitly "
            "(there is no default source)")
    if args.text_source_provenance is None:
        raise SystemExit(
            "--environment text-stream requires --text-source-provenance "
            f"({'|'.join(TEXT_PROVENANCE_CHOICES)}): the source's origin is "
            "evidence and is never defaulted. Use 'external' for a real "
            "external text source and 'synthetic' for a test fixture or any "
            "simulated text")
    declared_screen = [
        flag for flag, name in SCREEN_TARGET_FLAGS
        if getattr(args, name, None)
    ]
    if args.allow_full_desktop_input:
        declared_screen.append("--allow-full-desktop-input")
    if args.capture_scope != "window":
        declared_screen.append("--capture-scope")
    if declared_screen:
        raise SystemExit(
            "the text environment has no screen target: "
            f"{', '.join(sorted(declared_screen))} cannot be combined with "
            "--environment text-stream (a declaration that is silently dropped "
            "is refused instead)")
    path = Path(source)
    if not path.exists():
        raise SystemExit(
            f"--text-source does not exist: {source!r}; a real readable source "
            "path must be declared (no fallback source is guessed)")
    if path.is_dir():
        raise SystemExit(
            f"--text-source is a directory, not a text stream: {source!r}")
    if not os.access(path, os.R_OK):
        raise SystemExit(
            f"--text-source is not readable read-only: {source!r}")
    root = os.path.normcase(os.path.abspath(str(args.data_root)))
    resolved = os.path.normcase(os.path.abspath(str(path)))
    try:
        inside_data_root = os.path.commonpath([root, resolved]) == root
    except ValueError:  # different drives cannot contain each other
        inside_data_root = False
    if inside_data_root:
        raise SystemExit(
            f"--text-source {source!r} lives inside this run's data root "
            f"{str(args.data_root)!r}: a stream produced by the run itself is "
            "not an external source and cannot be declared as one")
    config: dict = {
        "stream_path": str(path),
        "source_provenance": str(args.text_source_provenance),
    }
    if args.text_sink:
        sink = Path(args.text_sink)
        if os.path.normcase(os.path.abspath(str(sink))) == resolved:
            raise SystemExit(
                "the action sink cannot be the observation source: the source "
                "is read-only and the sink is append-only; they must be "
                "different files")
        config["sink_path"] = str(sink)
    window = args.text_window_codepoints
    if window is not None:
        if int(window) < 1:
            raise SystemExit("--text-window-codepoints must be at least 1")
        config["window_codepoints"] = int(window)
    advance = args.text_advance_codepoints
    if advance is not None:
        if int(advance) < 1:
            raise SystemExit("--text-advance-codepoints must be at least 1")
        config["advance_codepoints"] = int(advance)
    if args.text_stream_encoding:
        config["stream_encoding"] = str(args.text_stream_encoding)
    contract = getattr(args, "text_encoding_contract", None)
    if contract is not None:
        # 声明式观察编码合同：入口**不认识任何具体合同**（环境无关），只把它原样
        # 交下去；"这个 id 是不是一条已声明的合同"由适配器自己的声明校验回答
        # （见下面的 `validate_declaration` 钩子）。不给这个参数时配置里根本没有
        # 这一项，环境用它自己的缺省声明（旧根/旧运行的路径一行都不多）。
        if not str(contract).strip():
            raise SystemExit(
                "--text-encoding-contract must be a non-empty declared contract id")
        config["encoding_contract"] = str(contract)
    segments = getattr(args, "text_source_segments", None)
    if segments:
        segments_path = Path(segments)
        if not segments_path.exists():
            raise SystemExit(
                f"--text-source-segments does not exist: {segments!r}")
        if segments_path.is_dir():
            raise SystemExit(
                f"--text-source-segments is a directory, not a manifest file: "
                f"{segments!r}")
        if not os.access(segments_path, os.R_OK):
            raise SystemExit(
                f"--text-source-segments is not readable read-only: {segments!r}")
        config["segments_path"] = str(segments_path)
    conditioning = getattr(args, "consequence_conditioning", None)
    if conditioning is not None:
        # 声明式机制：入口**不认识任何具体机制**，只把它原样交下去；"这个 id 是不是
        # 一条已声明的机制、它需要的情境身份是否已声明"由适配器自己的声明校验回答
        # （见下面的 `validate_declaration` 钩子）。不给这个参数时配置里根本没有
        # 这一项，运行时因此连这个键都读不到（旧路径一行都不多）。
        if not str(conditioning).strip():
            raise SystemExit(
                "--consequence-conditioning must be a non-empty declared "
                "mechanism id")
        config["consequence_conditioning"] = str(conditioning)
    read_interval = getattr(args, "text_read_interval_seconds", None)
    if read_interval is not None:
        # 声明的阅读节奏（秒）：入口**不认识它的语义**，只把它原样交下去；形状
        # （有限非负浮点）由适配器自己的声明校验回答。不给这个参数时配置里根本
        # 没有这一项，身体因此连这个键都读不到（旧路径一行都不多）。
        config["read_interval_seconds"] = float(read_interval)
    abstain_action = getattr(args, "text_abstain_action", None)
    if abstain_action is not None:
        # 声明的弃答动作：入口**不认识任何具体动作**，只把它原样交下去；"这个取值
        # 是不是一条已声明的动作"由适配器自己的声明校验回答（见下面的
        # `validate_declaration` 钩子）。不给这个参数时配置里根本没有这一项，身体
        # 因此连这个键都读不到（旧路径一行都不多）。
        if not str(abstain_action).strip():
            raise SystemExit(
                "--text-abstain-action must be a non-empty declared action name")
        config["abstain_action"] = str(abstain_action)
    into_void_fact = getattr(args, "text_into_void_fact", None)
    if into_void_fact is not None:
        # 声明的产出侧对称事实：与上面同一条入口规则（不认识语义，只原样交下去；
        # "这个取值是不是一条已声明的事实"由适配器自己的声明校验回答）。
        if not str(into_void_fact).strip():
            raise SystemExit(
                "--text-into-void-fact must be a non-empty declared fact name")
        config["into_void_fact"] = str(into_void_fact)
    aggregation = getattr(args, "text_situation_aggregation", None)
    if aggregation is not None:
        # 声明式聚合：入口**不认识它的语义**，只把它原样交下去；"这个取值是不是一条
        # 已声明的聚合、它需要的是哪条机制"由适配器自己的声明校验回答（见下面的
        # `validate_declaration` 钩子）。不给这个参数时配置里根本没有这一项（旧路径
        # 一行都不多）。
        if not str(aggregation).strip():
            raise SystemExit(
                "--text-situation-aggregation must be a non-empty declared "
                "aggregation id")
        config["situation_aggregation"] = str(aggregation)
    fact_source = getattr(args, "text_situation_fact_source", None)
    if fact_source is not None:
        # 声明的情境事实来源：入口**不认识它的语义**，只把它原样交下去；"这个取值
        # 是不是一条已声明的来源、它需要哪种聚合"由适配器自己的声明校验回答。不给
        # 这个参数时配置里根本没有这一项（旧路径一行都不多）。
        if not str(fact_source).strip():
            raise SystemExit(
                "--text-situation-fact-source must be a non-empty declared "
                "source id")
        config["situation_fact_source"] = str(fact_source)
    goal_matching = getattr(args, "text_goal_matching", None)
    if goal_matching is not None:
        # 声明的**目标匹配**通道：入口**不认识它的语义**，只把它原样交下去；
        # "这个 id 是不是一条已声明的机制、它需要哪条观察编码声明"由适配器自己的
        # 声明校验回答。不给这个参数时配置里根本没有这一项（旧路径一行都不多）。
        if not str(goal_matching).strip():
            raise SystemExit(
                "--text-goal-matching must be a non-empty declared mechanism id")
        config["goal_matching"] = str(goal_matching)
    goal_offset = getattr(args, "text_goal_segment_offset", None)
    if goal_offset is not None:
        # 目标段定位器的**声明参数**：入口不认识它的语义，只原样交下去；形状与
        # 合法性由适配器自己的声明校验回答。不给这个参数时配置里根本没有这一项。
        config["goal_segment_offset"] = int(goal_offset)
    identity_coordinate = getattr(args, "text_action_identity_coordinate", None)
    if identity_coordinate is not None:
        # 声明的**动作参数身份坐标**：入口**不认识它的语义**，只把它原样交下去；
        # "这个 id 是不是一条已声明的公式"由适配器自己的声明校验回答。不给这个
        # 参数时配置里根本没有这一项（旧路径一行都不多，动作码布局与全部事件
        # 逐字节不变）。
        if not str(identity_coordinate).strip():
            raise SystemExit(
                "--text-action-identity-coordinate must be a non-empty declared "
                "formula id")
        config["action_identity_coordinate"] = str(identity_coordinate)
    chain_task = getattr(args, "text_chain_task", None)
    if chain_task is not None:
        # 声明的**两步链式题**：入口**不认识它的语义**，只把它原样交下去；
        # "这个 id 是不是一条已声明的题形、分隔符与记号是否合法"由适配器自己的
        # 声明校验回答。不给这个参数时配置里根本没有这一项（旧路径一行都不多，
        # 题形、事实、判定理由与全部事件逐字节不变）。
        if not str(chain_task).strip():
            raise SystemExit(
                "--text-chain-task must be a non-empty declared mechanism id")
        config["chain_task"] = str(chain_task)
    chain_separator = getattr(args, "text_chain_separator", None)
    if chain_separator is not None:
        # 链式题声明的一部分（分隔符）：形状与合法性由适配器自己的声明校验回答；
        # 单独给出（没有机制）时同样由适配器拒绝，绝不静默丢掉一份声明。
        config["chain_separator"] = str(chain_separator)
    chain_token = getattr(args, "text_chain_previous_result_token", None)
    if chain_token is not None:
        config["chain_previous_result_token"] = str(chain_token)
    current_task_rule = getattr(args, "text_current_task_rule", None)
    if current_task_rule is not None:
        # 声明的**当前题规则**：入口不认识它的语义，只把它原样交下去；"这个取值
        # 是不是一条已声明的规则"由适配器自己的声明校验回答。不给这个参数时配置
        # 里根本没有这一项（旧路径一行都不多）。
        if not str(current_task_rule).strip():
            raise SystemExit(
                "--text-current-task-rule must be a non-empty declared rule name")
        config["current_task_rule"] = str(current_task_rule)
    judged_binding = getattr(args, "text_judged_problem_binding", None)
    if judged_binding is not None:
        # 声明的**判定绑定**：入口不认识它的语义，只把它原样交下去；"这个取值
        # 是不是一条已声明的绑定"由适配器自己的声明校验回答。不给这个参数时配置
        # 里根本没有这一项（旧路径一行都不多）。
        if not str(judged_binding).strip():
            raise SystemExit(
                "--text-judged-problem-binding must be a non-empty declared "
                "binding name")
        config["judged_problem_binding"] = str(judged_binding)
    if segments or contract is not None or conditioning is not None \
            or read_interval is not None or abstain_action is not None \
            or into_void_fact is not None or aggregation is not None             or fact_source is not None or goal_matching is not None \
            or goal_offset is not None or identity_coordinate is not None \
            or chain_task is not None or chain_separator is not None \
            or chain_token is not None or current_task_rule is not None \
            or judged_binding is not None:
        # 环境适配器自己登记的**声明校验**钩子：入口不认识任何具体环境/合同，却在
        # 构造任何运行时/身体之前把这份新声明交给适配器校验一遍；任何拒绝原因
        # 原样成为拒绝启动的理由（绝不用一份没验过的声明启动）。没有任何新声明时
        # 这一步根本不走——旧路径一行都不多。
        from xiaomeng.runtime.environment_registry import resolve_environment

        registration = resolve_environment(TEXT_ENVIRONMENT_ID)
        validate = getattr(registration, "validate_declaration", None)
        if callable(validate):
            try:
                validate(data_root=args.data_root, environment_config=config)
            except Exception as exc:  # noqa: BLE001 - 校验失败 = 拒绝启动
                raise SystemExit(
                    f"--environment {TEXT_ENVIRONMENT_ID} refused the declared "
                    f"configuration: {type(exc).__name__}: {exc}") from exc
    return config


def _live(args: argparse.Namespace) -> int:
    """Run the production subject over one explicitly authorized source.

    The environment is selected explicitly.  Both selections go through the
    same ``ProductionRuntime`` chain: one run lifecycle, one admission
    declaration, one independent-verification path, one pacing/effect-window
    declaration and one restart boundary.  Nothing here creates a second loop
    or a parallel entry.
    """
    region = tuple(args.region) if args.region else None
    max_cycles = _live_max_cycles(args)
    environment = getattr(args, "environment", SCREEN_ENVIRONMENT_ID)
    text_environment_config = None
    if environment == TEXT_ENVIRONMENT_ID:
        text_environment_config = _text_environment_config(args)
    else:
        if getattr(args, "text_source_segments", None):
            # 分区清单属于文字通道的声明：屏幕运行里静默丢掉一份声明是拒绝的。
            raise SystemExit(
                "--text-source-segments declares the text channel's source "
                f"partitions and cannot be combined with --environment "
                f"{environment} (a declaration that is silently dropped is "
                "refused instead)")
        _require_bound_target(args, region)
    # The learning phase is the operator's declared intent for this run: a
    # held-out phase observes and acts but must not update the subject, so the
    # one learning gate is off for it.  The declaration is written into every
    # settled episode, which is what makes the held-out set provable later.
    learning_enabled = args.learning_phase == "live"
    # The explicit grant (if any) is validated before anything runs: a refused
    # declaration must not leave a half-started subject behind.  Omitting the
    # flag keeps the pre-wiring behavior - no default grant is ever invented.
    action_grant = _load_action_grant(args.action_grant)
    from .production import ProductionRuntime

    live_joint_policy, live_joint_fairness_policy = _joint_policies_from_args(args)
    live_action_coupled_policy = _action_coupled_priority_from_args(args)
    live_projection_policy = _projection_readout_from_args(args)
    live_gated_readout_policy = _gated_readout_from_args(args)
    live_gated_attempt_priority = _gated_attempt_priority_from_args(args)
    live_preview_priority_policy = _projection_preview_priority_from_args(args)
    live_preview_clone_policy = _preview_clone_policy_from_args(args)
    live_growth_lock_scope = _growth_lock_scope_from_args(args)
    live_effect_policy = _acceptance_effect_from_args(args)
    live_verdict_supervision = _verdict_supervision_from_args(args)
    live_supervised_dimension_coverage = (
        _supervised_dimension_coverage_from_args(args))
    live_task_frame_binding = _task_frame_binding_from_args(args)
    live_timeline = _timeline_from_args(args)
    live_object_identity = _object_identity_from_args(args)
    live_eligibility_tag = _eligibility_tag_from_args(args)
    live_teaching_modulator = _teaching_modulator_from_args(args)
    live_credit_target = _credit_target_from_args(args)
    live_gated_decision_frame_columns = (
        _gated_decision_frame_columns_from_args(args))
    live_gated_support_items = _gated_support_items_from_args(args)
    live_gated_normalized_direction_solve = (
        _gated_normalized_direction_solve_from_args(args))
    live_gated_guard_prefix_search = _gated_guard_prefix_search_from_args(args)
    live_verified_binding = _verified_binding_from_args(args)
    # §AK：对象级那条声明（它**自己就是使能者**：声明它 ⇒ 既有那条绑定打分槽存在，
    # 槽里放对象级事实）。未声明时这一行返回 None，转交的选项集合与旧路径逐位相同。
    live_object_production_binding = _object_production_binding_from_args(args)
    exploration_mechanism, exploration_interval = _drive_exploration_from_args(args)
    shared = dict(
        data_root=args.data_root,
        audio_sources=tuple(args.audio_source or ()),
        audio_device_ids=tuple(args.audio_device_id or ()),
        audio_block_duration_s=args.audio_block_duration,
        dn_action_encoding=args.dn_action_encoding,
        dn_output_readout=args.dn_output_readout,
        dn_candidate_fairness_policy=_candidate_fairness_from_args(args),
        dn_joint_readout_policy=live_joint_policy,
        dn_joint_candidate_fairness_policy=live_joint_fairness_policy,
        action_grant=action_grant,
        learning_enabled=learning_enabled,
    )
    if live_action_coupled_policy is not None:
        # 只有**显式声明**了这条策略时才多传这个选项（未声明时转交的选项集合与
        # 旧路径逐位相同 —— 屏幕路径的"转发集合恰好是既有选项"这条不变量因此不变）。
        shared["dn_action_coupled_priority_policy"] = live_action_coupled_policy
    if live_projection_policy is not None:
        # 同上：只有显式声明时才多传这两个选项。
        shared["dn_projection_readout_policy"] = live_projection_policy
    if live_gated_readout_policy is not None:
        # M1+M3（R2）：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的
        # 选项集合与旧路径逐位相同）。
        shared["dn_gated_readout_policy"] = live_gated_readout_policy
    if live_preview_priority_policy is not None:
        # §L：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_projection_preview_priority_policy"] = live_preview_priority_policy
    if live_gated_attempt_priority is not None:
        # R2e：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_gated_attempt_priority_policy"] = live_gated_attempt_priority
    if live_preview_clone_policy is not None:
        # §H2/S2：同样只在显式声明时多传（默认关闭时选项集合逐位不变）。
        shared["dn_preview_clone_policy"] = live_preview_clone_policy
    if live_growth_lock_scope != "whole-cycle":
        # §H2/S3：默认作用域不产生任何新选项（逐位不变）。
        shared["dn_growth_lock_scope"] = live_growth_lock_scope
    if live_effect_policy is not None:
        shared["dn_acceptance_effect_policy"] = live_effect_policy
    if live_verdict_supervision is not None:
        # K1（§K）：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的
        # 选项集合与旧路径逐位相同）。
        shared["dn_verdict_supervision_policy"] = live_verdict_supervision
    if live_supervised_dimension_coverage is not None:
        # §Q：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_supervised_dimension_coverage_policy"] = (
            live_supervised_dimension_coverage)
    if live_task_frame_binding is not None:
        # §V：只有**显式声明**了这条策略时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_task_frame_binding_policy"] = live_task_frame_binding
    if live_timeline is not None:
        # §AD：只有**显式声明**了时间线时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_timeline_policy"] = live_timeline
    if live_object_identity is not None:
        # §AE：只有**显式声明**了对象身份时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_object_identity_policy"] = live_object_identity
    if live_eligibility_tag is not None:
        # §AF：只有**显式声明**了资格痕迹时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_eligibility_tag_policy"] = live_eligibility_tag
    if live_teaching_modulator is not None:
        # §AG：只有**显式声明**了教学通道时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_teaching_modulator_policy"] = live_teaching_modulator
    if live_credit_target is not None:
        # §AI：只有**显式声明**了信用目标时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_credit_target_policy"] = live_credit_target
    if live_gated_decision_frame_columns:
        # §V2：只有**显式声明**了这个开关时才多传这个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["dn_gated_readout_decision_frame_columns"] = True
    if live_gated_support_items is not None:
        # §Y：只有**显式声明**了这个支撑上界时才多传这个选项（未声明时转交的选项
        # 集合与旧路径逐位相同）。
        shared["dn_gated_readout_support_items"] = live_gated_support_items
    if live_gated_normalized_direction_solve:
        # §AC：把 §U 已交付的 T1 声明接上入口（只有**显式声明**时才多传这个选项；
        # 未声明时转交的选项集合与旧路径逐位相同）。
        shared["dn_gated_readout_normalized_direction_solve"] = True
    if live_gated_guard_prefix_search:
        # §AC：同上，§U 已交付的 T2 声明（未声明时选项集合逐位不变）。
        shared["dn_gated_readout_guard_prefix_search"] = True
    if live_verified_binding or live_object_production_binding is not None:
        # 只有**显式声明**了这条路径时才多传这个选项（未声明时转交的选项集合与
        # 旧路径逐位相同）。§AK：对象级声明**自己就是使能者**——它替换的是同一条
        # 打分槽的键与值，所以槽必须存在（`ProductionConfig` 里那条依赖会失败闭合）。
        shared["drive_verified_binding"] = True
    if live_object_production_binding is not None:
        shared["drive_object_production_binding"] = live_object_production_binding
    live_internal_value = getattr(args, "drive_internal_value", None)
    if live_internal_value is not None:
        # 只有**显式声明**时才多传这个键（未声明时转交的选项集合与旧路径逐位相同）。
        # 取值闭集在 `ProductionConfig` 里核对（同一件事一处实现）。
        shared["drive_internal_value"] = str(live_internal_value).strip()
    if bool(getattr(args, "drive_candidate_telemetry", False)):
        # §AO：只有显式声明时才多传这个选项（未声明时转交的选项集合与旧路径逐位
        # 相同）。维序核对在 `ProductionRuntime` 构造里做（同一件事一处实现）。
        shared["drive_candidate_telemetry"] = True
    if exploration_mechanism is not None:
        # 只有**显式声明**了这条机制时才多传这两个选项（未声明时转交的选项集合
        # 与旧路径逐位相同）。
        shared["drive_exploration_mechanism"] = exploration_mechanism
        shared["drive_exploration_interval"] = exploration_interval
    if environment == TEXT_ENVIRONMENT_ID:
        runtime = ProductionRuntime.create(
            environment_id=TEXT_ENVIRONMENT_ID,
            environment_config=text_environment_config,
            **shared,
        )
    else:
        runtime = ProductionRuntime.create(
            environment_id=SCREEN_ENVIRONMENT_ID,
            window_title=args.window_title or "",
            process=args.process,
            process_id=args.process_id,
            hwnd=args.hwnd,
            region=region,
            capture_scope=args.capture_scope,
            display_id=args.display_id,
            enable_input=True,
            allow_full_desktop_input=args.allow_full_desktop_input,
            **shared,
        )
    interrupted = False
    shutdown_warning = ""
    pool_before = 0
    try:
        runtime.boot()
        pool_before = len(runtime.evidence_pool)
        drive = runtime.create_drive()
        print("live: STARTING the production subject loop")
        print(f"data_root: {runtime.config.data_root}")
        if text_environment_config is None:
            # The screen path's start report is unchanged, line for line.
            print(f"capture_scope: {args.capture_scope}")
        else:
            print(f"environment: {environment}")
            print(f"text_source: {text_environment_config['stream_path']}")
            print("text_source_provenance: "
                  f"{text_environment_config['source_provenance']}")
            if "sink_path" in text_environment_config:
                print(f"text_sink: {text_environment_config['sink_path']}")
            if "segments_path" in text_environment_config:
                # 只在声明了分区清单时多打这一行：未声明时文本运行的输出与
                # 旧路径逐行相同。
                print("text_source_segments: "
                      f"{text_environment_config['segments_path']}")
            if "encoding_contract" in text_environment_config:
                # 同上：只有**显式声明**了观察编码合同时才多打这一行。
                print("text_encoding_contract: "
                      f"{text_environment_config['encoding_contract']}")
            if "consequence_conditioning" in text_environment_config:
                # 同上：只有显式声明了这条机制时才多打这一行。
                print("text_consequence_conditioning: "
                      f"{text_environment_config['consequence_conditioning']}")
            if "abstain_action" in text_environment_config:
                # 同上：只有显式声明了弃答动作时才多打这一行。
                print("text_abstain_action: "
                      f"{text_environment_config['abstain_action']}")
            if "into_void_fact" in text_environment_config:
                # 同上：只有显式声明了产出侧对称事实时才多打这一行。
                print("text_into_void_fact: "
                      f"{text_environment_config['into_void_fact']}")
            if "situation_aggregation" in text_environment_config:
                # 同上：只有显式声明了聚合方式时才多打这一行（未声明时文本运行的
                # 输出与旧路径逐行相同）。
                print("text_situation_aggregation: "
                      f"{text_environment_config['situation_aggregation']}")
            if "situation_fact_source" in text_environment_config:
                # 同上：只有显式声明了事实来源时才多打这一行。
                print("text_situation_fact_source: "
                      f"{text_environment_config['situation_fact_source']}")
            if "read_interval_seconds" in text_environment_config:
                # 同上：只有显式声明了阅读节奏时才多打这一行（未声明时文本运行
                # 的输出与旧路径逐行相同）。
                print("text_read_interval_seconds: "
                      f"{text_environment_config['read_interval_seconds']}")
            if "goal_matching" in text_environment_config:
                # 同上：只有显式声明了目标匹配通道时才多打这一行（未声明时文本
                # 运行的输出与旧路径逐行相同）。
                print("text_goal_matching: "
                      f"{text_environment_config['goal_matching']}")
                if "goal_segment_offset" in text_environment_config:
                    print("text_goal_segment_offset: "
                          f"{text_environment_config['goal_segment_offset']}")
            if "action_identity_coordinate" in text_environment_config:
                # 同上：只有显式声明了动作参数身份坐标时才多打这一行（未声明时
                # 文本运行的输出与旧路径逐行相同）。
                print("text_action_identity_coordinate: "
                      f"{text_environment_config['action_identity_coordinate']}")
            if "chain_task" in text_environment_config:
                # 只有显式声明了两步链式题时才多打这些行（未声明时输出逐行相同）。
                print("text_chain_task: "
                      f"{text_environment_config['chain_task']} "
                      f"separator={text_environment_config.get('chain_separator')!r} "
                      "previous_result_token="
                      f"{text_environment_config.get('chain_previous_result_token')!r}")
            if "current_task_rule" in text_environment_config:
                print("text_current_task_rule: "
                      f"{text_environment_config['current_task_rule']}")
        if exploration_mechanism is not None:
            # 只在显式声明这条机制时多打这一行（未声明时运行输出与旧路径逐行相同）。
            print("drive_exploration_rotation: "
                  f"{exploration_mechanism} interval={exploration_interval}")
        # 只在**显式声明**了非默认节奏时才多传一个关键字、多打一行：未声明时
        # 调用与输出与旧路径逐位相同（既有桩/测试的调用契约不受影响）。
        if args.live_checkpoint_cadence == "every-cycle":
            runtime.start_continuous_runtime(drive=drive, max_cycles=max_cycles)
        else:
            runtime.start_continuous_runtime(
                drive=drive, max_cycles=max_cycles,
                checkpoint_cadence=args.live_checkpoint_cadence)
            print("live_checkpoint_cadence: "
                  f"{args.live_checkpoint_cadence}")
        try:
            runtime.wait_subject()
        except KeyboardInterrupt:
            interrupted = True
    finally:
        try:
            runtime.stop_subject("cli_live_stop")
        finally:
            try:
                runtime.shutdown("cli_live_stop")
            except Exception as exc:
                shutdown_warning = f"{type(exc).__name__}: {exc}"
                print(f"shutdown_warning: {shutdown_warning}")

    state = runtime.subject_state()
    summary = {
        **state,
        "cycles": state["logical_tick"],
        "transitions": state["evidence_pool_size"] - pool_before,
        "data_root": str(runtime.config.data_root),
        "learning_phase": args.learning_phase,
        "interrupted": interrupted,
        "shutdown_warning": shutdown_warning,
        "authority": "production-runtime",
    }
    if text_environment_config is None:
        # The screen summary keeps its pre-existing shape byte for byte.
        summary["capture_scope"] = args.capture_scope
    else:
        # The text channel's own declared facts, read from the same run's
        # descriptor and (when the body exposes them) its production facts.
        body = getattr(runtime, "window", None)
        facts = (body.production_facts()
                 if callable(getattr(body, "production_facts", None)) else {})
        summary.update({
            "environment": environment,
            "observation_source": getattr(
                getattr(runtime, "descriptor", None), "observation_source", None),
            "text_source": text_environment_config["stream_path"],
            "text_source_provenance": text_environment_config["source_provenance"],
            "text_sink": str(facts.get("sink_path") or ""),
            "text_productions": int(facts.get("productions") or 0),
            "text_sink_records": int(facts.get("sink_records") or 0),
            "text_sink_prefix_unchanged": bool(facts.get("prefix_unchanged", False)),
        })
        if text_environment_config.get("segments_path"):
            summary["text_source_segments"] = str(
                text_environment_config["segments_path"])
            summary["text_segment_count"] = int(facts.get("segment_count") or 0)
        if text_environment_config.get("encoding_contract"):
            summary["text_encoding_contract"] = str(
                text_environment_config["encoding_contract"])
        if text_environment_config.get("consequence_conditioning"):
            # 声明的机制与它自己的声明事实（同一份声明，不做第二套解读）。
            summary["text_consequence_conditioning"] = str(
                text_environment_config["consequence_conditioning"])
            summary["consequence_conditioning_declaration"] = (
                facts.get("consequence_conditioning"))
        if text_environment_config.get("abstain_action"):
            # 声明的弃答动作与它自己的声明事实（同一份声明，不做第二套解读）。
            summary["text_abstain_action"] = str(
                text_environment_config["abstain_action"])
            summary["text_abstentions"] = {
                key: facts.get(key) for key in
                ("abstain_action", "abstentions_correct", "abstentions_missed",
                 "abstention_policy", "last_abstention")}
        if text_environment_config.get("situation_fact_source"):
            # 声明的事实来源与它自己的声明事实（同一份声明，不做第二套解读）。
            summary["text_situation_fact_source"] = str(
                text_environment_config["situation_fact_source"])
            summary["situation_fact_source_declaration"] = (
                (facts.get("consequence_conditioning") or {}).get(
                    "situation_fact_source"))
        if text_environment_config.get("situation_aggregation"):
            # 声明的聚合方式与它自己的声明事实（同一份声明，不做第二套解读）：
            # 键形、以及"它只改键、不改任何权重"这两件事都从同一份声明读出。
            summary["text_situation_aggregation"] = str(
                text_environment_config["situation_aggregation"])
            summary["situation_aggregation_declaration"] = (
                (facts.get("consequence_conditioning") or {}).get(
                    "situation_aggregation"))
        if text_environment_config.get("into_void_fact"):
            # 声明的产出侧对称事实与它自己的计数（同一份声明）。
            summary["text_into_void_fact"] = str(
                text_environment_config["into_void_fact"])
            summary["text_into_void"] = {
                key: facts.get(key) for key in
                ("into_void_fact", "productions_into_void",
                 "productions_with_statement", "last_produced_into_void")}
        if "read_interval_seconds" in text_environment_config:
            # 声明的阅读节奏与它自己的声明事实（同一份声明，不做第二套解读）。
            summary["text_read_interval_seconds"] = float(
                text_environment_config["read_interval_seconds"])
            summary["text_reading_cadence"] = {
                key: facts.get(key)
                for key in ("read_interval_seconds", "reads_suppressed",
                            "reads_advanced")}
        if text_environment_config.get("goal_matching"):
            # 声明的目标匹配通道与它自己的声明事实（**同一份声明**，不做第二套
            # 解读）：机制、定位器与参数、比较维度、目标段解析/缺失的计数。
            summary["text_goal_matching"] = str(
                text_environment_config["goal_matching"])
            summary["goal_matching_declaration"] = facts.get("goal_matching")
            summary["text_goal_matching_stats"] = {
                key: (facts.get("goal_matching") or {}).get(key)
                for key in ("goal_segments_resolved", "goal_segments_absent")}
        if text_environment_config.get("action_identity_coordinate"):
            # 声明的动作参数身份坐标与它自己的声明事实（**同一份声明**，不做第二套
            # 解读）：名字、公式、值域来源、域外取值、缺失规则。
            summary["text_action_identity_coordinate"] = str(
                text_environment_config["action_identity_coordinate"])
            summary["action_identity_coordinate_declaration"] = (
                facts.get("action_identity_coordinate"))
        if text_environment_config.get("chain_task"):
            # 声明的两步链式题与它自己的声明事实/账目（**同一份声明**，不做第二套
            # 解读）：题身份、两步的规范答案、每步状态都在证据里，这里只带账目。
            summary["text_chain_task"] = str(
                text_environment_config["chain_task"])
            summary["chain_task_declaration"] = facts.get("chain_task")
            summary["text_chain_task_stats"] = {
                key: (facts.get("chain_task") or {}).get(key)
                for key in ("chains_judged", "first_step_verified",
                            "second_step_written", "second_step_verified")}
        if text_environment_config.get("current_task_rule"):
            # 声明的当前题规则（同一份声明）：链式题声明里已带规则时从身体事实读，
            # 否则从描述符 metadata 读同一份声明（两处都是这一份声明本身）。
            summary["text_current_task_rule"] = str(
                text_environment_config["current_task_rule"])
            declaration = (facts.get("chain_task") or {}).get(
                "current_task_rule")
            if declaration is None:
                descriptor = getattr(runtime, "descriptor", None)
                metadata = getattr(descriptor, "metadata", None) or {}
                entry = metadata.get("current_task_rule")
                declaration = (entry.get("rule")
                               if isinstance(entry, dict) else None)
            summary["current_task_rule_declaration"] = declaration
    for key in sorted(summary):
        print(f"{key}: {summary[key]}")
    print("summary_json: " + json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 1 if shutdown_warning or state.get("last_error") else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xiaomeng")
    sub = parser.add_subparsers(dest="command")

    doctor = sub.add_parser("doctor", help="report organ health without enabling actions")
    doctor.add_argument("--data-root", type=Path, default=Path("data/runtime"))

    desktop = sub.add_parser("controlled-desktop", help="run against a local dedicated teaching window")
    desktop.add_argument("--data-root", type=Path, default=Path("data/local-teaching"))
    desktop.add_argument("--window-title")
    desktop.add_argument("--process")
    desktop.add_argument("--process-id", type=int)
    desktop.add_argument("--hwnd", type=int)
    desktop.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    desktop.add_argument("--connect", action="store_true", help="bind the actual foreground teaching window and capture one frame")
    desktop.add_argument("--capture-scope", choices=("desktop", "display", "window", "region"), default="window")
    desktop.add_argument("--display-id", help="physical display name such as \\\\.\\DISPLAY1")

    accept = sub.add_parser(
        "accept",
        help="run the one read-only acceptance authority over a durable data root",
        description=(
            "Verify one durable data root against the single acceptance "
            "contract: run-lifecycle identity, recovery, full-chain audit, "
            "read-only subject checkpoint, episode admission, chronology and "
            "the held-out learning assessment. Read-only; nothing is written "
            "unless --output names a path. Exit code 0 only on a structurally "
            "passed report; task_learning_verified always stays false here."
        ),
    )
    accept.add_argument("--data-root", type=Path, default=Path("data/live-subject"))
    accept.add_argument("--namespace", help="explicit ledger namespace of the data root")
    accept.add_argument(
        "--held-out", choices=("declared", "none"), default="declared",
        help=("declared: use the episodes this root's own durable declarations "
              "prove held out (default); none: judge without a held-out set"))
    accept.add_argument(
        "--output", type=Path,
        help="optional path for the canonical report JSON (default: print only)")

    live = sub.add_parser(
        "live",
        help="run the continuous subject loop over one explicitly bound target",
        description=(
            "Start the one continuous subject loop: observe, predict, select an "
            "action with the autonomous drive, execute it, verify the outcome, "
            "and feed the verified error back into the drive. A target must be "
            "bound explicitly; full-desktop capture is refused."
        ),
    )
    live.add_argument("--data-root", type=Path, default=Path("data/live-subject"))
    live.add_argument(
        "--environment", choices=(SCREEN_ENVIRONMENT_ID, TEXT_ENVIRONMENT_ID),
        default=SCREEN_ENVIRONMENT_ID,
        help=("the environment the subject runs against (default: "
              f"{SCREEN_ENVIRONMENT_ID}, the pre-existing behavior). "
              f"{TEXT_ENVIRONMENT_ID} runs the text channel: a real external "
              "text source is observed read-only, productions are appended to "
              "a declared sink, and this environment's own verifier judges the "
              "consequence. It requires --text-source and "
              "--text-source-provenance, and it takes no screen target"))
    live.add_argument(
        "--text-source", metavar="PATH",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the real external text file to "
              "observe read-only; it must be given explicitly, must exist, "
              "must be readable, and must not live inside --data-root"))
    live.add_argument(
        "--text-sink", metavar="PATH",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the append-only sink the produced "
              "symbols are appended to (default: inside the data root); it can "
              "never be the observation source"))
    live.add_argument(
        "--text-source-provenance", choices=TEXT_PROVENANCE_CHOICES, default=None,
        help=("(" + TEXT_ENVIRONMENT_ID + ") the explicit origin declaration of "
              "--text-source: 'external' = a real external source (non-simulated, "
              "recorded as its own non-physical label), 'synthetic' = a test "
              "fixture or any simulated text (such a run can never pass the "
              "acceptance authority). There is no default: the declaration is "
              "evidence and is never inferred from the path"))
    live.add_argument(
        "--text-window-codepoints", type=int, default=None,
        help=("(" + TEXT_ENVIRONMENT_ID + ") code points per observation window "
              "(default: the environment's own declared default)"))
    live.add_argument(
        "--text-advance-codepoints", type=int, default=None,
        help=("(" + TEXT_ENVIRONMENT_ID + ") code points the read cursor "
              "advances per window (default: the window length)"))
    live.add_argument(
        "--text-stream-encoding", default=None,
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared character encoding of "
              "the source (default: utf-8); invalid bytes fail closed"))
    live.add_argument(
        "--text-encoding-contract", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared observation encoding "
              "contract this run uses. There is no default here: omitted keeps "
              "the environment's own declared default (unchanged), and the id "
              "given must be one the environment declares — an unknown id is "
              "refused before anything starts instead of falling back to another "
              "contract's encoding. A contract is part of the data root: a root "
              "whose recorded forward contract names another encoding refuses to "
              "open, so a new contract needs a new root"))
    live.add_argument(
        "--text-source-segments", metavar="PATH", default=None,
        help=("(" + TEXT_ENVIRONMENT_ID + ") an optional declared partition "
              "manifest (JSON) that maps the reading cursor's code-point "
              "position to one declared partition identity "
              "(source-segment:<index>:<sha256(title)[:16]>). It is verified "
              "against the real source before anything starts (stream_sha256 "
              "must match byte for byte and the partitions must tile the whole "
              "stream exactly); any mismatch refuses the run instead of using "
              "an approximate boundary. Omitted: the pre-existing behavior (no "
              "declared target identity)"))
    live.add_argument(
        "--consequence-conditioning", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared mechanism that makes "
              "the environment's own verdicts a situation-conditioned, learnable "
              "target: 'situation-conditioned-consequence-v1' reads the recorded "
              "(declared situation identity, exact action identity) -> verdict "
              "distribution from the durable evidence pool and lets its bounded "
              "preference enter the drive's score. "
              "'situation-conditioned-consequence-v2' additionally keys the "
              "situation by the body-declared 'a complete statement is current' "
              "fact (when the body declares it) and adds a second, separately "
              "declared bounded term from the body-declared abstention facts "
              "(correct / missed); with no such declaration it is exactly "
              "equivalent to v1. There is no default here: "
              "omitted keeps the pre-existing behavior exactly (no conditioning). "
              "The declared mechanism needs a declared situation axis, so it is "
              "refused unless --text-source-segments is also declared; an unknown "
              "mechanism id is refused before anything starts"))
    live.add_argument(
        "--text-abstain-action", default=None, metavar="ACTION",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared second action that "
              "makes 'not producing' expressible: the named action appends "
              "nothing to the sink and its transition is judged from the "
              "environment's own dispatch-time fact (no complete statement "
              "current = 'correct', a complete statement current = 'missed'); "
              "its verification status is always INCONCLUSIVE and it carries no "
              "task credit. There is no default here: omitted keeps the "
              "pre-existing action domain exactly (one action). The name must be "
              "one the environment declares — an unknown name is refused before "
              "anything starts"))
    live.add_argument(
        "--text-situation-fact-source", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared source of the "
              "situation fact used by the selection side, under "
              "situation-conditioned-consequence-v2: 'settled-entry' (the "
              "pre-existing behaviour) keys by what the last settled evidence "
              "entry declared; 'dispatch-time-declaration' reads the fact the "
              "body declares right now (the same declaration the evidence "
              "entry carries) so the key used for the decision is the key the "
              "record lands in (on the real root 6 of 15 abstentions were "
              "'missed' because the previous settled entry still said 'no "
              "statement'). It requires --text-situation-aggregation "
              "pending-only (that fact carries no partition identity), changes "
              "no weight, verdict or gate, and is refused (never silently "
              "ignored) when unknown, without v2, or with another aggregation"))
    live.add_argument(
        "--text-situation-aggregation", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared aggregation of the "
              "situation key under situation-conditioned-consequence-v2: "
              "'pending-with-target' (the pre-existing behaviour) keys by the "
              "declared partition identity plus the body-declared 'a complete "
              "statement is current' bit; 'pending-only' keys by that declared "
              "fact alone, so all 'no statement is current' choices of one run "
              "fall into one situation key and the records actually accumulate "
              "(on the real root each per-partition key held a single record). "
              "It only changes how the key is spelled: no weight, verdict, gate "
              "or credit changes. Omitted keeps the pre-existing behaviour "
              "exactly; an unknown id, or declaring it without v2, is refused "
              "before anything starts"))
    live.add_argument(
        "--text-goal-matching", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared goal-matching channel: "
              "'goal-directed-matching-v1' lets the environment declare a goal "
              "segment of the observation (which dimensions, their values, and "
              "which prediction dimension they are compared with) and adds one "
              "added, bounded term to the drive's score: the candidate whose "
              "already-registered forward prediction of the next observation is "
              "closer to that segment scores higher. The subject side hardcodes "
              "no position, length or symbol; the environment only declares "
              "which segment counts as the goal (it never computes an answer). "
              "With no goal declared this term is exactly 0.0. There is no "
              "default here: omitted keeps the pre-existing behavior exactly "
              "(no declaration, no term, no trace key). One declared mechanism "
              "per run: combining it with --consequence-conditioning is refused, "
              "as is an unknown id"))
    live.add_argument(
        "--text-goal-segment-offset", type=int, default=None, metavar="K",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared locator parameter of "
              "the goal-matching channel: the (K+1)-th code point that belongs "
              "to the declared production-symbol domain after the current "
              "statement starts the goal segment (K=0, the default, is the "
              "segment immediately following the statement). Declaring it "
              "without --text-goal-matching, or with a negative value, is "
              "refused before anything starts"))
    live.add_argument(
        "--text-into-void-fact", default=None, metavar="FACT",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared symmetric fact on the "
              "production side: each emit_symbol transition declares the "
              "dispatch-time fact 'no complete statement was current when this "
              "symbol was produced' (produced_into_void: true|false). It is the "
              "missing half of the abstention accounting: without it, producing "
              "into the void costs nothing while abstaining is rewarded. There "
              "is no default here: omitted keeps the pre-existing production "
              "evidence exactly (no fact, no counter, no pool key). The name "
              "must be one the environment declares — an unknown name is refused "
              "before anything starts"))
    live.add_argument(
        "--text-read-interval-seconds", type=float, default=None,
        metavar="SECONDS",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared reading cadence of "
              "this read-only source: the source advances at most once every "
              "SECONDS, and captures in between return the same window (the "
              "cursor does not move; nothing sleeps). Omitted: the "
              "pre-existing behavior exactly (every capture advances). It is "
              "refused unless it is a finite, non-negative number; declaring a "
              "slow cadence also declares the body's motion period, so the "
              "runtime's effect-wait budget derived from declarations grows "
              "with it"))
    live.add_argument(
        "--text-action-identity-coordinate", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared identity coordinate of "
              "the text channel's action parameter: 'declared-symbol-identity-v1' "
              "appends one declared channel to the codepoint parameter's block -- "
              "the produced symbol's identity inside the body-declared production "
              "symbol domain ((index+1)/(width+1), the declared outside value for "
              "a code point outside it). The formula and the value domain are the "
              "same declared ones the observation encoding's symbol identity "
              "channel uses (one shared implementation), and no second symbol "
              "table is written here. It changes the action-encoding contract "
              "(the action schema digest), so it requires a new --data-root; "
              "omitted keeps the pre-existing action code layout, schema digest "
              "and every recorded event byte for byte. An unknown id is refused "
              "before anything starts"))
    live.add_argument(
        "--text-chain-task", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared two-step chain task "
              "form: 'math-chain-two-step-v1' makes the environment itself "
              "recognise a whole '<first statement><separator><previous-result "
              "token><second operator><second right operand>' token as ONE task, "
              "compute BOTH canonical answers itself (the second statement's left "
              "operand is the environment's OWN first answer, never the subject's "
              "production) and judge the subject's produced symbols in order: both "
              "steps correct = VERIFIED, first step correct and second not written "
              "yet = INCONCLUSIVE (a correct first step alone is never counted as "
              "success), any wrong step = FAILED. The first answer is never "
              "printed in the stream. It requires --text-chain-separator and "
              "--text-chain-previous-result-token; omitted keeps the pre-existing "
              "task form, facts, verdict reasons and every event byte for byte; an "
              "unknown id or a half declaration is refused before anything starts"))
    live.add_argument(
        "--text-chain-separator", default=None, metavar="CHAR",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared separator of the chain "
              "task form (exactly one character that collides with no digit, "
              "operator, whitespace or '.'); it is a declared marker, never "
              "hardcoded on the subject side. Declaring it without "
              "--text-chain-task is refused"))
    live.add_argument(
        "--text-chain-previous-result-token", default=None, metavar="CHAR",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared token that stands for "
              "'the first statement's result' inside the chain token (exactly one "
              "character, different from the separator). It is the only thing the "
              "second statement's left operand is written as in the stream: the "
              "first answer itself is never printed. Declaring it without "
              "--text-chain-task is refused"))
    live.add_argument(
        "--text-current-task-rule", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared rule that decides which "
              "task the environment treats as current: 'reading-progress' is the "
              "pre-existing behaviour (a newer statement read by the cursor "
              "replaces the current one; on the real root 433 of 514 verdicts bound "
              "to different tasks); 'pinned-until-judged' keeps the current task "
              "until it is judged VERIFIED or FAILED, so a two-step task can "
              "actually be finished (one production writes one symbol). It changes "
              "no verdict, weight, gate or credit, and omitted keeps the "
              "pre-existing behaviour exactly; an unknown id is refused before "
              "anything starts"))
    live.add_argument(
        "--text-judged-problem-binding", default=None, metavar="ID",
        help=("(" + TEXT_ENVIRONMENT_ID + ") the declared rule that decides which "
              "task a production is bound to: 'current-at-dispatch' is the "
              "pre-existing behaviour (the task that is current when the symbol is "
              "written; on the L0 root the reading cursor advances ~130 tasks per "
              "cycle, so the task the declared goal segment was located in and the "
              "task that is judged are never the same one: 0/628 frames share a "
              "problem id); 'goal-segment-problem' binds the production to the task "
              "the goal segment of this selection was located in, so the target the "
              "subject was pointed at and the task it is judged against are the "
              "same one; 'observation-problem' binds the production to the task of "
              "the observation frame this selection was made against (the frame "
              "marked when the selection read the body, or the frame the subject's "
              "observation state was last updated from), so the task the subject "
              "was looking at and the task it is judged against are the same one "
              "even when no goal segment was located (103/617 = 16.7%% of the "
              "accepted L0 frames). It changes no verdict rule, weight, gate or "
              "credit, and omitted keeps the pre-existing behaviour exactly; an "
              "unknown id is refused before anything starts"))
    live.add_argument(
        "--drive-exploration-rotation", default=None, metavar="ID",        help=("the declared exploration mechanism of the Drive, environment "
              "independent: 'layer-ordered-exploration-rotation-v1' gives every "
              "declared number of selections one declared *exploration turn* -- "
              "the candidates that can act are layered by their RECORDED basis "
              "(0 recorded transitions = never-tried; 1+ with 0 VERIFIED = "
              "tried-no-information; 1+ VERIFIED = has-positive-information), the "
              "turn takes the first non-empty layer in that declared order and "
              "rotates inside it over the body's own declared candidate order "
              "(winner = members[((s-1)/interval) mod len(members)]). It is a "
              "recomputable rotation, never a random source and never the content "
              "hash; it changes no weight, no fatigue, no cap, no gate and no "
              "verdict, and it acts only among candidates that already scored "
              "> 0. Omitted keeps the pre-existing behavior exactly (no "
              "declaration, no turn, no trace key). It requires "
              "--drive-exploration-interval; an unknown id or a half "
              "declaration is refused before anything starts"))
    live.add_argument(
        "--drive-exploration-interval", type=int, default=None, metavar="K",
        help=("the declared period of --drive-exploration-rotation in "
              "selections: an exploration turn happens on selection ordinal s "
              "when (s - 1) mod K == 0, i.e. the first selection and then every "
              "K-th one. It must be a positive integer; declaring it without the "
              "mechanism is refused (a declaration that is silently dropped is "
              "refused instead)"))
    live.add_argument("--window-title")
    live.add_argument("--process")
    live.add_argument("--process-id", type=int)
    live.add_argument("--hwnd", type=int)
    live.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    live.add_argument("--capture-scope", choices=("desktop", "display", "window", "region"), default="window")
    live.add_argument("--display-id", help="physical display name such as \\\\.\\DISPLAY1")
    live.add_argument("--steps", type=int, help="stop after this many subject cycles")
    live.add_argument(
        "--live-checkpoint-cadence", choices=("every-cycle", "measured"),
        default="every-cycle",
        help=("how often the live loop writes its **derived** subject checkpoint. "
              "'every-cycle' (default, unchanged behavior) writes one per cycle; "
              "'measured' uses the interval this run derives from its own measured "
              "checkpoint cost and cycle duration (the same declared rule the "
              "run(steps) path has always used). The append-only ledger, episode "
              "and event records stay durable per transition either way; this "
              "declaration only changes how often the derived snapshot is written"))
    live.add_argument(
        "--learning-phase", choices=("live", "heldout"), default="live",
        help=("live (default): the subject updates from verified experience; "
              "heldout: observe and act, but freeze every learning update so the "
              "run's episodes are provably not part of training"))
    live.add_argument(
        "--action-grant", type=Path, metavar="PATH",
        help=("path to one explicit user action grant declaration (JSON, schema "
              "xiaomeng.explicit-action-grant.v1). Omitting it keeps the current "
              "behavior: no grant means no live dispatch authorization. There is "
              "no --allow-all and no default grant; a refused declaration aborts "
              "the command before any runtime is built"))
    live.add_argument("--allow-full-desktop-input", action="store_true")
    live.add_argument("--max-cycles", type=int, help="alias of --steps")
    live.add_argument(
        "--audio-source", action="append", choices=("microphone", "system_audio"),
        help="explicitly attach a live audio organ; repeat for microphone/system output",
    )
    live.add_argument(
        "--audio-device-id", action="append",
        help="device id aligned with each --audio-source (omit to use the default device)",
    )
    live.add_argument("--audio-block-duration", type=float, default=0.1)
    live.add_argument(
        "--dn-action-encoding", choices=ACTION_ENCODING_MODES,
        default=ACTION_ENCODING_CONTENT_HASH,
        help=("DN action-code contract for the live subject: "
              "dn-action-code-v1 is the pre-fix content hash of the action name "
              "(default, old data roots keep working); "
              "dn-action-parameter-encoding-v1 encodes the body-declared action "
              "parameters as an explicit, order-preserving layout (numeric sign and "
              "magnitude preserved, discrete identities separated). The encoding "
              "belongs to the graph's contract, so it requires a new --data-root"),
    )
    live.add_argument(
        "--dn-output-readout", choices=OUTPUT_READOUT_MODES,
        default=READOUT_CLAMPED_BASIS,
        help=("DN output readout contract for the live subject: clamped-basis is "
              "the pre-fix behavior (output clamped to [0,1]); affine drops the "
              "output clamp so a prediction can reach the observation's own "
              "magnitude. The mode belongs to the graph's contract, so affine "
              "requires a new --data-root. Without it the DN's prediction is "
              "structurally limited to [0,1] while observations are far larger, "
              "which makes the DN error read as an all-zero baseline"),
    )
    _add_candidate_fairness_args(live)
    _add_joint_args(live)
    _add_action_coupled_priority_args(live)
    _add_projection_readout_args(live)
    _add_growth_lock_args(live)

    production = sub.add_parser("production", aliases=("train",), help="retired command; use live with an explicit target", description="Retired policy entry. No runtime is constructed; use live with an explicit target and permission scope.")
    production.add_argument("--data-root", type=Path, default=Path("data/production"))
    production.add_argument("--steps", type=int, default=20)
    production.add_argument("--seed", type=int, default=0)
    production.add_argument("--window-title")
    production.add_argument("--process")
    production.add_argument("--process-id", type=int)
    production.add_argument("--hwnd", type=int)
    production.add_argument("--capture-scope", choices=("desktop", "display", "window", "region"), default="window")
    production.add_argument("--display-id")
    production.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    production.add_argument("--allow-full-desktop-input", action="store_true")
    production.add_argument("--shadow", action="store_true", help="observe and persist policy decisions without dispatch")
    production.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    production.add_argument("--policy-path", type=Path, help="load a previously compiled project policy candidate")
    production.add_argument("--compile-manual", action="store_true", help="compile complete manual episodes into a candidate before running")
    production.add_argument("--explore", action="store_true", help="collect bounded verified experience using all declared actions; never promotes exploration")
    production.add_argument("--explore-interval", type=int, default=12)
    production.add_argument(
        "--audio-source", action="append", choices=("microphone", "system_audio"),
        help="explicitly attach a live audio organ; repeat for microphone/system output",
    )
    production.add_argument(
        "--audio-device-id", action="append",
        help="device id aligned with each --audio-source (omit to use the default device)",
    )
    production.add_argument("--audio-block-duration", type=float, default=0.1)
    production.add_argument(
        "--dn-output-readout", choices=OUTPUT_READOUT_MODES,
        default=READOUT_CLAMPED_BASIS,
        help=("DN output readout contract: clamped-basis is the pre-fix behavior "
              "(output clamped to [0,1]); affine drops the output clamp. The mode "
              "belongs to the graph's contract, so affine requires a new --data-root"),
    )
    production.add_argument(
        "--dn-action-encoding", choices=ACTION_ENCODING_MODES,
        default=ACTION_ENCODING_CONTENT_HASH,
        help=("DN action-code contract: dn-action-code-v1 is the pre-fix content "
              "hash of the action name (default, old data roots keep working); "
              "dn-action-parameter-encoding-v1 encodes the body-declared action "
              "parameters as an explicit, order-preserving layout (numeric sign and "
              "magnitude preserved, discrete identities separated). The encoding "
              "belongs to the graph's contract, so it requires a new --data-root"),
    )
    _add_candidate_fairness_args(production)
    _add_joint_args(production)
    _add_projection_readout_args(production)

    # Backward-compatible invocation without a subcommand remains doctor-only.
    parser.add_argument("--data-root", type=Path, default=Path("data/runtime"))
    args = parser.parse_args(argv)
    if args.command == "controlled-desktop":
        return _controlled_desktop(args)
    if args.command == "accept":
        return _accept(args)
    if args.command == "live":
        return _live(args)
    if args.command in {"production", "train"}:
        return _production(args)
    return _doctor(RuntimeConfig(data_root=args.data_root))


if __name__ == "__main__":
    raise SystemExit(main())
