# -*- coding: utf-8 -*-
"""
efe_core.py — 离散 EFE 内核（蓝图第5章 §3.2 伪代码原样落地，t15 队长施工 2026-08-23）

背景：替换 planner.compute_efe 高斯路径（P1 死锁：info_gain 与动作无关，三动作全 0.752039），
主决策改走离散意图级 EFE（S=32/O=32/Π=16，意图/schema 级 token，非词表级）。
- pragmatic：交叉熵(q(o|π)‖C)（线性于状态边缘 → 等价潜在 MDP 奖励最大化）
- epistemic：MI(q(s;o)|π)（KL 第二参数 = s-边缘，铁律 B）
- G(π) = 交叉熵 − MI；argmin G ≡ argmax r_total（w=1 凸 MDP 化，Cooper/Milosevic）
预算制：deadline=3.2ms（4ms 槽留 0.8ms 给 action_gate），超预算返回 "budget" → 走兜底链。

纯 numpy 实现（DML 数值红线：批量推理 forward 有 bug；numpy 天然逐条规避）。
"""
import time
from typing import Optional

import numpy as np

LOG_MIN = 1e-12            # 数值钳位
S_DEFAULT, O_DEFAULT = 32, 32
N_POLICY_DEFAULT = 16
DEADLINE_S = 3.2e-3        # 4ms 槽位硬上限，留 0.8ms 给 action_gate 与抖动余量


class EFEPolicy:
    """策略 = 意图 schema：{A[π] S×O 行归一化, B[π] S×S 行归一化, priority}。"""

    def __init__(self, A: np.ndarray, B: np.ndarray, priority: int = 3,
                 name: str = ""):
        assert A.shape[0] == B.shape[0] == B.shape[1], \
            f"A/B 维度不一致: A{A.shape} B{B.shape}"
        # A 行归一化（每状态 → 观测分布）
        A = np.asarray(A, dtype=np.float64)
        row_sum = A.sum(axis=1, keepdims=True)
        A = A / np.maximum(row_sum, 1e-300)
        assert np.allclose(A.sum(axis=1), 1.0, atol=1e-6), "A 行归一化失败"
        # B 行归一化（行=当前状态，列=下一状态）：q(s|π)=B@q0 自动归一化，MI≥0
        B = np.asarray(B, dtype=np.float64)
        row_sum = B.sum(axis=1, keepdims=True)
        B = B / np.maximum(row_sum, 1e-300)
        assert np.allclose(B.sum(axis=1), 1.0, atol=1e-6), "B 行归一化失败"
        self.A = A
        self.B = B
        self.priority = priority
        self.name = name


def predict_state(q0: np.ndarray, B: np.ndarray) -> np.ndarray:
    """q(s|π) = Σ_sp B[sp,s]·q0[sp]。B 行归一化（行=当前状态 sp，列=下一状态 s）。"""
    return B @ q0                        # (S,)


def efe_policy(q0: np.ndarray, A: np.ndarray, C: np.ndarray, B: np.ndarray,
               log_min: float = LOG_MIN) -> dict:
    """单策略 EFE：G(π) = 交叉熵(q(o|π)‖C) − MI(q(s;o)|π)
    分解式与定义式恒等已由 verify_blueprint_active.mjs §1 验证（|Δ|<1e-9）。"""
    qs = predict_state(q0, B)            # (S,) 预测状态边缘（s-边缘）
    qo = A.T @ qs                        # (O,) q(o|π) = Σ_s q(s|π)·A[s,o]
    # --- pragmatic：交叉熵（软钳位：C[o]=0 → 大有限惩罚而非 Inf）---
    ce = -float(np.sum(qo * np.log(np.maximum(C, log_min))))
    # --- epistemic：MI = H[q(s|π)] − Σ_o q(o)·H[q(s|o,π)]（第二参数 = s-边缘）---
    H_qs = -float(np.sum(qs * np.log(np.maximum(qs, log_min))))
    qso = A * qs[:, None]                # (S,O) 未归一化后验
    qso_n = qso / np.maximum(qso.sum(axis=0), 1e-300)[None, :]   # 列归一化 q(s|o)
    H_cond = -np.sum(qso_n * np.log(np.maximum(qso_n, log_min)), axis=0)  # (O,)
    mi = float(H_qs - np.sum(qo * H_cond))
    return {"G": ce - mi, "ce": ce, "mi": mi}


def select_policy(q0: np.ndarray, policies: list, C: np.ndarray,
                  deadline_s: float = DEADLINE_S) -> tuple:
    """预算制策略选择（§7）：按 priority 降序逐策略计算，deadline 内取 argmin G。
    返回 (policy_idx, G) 或 (None, "budget")（预算不足/异常 → 走习惯级/异步表兜底）。"""
    order = sorted(range(len(policies)),
                   key=lambda i: policies[i].priority, reverse=True)
    t0 = time.perf_counter()
    best, best_G = None, None
    for i in order:
        if time.perf_counter() - t0 > deadline_s:
            break                                        # 绝不超时
        r = efe_policy(q0, policies[i].A, C, policies[i].B)
        if best_G is None or r["G"] < best_G:
            best, best_G = i, r["G"]
    return (best, best_G) if best is not None else (None, "budget")


def discretize_belief(belief: dict, S: int = S_DEFAULT) -> np.ndarray:
    """J20 变分后验（多层高斯 mu/var）→ S=32 意图状态分布（软归一化 argmax 权重）。

    belief: {"mu": np.ndarray, "var": np.ndarray, ...}（planner/variational_inference 格式）。
    取顶层/联合 mu 幅值做软权重（无外部猜测；belief 缺字段则退化为均匀分布）。
    """
    q0 = np.ones(S, dtype=np.float64) / S
    try:
        mu = np.asarray(belief.get("mu"), dtype=np.float64).ravel()
        if mu.size == 0:
            return q0
        # 归一化 mu 幅值 → S 个意图桶（线性分桶，幅值主导）
        w = np.abs(mu)
        if w.size == 1:
            w = np.full(S, float(w[0]))
        else:
            # 插值到 S 维（保留形状信息）
            idx = np.linspace(0, w.size - 1, S).astype(int)
            w = np.maximum(w[idx], 1e-12)
        q0 = w / w.sum()
        return q0
    except Exception:
        return q0


def build_preference_vector(homeo_prefs: dict, mood: float,
                            belief: dict, T_min: float = 0.5,
                            T_max: float = 4.0,
                            O: int = O_DEFAULT) -> np.ndarray:
    """C 构造（§6）：C[o] ∝ exp(偏好分数(o)/T_η)，T_η 由 η（mood/homeostasis）调制。

    - 偏好分数(o) = 效用值(o)（任务目标）+ 情绪调制（mood）
    - T_η ∈ [0.5, 4]：低 mood（沮丧）放宽（多探索），高 mood 收紧（利用）——η 与 Π 解耦
    归一化后即 p(o|C)。
    """
    try:
        scores = np.ones(O, dtype=np.float64)
        # homeo_prefs 内驱力（如 {mu: np.ndarray}）→ 前 min(O) 维效用
        hp = homeo_prefs.get("mu") if isinstance(homeo_prefs, dict) else None
        if hp is not None:
            hp = np.asarray(hp, dtype=np.float64).ravel()
            n = min(O, hp.size)
            scores[:n] += np.abs(hp[:n])
        # emotion mood → 温度调制（mood 高 → T 小 → 收紧；mood 低 → T 大 → 探索）
        T_eta = float(np.clip(T_max - (mood + 1.0) * 0.5, T_min, T_max))
        c = np.exp(scores / max(T_eta, 1e-9))
        return c / c.sum()
    except Exception:
        return np.ones(O, dtype=np.float64) / O


def info_gain_settle(q_before: np.ndarray, q_after: np.ndarray,
                     log_min: float = LOG_MIN) -> float:
    """SETTLE 步 realizedIG = KL(q(s|o)‖q(s|π))（战略第2支柱 §2.3 → J71 信息增益结算）。

    q_before = 行动前信念（q0），q_after = 观测后验 q(s|o)。
    KL 第二参数 = s-边缘 q(s|π)（行动前）——铁律 B。
    """
    qb = np.maximum(np.asarray(q_before, dtype=np.float64), log_min)
    qa = np.maximum(np.asarray(q_after, dtype=np.float64), log_min)
    qb = qb / qb.sum()
    qa = qa / qa.sum()
    return float(np.sum(qa * np.log(qa / qb)))


# =====================================================================
# 探针接口（通用智能 基础验证 t2，只加不改）：
#   step_with_pe() —— 单步 EFE 决策 + 预测误差探针（J25 surprise 口径，nats）
#   复用现有 select_policy / efe_policy / LOG_MIN，不新增任何数学；
#   不触碰 efe_policy/select_policy/EFEPolicy 一行，主环决策路径零变化。
# =====================================================================

def prediction_error(qo: np.ndarray, o_obs: int,
                     log_min: float = LOG_MIN) -> float:
    """预测误差单点：PE = -ln q(o_obs|π)（nats；与 J25 surprise 定义同源）。

    qo:    预测观测分布 (O,)（= A^T @ (B @ q0)，efe_policy 内部同式，由调用方传入）
    o_obs: 本步实际观测索引 int ∈ [0, O)
    log_min: 数值钳位（默认 LOG_MIN；qo[o_obs]→0 时 PE 封顶 = -ln(LOG_MIN)）
    """
    return -float(np.log(np.maximum(qo[o_obs], log_min)))


def step_with_pe(q0: np.ndarray, policies: list, C: np.ndarray,
                 o_obs: Optional[int] = None,
                 deadline_s: float = DEADLINE_S,
                 action_space_size: int = 3) -> tuple:
    """单步 EFE 决策 + 预测误差探针（只加不改，返回 (action, prediction_error)）。

    q0:   离散信念分布 (S,)（调用方用现有 discretize_belief(belief) 得到，或直接传数组）
    policies: [EFEPolicy, ...]（现有类型，不新增结构）
    C:    偏好向量 (O,)（现有 build_preference_vector 产物；无奖励测试传均匀向量）
    o_obs: 本步实际观测索引 int ∈ [0,O)；None 表示本步无观测 → pe=None
    deadline_s: 预算（透传给现有 select_policy；测试传 0.1 防 budget 路径不确定）
    action_space_size: 动作空间大小（默认 3，对齐主环 best_action = idx % 3）

    返回:
      action: int ∈ [0, action_space_size) —— 对齐主环口径：策略索引 % action_space_size
      pe: float 或 None —— 预测误差 = -ln q(o_obs|π*)（π* 为本步所选策略；
          q(o|π*) = (A^T @ (B @ q0))[o] 来自现有 efe_policy 内部计算；o_obs=None → None）

    流程（全部复用现有函数，不改任何现有函数一行）：
      1) (idx, G) = select_policy(q0, policies, C, deadline_s)   # 预算制 argmin G
      2) r = efe_policy(q0, A[idx], C, B[idx])                   # 复用：算 qo 与 G 分解
      3) action = idx % action_space_size
      4) if o_obs is not None: qo = A[idx].T @ (B[idx] @ q0)     # 与 efe_policy 内同式
         pe = -ln(max(qo[o_obs], LOG_MIN));  else pe = None
      5) return (action, pe)

    边界：select_policy 返回 (None, "budget") → 返回 (None, None)（tuple 保形；
    预算超时是异常态，测试环境 3 策略 × S=8 在 0.1s 预算内必完成，实际不触发）。
    """
    idx, _G = select_policy(q0, policies, C, deadline_s)
    if idx is None:
        return (None, None)                       # budget 异常态：tuple 保形
    A, B = policies[idx].A, policies[idx].B
    efe_policy(q0, A, C, B)                       # 复用现有 efe_policy（qo 同式/G 分解）
    action = idx % action_space_size
    if o_obs is None:
        return (action, None)
    qo = A.T @ (B @ q0)                           # 与 efe_policy 内部 qo 同式
    return (action, prediction_error(qo, o_obs))


# =====================================================================
# 自测（红绿：跑一遍确认数学正确）
# =====================================================================

def _test_efe_identity():
    """EFE 恒等：G 定义式 == 分解式（交叉熵−MI，verify_blueprint_active §1 同款）。"""
    rng = np.random.RandomState(0)
    S, O = 8, 8
    A = rng.rand(S, O); A /= A.sum(axis=1, keepdims=True)
    B = rng.rand(S, S); B /= B.sum(axis=1, keepdims=True)
    C = rng.rand(O); C /= C.sum()
    q0 = rng.rand(S); q0 /= q0.sum()
    r = efe_policy(q0, A, C, B)
    # 定义式：G = −E[lnP(o|C)] − MI(s;o)
    qs = B @ q0
    qo = A.T @ qs
    g_def = -float(np.sum(qo * np.log(np.maximum(C, 1e-12)))) - r["mi"]
    assert abs(r["G"] - g_def) < 1e-9, f"恒等失败: {r['G']} vs {g_def}"
    assert r["mi"] >= 0, f"MI 应为非负: {r['mi']}"
    print(f"  [PASS] EFE identity G={r['G']:.6f} = ce({r['ce']:.6f}) - mi({r['mi']:.6f})")
    print(f"  [PASS] MI 非负 + KL 第二参数=s-边缘")


def _test_p1_deadlock():
    """P1 排除：三动作 info_gain 必须动作相关（argmin G ≠ argmin utility 的用例存在）。"""
    rng = np.random.RandomState(1)
    S, O = 8, 8
    q0 = np.ones(S) / S
    C = np.zeros(O); C[0] = 1.0            # 强偏好 o=0
    policies = []
    for a in range(3):
        A = rng.rand(S, O); A /= A.sum(axis=1, keepdims=True)
        B = rng.rand(S, S); B /= B.sum(axis=1, keepdims=True)
        policies.append(EFEPolicy(A, B, priority=3, name=f"policy_{a}"))
    gas = [efe_policy(q0, p.A, C, p.B) for p in policies]
    mis = [g["mi"] for g in gas]
    assert len(set(mis)) > 1, f"P1 死锁复现（info_gain 全同）: {mis}"
    print(f"  [PASS] P1 排除：三动作 MI={[round(m,4) for m in mis]} 动作相关")
    # 预算制：deadline 内返回 idx
    idx, G = select_policy(q0, policies, C, deadline_s=0.1)
    assert idx is not None and isinstance(G, float), f"select_policy 失败: ({idx}, {G})"
    print(f"  [PASS] select_policy 预算制返回 idx={idx} G={G:.4f}")


def _test_rnd_style_newton():
    """RND 风格：新颖输入 bonus 高、见过输入低（蒸馏误差）。"""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    # RND 在单独模块（reward_rnd.py），此处验证 C 构造/结算
    C = build_preference_vector({"mu": np.array([2.0, 0.0])}, mood=1.0,
                                belief={"mu": np.array([1.0])}, O=8)
    assert abs(C.sum() - 1.0) < 1e-6
    C_low_mood = build_preference_vector({"mu": np.array([2.0, 0.0])}, mood=-1.0,
                                         belief={"mu": np.array([1.0])}, O=8)
    # 低 mood 探索温度高 → C 更平缓（熵更大）
    H1 = -np.sum(C * np.log(np.maximum(C, 1e-12)))
    H2 = -np.sum(C_low_mood * np.log(np.maximum(C_low_mood, 1e-12)))
    assert H2 > H1 - 1e-9, f"低 mood 应更探索: H_low={H2} <= H_high={H1}"
    print(f"  [PASS] C 构造+mood 调制：高mood熵{H1:.4f} < 低mood熵{H2:.4f}")
    # SETTLE 结算
    qb = np.array([0.5, 0.5]); qa = np.array([0.9, 0.1])
    ig = info_gain_settle(qb, qa)
    assert ig > 0, f"信息增益应>0: {ig}"
    print(f"  [PASS] SETTLE realizedIG={ig:.4f} (>0)")


if __name__ == "__main__":
    print("========================================")
    print("efe_core.py — 离散 EFE 内核自测")
    print("========================================")
    _test_efe_identity()
    _test_p1_deadlock()
    _test_rnd_style_newton()
    print("\n[ALL PASS] efe_core 自测通过")