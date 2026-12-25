# -*- coding: utf-8 -*-
"""
reward_rnd.py — RND 风格探索奖励（蓝图第5章 §5 伪代码原样，t15 队长施工 2026-08-23）

动机：R5 结论——ICM/RND/Go-Explore 是 epistemic 项（MI）的启发式近似。
数据采集层不需要精确 MI，用**蒸馏误差**做新颖性奖励（便宜、稳定、可窗口冻结）。

J66 接线：J12 新奇候选 → RND 蒸馏奖励 r_int → training_inbox(J39) 课程批次，
与 J60 经验合并（r_total = r_task + EIG 或 r_task + r_int）。

纯 numpy 实现（DML 数值红线：批量推理 forward 有 bug；numpy 天然逐条规避）。
"""
import numpy as np


class RNDReward:
    """随机目标网络 f*（冻结）+ 预测器 f̂（训练）；r_int = ‖f̂(o) − f*(o)‖²。"""

    def __init__(self, feat_dim: int = 64, hidden: int = 128,
                 lr: float = 1e-3, gamma_rnd: float = 0.99):
        self.feat_dim = feat_dim
        self.hidden = hidden
        self.lr = lr
        self.gamma_rnd = gamma_rnd
        self._rng = np.random.RandomState(42)
        # 冻结随机目标网络 f*（tanh 投影，无训练）
        self._W_f = self._rng.randn(feat_dim, feat_dim) / (feat_dim ** 0.5)
        self._b_f = np.zeros(feat_dim)
        # 预测器：两层 MLP（Adam 简化为 SGD gd，DML 可用；训练只更新预测器）
        self.W1 = np.random.randn(feat_dim, hidden) * 0.1
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, feat_dim) * 0.1
        self.b2 = np.zeros(feat_dim)
        self._train_steps = 0

    # ------------------------------------------------------------------
    # 目标网络（冻结随机投影）
    # ------------------------------------------------------------------

    def _f_star(self, o: np.ndarray) -> np.ndarray:
        """f*(o) = tanh(o @ W_f / √d + b_f)（随机冻结，与输入同批）。"""
        return np.tanh(np.asarray(o, dtype=np.float64) @ self._W_f + self._b_f)

    # ------------------------------------------------------------------
    # 蒸馏误差 = 新颖性奖励
    # ------------------------------------------------------------------

    def bonus(self, o: np.ndarray) -> float:
        """蒸馏误差 = 新颖性奖励（逐条/批均可；纯 numpy 规避 DML 批量 bug）。"""
        o = np.asarray(o, dtype=np.float64)
        h = np.maximum(0, o @ self.W1 + self.b1)
        pred = h @ self.W2 + self.b2
        target = self._f_star(o)
        return float(np.mean((pred - target) ** 2))

    def update(self, o: np.ndarray) -> float:
        """只更新预测器（f* 冻结）：梯度下降一列（§5 伪代码原样）。"""
        o = np.asarray(o, dtype=np.float64)
        h = np.maximum(0, o @ self.W1 + self.b1)
        pred = h @ self.W2 + self.b2
        err = pred - self._f_star(o)
        g2 = err
        g1 = err @ self.W2.T * (h > 0)
        n = max(len(o), 1)
        self.W2 -= self.lr * h.T @ g2 / n
        self.b2 -= self.lr * g2.mean(axis=0)
        self.W1 -= self.lr * o.T @ g1 / n
        self.b1 -= self.lr * g1.mean(axis=0)
        self._train_steps += 1
        return float(np.mean(err ** 2))

    def save_state(self) -> dict:
        """预测器状态（供持久化；f* 冻结无需存）。"""
        return {"W1": self.W1.copy(), "b1": self.b1.copy(),
                "W2": self.W2.copy(), "b2": self.b2.copy(),
                "steps": self._train_steps}

    def load_state(self, state: dict) -> None:
        self.W1 = np.asarray(state["W1"])
        self.b1 = np.asarray(state["b1"])
        self.W2 = np.asarray(state["W2"])
        self.b2 = np.asarray(state["b2"])
        self._train_steps = int(state.get("steps", 0))


# =====================================================================
# 自测（红绿）
# =====================================================================

def _test():
    print("========================================")
    print("reward_rnd.py — RND 探索奖励自测")
    print("========================================")
    rnd = RNDReward(feat_dim=16, hidden=32, lr=1e-2)
    # 新颖输入（随机初始化权重下误差应大）
    novel = np.random.RandomState(0).randn(1, 16)
    b1 = rnd.bonus(novel)
    # 学习 50 步后同一输入 → 误差下降（预测器学会 → 奖励减淡）
    for _ in range(50):
        rnd.update(novel)
    b2 = rnd.bonus(novel)
    assert b2 < b1 * 0.9, f"蒸馏误差应随训练下降: {b1} -> {b2}"
    print(f"  [PASS] 新颖性奖励随训练减淡: {b1:.4f} -> {b2:.4f}")
    # 新分布输入 → 误差回升（真正新颖）
    other = np.random.RandomState(9).randn(1, 16)
    b3 = rnd.bonus(other)
    assert b3 > b2, f"新分布应更'新颖': {b3:.4f} vs 已学 {b2:.4f}"
    print(f"  [PASS] 未见输入奖励回升: {b2:.4f} -> {b3:.4f}")
    # 状态保存/恢复
    st = rnd.save_state()
    rnd2 = RNDReward(feat_dim=16, hidden=32, lr=1e-2)
    rnd2.load_state(st)
    assert abs(rnd2.bonus(novel) - rnd.bonus(novel)) < 1e-12
    print("  [PASS] 状态保存/恢复一致")
    print("\n[ALL PASS] reward_rnd 自测通过")


if __name__ == "__main__":
    _test()