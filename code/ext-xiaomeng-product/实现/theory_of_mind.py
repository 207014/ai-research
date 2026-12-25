# -*- coding: utf-8 -*-
"""
theory_of_mind.py — 他者模拟器（Theory of Mind）

施工手册引用：
  第 22 章：社会认知
    22.1：嵌套生成模型（心智理论）——双实例环境
    22.2：合作与意图预测——目标预测 + 意图推断
  25.3：theory_of_mind 模块行（审查·25.3全量核对 P2-7 补）
    输入：他者观察/交互事件
    输出：目标预测/意图推断
    依赖：memory, 语言引擎（本实现为独立双实例模拟）
  25.4 Step 12：他者模拟器（P9，防迷失审查 P1-1 补）
  验收：双实例环境下目标预测准确率 >60%（P9 验收）

设计（22.1）：
  - 双实例环境：自我（Self）观察他者（Other）的行动序列，推断他者的目标
  - 他者模拟器 = 轻量规划器（参数共享世界模型，独立信念状态）
  - 预算桶：社交情境触发时分配一次性额外推理预算
  - 嵌套深度 ≤ 2：只允许"我模型他"一层
  - 意图极性：合作/对抗标签附加到他者信念状态

本模块实现：
  1. OtherSimulator — 模拟他者智能体（具隐藏目标，据目标生成行动）
  2. TheoryOfMind — 他者目标推断引擎（贝叶斯信念更新）
  3. DualInstanceDemo — 双实例环境运行器，演示目标预测
  4. self_test — 自测：验证目标预测准确率 >60%
"""

import math
import random
import numpy as np
from collections import deque

# t42 护航：无界 history 容量上限（长跑内存收口）
TOM_ACTION_HISTORY_MAX = 2000      # 动作/位置/观察历史（deque 上限）
TOM_BELIEF_HISTORY_MAX = 1000      # 信念历史（保留 list+手动裁剪，兼容 [-3:] 切片）


# =====================================================================
# 全局常量
# =====================================================================

# 他者可能目标（P9 验收覆盖 ≥3 类）
GOAL_APPROACH = "approach_target"    # 趋向目标位置
GOAL_AVOID = "avoid_target"          # 远离目标位置
GOAL_EXPLORE = "explore"             # 随机探索
GOAL_STATIONARY = "stationary"       # 保持在附近
ALL_GOALS = [GOAL_APPROACH, GOAL_AVOID, GOAL_EXPLORE, GOAL_STATIONARY]
NUM_GOALS = len(ALL_GOALS)

# 环境参数
ENV_BOUNDS = (-10.0, 10.0)           # 环境边界
TARGET_POS = 8.0                     # 目标位置（Other 的隐藏目标坐标）
OBS_NOISE = 0.1                      # 观察噪声标准差
POS_NOISE = 0.15                     # 位置转移噪声

# 其他参数
N_ACTIONS = 3                        # 动作数：-1（左）/ 0（停）/ +1（右）
ACTION_LABELS = ["LEFT", "STAY", "RIGHT"]
ACTION_VALUES = [-1.0, 0.0, 1.0]

# 推断参数
SELF_BELIEF_LEARNING_RATE = 0.15     # 信念更新率
SOFTMAX_TEMP = 0.8                   # 动作选择温度（越高越均匀）
ACTION_NOISE_FLOOR = 0.15           # 动作似然噪声地板（防单一模型支配）
PRIOR_EQUAL = 1.0 / NUM_GOALS        # 先验均匀

# 自测参数
N_TRIALS = 200                       # 自测试验数
STEPS_PER_TRIAL = 50                 # 每试验步数
ACCURACY_THRESHOLD = 0.60            # 准确率阈值（P9 验收标准）


# =====================================================================
# 工具函数
# =====================================================================

def softmax(logits, temp=1.0):
    """Softmax 归一化（温度参数控制随机性）"""
    logits = np.asarray(logits, dtype=np.float64)
    if temp < 1e-12:
        temp = 1e-12
    logits = logits / temp
    max_l = np.max(logits)
    exp_l = np.exp(logits - max_l)
    return exp_l / (np.sum(exp_l) + 1e-12)


def clip_position(pos):
    """将位置夹逼到环境边界内"""
    return max(ENV_BOUNDS[0], min(ENV_BOUNDS[1], pos))


def _to_scalar(val):
    """安全转换为标量 float"""
    v = np.asarray(val, dtype=np.float64)
    if v.ndim == 0 or v.size == 1:
        return float(v.flat[0])
    return v


# =====================================================================
# 他者模拟器（OtherSimulator）
# =====================================================================

class OtherSimulator:
    """
    他者智能体模拟器（22.1）。

    架构：
      - 持有隐藏目标（goal），不对外暴露
      - 在其世界模型上运行轻量规划（选择动作趋向/背离目标）
      - 信念状态独立于 Self
      - 包含意图极性标签（合作/对抗，影响策略选择）

    Args:
        goal: 隐藏目标（GOAL_APPROACH / GOAL_AVOID / GOAL_EXPLORE / GOAL_STATIONARY）
        start_pos: 初始位置（默认随机）
        polarity: 意图极性（"cooperative" / "adversarial"）
    """

    def __init__(self, goal, start_pos=None, polarity="cooperative"):
        self.goal = goal                      # 隐藏目标
        self.polarity = polarity              # 意图极性（22.1-1 V8修订）

        # 信念状态（位置信念）
        if start_pos is None:
            start_pos = random.uniform(-5, 5)
        self.pos = start_pos
        self.belief_mean = start_pos          # 对自身位置的信念均值
        self.belief_var = 1.0                 # 信念方差

        # 内部状态
        self.step_count = 0
        # t42: deque 上限（action/pos 无切片）
        self.action_history: deque = deque(maxlen=TOM_ACTION_HISTORY_MAX)   # 已执行动作序列
        self.pos_history: deque = deque(maxlen=TOM_ACTION_HISTORY_MAX)      # 位置序列

    def _goal_driven_action(self):
        """
        根据隐藏目标选择动作（内部规划）。

        每种目标对应的策略：
          - APPROACH: 朝向 target_pos 移动 (←|→ 中的趋近方向)
          - AVOID:    远离 target_pos (←|→ 中的背离方向)
          - EXPLORE:  随机游走 (无偏)
          - STATIONARY: 保持在原点附近 (偏向 0)
        """
        if self.goal == GOAL_APPROACH:
            # 朝目标移动
            diff = TARGET_POS - self.pos
            if abs(diff) < 0.5:
                return 1  # STAY（已到达目标附近）
            return 0 if diff < 0 else 2  # LEFT 或 RIGHT

        elif self.goal == GOAL_AVOID:
            # 远离目标
            diff = TARGET_POS - self.pos
            if abs(diff) < 0.5:
                # 已经在目标附近 → 朝相反方向逃
                return 0 if random.random() < 0.5 else 2
            return 2 if diff < 0 else 0  # 背离目标方向

        elif self.goal == GOAL_EXPLORE:
            # 随机探索（无偏随机）
            return random.choice([0, 1, 2])

        elif self.goal == GOAL_STATIONARY:
            # 保持在 0 附近
            if abs(self.pos) < 1.0:
                return 1  # STAY
            return 0 if self.pos > 0 else 2  # 朝原点移动

        return 1  # 默认 STAY

    def _add_exploration_noise(self, action_idx, noise_prob=0.10):
        """
        为行动加入探索噪声（使他者行为不完全可预测）。

        Args:
            action_idx: 目标驱动选择的动作
            noise_prob: 探索概率

        Returns:
            int: 实际执行的动作索引
        """
        if random.random() < noise_prob:
            return random.choice([0, 1, 2])
        return action_idx

    def step(self):
        """
        执行一步：选择动作 → 更新位置 → 更新信念。

        Returns:
            dict: {
                "action": 动作索引 (0/1/2),
                "action_label": "LEFT"/"STAY"/"RIGHT",
                "pos": 新位置,
                "observation": 带噪声的位置观察
            }
        """
        # 1. 目标驱动动作选择
        target_action = self._goal_driven_action()

        # 2. 加入探索噪声
        actual_action = self._add_exploration_noise(target_action)

        # 3. 执行动作（更新位置）
        move = ACTION_VALUES[actual_action]
        self.pos = clip_position(self.pos + move + random.gauss(0, POS_NOISE))
        self.step_count += 1

        # 4. 记录历史
        self.action_history.append(actual_action)
        self.pos_history.append(self.pos)

        # 5. 生成观察值（他者位置 + 噪声）
        observation = self.pos + random.gauss(0, OBS_NOISE)

        return {
            "action": actual_action,
            "action_label": ACTION_LABELS[actual_action],
            "pos": self.pos,
            "observation": observation,
        }

    def reset(self, goal=None, start_pos=None, polarity=None):
        """重置他者状态（可换目标）"""
        if goal is not None:
            self.goal = goal
        if polarity is not None:
            self.polarity = polarity
        if start_pos is None:
            start_pos = random.uniform(-5, 5)
        self.pos = start_pos
        self.belief_mean = start_pos
        self.belief_var = 1.0
        self.step_count = 0
        self.action_history.clear()                                    # t42 deque 兼容
        self.pos_history.clear()
        self.pos_history.append(start_pos)


# =====================================================================
# 他者模型（Self 用来模拟 Other 的内部模型）
# =====================================================================

class OtherModel:
    """
    Self 对 Other 的内部生成模型（22.1 "我模型他"）。

    给定一个假设的目标 g，预测 Other 最可能采取的动作。
    这是 Self"站在 Other 角度"的模拟器——与 OtherSimulator 共享世界模型结构,
    但 Self 用它来做预测而不是执行。
    """

    def __init__(self):
        pass

    def predict_action_probs(self, other_obs_pos, goal, step_count=0):
        """
        给定假设目标，预测下一动作的概率分布。

        Args:
            other_obs_pos: 观察到的他者位置（float）
            goal: 假设的目标
            step_count: 当前步数（用于时间相关策略）

        Returns:
            np.ndarray: 动作概率 [p_left, p_stay, p_right]
        """
        # 用与 OtherSimulator._goal_driven_action 相同的逻辑
        logits = np.zeros(N_ACTIONS)

        if goal == GOAL_APPROACH:
            diff = TARGET_POS - other_obs_pos
            if abs(diff) < 0.5:
                logits[1] = 3.0  # STAY
                logits[0] = 0.5  # LEFT (low)
                logits[2] = 0.5  # RIGHT (low)
            elif diff < 0:
                logits[0] = 4.0  # LEFT (go towards)
                logits[2] = -1.0  # RIGHT (away)
                logits[1] = 0.0  # STAY
            else:
                logits[2] = 4.0  # RIGHT (go towards)
                logits[0] = -1.0  # LEFT (away)
                logits[1] = 0.0  # STAY

        elif goal == GOAL_AVOID:
            diff = TARGET_POS - other_obs_pos
            if abs(diff) < 0.5:
                logits[0] = 2.0  # LEFT (flee)
                logits[2] = 2.0  # RIGHT (flee)
                logits[1] = -1.0  # STAY (low)
            elif diff < 0:
                logits[2] = 4.0  # RIGHT (away from target)
                logits[0] = -1.0  # LEFT
                logits[1] = 0.0
            else:
                logits[0] = 4.0  # LEFT (away from target)
                logits[2] = -1.0  # RIGHT
                logits[1] = 0.0

        elif goal == GOAL_EXPLORE:
            # 无偏随机
            logits[:] = 1.0

        elif goal == GOAL_STATIONARY:
            if abs(other_obs_pos) < 1.0:
                logits[1] = 4.0  # STAY
                logits[0] = -0.5
                logits[2] = -0.5
            elif other_obs_pos > 0:
                logits[0] = 3.0  # LEFT (towards 0)
                logits[2] = -1.0  # RIGHT (away)
                logits[1] = 0.0
            else:
                logits[2] = 3.0  # RIGHT (towards 0)
                logits[0] = -1.0  # LEFT (away)
                logits[1] = 0.0

        # 基础 softmax 概率
        probs = softmax(logits, temp=SOFTMAX_TEMP)

        # 加入噪声地板：P = (1-ε)·softmax + ε·uniform
        # 防止单个噪声动作使正确目标似然归零
        uniform = np.full(N_ACTIONS, 1.0 / N_ACTIONS)
        return (1.0 - ACTION_NOISE_FLOOR) * probs + ACTION_NOISE_FLOOR * uniform


# =====================================================================
# 他者目标推断引擎（TheoryOfMind）
# =====================================================================

class TheoryOfMind:
    """
    他者目标推断引擎（22.1 "我模型他"）。

    从观察到的他者行为序列推断他者的目标/意图。

    架构（22.1 V8修订）：
      - 贝叶斯信念更新：P(g | a_1:T) ∝ P(a_T | g, a_1:T-1) * P(g | a_1:T-1)
      - 维护他者目标的后验分布
      - 输出最大后验目标 + 置信度
      - 嵌套深度 ≤ 2：只做"我模型他"一层（不递归建模"他模型我"）
      - 意图极性推断：基于 inferred goal 判定合作/对抗
    """

    def __init__(self, goals_list=None, pos_smoothing=0.3):
        """
        Args:
            goals_list: 可能的目标列表（默认 ALL_GOALS）
            pos_smoothing: 位置观测 EMA 平滑系数（0=none, 1=全部新值）
        """
        self.goals = goals_list if goals_list is not None else ALL_GOALS
        self.num_goals = len(self.goals)
        self.pos_smoothing = pos_smoothing

        # 信念分布 P(g | observations)
        self.belief = np.full(self.num_goals, PRIOR_EQUAL)

        # Other 模型（Self 用来模拟 Other）
        self.other_model = OtherModel()

        # 观察历史——t42: obs/action deque 上限；belief 保留 list+手动裁剪（兼容 [-3:] 切片）
        self.obs_history: deque = deque(maxlen=TOM_ACTION_HISTORY_MAX)     # 观察到的位置序列
        self.action_history: deque = deque(maxlen=TOM_ACTION_HISTORY_MAX)  # 观察到的动作序列
        self.belief_history: list = []                                     # 信念分布历史

        # 平滑位置（用于模型预测，减少观察噪声影响）
        self.smoothed_pos = None

        # 记录当前推断结果
        self.inferred_goal = None
        self.inferred_goal_idx = -1
        self.confidence = 0.0

    def update(self, observed_action, observed_pos):
        """
        观察到他者的一步动作后，更新目标信念分布。

        Args:
            observed_action: 观察到的动作索引 (0/1/2)
            observed_pos: 观察到的他者位置

        Returns:
            dict: 更新后的推断状态
        """
        # 记录观察
        self.action_history.append(observed_action)
        self.obs_history.append(observed_pos)

        # 平滑位置（EMA），减少观察噪声对模型预测的扰动
        if self.smoothed_pos is None:
            self.smoothed_pos = observed_pos
        else:
            self.smoothed_pos = ((1.0 - self.pos_smoothing) * self.smoothed_pos
                                 + self.pos_smoothing * observed_pos)
        model_pos = self.smoothed_pos

        # 对每个可能的目标，计算似然 P(action | goal, position)
        likelihoods = np.zeros(self.num_goals)
        for i, goal in enumerate(self.goals):
            # 使用 OtherModel 预测该目标下各动作的概率
            probs = self.other_model.predict_action_probs(
                model_pos, goal, len(self.action_history) - 1
            )
            # 观察到的动作的概率 = 似然
            likelihoods[i] = max(probs[observed_action], 1e-12)

        # 贝叶斯更新：posterior ∝ likelihood * prior
        # 含 leaky 积分：P_new = (1-λ)·P_old·likelihood + λ·prior (归一化后)
        # λ防止单一噪声动作使信念完全锁定错误目标
        unnormalized = self.belief * likelihoods
        belief_sum = np.sum(unnormalized)
        if belief_sum > 0:
            posterior = unnormalized / belief_sum
        else:
            posterior = np.full(self.num_goals, PRIOR_EQUAL)

        # Leaky integration: blend with flat prior to allow recovery from noise
        leak = 0.05
        self.belief = (1.0 - leak) * posterior + leak * np.full(self.num_goals, PRIOR_EQUAL)
        self.belief /= np.sum(self.belief)

        # 记录信念历史
        self.belief_history.append(self.belief.copy())
        # t42: 手动裁剪（保留 list 兼容 [-3:] 切片）
        if len(self.belief_history) > TOM_BELIEF_HISTORY_MAX:
            del self.belief_history[:-TOM_BELIEF_HISTORY_MAX]

        # 推断结果（使用最后 N 步的平均信念做决策，提高稳定性）
        self._update_inference()

        return self.get_state()

    def _update_inference(self):
        """从信念历史中推断目标（使用最近若干步的平均信念）"""
        if len(self.belief_history) < 3:
            # 不足 3 步时使用最新信念
            recent_belief = self.belief
        else:
            # 最后 3 步的平均信念（抗单步扰动）
            recent_belief = np.mean(self.belief_history[-3:], axis=0)
            recent_belief /= np.sum(recent_belief)

        self.inferred_goal_idx = int(np.argmax(recent_belief))
        self.inferred_goal = self.goals[self.inferred_goal_idx]
        self.confidence = float(recent_belief[self.inferred_goal_idx])

    def get_state(self):
        """返回当前推断状态"""
        return {
            "inferred_goal": self.inferred_goal,
            "confidence": self.confidence,
            "belief": self.belief.copy(),
            "steps_observed": len(self.action_history),
        }

    def infer_polarity(self, inferred_goal):
        """
        推断意图极性（22.1-1 V8修订：合作/对抗）。

        Args:
            inferred_goal: 推断出的目标

        Returns:
            str: "cooperative" 或 "adversarial"
        """
        # 简单策略：趋近目标 = 合作（与环境目标一致），
        # 远离/静止 = 对抗或冷漠（与环境目标不一致）
        if inferred_goal == GOAL_APPROACH:
            return "cooperative"
        elif inferred_goal == GOAL_AVOID:
            return "adversarial"
        elif inferred_goal == GOAL_EXPLORE:
            return "cooperative"  # 中立偏合作
        else:  # STATIONARY
            return "adversarial"  # 无作为 = 潜在对抗

    def reset(self):
        """重置推断状态"""
        self.belief = np.full(self.num_goals, PRIOR_EQUAL)
        self.obs_history.clear()                                  # t42 deque 兼容
        self.action_history.clear()
        self.belief_history.clear()
        self.smoothed_pos = None
        self.inferred_goal = None
        self.inferred_goal_idx = -1
        self.confidence = 0.0


# =====================================================================
# 双实例环境运行器（DualInstanceDemo）
# =====================================================================

class DualInstanceDemo:
    """
    双实例环境（22.1 "我模型他"）。

    运行一个完整的双实例场景：
      - Other 持有隐藏目标并执行动作
      - Self 观察 Other 的动作并推断目标
      - 记录每一步的推断准确率
    """

    def __init__(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.other = None
        self.tom = TheoryOfMind()
        self.results = []

    def run_episode(self, other_goal, n_steps=STEPS_PER_TRIAL,
                    start_pos=None, polarity="cooperative"):
        """
        运行一个完整 episode。

        Args:
            other_goal: Other 的隐藏目标
            n_steps: 步数
            start_pos: Other 初始位置
            polarity: Other 的意图极性

        Returns:
            dict: 结果（最终信念、推断目标、是否正确等）
        """
        # 初始化
        self.other = OtherSimulator(goal=other_goal, start_pos=start_pos,
                                     polarity=polarity)
        self.tom.reset()

        episode_data = []

        for t in range(n_steps):
            # Other 执行一步
            other_step = self.other.step()

            # Self 观察 Other 的动作和位置（带噪声）
            observed_action = other_step["action"]
            observed_pos = other_step["observation"]

            # Self 更新目标信念
            state = self.tom.update(observed_action, observed_pos)

            # 记录
            correct = (state["inferred_goal"] == other_goal)
            episode_data.append({
                "step": t,
                "other_pos": other_step["pos"],
                "observed_pos": observed_pos,
                "other_action": observed_action,
                "other_goal": other_goal,
                "inferred_goal": state["inferred_goal"],
                "confidence": state["confidence"],
                "correct": correct,
            })

        # Episode 结果摘要
        final_correct = episode_data[-1]["correct"] if episode_data else False
        final_confidence = episode_data[-1]["confidence"] if episode_data else 0.0
        last_n = max(1, n_steps // 3)  # 最后 1/3 步的准确率
        late_correct = sum(1 for d in episode_data[-last_n:] if d["correct"])
        late_accuracy = late_correct / last_n

        result = {
            "other_goal": other_goal,
            "n_steps": n_steps,
            "final_inferred_goal": self.tom.inferred_goal,
            "final_confidence": final_confidence,
            "final_correct": final_correct,
            "late_accuracy": late_accuracy,       # 后期收敛准确率（更稳定）
            "overall_accuracy": sum(1 for d in episode_data if d["correct"]) / n_steps,
            "belief_trace": [d["confidence"] for d in episode_data],
            "data": episode_data,
        }

        self.results.append(result)
        return result

    def run_multi_episode(self, trials=N_TRIALS):
        """
        运行多轮 episode（随机目标）并统计准确率。

        Args:
            trials: EPISODE 轮数

        Returns:
            dict: 统计结果
        """
        results_by_goal = {g: [] for g in ALL_GOALS}

        for t in range(trials):
            goal = random.choice(ALL_GOALS)
            result = self.run_episode(goal)
            results_by_goal[goal].append(result)

        # 计算总体统计
        all_final_correct = sum(1 for g, res_list in results_by_goal.items()
                                 for res in res_list if res["final_correct"])
        all_late_accurate = sum(
            1 for g, res_list in results_by_goal.items()
            for res in res_list
            if res["late_accuracy"] >= 0.5  # 后期半数以上正确
        )
        total = trials

        stats = {
            "total_trials": total,
            "final_correct_count": all_final_correct,
            "final_accuracy": all_final_correct / max(total, 1),
            "late_accuracy_count": all_late_accurate,
            "late_accuracy_rate": all_late_accurate / max(total, 1),
            "by_goal": {},
        }

        for goal in ALL_GOALS:
            res_list = results_by_goal[goal]
            n = len(res_list)
            if n > 0:
                correct = sum(1 for r in res_list if r["final_correct"])
                avg_conf = np.mean([r["final_confidence"] for r in res_list])
                avg_late = np.mean([r["late_accuracy"] for r in res_list])
                stats["by_goal"][goal] = {
                    "trials": n,
                    "final_correct": correct,
                    "final_accuracy": correct / n,
                    "avg_confidence": float(avg_conf),
                    "avg_late_accuracy": float(avg_late),
                }

        return stats


# =====================================================================
# 自测函数
# =====================================================================

def self_test(verbose=True):
    """
    自测：验证目标预测准确率 >60%（P9 验收标准）。

    运行多轮双实例 episode，统计 Each 目标类别的最终准确率。

    Returns:
        dict: {"passed": bool, "accuracy": float, "details": dict}
    """
    if verbose:
        print("=" * 70)
        print(" 他者模拟器（Theory of Mind）自测")
        print(" 验收标准：双实例目标预测准确率 >60% (P9)")
        print("=" * 70)
        print()

    demo = DualInstanceDemo(seed=42)

    if verbose:
        print(f"运行 {N_TRIALS} 轮双实例场景（每轮 {STEPS_PER_TRIAL} 步）...")
        print()

    stats = demo.run_multi_episode(trials=N_TRIALS)

    accuracy = stats["final_accuracy"]
    passed = accuracy >= ACCURACY_THRESHOLD

    if verbose:
        print(f" 总体准确率: {accuracy*100:.1f}% (阈值 {ACCURACY_THRESHOLD*100:.0f}%)")
        print(f" 后期收敛准确率: {stats['late_accuracy_rate']*100:.1f}%")
        print(f" 总试验数: {stats['total_trials']}")
        print(f" 最终正确数: {stats['final_correct_count']}/{stats['total_trials']}")
        print()
        print(" 按目标类别:")
        for goal in ALL_GOALS:
            gs = stats["by_goal"].get(goal, {})
            print(f"   {goal:20s}: 准确率 {gs.get('final_accuracy', 0)*100:5.1f}%  "
                  f"({gs.get('final_correct', 0)}/{gs.get('trials', 0)})  "
                  f"平均置信度 {gs.get('avg_confidence', 0)*100:5.1f}%")
        print()
        print(f"  {'[PASS]' if passed else '[FAIL]'} 目标预测准确率 = {accuracy*100:.1f}% "
              f"{'≥' if passed else '<'} {ACCURACY_THRESHOLD*100:.0f}%")
        print()

    return {
        "passed": passed,
        "accuracy": accuracy,
        "late_accuracy_rate": stats["late_accuracy_rate"],
        "details": stats,
    }


def demo_single_episode(goal=None, n_steps=STEPS_PER_TRIAL, seed=123):
    """
    示踪一次双实例 episode 的详细过程。

    Args:
        goal: Other 的隐藏目标（默认随机选择）
        n_steps: 步数
        seed: 随机种子
    """
    if goal is None:
        goal = random.choice(ALL_GOALS)

    demo = DualInstanceDemo(seed=seed)
    result = demo.run_episode(goal, n_steps=n_steps)

    print("=" * 70)
    print(f" 双实例 Episode 示踪")
    print(f" Other 隐藏目标: {goal}")
    print("=" * 70)
    print(f"{'步':>4s} | {'动作':6s} | {'位置':>6s} | {'推断目标':18s} | {'置信度':>7s} | {'正确':>5s}")
    print("-" * 70)

    for d in result["data"][::max(1, n_steps // 15)]:  # 采样显示
        print(f"{d['step']:4d} | {ACTION_LABELS[d['other_action']]:6s} | "
              f"{d['observed_pos']:>6.2f} | {d['inferred_goal']:18s} | "
              f"{d['confidence']*100:>6.1f}% | {'✓' if d['correct'] else '✗':>5s}")

    print("-" * 70)
    print(f" 最终推断目标: {result['final_inferred_goal']} "
          f"(置信度 {result['final_confidence']*100:.1f}%)")
    print(f" 实际隐藏目标: {goal}")
    print(f" 最终准确: {'✓ 正确' if result['final_correct'] else '✗ 错误'}")
    print(f" 后期准确率 (最后{max(1,n_steps//3)}步): "
          f"{result['late_accuracy']*100:.1f}%")
    print()

    return result


# =====================================================================
# 意图推断演示
# =====================================================================

def polarity_inference_demo():
    """
    演示意图极性推断（22.1-1 V8修订）。
    展示不同目标如何映射到合作/对抗极性。
    """
    print("=" * 70)
    print(" 意图极性推断演示（22.1-1 V8修订）")
    print("=" * 70)
    print()

    tom = TheoryOfMind()

    for goal in ALL_GOALS:
        polarity = tom.infer_polarity(goal)
        print(f"  目标 '{goal:20s}' → 意图极性: {polarity}")

    print()
    print("  说明: 合作的 Other 趋向目标（与环境规划一致）")
    print("        对抗的 Other 偏离目标或静止（与环境冲突）")
    print()


# =====================================================================
# 主入口
# =====================================================================

if __name__ == "__main__":
    import sys

    print()
    print("╔" + "═" * 68 + "╗")
    print("║  他者模拟器 (Theory of Mind) — Step 12 / P9             ║")
    print("║  22 章社会认知 · 双实例环境 · 目标预测 >60%              ║")
    print("╚" + "═" * 68 + "╝")
    print()

    # --- 示踪单次 episode ---
    demo_single_episode(goal=GOAL_APPROACH, seed=42)
    demo_single_episode(goal=GOAL_AVOID, seed=42)
    demo_single_episode(goal=GOAL_EXPLORE, seed=123)
    demo_single_episode(goal=GOAL_STATIONARY, seed=123)

    # --- 意图极性 ---
    polarity_inference_demo()

    # --- 自测（P9 验收） ---
    result = self_test(verbose=True)

    sys.exit(0 if result["passed"] else 1)