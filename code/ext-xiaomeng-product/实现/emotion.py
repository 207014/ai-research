# -*- coding: utf-8 -*-
"""
emotion.py — V8 情绪与精度控制模块（mood 电平项、reliability、探针恢复）

施工手册引用：
  第 8 章：情绪是控制信号不是装饰
  8.1：mood 电平项（M3）：mood_t = (1-alpha)*mood_{t-1} + alpha*(-dF^ref_t) - lambda*(F^ref_t - F_ref)
  8.2：精度控制—reliability 修正（M5）、冻结 Pi 参照系、e 归一化、探针恢复 T=60
  8.3：三回路（C1感知环/C2情绪环/C3认知环）
  25.5 Step 3：接线 J22（精度）/ J23（mood）/ J25（惊讶信号）

接线：
  IN:  J31（F_seq: F_t, dF_t^ref, A_t）、误差序列
  OUT: J22（LayerPrecision{ pi_global, reliability_l[5] }）
       J23（mood 值）
       J25（惊讶信号：surprise = -ln q(o|theta) 或 dF_ref 的门控阈值）

验收：
  P0 三现象 #2 信念修正（mu 跳跃触发情绪变化）
  P0 三现象 #3 情绪相关性 corr(mood, -dF) > 0.5
  reliability 非零渐近线（rho_min=1e-2）解除吸收态
  探针恢复 T=60 周期
"""

import numpy as np
import warnings


# =====================================================================
# 全局常量
# =====================================================================

ALPHA_DEFAULT = 0.1      # mood EMA 因子
LAMBDA_DEFAULT = 0.3     # 电平项权重
BETA_REF_DEFAULT = 0.01  # Pi_ref 慢 EMA 因子（beta << alpha）
RHO_MIN = 1e-2           # reliability 硬下界
ALPHA_V_DEFAULT = 0.05   # v = EMA(eps_tilde^2) 的平滑因子
PROBE_THRESHOLD = 60     # 探针触发阈值 T=60 周期
PI_MIN = 1e-2            # Pi 下界
PI_MAX = 1e2             # Pi 上界
K_MOOD = 1.0             # sigmoid(k*mood + b) 斜率
B_MOOD = 0.0             # sigmoid 偏置
N_LAYERS = 5             # L1-L5 默认层数
SURPRISE_THRESHOLD = 2.0 # 惊讶门控阈值（sigma 单位）


# =====================================================================
# 精度钳位
# =====================================================================

def hard_clamp_precision(Pi, Pi_min=PI_MIN, Pi_max=PI_MAX):
    """Clamp precision to [Pi_min, Pi_max]"""
    return np.clip(Pi, Pi_min, Pi_max)


# =====================================================================
# 情绪引擎（V8 多层版）
# =====================================================================

class Emotion:
    """
    V8 多层情绪与精度控制引擎。

    核心公式（V8 sec 8.1-8.2）：

    mood_t = (1-alpha)*mood_{t-1} + alpha*(-dF^ref_t) - lambda*(F^ref_t - F_ref)

    其中：
      dF^ref_t：冻结 Pi 参照系下的自由能差分（高通信号）
      -lambda*(F^ref_t - F_ref)：电平项（恢复持续情绪信号）

    Reliability（V8 M5）：
      r_l = rho_min + (1 - rho_min) * exp(-v_l)
      v_l = EMA(eps_tilde_l^2)
      eps_tilde_l = eps_l / sigma_l  (归一化误差)

    Pi_global（情绪->感知闭环）：
      Pi_global = Pi_base * sigmoid(k*mood + b)

    探针恢复（T=60）：
      Pi 连续触底超 T 周期 -> 强制全权重注入

    冻结 Pi 参照系：
      dF 计算使用 Pi_ref（慢 EMA, beta << alpha），剔除 Pi 漂移污染
    """

    def __init__(self, n_layers=N_LAYERS, alpha=ALPHA_DEFAULT,
                 lam=LAMBDA_DEFAULT, beta_ref=BETA_REF_DEFAULT,
                 alpha_v=ALPHA_V_DEFAULT):
        """
        Args:
            n_layers: 层数（默认 5）
            alpha: mood EMA 因子 [default 0.1]
            lam: 电平项权重 [default 0.3]
            beta_ref: Pi_ref 慢 EMA 因子 (beta << alpha) [default 0.01]
            alpha_v: v = EMA(eps_tilde^2) 平滑因子 [default 0.05]
        """
        self.n_layers = n_layers
        self.alpha = alpha
        self.lam = lam
        self.beta_ref = beta_ref
        self.alpha_v = alpha_v

        # --- Mood 状态 ---
        self.mood = 0.0
        self.prev_F_ref = None
        self.F_ref_ema = None  # 自适应 F_cal（Variant B）

        # --- F 参考值 ---
        self.F_cal = 0.0

        # --- Reliability 状态（逐层） ---
        # v_l = EMA(eps_tilde_l^2)
        self.v = np.zeros(n_layers, dtype=np.float64)
        # sigma_est_l = running estimate of |eps| for normalization
        self.sigma_est = np.ones(n_layers, dtype=np.float64) * 0.5
        self.floor_count = np.zeros(n_layers, dtype=np.int64)

        # --- 精度状态 ---
        # Pi_global: 全局基准精度（由 mood 调制）
        self.Pi_global = 5.0
        # Pi_base: 基础精度（不受 mood 影响）
        self.Pi_base = 5.0
        # layer_Pi_l: 各层有效精度 = Pi_global * reliability_l
        # 外部可通过 get_layer_precision() 获取

        # --- 冻结 Pi 参照系（从 variational_inference 同步） ---
        self.Pi_ref = None  # 外部注入

        # --- Surprise 状态 ---
        self.surprise = 0.0             # J25 惊讶信号
        self.surprise_history = []      # 惊讶历史

        # --- 审计 ---
        self.A_t = 0.0  # Pi 漂移审计项

    # ------------------------------------------------------------------
    # 核心更新方法
    # ------------------------------------------------------------------

    def update(self, F_ref, errors=None, Pi_ref=None):
        """
        单周期情绪与精度更新。

        Args:
            F_ref: 冻结 Pi 参照系下的自由能（来自 VariationalInference）
            errors: 各层预测误差 eps_l (n_layers,)，用于 reliability 更新
            Pi_ref: 冻结 Pi 参照系（来自 VariationalInference），
                    若提供则同步

        Returns:
            dict: {
                "dF_ref": 冻结参照系下的自由能差分,
                "mood": 当前心境,
                "Pi_global": 全局精度（mood 调制后的）,
                "layer_precision": 各层有效精度 (n_layers,),
                "reliability": 各层 reliability 因子 (n_layers,),
                "surprise": 惊讶信号,
                "A_t": Pi 漂移审计项,
                "probe_active": 是否有层触发了探针
            }
        """
        # ---- 同步 Pi_ref ----
        if Pi_ref is not None:
            self.Pi_ref = Pi_ref

        # ---- Auto-calibration on first call ----
        if self.F_ref_ema is None:
            self.set_calibration(F_ref)

        # ---- dF_ref（冻结 Pi 参照系） ----
        if self.prev_F_ref is None:
            dF_ref = 0.0
        else:
            dF_ref = F_ref - self.prev_F_ref
        self.prev_F_ref = F_ref

        # ---- F_ref EMA（自适应 F_cal 变体 B） ----
        if self.F_ref_ema is None:
            self.F_ref_ema = F_ref
        else:
            self.F_ref_ema = ((1 - self.beta_ref) * self.F_ref_ema
                              + self.beta_ref * F_ref)

        # ---- Mood 更新（V8 M3：电平项） ----
        # mood_t = (1-alpha)*mood_{t-1} + alpha*(-dF^ref_t)
        #          - lambda*(F^ref_t - F_ref)
        # 取负号：F 下降 = 愉悦（mood 上升）
        # 2026-08-20 切换变体 B：电平参照 F_cal（固定校准值）→ F_ref_ema（长期 EMA）
        #   设计依据：手册 8.1 §7353-7359（变体 B = 短期情绪，习惯化后归零，
        #   更接近人——享乐适应；变体 A 会随"持续顺畅"无限累积，不接近人）
        #   必要条件 β ≪ α 已满足（beta_ref=0.01 << alpha=0.1）
        self.mood = ((1 - self.alpha) * self.mood
                     + self.alpha * (-dF_ref)
                     - self.lam * (F_ref - self.F_ref_ema))

        # ---- Pi_global（mood 调制） ----
        # Pi_global = Pi_base * sigmoid(k*mood + b)
        # Clamp to avoid overflow in exp
        mood_arg = np.clip(K_MOOD * self.mood + B_MOOD, -20, 20)
        mood_sig = 1.0 / (1.0 + np.exp(-mood_arg))
        self.Pi_global = self.Pi_base * max(mood_sig, 0.1)

        # ---- Reliability 更新（逐层，V8 M5） ----
        if errors is not None:
            errors = np.asarray(errors, dtype=np.float64).ravel()
            if len(errors) < self.n_layers:
                # Pad with zeros if fewer errors than layers
                errors = np.pad(errors, (0, self.n_layers - len(errors)),
                                'constant')
            errors = errors[:self.n_layers]
        else:
            errors = np.zeros(self.n_layers)

        probe_active = False
        r_l = np.zeros(self.n_layers, dtype=np.float64)

        for l in range(self.n_layers):
            eps = errors[l]

            # sigma_est_l = running estimate of |eps|
            abs_err = abs(eps)
            self.sigma_est[l] = ((1 - self.alpha_v) * self.sigma_est[l]
                                 + self.alpha_v * abs_err)

            # eps_tilde_l = eps_l / sigma_l（归一化误差）
            eps_tilde = eps / (self.sigma_est[l] + 1e-12)

            # v_l = EMA(eps_tilde^2)
            self.v[l] = ((1 - self.alpha_v) * self.v[l]
                         + self.alpha_v * (eps_tilde ** 2))

            # r_l = rho_min + (1 - rho_min) * exp(-v_l)
            r_l[l] = RHO_MIN + (1.0 - RHO_MIN) * np.exp(-self.v[l])

            # --- 探针检测 ---
            if self._check_probe(l, r_l[l]):
                r_l[l] = 1.0  # 探针：全权重注入
                probe_active = True

        # ---- 层精度 = Pi_global * reliability_l ----
        layer_precision = self.Pi_global * r_l
        layer_precision = hard_clamp_precision(layer_precision)

        # ---- Surprise（J25） ----
        # surprise = max(dF_ref 的惊讶成分, 分层误差的门控值)
        self.surprise = self._compute_surprise(dF_ref, errors)

        # ---- 记录惊讶历史 ----
        self.surprise_history.append(self.surprise)
        if len(self.surprise_history) > 1000:
            self.surprise_history.pop(0)

        return {
            "dF_ref": float(dF_ref),
            "mood": float(self.mood),
            "Pi_global": float(self.Pi_global),
            "layer_precision": layer_precision.copy(),
            "reliability": r_l.copy(),
            "surprise": float(self.surprise),
            "A_t": float(self.A_t),
            "probe_active": probe_active,
        }

    # ------------------------------------------------------------------
    # 探针检测
    # ------------------------------------------------------------------

    def _check_probe(self, layer_idx, r_current):
        """
        检查该层是否需要触发探针恢复。
        Pi 触底超 T 周期（全篇统一 T=60）-> 强制全权重注入。

        触底条件：有效层精度 (Pi_global * r_l) 接近 Pi_min。
        r_l 单看可能不触底（因 rho_min=1e-2 保证下界），
        但 Pi_global 也可能因 mood 很低而压缩。

        Args:
            layer_idx: 层索引
            r_current: 当前 reliability

        Returns:
            bool: 是否触发探针
        """
        # 有效精度 = Pi_global * r_current
        effective_Pi = self.Pi_global * r_current

        # 触底条件：有效精度接近 Pi_min
        if effective_Pi <= PI_MIN * 1.01:
            self.floor_count[layer_idx] += 1
        else:
            self.floor_count[layer_idx] = 0

        if self.floor_count[layer_idx] >= PROBE_THRESHOLD:
            self.floor_count[layer_idx] = 0  # 重置计数器
            return True

        return False

    # ------------------------------------------------------------------
    # 惊讶信号（J25）
    # ------------------------------------------------------------------

    def _compute_surprise(self, dF_ref, errors):
        """
        计算惊讶信号（J25）。

        惊讶 = 当前帧的惊讶程度：
          - 使用 dF_ref 的绝对值作为主要指标
          - 叠加分层误差的范数

        Returns:
            float: 惊讶值（>= 0）
        """
        # dF_ref 的惊讶成分（负 dF = F 下降 = 好，正 dF = F 上升 = 惊讶）
        dF_surprise = max(dF_ref, 0.0)

        # 误差成分
        err_norm = float(np.mean(np.abs(errors))) if len(errors) > 0 else 0.0

        # 综合惊讶
        surprise = dF_surprise * 2.0 + err_norm * 0.5

        return max(surprise, 0.0)

    def is_surprised(self):
        """惊讶门控：当前是否处于惊讶状态"""
        return self.surprise > SURPRISE_THRESHOLD

    # ------------------------------------------------------------------
    # 访问器
    # ------------------------------------------------------------------

    def set_calibration(self, F_value):
        """设置 F_cal 标定参考值"""
        self.F_cal = F_value
        self.F_ref_ema = F_value

    def set_Pi_base(self, Pi_base):
        """设置基础精度（不受 mood 影响）"""
        self.Pi_base = max(float(Pi_base), PI_MIN)

    def get_mood(self):
        """返回当前 mood"""
        return self.mood

    def get_Pi_global(self):
        """返回当前全局精度"""
        return self.Pi_global

    def get_layer_precision(self, errors=None):
        """
        返回各层精度 Pi_l (n_layers,)。

        Args:
            errors: 各层误差（可选，用于 reliability 计算）
        """
        if errors is not None:
            errors = np.asarray(errors, dtype=np.float64).ravel()
        else:
            errors = np.zeros(self.n_layers)

        r_l = np.zeros(self.n_layers)
        for l in range(self.n_layers):
            eps = errors[l] if l < len(errors) else 0.0
            abs_err = abs(eps)
            self.sigma_est[l] = ((1 - self.alpha_v) * self.sigma_est[l]
                                 + self.alpha_v * abs_err)
            eps_tilde = eps / (self.sigma_est[l] + 1e-12)
            self.v[l] = ((1 - self.alpha_v) * self.v[l]
                         + self.alpha_v * (eps_tilde ** 2))
            r_l[l] = RHO_MIN + (1.0 - RHO_MIN) * np.exp(-self.v[l])

        layer_precision = self.Pi_global * r_l
        return hard_clamp_precision(layer_precision)

    def get_reliability(self):
        """返回各层 reliability"""
        r_l = RHO_MIN + (1.0 - RHO_MIN) * np.exp(-self.v)
        return r_l.copy()

    def get_surprise(self):
        """返回当前惊讶信号（J25）"""
        return self.surprise

    def get_surprise_history(self):
        """返回惊讶历史"""
        return self.surprise_history.copy()

    def get_F_ref_ema(self):
        """返回 F_ref 的慢 EMA（习惯化电平）"""
        return self.F_ref_ema if self.F_ref_ema is not None else 0.0

    def get_floor_status(self):
        """返回触底计数和探针状态"""
        return {
            "floor_count": self.floor_count.copy(),
            "probe_active": [c >= PROBE_THRESHOLD for c in self.floor_count],
        }

    def reset(self):
        """重置情绪状态"""
        self.mood = 0.0
        self.prev_F_ref = None
        self.F_ref_ema = None
        self.v = np.zeros(self.n_layers, dtype=np.float64)
        self.sigma_est = np.ones(self.n_layers, dtype=np.float64) * 0.5
        self.floor_count = np.zeros(self.n_layers, dtype=np.int64)
        self.Pi_global = 5.0
        self.Pi_base = 5.0
        self.surprise = 0.0
        self.surprise_history = []
        self.A_t = 0.0


# =====================================================================
# 自测
# =====================================================================

def _test_emotion_basic():
    """基础自测：情绪更新"""
    print("[TEST] emotion.py -- basic emotion update")
    emo = Emotion(n_layers=3)

    result = emo.update(F_ref=10.0, errors=np.array([0.5, 1.0, 0.3]))

    assert "dF_ref" in result
    assert "mood" in result
    assert "Pi_global" in result
    assert "layer_precision" in result
    assert "reliability" in result
    assert "surprise" in result

    print(f"  mood = {result['mood']:.4f}")
    print(f"  Pi_global = {result['Pi_global']:.4f}")
    print(f"  reliability = {result['reliability']}")
    print(f"  surprise = {result['surprise']:.4f}")
    print("  [PASS] basic emotion update")
    return True


def _test_emotion_level_term():
    """
    电平项测试：持续 F 下降应产生持续正情绪。
    V7 无电平项：持续顺畅时 mood 指数衰减回 0。
    V8 有电平项：持续顺畅（F 持续下降）产生持续正情绪。
    """
    print("\n[TEST] emotion.py -- level term (sustained positive)")
    emo = Emotion(n_layers=2, alpha=0.1, lam=0.3)
    emo.set_calibration(15.0)

    moods = []
    F_ref = 15.0
    for step in range(30):
        # F 持续下降（顺畅）
        F_ref -= 0.5
        result = emo.update(F_ref=F_ref, errors=np.zeros(2))
        moods.append(result["mood"])

    print(f"  mood after sustained F drop: {moods[-1]:.4f} (first: {moods[0]:.4f})")
    print(f"  mood min/max: {min(moods):.4f}/{max(moods):.4f}")

    # V8 特征：有电平项，持续顺畅应维持正情绪
    assert moods[-1] > 0, f"Level term failed: sustained drop should give positive mood, got {moods[-1]}"
    print("  [PASS] level term sustains positive emotion")
    return True


def _test_emotion_reliability():
    """Reliability 非零渐近线测试"""
    print("\n[TEST] emotion.py -- reliability non-zero asymptote")
    emo = Emotion(n_layers=1, alpha_v=0.05)

    # 注入大误差，观察 reliability 下限
    errors = np.array([100.0])
    for _ in range(200):
        emo.update(F_ref=10.0, errors=errors)

    r = emo.get_reliability()[0]
    v = emo.v[0]
    print(f"  v = {v:.6f}, r = {r:.6f}")
    print(f"  rho_min = {RHO_MIN}, exp(-v) = {np.exp(-v):.6f}")

    assert r >= RHO_MIN - 1e-6, f"Reliability below rho_min: {r} < {RHO_MIN}"
    print("  [PASS] reliability non-zero asymptote")
    return True


def _test_emotion_probe():
    """探针恢复测试（T=60 周期后全权重注入）"""
    print("\n[TEST] emotion.py -- probe recovery (T=60)")
    emo = Emotion(n_layers=1, alpha_v=0.05)
    emo.set_Pi_base(0.01)  # 低基础精度使有效精度更容易触底

    # 持续大误差 + F 大幅上升（mood 负 -> Pi_global 低）
    errors = np.array([50.0])
    F_ref = 100.0
    probe_triggers = 0

    for step in range(100):
        F_ref += 2.0  # F 持续上升 = 持续意外
        result = emo.update(F_ref=F_ref, errors=errors)
        if result["probe_active"]:
            probe_triggers += 1
            if probe_triggers == 1:
                print(f"  First probe at step {step}")

    print(f"  Probe triggers in 100 steps: {probe_triggers}")

    # 探针应在 T=60 周期附近触发
    assert probe_triggers >= 1, "Probe should trigger at least once"
    print("  [PASS] probe recovery")
    return True


def _test_emotion_surprise():
    """惊讶信号（J25）测试"""
    print("\n[TEST] emotion.py -- surprise signal (J25)")
    emo = Emotion(n_layers=2)

    # 无惊讶
    result_calm = emo.update(F_ref=10.0, errors=np.zeros(2))
    # 有惊讶（F 大幅上升）
    result_surprise = emo.update(F_ref=20.0, errors=np.array([3.0, 5.0]))

    assert result_surprise["surprise"] > result_calm["surprise"], \
        "Surprise should increase with F rise"
    print(f"  Calm surprise: {result_calm['surprise']:.4f}")
    print(f"  Surprise: {result_surprise['surprise']:.4f}")
    print("  [PASS] surprise signal")
    return True


def _test_emotion_j22_j23():
    """J22/J23 接口测试"""
    print("\n[TEST] emotion.py -- J22/J23 outputs")
    emo = Emotion(n_layers=3)

    emo.update(F_ref=10.0, errors=np.array([0.2, 0.5, 0.1]))

    # J23: mood (心境)
    mood = emo.get_mood()
    print(f"  J23 mood = {mood:.4f}")

    # J22: layer precision
    lp = emo.get_layer_precision()
    print(f"  J22 layer_precision = {lp}")

    assert isinstance(mood, float)
    assert len(lp) == 3
    print("  [PASS] J22/J23 outputs")
    return True


def run_all_tests():
    """运行全部自测"""
    print("=" * 60)
    print("emotion.py -- Self Tests")
    print("=" * 60)

    tests = [
        ("Basic Update", _test_emotion_basic),
        ("Level Term", _test_emotion_level_term),
        ("Reliability", _test_emotion_reliability),
        ("Probe", _test_emotion_probe),
        ("Surprise", _test_emotion_surprise),
        ("J22/J23", _test_emotion_j22_j23),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nResult: {passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)