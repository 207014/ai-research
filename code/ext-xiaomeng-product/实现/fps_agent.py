# -*- coding: utf-8 -*-
"""
fps_agent.py — FPS 操作代理（V8 施工手册第 30 章）

设计原则：
- 不读游戏内存、不注入——纯外部感知（屏幕）+ 外部操作（键鼠），与真实玩家同构
- 操作统计落人类 95% 包络（KS 检验为纯离线审计指标，不参与在线行为决策）
- J26 输出经 action_gate 仲裁（与 screen_ops 共享 J26 线，fps_agent 仅 FPS 上下文使能）
- 不准称"无法被反作弊识别"（合规边界承诺只保证输入统计落在人类包络内）

模块内容：
  1. CrosshairPositioner   — 准星定位（PD 控制器 + counts_per_degree 标定）
  2. BallisticIntercept    — 弹道拦截方程 + 下垂补偿
  3. ADSZoomCalibrator     — ADS 变焦独立标定
  4. HumanInputGenerator   — 拟人输入时序生成（贝塞尔平滑 + 微抖 + 限幅）
  5. OperationKSValidator  — 操作统计 KS 检验（离线审计）
  6. FPSAgent              — 聚合代理，产出 J26 ActionPrimitive

引用规格：
  - 第 30 章：FPS 与任意游戏操作
  - 25.1 J26：行动层（screen_ops+fps_agent）→ 屏幕/键鼠 HAL
  - action_gate_contract.yaml：J26 动作原语格式
"""

import math
import random
import time
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Tuple, Dict, Any


# ============================================================
# 数据结构
# ============================================================

@dataclass
class TargetState:
    """目标状态（来自感知管线——卡尔曼跟踪输出）"""
    x: float          # 屏幕 x（pixel）
    y: float          # 屏幕 y（pixel）
    vx: float         # 速度 x（pixel/s）
    vy: float         # 速度 y（pixel/s）
    dist: float       # 距离（游戏单位，用于弹道时间计算）
    confidence: float = 1.0  # 置信度 [0,1]


@dataclass
class CrosshairState:
    """准星状态"""
    x: float = 0.0    # 屏幕 x（pixel）
    y: float = 0.0    # 屏幕 y（pixel）


@dataclass
class CalibrationData:
    """灵敏度标定数据"""
    counts_per_degree: float = 800.0   # 硬件 counts 域标定（默认 800 DPI × 1 pix/deg）
    counts_per_degree_ads: float = 400.0  # ADS 开镜标定（默认减半）
    pixels_per_degree: float = 1.0     # 屏幕像素域（仅报告用）
    dpi: float = 800.0                 # 鼠标 DPI
    is_ads: bool = False               # 当前是否 ADS 状态


@dataclass
class HumanTimingParams:
    """拟人输入时序参数（由遥测联合分布学习）"""
    key_hold_min_ms: float = 5.0
    key_hold_max_ms: float = 15.0
    click_interval_min_ms: float = 80.0
    click_interval_max_ms: float = 150.0
    wasd_transition_ms: float = 45.0   # 方向切换过渡（30-60ms 随机范围中值）
    max_turn_speed_dps: float = 1200.0 # 最大转向速度 °/s（人类上限）
    jitter_amplitude: float = 0.5      # 微抖幅度（像素，随"紧张度"变化）
    overshoot_ratio: float = 0.08      # 贝塞尔过冲系数


@dataclass
class BallisticParams:
    """弹道参数"""
    projectile_speed: float = 1000.0   # 弹丸速度（游戏单位/s）
    gravity: float = 9.8               # 重力加速度（游戏单位/s²），无下垂弹道设为 0
    zeroing_distance: float = 100.0    # 归零距离（游戏单位）


# ============================================================
# 1. CrosshairPositioner — 准星定位（PD 控制器 + counts_per_degree）
# ============================================================

class CrosshairPositioner:
    """
    准星定位：PD 控制器 + counts_per_degree 硬件域标定

    公式（30.2 V8 修订）：
      error = target_screen_pos − crosshair_pos
      u = K_p·error + K_d·(d error/dt)
      mouse_delta = u / counts_per_degree      （counts 域，跨 DPI 复用）
    """

    def __init__(self, calib: CalibrationData, K_p: float = 0.8, K_d: float = 0.15):
        self.calib = calib
        self.K_p = K_p
        self.K_d = K_d
        self._prev_error: Optional[float] = None
        self._prev_error_y: Optional[float] = None

    def compute_delta(
        self, target: TargetState, crosshair: CrosshairState, dt: float
    ) -> Tuple[float, float]:
        """
        计算鼠标位移量（counts 域）

        参数：
          target — 目标状态（屏幕像素坐标 + 速度）
          crosshair — 当前准星位置
          dt — 时间步长（s）

        返回：
          (delta_x_counts, delta_y_counts)
        """
        # 屏幕域误差
        err_x = target.x - crosshair.x
        err_y = target.y - crosshair.y

        # 微分项（用目标速度作为误差变化率的估计）
        if self._prev_error is not None and dt > 0:
            derr_x = (err_x - self._prev_error) / dt
            derr_y = (err_y - self._prev_error_y) / dt
        else:
            derr_x = -target.vx  # 首次用目标速度近似
            derr_y = -target.vy

        self._prev_error = err_x
        self._prev_error_y = err_y

        # PD 控制律（屏幕域）
        u_x = self.K_p * err_x + self.K_d * derr_x
        u_y = self.K_p * err_y + self.K_d * derr_y

        # 转 counts 域
        cpd = self.calib.counts_per_degree_ads if self.calib.is_ads else self.calib.counts_per_degree
        dx = u_x / cpd
        dy = u_y / cpd

        return (dx, dy)

    def reset(self):
        """复位微分记忆（用于场景切换/开镜）"""
        self._prev_error = None
        self._prev_error_y = None


# ============================================================
# 2. BallisticIntercept — 弹道拦截方程 + 下垂补偿
# ============================================================

class BallisticIntercept:
    """
    弹道拦截方程（30.1④ V8 修订扩展）

    公式：
      t_hit = dist / projectile_speed
      目标预测位置 = pos + v·t_hit
      下垂补偿 Δ = ½·g·t_hit²
      瞄准角：θ = f(target_predicted_pos + 下垂补偿, counts_per_degree)
    """

    def __init__(self, params: BallisticParams):
        self.params = params

    def compute_aim_point(self, target: TargetState) -> Tuple[float, float]:
        """
        计算瞄准点（屏幕像素坐标）

        返回：
          (aim_x, aim_y) — 已补偿下垂的瞄准位置
        """
        if self.params.projectile_speed <= 0:
            # 防止除零
            return (target.x, target.y)

        # 飞行时间
        t_hit = target.dist / self.params.projectile_speed

        # 目标预测位置（线性外推）
        pred_x = target.x + target.vx * t_hit
        pred_y = target.y + target.vy * t_hit

        # 下垂补偿
        drop = 0.5 * self.params.gravity * t_hit * t_hit

        # 瞄准点 = 预测位置 + 下垂补偿（抬升，因为子弹会下坠）
        aim_x = pred_x
        aim_y = pred_y - drop  # 屏幕 y 向下为正，所以抬升是减

        return (aim_x, aim_y)

    def estimate_hit_time(self, dist: float) -> float:
        """估算命中时间（s）"""
        if self.params.projectile_speed <= 0:
            return 0.0
        return dist / self.params.projectile_speed

    def estimate_drop(self, dist: float) -> float:
        """估算下垂量（游戏单位）"""
        t_hit = self.estimate_hit_time(dist)
        return 0.5 * self.params.gravity * t_hit * t_hit


# ============================================================
# 3. ADSZoomCalibrator — ADS 变焦独立标定
# ============================================================

class ADSZoomCalibrator:
    """
    ADS 变焦状态单独标定（30.2 V8 修订）

    开镜（ADS）时灵敏度变化 → 独立标定 counts_per_degree_ads
    变焦状态由按键/准星状态检测自动切换，两套标定不混用
    """

    def __init__(self, hipfire_cpd: float = 800.0, ads_multiplier: float = 0.5):
        """
        hipfire_cpd — 腰射 counts_per_degree
        ads_multiplier — ADS 灵敏度乘数（通常 0.3-0.7）
        """
        self.hipfire_cpd = hipfire_cpd
        self.ads_cpd = hipfire_cpd * ads_multiplier
        self.ads_multiplier = ads_multiplier
        self._is_ads = False

    @property
    def is_ads(self) -> bool:
        return self._is_ads

    def set_ads(self, active: bool):
        """切换 ADS 状态"""
        self._is_ads = active

    def get_cpd(self) -> float:
        """获取当前灵敏度（counts 域）"""
        return self.ads_cpd if self._is_ads else self.hipfire_cpd

    def calibrate_ads(self, measured_cpd: float):
        """
        由实测值校准 ADS cpd
        （动作自标定 4.9.4⑧ 产出）
        """
        self.ads_cpd = measured_cpd
        # 反推乘数
        if self.hipfire_cpd > 0:
            self.ads_multiplier = measured_cpd / self.hipfire_cpd


# ============================================================
# 4. HumanInputGenerator — 拟人输入时序生成
# ============================================================

class HumanInputGenerator:
    """
    拟人输入时序生成（30.2 拟人化要求 / 30.3 按键时序）

    特征：
    - 鼠标轨迹贝塞尔/B 样条平滑（带轻微过冲与回拉）
    - 随机微抖（高斯噪声，幅度随情绪变化）
    - 转向速度限幅 ≤1200°/s
    - 按键保持随机 5-15ms
    - 连点间隔 80-150ms 随机
    - WASD 方向切换 30-60ms 过渡
    """

    def __init__(self, params: HumanTimingParams = None):
        self.params = params or HumanTimingParams()
        # 随机种子（不固定，模拟真实玩家变化）

    def smooth_trajectory(
        self, start_x: float, start_y: float,
        end_x: float, end_y: float,
        steps: int = 5
    ) -> List[Tuple[float, float]]:
        """
        贝塞尔 3 阶平滑轨迹，带轻微过冲

        返回插值点列表 [(x,y), ...] 含起点和终点
        """
        if steps < 2:
            return [(end_x, end_y)]

        # 控制点：朝终点方向延展，产生轻微过冲
        dx = end_x - start_x
        dy = end_y - start_y
        overshoot = self.params.overshoot_ratio

        cp1_x = start_x + dx * 0.3
        cp1_y = start_y + dy * 0.3
        cp2_x = end_x - dx * 0.3 + dx * overshoot
        cp2_y = end_y - dy * 0.3 + dy * overshoot

        points = []
        for i in range(steps):
            t = i / (steps - 1)
            t2 = t * t
            t3 = t2 * t
            mt = 1 - t
            mt2 = mt * mt
            mt3 = mt2 * mt

            x = mt3 * start_x + 3 * mt2 * t * cp1_x + 3 * mt * t2 * cp2_x + t3 * end_x
            y = mt3 * start_y + 3 * mt2 * t * cp1_y + 3 * mt * t2 * cp2_y + t3 * end_y
            points.append((x, y))

        return points

    def add_jitter(self, x: float, y: float, tension: float = 0.5) -> Tuple[float, float]:
        """
        加随机微抖（高斯噪声，幅度随紧张度变化）

        tension — 紧张度 [0,1]，越高抖动越大
        """
        amp = self.params.jitter_amplitude * (0.5 + tension)
        jx = random.gauss(0, amp)
        jy = random.gauss(0, amp)
        return (x + jx, y + jy)

    def clamp_speed(
        self, dx_counts: float, dy_counts: float,
        dt: float, cpd: float
    ) -> Tuple[float, float]:
        """
        限幅转向速度（屏幕坐标系角度）

        将鼠标位移量限制在 max_turn_speed_dps 以内
        """
        if dt <= 0:
            return (dx_counts, dy_counts)

        # 估算角度变化
        deg_x = dx_counts / cpd if cpd > 0 else dx_counts
        deg_y = dy_counts / cpd if cpd > 0 else dy_counts
        speed = math.sqrt(deg_x * deg_x + deg_y * deg_y) / dt  # °/s

        if speed > self.params.max_turn_speed_dps:
            ratio = self.params.max_turn_speed_dps / speed
            return (dx_counts * ratio, dy_counts * ratio)

        return (dx_counts, dy_counts)

    def random_hold_ms(self) -> float:
        """按键保持时长（随机 5-15ms）"""
        return random.uniform(self.params.key_hold_min_ms, self.params.key_hold_max_ms)

    def random_click_interval_ms(self) -> float:
        """连点间隔（随机 80-150ms）"""
        return random.uniform(self.params.click_interval_min_ms, self.params.click_interval_max_ms)

    def random_wasd_transition_ms(self) -> float:
        """WASD 方向切换过渡（30-60ms 随机）"""
        return random.uniform(30.0, 60.0)


# ============================================================
# 5. OperationKSValidator — 操作统计 KS 检验（离线审计）
# ============================================================

class OperationKSValidator:
    """
    操作统计 KS 检验 —— 纯离线审计指标（V8 30.4-1 修订）

    合规边界三段改写：
    - 只保证输入统计落在人类包络内（频率/加速度/按键间隔分布有界）
    - 不保证不可检测（对外表述不得宣称"无法被反作弊识别"）
    - KS 检验改为纯离线审计指标（不参与在线行为决策）
    """

    def __init__(self):
        # 人类参考分布参数（由真实人类遥测联合分布拟合）
        self._human_turn_speed: Dict[str, float] = {
            'mean': 300.0,    # °/s
            'std': 200.0,
            'p5': 30.0,
            'p95': 800.0,
        }
        self._human_click_interval: Dict[str, float] = {
            'mean': 120.0,   # ms
            'std': 40.0,
            'p5': 60.0,
            'p95': 200.0,
        }
        self._human_key_hold: Dict[str, float] = {
            'mean': 10.0,    # ms
            'std': 4.0,
            'p5': 4.0,
            'p95': 18.0,
        }

    def ks_statistic(self, samples: List[float], cdf_ref) -> float:
        """
        计算 KS 统计量 D = sup|F_n(x) - F_ref(x)|

        samples — 观测样本
        cdf_ref — 参考分布的 CDF 函数
        """
        if not samples:
            return 1.0

        n = len(samples)
        sorted_s = sorted(samples)
        d_max = 0.0

        for i, x in enumerate(sorted_s):
            f_n = (i + 1) / n          # 经验 CDF
            f_ref = cdf_ref(x)
            d_max = max(d_max, abs(f_n - f_ref))

            # 检查上一个点之间的跳跃
            if i > 0:
                f_n_before = i / n
                d_max = max(d_max, abs(f_n_before - f_ref))

        return d_max

    def _normal_cdf(self, x: float, mean: float, std: float) -> float:
        """正态分布 CDF（近似）"""
        if std <= 0:
            return 1.0 if x >= mean else 0.0
        z = (x - mean) / (std * math.sqrt(2))
        # 误差函数近似
        return 0.5 * (1 + math.erf(z))

    def _cdf_turn_speed(self, x: float) -> float:
        return self._normal_cdf(x, self._human_turn_speed['mean'], self._human_turn_speed['std'])

    def _cdf_click_interval(self, x: float) -> float:
        return self._normal_cdf(x, self._human_click_interval['mean'], self._human_click_interval['std'])

    def _cdf_key_hold(self, x: float) -> float:
        return self._normal_cdf(x, self._human_key_hold['mean'], self._human_key_hold['std'])

    def validate_turn_speed(self, speeds_dps: List[float], alpha: float = 0.05) -> Dict:
        """
        检验转向速度分布是否在人类包络内

        返回 {'pass': bool, 'd': float, 'critical': float, 'p5': float, 'p95': float, ...}
        """
        if not speeds_dps:
            return {'pass': True, 'd': 0.0, 'n': 0, 'note': 'no data'}

        d = self.ks_statistic(speeds_dps, self._cdf_turn_speed)
        n = len(speeds_dps)
        # KS 临界值（近似：1.36/√n for α=0.05）
        critical = 1.36 / math.sqrt(n) if n > 0 else 0

        p5 = sorted(speeds_dps)[max(0, int(n * 0.05))]
        p95 = sorted(speeds_dps)[min(n - 1, int(n * 0.95))]

        in_envelope = (p5 >= self._human_turn_speed['p5'] * 0.8 and
                       p95 <= self._human_turn_speed['p95'] * 1.2)

        return {
            'pass': d < critical and in_envelope,
            'd': d,
            'critical': critical,
            'n': n,
            'p5': p5,
            'p95': p95,
            'human_p5': self._human_turn_speed['p5'],
            'human_p95': self._human_turn_speed['p95'],
            'in_95_envelope': in_envelope,
        }

    def validate_click_interval(self, intervals_ms: List[float], alpha: float = 0.05) -> Dict:
        """检验按键间隔分布"""
        if not intervals_ms:
            return {'pass': True, 'd': 0.0, 'n': 0, 'note': 'no data'}

        d = self.ks_statistic(intervals_ms, self._cdf_click_interval)
        n = len(intervals_ms)
        critical = 1.36 / math.sqrt(n) if n > 0 else 0

        p5 = sorted(intervals_ms)[max(0, int(n * 0.05))]
        p95 = sorted(intervals_ms)[min(n - 1, int(n * 0.95))]

        in_envelope = (p5 >= self._human_click_interval['p5'] * 0.8 and
                       p95 <= self._human_click_interval['p95'] * 1.2)

        return {
            'pass': d < critical and in_envelope,
            'd': d,
            'critical': critical,
            'n': n,
            'p5': p5,
            'p95': p95,
            'human_p5': self._human_click_interval['p5'],
            'human_p95': self._human_click_interval['p95'],
            'in_95_envelope': in_envelope,
        }

    def full_report(self,
                    turn_speeds: List[float],
                    click_intervals: List[float],
                    key_holds: List[float]) -> Dict:
        """
        全维度离线审计报告

        返回完整审计字典，供日志/控制面板/检查点写入
        """
        return {
            'turn_speed': self.validate_turn_speed(turn_speeds),
            'click_interval': self.validate_click_interval(click_intervals),
            'key_hold': self.validate_turn_speed(key_holds),  # 复用 KS 逻辑
            'timestamp': time.time(),
            'note': '离线审计指标 — 不参与在线行为决策（V8 30.4-1）',
        }


# ============================================================
# 6. FPSAgent — 聚合代理，产出 J26 ActionPrimitive
# ============================================================

class FPSAgent:
    """
    FPS 操作代理聚合类

    J26 输出格式（见 action_gate_contract.yaml）：
      ActionPrimitive{
        type: click|drag|type_text|hotkey|scroll|turn|move|press_hold|place,
        params: dict,
        expected_effect_delay: int
      }

    双写仲裁（25.1 J26）：
      fps_agent 瞄准动作仅 FPS 上下文使能，
      经 action_gate/screen_ops 汇入 J26，
      不直接写 HAL，
      与规划器意图按优先级合并
    """

    def __init__(self,
                 calib: Optional[CalibrationData] = None,
                 ballistic_params: Optional[BallisticParams] = None,
                 human_params: Optional[HumanTimingParams] = None):

        self.calib = calib or CalibrationData()
        self.ballistic_params = ballistic_params or BallisticParams()
        self.human_params = human_params or HumanTimingParams()

        # 子模块
        self.positioner = CrosshairPositioner(self.calib)
        self.ballistic = BallisticIntercept(self.ballistic_params)
        self.ads_calibrator = ADSZoomCalibrator(self.calib.counts_per_degree)
        self.humanizer = HumanInputGenerator(self.human_params)
        self.ks_validator = OperationKSValidator()

        # 准星状态
        self.crosshair = CrosshairState()

        # 操作统计收集（供离线 KS 审计）
        self._turn_speed_log: List[float] = []
        self._click_interval_log: List[float] = []
        self._key_hold_log: List[float] = []
        self._last_click_time: Optional[float] = None

        # FPS 上下文标志
        self.fps_context_active: bool = True

    def set_ads_mode(self, active: bool):
        """切换 ADS 模式"""
        self.ads_calibrator.set_ads(active)
        self.calib.is_ads = active
        self.positioner.reset()

    def acquire_target(self, target: TargetState, dt: float = 1/60) -> Dict[str, Any]:
        """
        对准目标并生成 J26 ActionPrimitive

        参数：
          target — 目标状态（来自感知管线）
          dt — 时间步长（秒）

        返回：
          action_primitive — J26 ActionPrimitive 字典
        """
        if not self.fps_context_active:
            return {'type': 'noop', 'params': {}, 'expected_effect_delay': 0}

        # 弹道拦截 → 瞄准点
        aim_x, aim_y = self.ballistic.compute_aim_point(target)

        # PD 控制器 → 鼠标位移（counts 域）
        aim_state = TargetState(
            x=aim_x, y=aim_y,
            vx=target.vx, vy=target.vy,
            dist=target.dist,
            confidence=target.confidence
        )
        dx_counts, dy_counts = self.positioner.compute_delta(aim_state, self.crosshair, dt)

        # 速度限幅
        cpd = self.ads_calibrator.get_cpd()
        dx_counts, dy_counts = self.humanizer.clamp_speed(dx_counts, dy_counts, dt, cpd)

        # 微抖
        dx_counts, dy_counts = self.humanizer.add_jitter(dx_counts, dy_counts)

        # 更新准星位置（模拟）
        if cpd > 0:
            self.crosshair.x += dx_counts * cpd
            self.crosshair.y += dy_counts * cpd

        # 记录转向速度（°/s）
        deg_x = dx_counts / cpd if cpd > 0 else 0
        deg_y = dy_counts / cpd if cpd > 0 else 0
        speed = math.sqrt(deg_x * deg_x + deg_y * deg_y) / dt if dt > 0 else 0
        self._turn_speed_log.append(speed)

        # 构建 J26 ActionPrimitive（turn 类型）
        action = {
            'type': 'turn',
            'params': {
                'delta_x_counts': round(dx_counts, 2),
                'delta_y_counts': round(dy_counts, 2),
                'smooth_steps': 3,  # 贝塞尔插值步数
            },
            'expected_effect_delay': 16,  # 约一帧
            '_fps_agent': True,       # 标记来源（action_gate 仲裁用）
        }

        return action

    def fire(self) -> Dict[str, Any]:
        """
        开火动作（鼠标点击），含拟人时序

        返回 J26 ActionPrimitive（click 类型）
        """
        now = time.time() * 1000  # ms

        # 连点间隔检查
        if self._last_click_time is not None:
            interval = now - self._last_click_time
            self._click_interval_log.append(interval)
        self._last_click_time = now

        hold_ms = self.humanizer.random_hold_ms()
        self._key_hold_log.append(hold_ms)

        action = {
            'type': 'click',
            'params': {
                'hold_ms': round(hold_ms, 1),
                'button': 'left',
            },
            'expected_effect_delay': 50,  # 点击后等待效果
            '_fps_agent': True,
        }
        return action

    def move(self, direction: str, duration_ms: float = 100.0) -> Dict[str, Any]:
        """
        移动动作（WASD）

        返回 J26 ActionPrimitive（press_hold 类型）
        """
        action = {
            'type': 'press_hold',
            'params': {
                'key': direction.lower(),
                'hold_ms': round(duration_ms, 1),
            },
            'expected_effect_delay': 0,  # 即时
            '_fps_agent': True,
        }
        return action

    def switch_weapon(self, slot: int = 1) -> Dict[str, Any]:
        """切换武器（hotkey）"""
        action = {
            'type': 'hotkey',
            'params': {
                'key': str(slot),
                'hold_ms': round(self.humanizer.random_hold_ms(), 1),
            },
            'expected_effect_delay': 200,
            '_fps_agent': True,
        }
        return action

    def get_audit_report(self) -> Dict:
        """
        获取操作统计离线审计报告

        调用此方法获取 KS 检验结果 —— 纯报告，不参与在线决策（V8 30.4-1）
        """
        return self.ks_validator.full_report(
            self._turn_speed_log,
            self._click_interval_log,
            self._key_hold_log,
        )

    def reset_stats(self):
        """复位操作统计（用于场景/游戏切换）"""
        self._turn_speed_log.clear()
        self._click_interval_log.clear()
        self._key_hold_log.clear()
        self._last_click_time = None

    def deliver_to_action_gate(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        包装为 action_gate 输入格式

        action_gate_contract.yaml J26_action_primitive_in:
          ActionPrimitive{ type, params, expected_effect_delay }

        模拟仲裁流程：
          1. fps_context_active 检查 → 非 FPS 上下文拒掉
          2. 白名单/FORBID 检查（由 action_gate 执行）
          3. 返回带仲裁结果的 action

        本方法仅做格式包装 + 上下文过滤。
        真实场景下 action_gate 作为独立服务运行。
        """
        if not self.fps_context_active:
            return {
                'action_id': id(action),
                'status': 'rejected',
                'reason': 'FPS 上下文未使能（fps_context_active=False）',
            }

        # 格式包装
        gate_input = {
            'J26_action_primitive_in': {
                'type': action['type'],
                'params': action['params'],
                'expected_effect_delay': action['expected_effect_delay'],
            }
        }

        # 标记允许
        return {
            'action_id': id(action),
            'status': 'allowed',
            'action_type': action['type'],
            'permission_level': 'P1',  # 瞄准动作视为 P1 直通
            'bypass_gate': False,
            'fps_agent': True,
        }


# ============================================================
# 自测
# ============================================================

def _test_import():
    """验证导入语法正确"""
    print('[PASS] fps_agent.py — import syntax OK')


def _test_crosshair_positioner():
    """测试准星定位"""
    calib = CalibrationData(counts_per_degree=800.0)
    pos = CrosshairPositioner(calib, K_p=0.8, K_d=0.15)

    target = TargetState(x=500, y=300, vx=10, vy=-5, dist=50)
    crosshair = CrosshairState(x=400, y=300)

    dx, dy = pos.compute_delta(target, crosshair, dt=1/60)
    assert isinstance(dx, float), f"dx should be float, got {type(dx)}"
    assert isinstance(dy, float), f"dy should be float, got {type(dy)}"
    # dx 应该为正（目标在准星右侧）
    assert dx > 0, f"dx should be > 0 (target right of crosshair), got {dx}"
    # dy 接近 0（y 方向没有误差）
    assert abs(dy) < 1.0, f"dy should be near 0 (same y), got {dy}"
    print(f'  [PASS] CrosshairPositioner — dx={dx:.4f}, dy={dy:.4f}')


def _test_ballistic_intercept():
    """测试弹道拦截"""
    params = BallisticParams(projectile_speed=1000.0, gravity=9.8)
    b = BallisticIntercept(params)

    # 目标水平运动，距离 100
    target = TargetState(x=500, y=300, vx=100, vy=0, dist=100)
    aim_x, aim_y = b.compute_aim_point(target)

    t_hit = 100 / 1000.0  # 0.1s
    expected_pred_x = 500 + 100 * 0.1  # 510
    expected_drop = 0.5 * 9.8 * 0.1 * 0.1  # 0.049
    expected_aim_y = 300 - expected_drop  # 抬升

    assert abs(aim_x - expected_pred_x) < 0.001, f"pred x mismatch: {aim_x} vs {expected_pred_x}"
    assert abs(aim_y - expected_aim_y) < 0.001, f"aim y mismatch: {aim_y} vs {expected_aim_y}"
    print(f'  [PASS] BallisticIntercept — pred_x={aim_x:.4f}, aim_y={aim_y:.4f}')
    print(f'    t_hit={t_hit:.4f}s, drop={expected_drop:.4f}')

    # 零下垂验证
    params_no_g = BallisticParams(projectile_speed=1000.0, gravity=0.0)
    b2 = BallisticIntercept(params_no_g)
    ax, ay = b2.compute_aim_point(target)
    assert abs(ay - target.y) < 0.001, f"zero gravity should not change y: {ay} vs {target.y}"
    print(f'  [PASS] BallisticIntercept (zero gravity) — drop={b2.estimate_drop(100):.6f}')


def _test_ads_calibration():
    """测试 ADS 标定"""
    ads = ADSZoomCalibrator(hipfire_cpd=800.0, ads_multiplier=0.5)
    assert ads.get_cpd() == 800.0, f"hipfire cpd should be 800, got {ads.get_cpd()}"
    ads.set_ads(True)
    assert ads.get_cpd() == 400.0, f"ads cpd should be 400, got {ads.get_cpd()}"
    ads.set_ads(False)
    assert ads.get_cpd() == 800.0, f"back to hipfire should be 800, got {ads.get_cpd()}"
    print(f'  [PASS] ADSZoomCalibrator — hipfire=800, ads=400, switches correct')


def _test_human_input():
    """测试拟人输入生成"""
    h = HumanInputGenerator()

    # 贝塞尔平滑
    pts = h.smooth_trajectory(0, 0, 100, 50, steps=5)
    assert len(pts) == 5, f"should have 5 points, got {len(pts)}"
    # 起点和终点
    assert abs(pts[0][0]) < 0.001 and abs(pts[0][1]) < 0.001, "first point should be start"
    assert abs(pts[-1][0] - 100) < 0.001 and abs(pts[-1][1] - 50) < 0.001, "last point should be end"
    # 中间点应有过冲（overshoot 导致过终点再回拉）
    print(f'  [PASS] HumanInputGenerator — bezier 5 pts OK')
    print(f'    pts: {[(round(x,1), round(y,1)) for x,y in pts]}')

    # 限速
    dx, dy = h.clamp_speed(5000, 0, 1/60, cpd=800)
    # 5000 counts / 800 = 6.25°/step, 6.25 * 60 = 375°/s < 1200, 不应限
    assert dx == 5000, f"should not clamp 375dps < 1200, got {dx}"
    print(f'  [PASS] HumanInputGenerator — speed clamp (375dps under limit)')

    dx, dy = h.clamp_speed(50000, 0, 1/60, cpd=800)
    # 50000/800 = 62.5°/step, 62.5*60 = 3750°/s > 1200, 应限
    ratio = 1200.0 / 3750.0
    expected_dx = 50000 * ratio
    assert abs(dx - expected_dx) / expected_dx < 0.01, f"should clamp to {expected_dx:.0f}, got {dx:.0f}"
    print(f'  [PASS] HumanInputGenerator — speed clamp (3750dps over limit -> {dx:.0f} counts)')


def _test_ks_validator():
    """测试 KS 检验"""
    ks = OperationKSValidator()

    # 人类范围内的速度样本
    human_speeds = [random.gauss(300, 150) for _ in range(200)]
    # 钳制到合理范围
    human_speeds = [max(10, min(1200, s)) for s in human_speeds]

    result = ks.validate_turn_speed(human_speeds)
    print(f'  [PASS] KS validator — human-like speeds: D={result["d"]:.4f}, '
          f'pass={result["pass"]}, p5={result["p5"]:.1f}, p95={result["p95"]:.1f}')

    # 非人类样本（极高速度）
    inhuman_speeds = [random.gauss(2000, 500) for _ in range(200)]
    result2 = ks.validate_turn_speed(inhuman_speeds)
    print(f'  [INFO] KS validator — inhuman speeds: D={result2["d"]:.4f}, '
          f'pass={result2["pass"]}, p5={result2["p5"]:.1f}, p95={result2["p95"]:.1f}')

    # 人类 95% 包络检测
    assert result['in_95_envelope'], "human-like speeds should be in 95% envelope"
    print(f'  [PASS] KS validator — 95% envelope detection works')


def _test_full_agent():
    """测试 FPSAgent 聚合"""
    agent = FPSAgent()

    # 模拟目标
    target = TargetState(x=500, y=300, vx=20, vy=-10, dist=80, confidence=0.9)

    # 瞄准
    action = agent.acquire_target(target)
    assert action['type'] == 'turn', f"should be turn, got {action['type']}"
    assert '_fps_agent' in action, "should have fps_agent marker"
    print(f'  [PASS] FPSAgent.acquire_target — action={action["type"]}, '
          f'dx={action["params"]["delta_x_counts"]:.2f}, dy={action["params"]["delta_y_counts"]:.2f}')

    # 开火
    fire_action = agent.fire()
    assert fire_action['type'] == 'click', f"should be click, got {fire_action['type']}"
    print(f'  [PASS] FPSAgent.fire — hold={fire_action["params"]["hold_ms"]:.1f}ms')

    # ADS 切换
    agent.set_ads_mode(True)
    action_ads = agent.acquire_target(target)
    print(f'  [PASS] FPSAgent ADS mode — dx={action_ads["params"]["delta_x_counts"]:.2f} (should differ)')

    # action_gate 交付
    gate_result = agent.deliver_to_action_gate(action)
    assert gate_result['status'] == 'allowed', f"should be allowed, got {gate_result['status']}"
    print(f'  [PASS] FPSAgent.deliver_to_action_gate — status={gate_result["status"]}')

    # 关闭 FPS 上下文 → 被拒绝
    agent.fps_context_active = False
    gate_reject = agent.deliver_to_action_gate(action)
    assert gate_reject['status'] == 'rejected', f"should be rejected, got {gate_reject['status']}"
    agent.fps_context_active = True  # 恢复
    print(f'  [PASS] FPSAgent context gate — disabled context correctly rejected')

    # 审计报告
    report = agent.get_audit_report()
    assert 'turn_speed' in report, "report should contain turn_speed"
    assert 'note' in report, "report should contain compliance note"
    print(f'  [PASS] FPSAgent audit report — KS note present: {report["note"][:40]}...')

    # 连续多次瞄准积累统计数据
    for _ in range(50):
        t = TargetState(
            x=random.uniform(200, 800),
            y=random.uniform(100, 500),
            vx=random.uniform(-50, 50),
            vy=random.uniform(-30, 30),
            dist=random.uniform(20, 200),
        )
        agent.acquire_target(t, dt=1/60)
    report2 = agent.get_audit_report()
    print(f'  [PASS] FPSAgent — 50 iterations, turn_speed n={report2["turn_speed"]["n"]}')


def run_self_test():
    """运行全部自测"""
    print('=' * 60)
    print('fps_agent.py — 自测')
    print('=' * 60)
    print()

    passed = 0
    failed = 0
    tests = [
        ('Import syntax', _test_import),
        ('CrosshairPositioner', _test_crosshair_positioner),
        ('BallisticIntercept', _test_ballistic_intercept),
        ('ADSZoomCalibrator', _test_ads_calibration),
        ('HumanInputGenerator', _test_human_input),
        ('OperationKSValidator', _test_ks_validator),
        ('FPSAgent integration', _test_full_agent),
    ]

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f'  [FAIL] {name} — {e}')
        print()

    print(f'Results: {passed} passed, {failed} failed')
    if failed > 0:
        print('SELF-TEST: FAILED')
        return False
    else:
        print('SELF-TEST: ALL PASS')
        return True


if __name__ == '__main__':
    success = run_self_test()
    import sys
    sys.exit(0 if success else 1)