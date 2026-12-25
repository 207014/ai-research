# -*- coding: utf-8 -*-
"""
input_occupancy.py — 人机仲裁·输入占用检测子模块（S8，施工图纸 §6）

需求（用户点名核心）：用户操控键鼠时小梦**不能控制**；设定"空闲时间阈值"——
用户多久没操控，小梦才恢复操控。

设计（图纸 §6.1-6.3，挂在 screen_ops 旁的独立子模块，不发明 J 编号）：
  - last_input_ts：用户最后一次键鼠活动时间（系统级，连面板输入也算用户的）
  - idle_duration = now - last_input_ts
  - 行动门控 J26 前仲裁：user_idle(idle > T_release) → 小梦可操控；否则挂起
  - 即时让位：用户在小梦操控期间动键鼠 → 立即挂起（不等 T_release，抢占优先）
  - 三模式：分享（默认）/ 托管 / 禁用

真实键鼠检测：Windows GetLastInputInfo（ctypes 调 user32）——纯标准库可用。
测试注入：`inject_input()` 显式设置 last_input_ts（验收脚本不依赖真实键鼠）。

本模块**不接 16ms 主环**：仲裁结果是状态快照（should_allow_action()），
由 action_gate 检查点消费（挂点留待 T 终验收对接或注明）。
"""
import ctypes
import time
from typing import Optional

# ---------------------------------------------------------------- 常量
MODE_SHARE = "share"      # 分享（默认）：空闲>T_release 可操控；用户动手即让位
MODE_MANAGED = "managed"  # 托管：小梦可一直操控（忽略输入占用）
MODE_DISABLED = "disabled"  # 禁用：小梦永不操控（只观察+交流）
MODES = (MODE_SHARE, MODE_MANAGED, MODE_DISABLED)

DEFAULT_T_RELEASE_S = 3.0      # 默认空闲阈值（用户可调，0.5-60s）
T_RELEASE_MIN_S = 0.5
T_RELEASE_MAX_S = 60.0


def get_last_input_ts() -> Optional[float]:
    """系统级：用户最后一次键鼠输入的时间戳（Windows GetLastInputInfo）。

    失败（非 Windows/API 不可用）返回 None——上层用注入/降级策略。
    """
    try:
        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
        lii = LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return None
        # GetTickCount 基准（ms），对齐到 time.time()
        tick_now = ctypes.windll.kernel32.GetTickCount()
        idle_ms = tick_now - lii.dwTime
        return time.time() - idle_ms / 1000.0
    except Exception:
        return None


class InputOccupancy:
    """输入占用状态机 + 人机仲裁（S8 核心）。

    状态机：
      occupied  = 用户输入占用中（idle <= T_release 或 依赖注入事件）
      idle      = 用户空闲超 T_release
      仲裁输出：should_allow_action() → True=小梦可操控 / False=挂起

    三模式：
      share    空闲>T_release 可操控，用户动手立即让位（默认）
      managed  忽略占用，一直可操控
      disabled 永不操控（只看不控）
    """

    def __init__(self, t_release_s: float = DEFAULT_T_RELEASE_S,
                 mode: str = MODE_SHARE,
                 last_input_ts: Optional[float] = None,
                 input_probe=None):
        if not (T_RELEASE_MIN_S <= t_release_s <= T_RELEASE_MAX_S):
            raise ValueError(
                f"T_release {t_release_s} 超出 [{T_RELEASE_MIN_S}, {T_RELEASE_MAX_S}]s")
        if mode not in MODES:
            raise ValueError(f"mode {mode} 非法，允许 {MODES}")
        self.t_release_s = t_release_s
        self.mode = mode
        self._last_input_ts = last_input_ts if last_input_ts is not None \
            else time.time()          # 启动默认认为用户刚操作过（保守：初始挂起）
        self._probe = input_probe or get_last_input_ts
        self._event_log: list[dict] = []     # 事件审计（状态迁移记录）

    # ---------------- 配置 ----------------
    def set_t_release(self, t: float):
        """T_release 滑杆（0.5-60s，用户面板随时调）。"""
        if not (T_RELEASE_MIN_S <= t <= T_RELEASE_MAX_S):
            raise ValueError(f"T_release {t} 超出范围")
        self.t_release_s = t

    def set_mode(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"mode {mode} 非法")
        self.mode = mode
        self._log("set_mode", {"mode": mode})

    # ---------------- 输入事件 ----------------
    def inject_input(self, ts: Optional[float] = None):
        """注入用户输入事件（测试用；也可由 screen_ops 钩子调用）。

        ts=None → 用当前时间（= 用户此刻操作）。
        """
        self._last_input_ts = ts if ts is not None else time.time()
        self._log("input", {"ts": self._last_input_ts})

    def _poll_system(self):
        """系统级探测（真实键鼠）：探到更新则刷新 last_input_ts。"""
        ts = self._probe() if callable(self._probe) else None
        if ts is not None:
            if self._last_input_ts is None or ts > self._last_input_ts:
                self._last_input_ts = ts

    # ---------------- 状态查询 ----------------
    def idle_duration(self, now: Optional[float] = None) -> float:
        """用户空闲时长（秒）。"""
        now = now if now is not None else time.time()
        self._poll_system()
        if self._last_input_ts is None:
            return float("inf")        # 无输入历史 → 视为完全空闲
        return max(0.0, now - self._last_input_ts)

    def is_occupied(self, now: Optional[float] = None) -> bool:
        """用户当前是否占用输入（idle <= T_release）。"""
        return self.idle_duration(now) <= self.t_release_s

    # ---------------- 仲裁核心 ----------------
    def should_allow_action(self, now: Optional[float] = None) -> bool:
        """行动门控 J26 前仲裁：小梦此刻能否操控键鼠。

        规则（图纸 §6.2/6.3）：
          managed  → 恒 True（忽略占用）
          disabled → 恒 False（永不操控）
          share    → 用户空闲 > T_release（未占用）才允许；占用则挂起
        用户即时让位：share 下用户一动（is_occupied=True）立即 False（不等 T_release）。
        """
        if self.mode == MODE_MANAGED:
            return True
        if self.mode == MODE_DISABLED:
            return False
        # share：占用即挂起（抢占优先），空闲超阈值才恢复
        return not self.is_occupied(now)

    def occupancy_report(self, now: Optional[float] = None) -> dict:
        """状态快照（J46 推送/API 用）。"""
        now = now if now is not None else time.time()
        idle = self.idle_duration(now)
        return {
            "mode": self.mode,
            "t_release_s": self.t_release_s,
            "idle_s": round(idle, 3),
            "occupied": idle <= self.t_release_s,
            "allow_action": self.should_allow_action(now),
            "timestamp_ms": int(now * 1000),
        }

    # ---------------- 内部 ----------------
    def _log(self, kind: str, detail: dict):
        self._event_log.append({"kind": kind, **detail, "ts": time.time()})

    def get_event_log(self) -> list:
        return list(self._event_log)


def _self_test() -> bool:
    """自测：仲裁四判据（图纸 §6.4）+ 三模式（纯逻辑，注入事件不依赖真实键鼠）。"""
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("[TEST] input_occupancy 自测（人机仲裁四判据）")
    ok = 0
    red = 0

    def check(name, cond, detail=""):
        nonlocal ok, red
        if cond:
            ok += 1
            print(f"  [PASS] {name} {detail}")
        else:
            red += 1
            print(f"  [FAIL] {name} {detail}")

    # 固定时钟：用注入事件控制 last_input_ts，now 用参数传
    occ = InputOccupancy(t_release_s=3.0, mode=MODE_SHARE,
                         last_input_ts=100.0, input_probe=lambda: None)

    # 判据1：用户输入占用 → 小梦行动挂起
    check("判据1 占用→挂起(now=100.5, idle=0.5s≤3s)",
          occ.should_allow_action(now=100.5) is False)

    # 判据2：空闲>T_release → 恢复
    check("判据2 空闲超阈值→恢复(now=104.0, idle=4s>3s)",
          occ.should_allow_action(now=104.0) is True)

    # 判据3：小梦操控中用户介入 → 立即让位（不等 T_release）
    #   now=104.5 时本已恢复（可操控）；此刻用户注入输入 ts=104.3 → 立即挂起
    occ.inject_input(ts=104.3)
    check("判据3 介入→立即让位(now=104.5, 距介入0.2s<3s)",
          occ.should_allow_action(now=104.5) is False)

    # 判据4a：三模式——托管（忽略占用，一直可操控）
    occ.set_mode(MODE_MANAGED)
    check("判据4a 托管→占用中也允许操控(now=104.6)",
          occ.should_allow_action(now=104.6) is True)
    # 判据4b：禁用（永不操控）
    occ.set_mode(MODE_DISABLED)
    check("判据4b 禁用→永不操控(now=999.0 完全空闲)",
          occ.should_allow_action(now=999.0) is False)
    # 判据4c：回分享
    occ.set_mode(MODE_SHARE)
    check("判据4c 分享→空闲恢复(now=999.0, idle 远超阈值)",
          occ.should_allow_action(now=999.0) is True)

    # 负控：T_release 越界必抛
    try:
        occ.set_t_release(0.1)
        check("负控 T_release<0.5 → 拒绝", False, "未抛错")
    except ValueError:
        check("负控 T_release<0.5 → 拒绝", True)
    try:
        occ.set_t_release(120.0)
        check("负控 T_release>60 → 拒绝", False, "未抛错")
    except ValueError:
        check("负控 T_release>60 → 拒绝", True)

    print(f"========== {ok} PASS / {red} FAIL ==========")
    return red == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)