# -*- coding: utf-8 -*-
"""
focus_guard.py — 焦点保护（施工手册：focus_guard 章节）

能力：
  1. 执行动作前检查 GetForegroundWindow
  2. 失焦时不执行动作，标记未执行
  3. 支持失焦时选择等待或跳过

接线：
  供 screen_ops.py 使用，执行动作前先通过 focus_guard 检查

参考：
  手册 focus_guard 章节
  4.9.3/4.9.4 屏幕操作安全
"""
import ctypes
import ctypes.wintypes
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


# =====================================================================
# Windows API
# =====================================================================

user32 = ctypes.windll.user32

# GetForegroundWindow
user32.GetForegroundWindow.restype = ctypes.c_ulong
user32.GetForegroundWindow.argtypes = []

# GetWindowTextW
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [ctypes.c_ulong, ctypes.c_wchar_p, ctypes.c_int]

# GetClassNameW
user32.GetClassNameW.restype = ctypes.c_int
user32.GetClassNameW.argtypes = [ctypes.c_ulong, ctypes.c_wchar_p, ctypes.c_int]

# GetWindowThreadProcessId
user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
user32.GetWindowThreadProcessId.argtypes = [ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]


# =====================================================================
# 类型定义
# =====================================================================

class FocusAction(Enum):
    """失焦时可选动作"""
    SKIP = "skip"           # 跳过动作，标记未执行
    WAIT = "wait"           # 等待目标窗口获得焦点
    FORCE = "force"         # 强制切换焦点到目标窗口（需 P2 确认）


@dataclass
class FocusCheckResult:
    """焦点检查结果"""
    is_focused: bool              # 是否已聚焦
    foreground_hwnd: int          # 当前前台窗口句柄
    foreground_title: str         # 当前前台窗口标题
    foreground_class: str         # 当前前台窗口类名
    target_identified: bool       # 是否确定了目标窗口
    action_taken: str = ""        # 采取的动作（skip/wait/force/none）
    wait_elapsed_ms: float = 0.0  # 等待耗时（毫秒）


# =====================================================================
# 焦点守卫
# =====================================================================

class FocusGuard:
    """
    焦点保护守卫。

    在动作执行前检查目标窗口是否为前台窗口，
    失焦时按策略处理（跳过/等待/强制切换）。
    """

    def __init__(self, default_action: FocusAction = FocusAction.SKIP):
        self._default_action = default_action
        self._target_hwnd: Optional[int] = None  # 目标窗口句柄
        self._target_title: str = ""             # 目标窗口标题（用于匹配）
        self._target_class: str = ""             # 目标窗口类名（用于匹配）

        # 统计
        self._total_checks: int = 0
        self._focus_ok_count: int = 0
        self._focus_skip_count: int = 0
        self._focus_wait_count: int = 0
        self._focus_force_count: int = 0

    # -----------------------------------------------------------------
    # 配置
    # -----------------------------------------------------------------

    def set_target(self, hwnd: Optional[int] = None,
                   title: str = "",
                   class_name: str = "") -> None:
        """
        设置目标窗口。

        Args:
            hwnd: 窗口句柄（可选）
            title: 窗口标题（用于匹配，支持子串匹配）
            class_name: 窗口类名（用于匹配）
        """
        self._target_hwnd = hwnd
        self._target_title = title
        self._target_class = class_name

    def set_default_action(self, action: FocusAction) -> None:
        """设置默认失焦动作"""
        self._default_action = action

    def clear_target(self) -> None:
        """清除目标窗口设置"""
        self._target_hwnd = None
        self._target_title = ""
        self._target_class = ""

    # -----------------------------------------------------------------
    # 核心检查
    # -----------------------------------------------------------------

    def get_foreground_info(self) -> tuple:
        """
        获取当前前台窗口信息。

        Returns:
            (hwnd, title, class_name, pid)
        """
        hwnd = user32.GetForegroundWindow()
        if hwnd == 0:
            return (0, "", "", 0)

        # 标题
        title_buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title_buf, 256)

        # 类名
        class_buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_buf, 256)

        # PID
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

        return (hwnd, title_buf.value, class_buf.value, pid.value)

    def check(self, action: FocusAction = None) -> FocusCheckResult:
        """
        焦点检查。

        比较前台窗口与目标窗口：
          - 若设置了 hwnd，直接比较句柄
          - 若设置了 title/class，匹配子串

        Args:
            action: 失焦动作（None 时使用默认策略）

        Returns:
            FocusCheckResult
        """
        self._total_checks += 1
        fg_hwnd, fg_title, fg_class, fg_pid = self.get_foreground_info()
        effective_action = action or self._default_action

        # 判断目标是否已识别
        target_identified = (self._target_hwnd is not None
                             or self._target_title
                             or self._target_class)

        # 判断是否聚焦
        is_focused = False
        if self._target_hwnd is not None:
            is_focused = (fg_hwnd == self._target_hwnd)
        elif self._target_title:
            is_focused = self._target_title.lower() in fg_title.lower()
        elif self._target_class:
            is_focused = self._target_class.lower() in fg_class.lower()
        else:
            # 未设置目标 → 默认通过（不做焦点限制）
            is_focused = True

        result = FocusCheckResult(
            is_focused=is_focused,
            foreground_hwnd=fg_hwnd,
            foreground_title=fg_title,
            foreground_class=fg_class,
            target_identified=target_identified,
        )

        if not is_focused:
            if effective_action == FocusAction.SKIP:
                result.action_taken = "skip"
                self._focus_skip_count += 1

            elif effective_action == FocusAction.WAIT:
                # 等待目标窗口获得焦点（最多等 5 秒）
                t_start = time.perf_counter()
                waited = False
                while (time.perf_counter() - t_start) < 5.0:
                    fg2, _, _, _ = self.get_foreground_info()
                    if self._is_match(fg2):
                        waited = True
                        break
                    time.sleep(0.05)  # 50ms 轮询
                result.wait_elapsed_ms = (time.perf_counter() - t_start) * 1000
                if waited:
                    result.is_focused = True
                    result.action_taken = "wait_ok"
                    self._focus_wait_count += 1
                else:
                    result.action_taken = "wait_timeout"
                    self._focus_skip_count += 1

            elif effective_action == FocusAction.FORCE:
                # 强制切换焦点
                if self._target_hwnd is not None:
                    user32.SetForegroundWindow(self._target_hwnd)
                    time.sleep(0.1)  # 等待切换生效
                    fg3, _, _, _ = self.get_foreground_info()
                    if fg3 == self._target_hwnd:
                        result.is_focused = True
                        result.action_taken = "force_ok"
                        self._focus_force_count += 1
                    else:
                        result.action_taken = "force_fail"
                        self._focus_skip_count += 1
                else:
                    result.action_taken = "force_no_target"
                    self._focus_skip_count += 1
        else:
            self._focus_ok_count += 1
            result.action_taken = "none"

        return result

    def _is_match(self, hwnd: int) -> bool:
        """判断句柄是否匹配目标"""
        if self._target_hwnd is not None and hwnd == self._target_hwnd:
            return True
        if self._target_title or self._target_class:
            title_buf = ctypes.create_unicode_buffer(256)
            class_buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title_buf, 256)
            user32.GetClassNameW(hwnd, class_buf, 256)
            if self._target_title and self._target_title.lower() in title_buf.value.lower():
                return True
            if self._target_class and self._target_class.lower() in class_buf.value.lower():
                return True
        return False

    # -----------------------------------------------------------------
    # 统计
    # -----------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取焦点检查统计"""
        return {
            "total_checks": self._total_checks,
            "focus_ok": self._focus_ok_count,
            "skip": self._focus_skip_count,
            "wait": self._focus_wait_count,
            "force": self._focus_force_count,
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._total_checks = 0
        self._focus_ok_count = 0
        self._focus_skip_count = 0
        self._focus_wait_count = 0
        self._focus_force_count = 0


# =====================================================================
# 全局单例
# =====================================================================

_global_focus_guard: Optional[FocusGuard] = None


def get_focus_guard() -> FocusGuard:
    """获取全局 FocusGuard 单例"""
    global _global_focus_guard
    if _global_focus_guard is None:
        _global_focus_guard = FocusGuard()
    return _global_focus_guard


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("focus_guard 自测")
    print("=" * 60)

    all_pass = True

    # --- 焦点信息 ---
    print("\n--- 前台窗口信息 ---")
    guard = FocusGuard()
    fg = guard.get_foreground_info()
    print(f"  前台窗口: hwnd={fg[0]}, title='{fg[1][:40]}', "
          f"class='{fg[2][:20]}', pid={fg[3]}")
    if fg[0] != 0:
        print("  [OK] 成功获取前台窗口信息")
    else:
        print("  [WARN] 未获取到前台窗口（可能无窗口）")

    # --- 无目标时默认通过 ---
    print("\n--- 无目标窗口设置 → 通过 ---")
    result = guard.check()
    if result.is_focused:
        print("  [OK] 未设目标时默认通过")
    else:
        print("  [WARN] 未设目标但检查未通过（可接受）")

    # --- 设置目标后检查 ---
    print("\n--- 设定目标窗口测试 ---")
    # 使用当前前台窗口作为目标
    hwnd = fg[0]
    if hwnd != 0:
        guard.set_target(hwnd=hwnd)
        result = guard.check()
        if result.is_focused:
            print(f"  [OK] 当前前台窗口匹配: hwnd={hwnd}")
        else:
            print(f"  [WARN] 前台窗口不匹配（可能已切换）")

    # --- SetForegroundWindow 测试 ---
    print("\n--- SetForegroundWindow 可用性 ---")
    try:
        from ctypes import windll
        result = windll.user32.SetForegroundWindow(fg[0])
        print(f"  [INFO] SetForegroundWindow call: {result}")
    except Exception as e:
        print(f"  [INFO] SetForegroundWindow: {e}")

    # --- 统计 ---
    print("\n--- 统计 ---")
    stats = guard.get_stats()
    print(f"  总检查: {stats['total_checks']}, 通过: {stats['focus_ok']}, "
          f"跳过: {stats['skip']}, 等待: {stats['wait']}, 强制: {stats['force']}")
    if stats['total_checks'] > 0:
        print("  [OK] 统计正常")
    else:
        print("  [FAIL] 统计异常（未记录检查）")
        all_pass = False

    # --- 标题匹配 ---
    print("\n--- 标题子串匹配 ---")
    guard2 = FocusGuard()
    guard2.set_target(title=fg[1][:max(1, len(fg[1]) // 2)])  # 前半部分
    result2 = guard2.check()
    print(f"  目标标题: '{fg[1][:max(1, len(fg[1]) // 2)]}'")
    print(f"  匹配结果: is_focused={result2.is_focused}")
    if result2.is_focused or fg[1] == "":
        print("  [OK] 标题子串匹配正常")
    else:
        print("  [WARN] 标题未匹配（前台窗口可能已变化）")

    # --- 全局单例 ---
    print("\n--- 全局单例 ---")
    g1 = get_focus_guard()
    g2 = get_focus_guard()
    assert g1 is g2, "get_focus_guard 应返回同一实例"
    print("  [OK] 全局单例一致")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()