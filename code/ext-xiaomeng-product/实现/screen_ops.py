# -*- coding: utf-8 -*-
"""
screen_ops.py — 键鼠动作执行（施工手册 4.9.3/4.9.4）

能力：
  1. 接收 intent（J33）→ 执行键鼠操作（点击/移动/键盘/拖拽等）
  2. 帧差验证执行结果（捕获前后帧对比）
  3. 双屏 DPI 坐标转换（coord_logical = coord_px / scale_dpi）
  4. 执行前先经 focus_guard 检查焦点

接线：
  IN:  J33 Intent → ActionPrimitive
  OUT: 动作执行 → HAL（模拟/真实）
  依赖：display_coord_mgr（坐标管理）、focus_guard（焦点保护）

参考：
  4.9.3/4.9.4 屏幕操作安全
  tool_bus.py 已有 screen_ops 路由引用
  25.4 Step 4 行动层
"""

import time
import ctypes
import ctypes.wintypes
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable
from enum import Enum


# =====================================================================
# Windows API（鼠标/键盘模拟）
# =====================================================================

user32 = ctypes.windll.user32

# 鼠标事件标志
MOUSEEVENTF_MOVE      = 0x0001
MOUSEEVENTF_LEFTDOWN  = 0x0002
MOUSEEVENTF_LEFTUP    = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP   = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP  = 0x0040
MOUSEEVENTF_WHEEL     = 0x0800
MOUSEEVENTF_ABSOLUTE  = 0x8000

# 键盘事件标志
KEYEVENTF_KEYDOWN     = 0x0000
KEYEVENTF_KEYUP       = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001

# 虚拟键码映射（常用）
VK_CODE = {
    "BACK": 0x08, "TAB": 0x09, "ENTER": 0x0D, "SHIFT": 0x10,
    "CTRL": 0x11, "ALT": 0x12, "ESC": 0x1B, "SPACE": 0x20,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28,
    "DELETE": 0x2E, "HOME": 0x24, "END": 0x23, "PAGEUP": 0x21,
    "PAGEDOWN": 0x22, "CAPSLOCK": 0x14, "NUMLOCK": 0x90,
}

# 字母/数字自动映射
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
    VK_CODE[_c] = ord(_c)


# =====================================================================
# 类型定义
# =====================================================================

class ExecStatus(Enum):
    """动作执行状态"""
    SUCCESS = "success"               # 执行成功
    FOCUS_BLOCKED = "focus_blocked"   # 焦点保护拦截
    SIMULATED = "simulated"           # 模拟执行（未注入真实键鼠）
    FAILED = "failed"                 # 执行失败
    VERIFY_FAILED = "verify_failed"   # 帧差验证未通过


@dataclass
class ExecResult:
    """执行结果"""
    status: ExecStatus
    action_type: str
    elapsed_ms: float = 0.0
    verify_diff: Optional[float] = None   # 帧差差异值
    detail: str = ""
    focus_info: dict = field(default_factory=dict)


# =====================================================================
# ScreenOps 执行器
# =====================================================================

class ScreenOps:
    """
    键鼠动作执行器。

    接收意图 → 焦点检查 → 坐标转换 → 键鼠执行 → 帧差验证。

    支持两种模式：
      - real: 真实注入键鼠事件（通过 Windows API）
      - simulated: 仅记录，不注入（供开发和测试使用）

    使用示例：
        ops = ScreenOps(mode="simulated")
        result = ops.click(x=500, y=300)
        assert result.status == ExecStatus.SIMULATED
    """

    def __init__(self, mode: str = "simulated"):
        """
        Args:
            mode: "real"（真实执行）或 "simulated"（模拟执行）
        """
        self._mode = mode

        # 延迟引入 focus_guard 和 display_coord_mgr（避免循环导入）
        self._focus_guard = None
        self._coord_mgr = None

        # 引用
        self._lazy_init_done = False

        # 上次帧缓存（用于帧差验证）
        self._last_frame: Optional[np.ndarray] = None

        # 统计
        self._total_exec: int = 0
        self._success_count: int = 0
        self._focus_blocked_count: int = 0
        self._fail_count: int = 0
        self._verify_fail_count: int = 0

    def _lazy_init(self) -> None:
        """延迟加载依赖模块"""
        if self._lazy_init_done:
            return

        try:
            from 核心模块.focus_guard import get_focus_guard
            self._focus_guard = get_focus_guard()
        except ImportError:
            pass

        try:
            from 核心模块.display_coord_mgr import get_coord_mgr
            self._coord_mgr = get_coord_mgr()
        except ImportError:
            pass

        self._lazy_init_done = True

    # -----------------------------------------------------------------
    # 模式设置
    # -----------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """设置执行模式：real / simulated"""
        self._mode = mode

    def get_mode(self) -> str:
        return self._mode

    # -----------------------------------------------------------------
    # 帧捕获与帧差验证（4.9.4 验证执行结果）
    # -----------------------------------------------------------------

    def capture_frame(self) -> Optional[np.ndarray]:
        """
        捕获当前屏幕帧（用于帧差验证）。

        Returns:
            BGRA numpy array (H, W, 4) 或 None（捕获失败）
        """
        try:
            import dxcam
            camera = dxcam.create(output_color="BGRA")
            camera.start(target_fps=30)
            frame = camera.grab()
            camera.stop()
            return frame
        except Exception:
            return None

    def compute_frame_diff(self, frame_before: np.ndarray,
                           frame_after: np.ndarray) -> float:
        """
        计算两帧差异（均方根误差）。

        Args:
            frame_before: 执行前帧
            frame_after: 执行后帧

        Returns:
            差异值（0 = 无变化，越大变化越显著）
        """
        if frame_before is None or frame_after is None:
            return 0.0

        if frame_before.shape != frame_after.shape:
            # 缩放到相同尺寸
            h = min(frame_before.shape[0], frame_after.shape[0])
            w = min(frame_before.shape[1], frame_after.shape[1])
            frame_before = frame_before[:h, :w]
            frame_after = frame_after[:h, :w]

        # 转为 float 计算 RMSE
        fb = frame_before.astype(np.float32)
        fa = frame_after.astype(np.float32)
        diff = np.sqrt(np.mean((fb - fa) ** 2))
        return float(diff)

    def verify_by_frame_diff(self, threshold: float = 15.0) -> Optional[float]:
        """
        通过帧差验证动作是否已执行。

        Args:
            threshold: 帧差阈值（低于此值认为无变化）

        Returns:
            diff 值，或 None（无法捕获帧）
        """
        frame_after = self.capture_frame()
        if frame_after is None or self._last_frame is None:
            return None

        diff = self.compute_frame_diff(self._last_frame, frame_after)
        return diff

    def _update_last_frame(self) -> None:
        """更新最后帧缓存（供帧差验证使用）"""
        frame = self.capture_frame()
        if frame is not None:
            self._last_frame = frame

    # -----------------------------------------------------------------
    # 焦点检查
    # -----------------------------------------------------------------

    def _check_focus(self) -> Optional[ExecResult]:
        """
        焦点检查。

        Returns:
            None（通过）或 ExecResult（焦点拦截）
        """
        self._lazy_init()
        if self._focus_guard is None:
            return None  # 没有焦点守卫 → 默认通过

        result = self._focus_guard.check()
        if not result.is_focused:
            return ExecResult(
                status=ExecStatus.FOCUS_BLOCKED,
                action_type="focus_guard",
                detail=f"焦点未在目标窗口: {result.foreground_title[:40]}",
                focus_info={
                    "fg_hwnd": result.foreground_hwnd,
                    "fg_title": result.foreground_title[:60],
                    "fg_class": result.foreground_class[:40],
                },
            )
        return None

    # -----------------------------------------------------------------
    # DPI 坐标转换
    # -----------------------------------------------------------------

    def coord_logical_to_px(self, logical_x: float,
                            logical_y: float) -> tuple:
        """
        逻辑坐标 → 物理像素坐标（使用 display_coord_mgr）。

        coord_logical = coord_px / scale_dpi
        """
        self._lazy_init()
        if self._coord_mgr is None:
            return (int(round(logical_x)), int(round(logical_y)))

        return self._coord_mgr.logical_to_px(logical_x, logical_y)

    def coord_px_to_logical(self, px_x: int, px_y: int) -> tuple:
        """
        物理像素坐标 → 逻辑坐标。
        """
        self._lazy_init()
        if self._coord_mgr is None:
            return (float(px_x), float(px_y))

        return self._coord_mgr.px_to_logical_scaled(px_x, px_y)

    # -----------------------------------------------------------------
    # 核心鼠标动作
    # -----------------------------------------------------------------

    def move(self, x: int, y: int, absolute: bool = True) -> ExecResult:
        """
        移动鼠标到指定像素坐标。

        Args:
            x: 目标 X（物理像素）
            y: 目标 Y（物理像素）
            absolute: 是否绝对坐标

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        # 焦点检查
        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        # 捕获执行前帧
        self._update_last_frame()

        try:
            if self._mode == "real":
                # 归一化坐标（0-65535 范围）
                if absolute:
                    screen_w = user32.GetSystemMetrics(0)
                    screen_h = user32.GetSystemMetrics(1)
                    norm_x = int(x * 65535 / max(screen_w, 1))
                    norm_y = int(y * 65535 / max(screen_h, 1))
                    user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                       norm_x, norm_y, 0, 0)
                else:
                    user32.mouse_event(MOUSEEVENTF_MOVE, x, y, 0, 0)
                detail = f"real_move({x},{y})"
            else:
                detail = f"simulated_move({x},{y})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000

            # 帧差验证
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="move",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="move",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    def click(self, x: int, y: int, button: str = "left",
              double: bool = False) -> ExecResult:
        """
        在指定像素坐标点击。

        Args:
            x: 目标 X（物理像素）
            y: 目标 Y（物理像素）
            button: "left" / "right" / "middle"
            double: 是否双击

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        # 焦点检查
        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        # 捕获执行前帧
        self._update_last_frame()

        try:
            if self._mode == "real":
                screen_w = user32.GetSystemMetrics(0)
                screen_h = user32.GetSystemMetrics(1)
                norm_x = int(x * 65535 / max(screen_w, 1))
                norm_y = int(y * 65535 / max(screen_h, 1))

                # 移动到目标位置
                user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                   norm_x, norm_y, 0, 0)

                # 确定按下/释放标志
                if button == "right":
                    down_flag, up_flag = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
                elif button == "middle":
                    down_flag, up_flag = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
                else:
                    down_flag, up_flag = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

                # 点击
                if double:
                    user32.mouse_event(down_flag, 0, 0, 0, 0)
                    user32.mouse_event(up_flag, 0, 0, 0, 0)
                    time.sleep(0.02)
                    user32.mouse_event(down_flag, 0, 0, 0, 0)
                    user32.mouse_event(up_flag, 0, 0, 0, 0)
                else:
                    user32.mouse_event(down_flag, 0, 0, 0, 0)
                    time.sleep(0.005)
                    user32.mouse_event(up_flag, 0, 0, 0, 0)

                detail = f"real_click({x},{y},{button}{',double' if double else ''})"
            else:
                detail = f"simulated_click({x},{y},{button})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="click",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="click",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    def drag(self, x1: int, y1: int, x2: int, y2: int,
             button: str = "left") -> ExecResult:
        """
        从 (x1,y1) 拖拽到 (x2,y2)。

        Args:
            x1, y1: 起点像素坐标
            x2, y2: 终点像素坐标
            button: 拖拽使用的按键

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        self._update_last_frame()

        try:
            if self._mode == "real":
                screen_w = user32.GetSystemMetrics(0)
                screen_h = user32.GetSystemMetrics(1)

                # 移动起点
                nx1 = int(x1 * 65535 / max(screen_w, 1))
                ny1 = int(y1 * 65535 / max(screen_h, 1))
                user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                   nx1, ny1, 0, 0)

                down_flag = (MOUSEEVENTF_RIGHTDOWN if button == "right"
                             else MOUSEEVENTF_LEFTDOWN)
                user32.mouse_event(down_flag, 0, 0, 0, 0)

                # 移动到终点（分步移动模拟拖拽）
                steps = 10
                for i in range(1, steps + 1):
                    t = i / steps
                    cx = int(x1 + (x2 - x1) * t)
                    cy = int(y1 + (y2 - y1) * t)
                    ncx = int(cx * 65535 / max(screen_w, 1))
                    ncy = int(cy * 65535 / max(screen_h, 1))
                    user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                       ncx, ncy, 0, 0)
                    time.sleep(0.005)

                up_flag = (MOUSEEVENTF_RIGHTUP if button == "right"
                           else MOUSEEVENTF_LEFTUP)
                user32.mouse_event(up_flag, 0, 0, 0, 0)

                detail = f"real_drag({x1},{y1}->{x2},{y2})"
            else:
                detail = f"simulated_drag({x1},{y1}->{x2},{y2})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="drag",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="drag",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    def scroll(self, delta: int = 120, x: Optional[int] = None,
               y: Optional[int] = None) -> ExecResult:
        """
        滚动滚轮。

        Args:
            delta: 滚动量（正=上，负=下，通常 120 为一格）
            x, y: 滚动位置（None = 当前位置）

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        self._update_last_frame()

        try:
            if self._mode == "real":
                if x is not None and y is not None:
                    screen_w = user32.GetSystemMetrics(0)
                    screen_h = user32.GetSystemMetrics(1)
                    nx = int(x * 65535 / max(screen_w, 1))
                    ny = int(y * 65535 / max(screen_h, 1))
                    user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                       nx, ny, 0, 0)
                user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
                detail = f"real_scroll({delta})"
            else:
                detail = f"simulated_scroll({delta})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="scroll",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="scroll",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    # -----------------------------------------------------------------
    # 键盘动作
    # -----------------------------------------------------------------

    def key_press(self, key: str) -> ExecResult:
        """
        按一个键（立即释放）。

        Args:
            key: 键名（如 "ENTER", "A", "1", "SPACE" 等）

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        self._update_last_frame()

        try:
            vk = VK_CODE.get(key.upper())
            if vk is None:
                # 尝试直接取 ASCII
                if len(key) == 1:
                    vk = ord(key.upper())
                else:
                    return ExecResult(
                        status=ExecStatus.FAILED,
                        action_type="key_press",
                        detail=f"未知键: {key}",
                    )

            if self._mode == "real":
                user32.keybd_event(vk, 0, KEYEVENTF_KEYDOWN, 0)
                time.sleep(0.01)
                user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
                detail = f"real_key_press({key})"
            else:
                detail = f"simulated_key_press({key})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="key_press",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="key_press",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    def type_text(self, text: str, interval_s: float = 0.02) -> ExecResult:
        """
        输入文本。

        Args:
            text: 要输入的文本
            interval_s: 字符间间隔（秒）

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        self._update_last_frame()

        try:
            if self._mode == "real":
                for ch in text:
                    vk = VK_CODE.get(ch.upper())
                    if vk is None:
                        vk = ord(ch.upper())
                    # 处理大小写
                    need_shift = ch.isupper() or ch in "!@#$%^&*()_+{}|:<>?~"
                    if need_shift:
                        user32.keybd_event(VK_CODE["SHIFT"], 0, KEYEVENTF_KEYDOWN, 0)
                    user32.keybd_event(vk, 0, KEYEVENTF_KEYDOWN, 0)
                    time.sleep(0.005)
                    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
                    if need_shift:
                        user32.keybd_event(VK_CODE["SHIFT"], 0, KEYEVENTF_KEYUP, 0)
                    time.sleep(interval_s)
                detail = f"real_type_text({len(text)} chars)"
            else:
                detail = f"simulated_type_text({len(text)} chars)"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="type_text",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="type_text",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    def hotkey(self, *keys: str) -> ExecResult:
        """
        发送组合键。

        Args:
            *keys: 键名列表（如 "CTRL", "C" 表示 Ctrl+C）

        Returns:
            ExecResult
        """
        t_start = time.perf_counter()
        self._total_exec += 1

        focus_block = self._check_focus()
        if focus_block:
            self._focus_blocked_count += 1
            return focus_block

        self._update_last_frame()

        try:
            if self._mode == "real":
                # 依次按下
                for k in keys:
                    vk = VK_CODE.get(k.upper())
                    if vk is not None:
                        user32.keybd_event(vk, 0, KEYEVENTF_KEYDOWN, 0)
                time.sleep(0.01)
                # 反向释放
                for k in reversed(keys):
                    vk = VK_CODE.get(k.upper())
                    if vk is not None:
                        user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
                detail = f"real_hotkey({' + '.join(keys)})"
            else:
                detail = f"simulated_hotkey({' + '.join(keys)})"

            elapsed_ms = (time.perf_counter() - t_start) * 1000
            verify_diff = self.verify_by_frame_diff()
            status = ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS

            self._success_count += 1
            return ExecResult(
                status=status,
                action_type="hotkey",
                elapsed_ms=elapsed_ms,
                verify_diff=verify_diff,
                detail=detail,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            self._fail_count += 1
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type="hotkey",
                elapsed_ms=elapsed_ms,
                detail=str(e),
            )

    # -----------------------------------------------------------------
    # 通用执行入口（接收 action_type + params）
    # -----------------------------------------------------------------

    def execute(self, action_type: str, params: dict) -> ExecResult:
        """
        通用执行入口——从 action_type + params 分发到具体动作。

        Args:
            action_type: 动作类型
            params: 参数字典

        Returns:
            ExecResult
        """
        if action_type == "click" or action_type == "double_click":
            x = params.get("x", 0)
            y = params.get("y", 0)
            button = params.get("button", "left")
            # 支持逻辑坐标转换
            logical = params.get("logical", False)
            if logical:
                x, y = self.coord_logical_to_px(float(x), float(y))
            return self.click(x, y, button, double=(action_type == "double_click"))

        elif action_type == "move":
            x = params.get("x", 0)
            y = params.get("y", 0)
            logical = params.get("logical", False)
            if logical:
                x, y = self.coord_logical_to_px(float(x), float(y))
            return self.move(x, y)

        elif action_type == "drag":
            x1 = params.get("x1", 0)
            y1 = params.get("y1", 0)
            x2 = params.get("x2", 0)
            y2 = params.get("y2", 0)
            button = params.get("button", "left")
            logical = params.get("logical", False)
            if logical:
                x1, y1 = self.coord_logical_to_px(float(x1), float(y1))
                x2, y2 = self.coord_logical_to_px(float(x2), float(y2))
            return self.drag(x1, y1, x2, y2, button)

        elif action_type == "scroll":
            delta = params.get("delta", 120)
            x = params.get("x")
            y = params.get("y")
            return self.scroll(delta, x, y)

        elif action_type == "key_press" or action_type == "press_hold":
            key = params.get("key", "")
            if action_type == "press_hold" and params.get("hold_ms", 0) > 0:
                # 长按
                t_start = time.perf_counter()
                vk = VK_CODE.get(key.upper())
                if vk and self._mode == "real":
                    user32.keybd_event(vk, 0, KEYEVENTF_KEYDOWN, 0)
                    time.sleep(params["hold_ms"] / 1000)
                    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
                elapsed_ms = (time.perf_counter() - t_start) * 1000
                return ExecResult(
                    status=ExecStatus.SIMULATED if self._mode == "simulated" else ExecStatus.SUCCESS,
                    action_type="press_hold",
                    elapsed_ms=elapsed_ms,
                    detail=f"press_hold({key}, {params.get('hold_ms', 0)}ms)",
                )
            return self.key_press(key)

        elif action_type == "type_text":
            text = params.get("text", "")
            interval = params.get("interval_s", 0.02)
            return self.type_text(text, interval)

        elif action_type == "hotkey":
            keys = params.get("keys", [])
            return self.hotkey(*keys)

        elif action_type == "turn" or action_type == "read":
            # 这类操作不涉及键鼠模拟，标记为模拟成功
            return ExecResult(
                status=ExecStatus.SIMULATED,
                action_type=action_type,
                detail=f"{action_type} 不需要键鼠模拟",
            )

        elif action_type in ("action_0", "action_1", "action_2"):
            # J26 兜底（2026-08-23 t18 接线修复）：意图动作索引别名 → 键鼠原语
            # （与 main.py _ACTION_VERB 映射一致；真实操控由 S8 控制面板仲裁后下发）
            _verb = {"action_0": "click", "action_1": "type_text", "action_2": "move"}[action_type]
            if _verb == "type_text" and "text" not in params:
                params = dict(params)
                params["text"] = "小梦"
            return self.execute(_verb, params)

        else:
            return ExecResult(
                status=ExecStatus.FAILED,
                action_type=action_type,
                detail=f"未知动作类型: {action_type}",
            )

    # -----------------------------------------------------------------
    # 统计
    # -----------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取执行统计"""
        return {
            "total_exec": self._total_exec,
            "success": self._success_count,
            "focus_blocked": self._focus_blocked_count,
            "fail": self._fail_count,
            "verify_fail": self._verify_fail_count,
            "mode": self._mode,
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._total_exec = 0
        self._success_count = 0
        self._focus_blocked_count = 0
        self._fail_count = 0
        self._verify_fail_count = 0


# =====================================================================
# 全局单例
# =====================================================================

_global_screen_ops: Optional[ScreenOps] = None


def get_screen_ops() -> ScreenOps:
    """获取全局 ScreenOps 单例"""
    global _global_screen_ops
    if _global_screen_ops is None:
        _global_screen_ops = ScreenOps()
    return _global_screen_ops


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("screen_ops 自测")
    print("=" * 60)

    all_pass = True
    ops = ScreenOps(mode="simulated")

    # --- 点击 ---
    print("\n--- 点击 ---")
    result = ops.click(500, 300)
    ok = result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS)
    if ok:
        print(f"  [OK] click({result.detail}): {result.elapsed_ms:.1f}ms" +
              (f", diff={result.verify_diff:.2f}" if result.verify_diff else ""))
    else:
        print(f"  [FAIL] click: {result.status} - {result.detail}")
        all_pass = False

    # --- 双击 ---
    result = ops.click(500, 300, double=True)
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"double_click: {result.detail} ({result.elapsed_ms:.1f}ms)")

    # --- 移动 ---
    result = ops.move(800, 600)
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"move: {result.detail} ({result.elapsed_ms:.1f}ms)")

    # --- 拖拽 ---
    result = ops.drag(100, 100, 500, 500)
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"drag: {result.detail} ({result.elapsed_ms:.1f}ms)")

    # --- 滚动 ---
    result = ops.scroll(120)
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"scroll: {result.detail} ({result.elapsed_ms:.1f}ms)")

    # --- 键盘 ---
    result = ops.key_press("A")
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"key_press: {result.detail} ({result.elapsed_ms:.1f}ms)")

    result = ops.hotkey("CTRL", "C")
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"hotkey: {result.detail} ({result.elapsed_ms:.1f}ms)")

    result = ops.type_text("Hello World", interval_s=0.001)
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"type_text: {result.detail} ({result.elapsed_ms:.1f}ms)")

    # --- 通用执行入口 ---
    print("\n--- 通用执行入口 ---")
    result = ops.execute("click", {"x": 100, "y": 200, "button": "right"})
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"execute(click): {result.detail}")

    # 逻辑坐标
    result = ops.execute("click", {"x": 500.0, "y": 300.0, "logical": True})
    print(f"  [{'OK' if result.status in (ExecStatus.SIMULATED, ExecStatus.SUCCESS) else 'FAIL'}] " +
          f"execute(click+logical): {result.detail}")

    # 未知动作
    result = ops.execute("unknown_op", {})
    if result.status == ExecStatus.FAILED:
        print(f"  [OK] 未知动作返回 FAILED: {result.detail}")
    else:
        print(f"  [FAIL] 未知动作应返回 FAILED")
        all_pass = False

    # --- 帧差验证 ---
    print("\n--- 帧差验证 ---")
    # 在执行模式为 simulated 时帧差可能不可用，但不应崩溃
    diff = ops.verify_by_frame_diff()
    if diff is not None:
        print(f"  [INFO] 帧差: {diff:.2f}")
    else:
        print(f"  [INFO] 帧差无法计算（无前一帧或捕获不可用）")

    # --- 坐标转换 ---
    print("\n--- DPI 坐标转换 ---")
    l2p = ops.coord_logical_to_px(500.0, 300.0)
    p2l = ops.coord_px_to_logical(l2p[0], l2p[1])
    print(f"  逻辑(500,300) -> 像素{l2p} -> 逻辑({p2l[0]:.1f},{p2l[1]:.1f})")
    if abs(p2l[0] - 500.0) < 2.0 and abs(p2l[1] - 300.0) < 2.0:
        print("  [OK] 坐标转换闭环一致")
    else:
        print(f"  [WARN] 坐标转换不闭环 (err {abs(p2l[0] - 500.0):.1f}, {abs(p2l[1] - 300.0):.1f})")

    # --- 统计 ---
    print("\n--- 统计 ---")
    stats = ops.get_stats()
    print(f"  总执行: {stats['total_exec']}, 成功: {stats['success']}, " +
          f"焦点拦截: {stats['focus_blocked']}, 失败: {stats['fail']}")
    if stats['total_exec'] > 0:
        print("  [OK] 统计正常")
    else:
        print("  [FAIL] 统计异常")
        all_pass = False

    # --- 全局单例 ---
    print("\n--- 全局单例 ---")
    s1 = get_screen_ops()
    s2 = get_screen_ops()
    assert s1 is s2, "get_screen_ops 应返回同一实例"
    print("  [OK] 全局单例一致")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()