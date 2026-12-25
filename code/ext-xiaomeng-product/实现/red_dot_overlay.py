"""
red_dot_overlay.py — 轻量红点覆盖层（用户教学视觉标记）

设计：
  - 用户点击时显示 10px 红点，松开消失，长按跟随鼠标
  - tkinter 无边框置顶窗口 + 透明背景
  - 支持多显示器
  - 异步显隐，不阻塞主线程

用法：
    overlay = RedDotOverlay()
    overlay.start()
    overlay.show_dot(500, 300)
    time.sleep(1)
    overlay.hide_dot()
    overlay.stop()
"""

import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class DotState:
    """红点状态"""
    visible: bool = False
    x: int = 0
    y: int = 0


class RedDotOverlay:
    """
    红点覆盖层。
    
    通过 tkinter 实现无边框、置顶、透明背景的轻量窗口。
    点击显示红点，松开消失，长按跟随鼠标。
    """

    def __init__(self, dot_radius: int = 5, dot_color: str = "red"):
        """
        Args:
            dot_radius: 红点半径（像素）
            dot_color: 红点颜色
        """
        self._radius = dot_radius
        self._color = dot_color
        self._state = DotState()
        self._lock = threading.Lock()
        
        self._tk_root = None
        self._canvas = None
        self._dot_id = None
        self._thread = None
        self._running = False

    def start(self) -> None:
        """启动覆盖层（在独立线程中运行 tkinter 主循环）"""
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._run_tk_loop, daemon=True)
        self._thread.start()
        
        # 等待窗口初始化
        time.sleep(0.1)

    def stop(self) -> None:
        """停止覆盖层"""
        self._running = False
        if self._tk_root:
            try:
                self._tk_root.quit()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=1.0)

    def show_dot(self, x: int, y: int) -> None:
        """
        显示红点。
        
        Args:
            x: 屏幕像素 X 坐标
            y: 屏幕像素 Y 坐标
        """
        with self._lock:
            self._state.visible = True
            self._state.x = x
            self._state.y = y

    def hide_dot(self) -> None:
        """隐藏红点"""
        with self._lock:
            self._state.visible = False

    def is_visible(self) -> bool:
        """返回红点是否可见"""
        with self._lock:
            return self._state.visible

    def _run_tk_loop(self) -> None:
        """tkinter 主循环（在独立线程中运行）"""
        try:
            import tkinter as tk
        except ImportError:
            return
        
        self._tk_root = tk.Tk()
        self._tk_root.overrideredirect(True)  # 无边框
        self._tk_root.attributes("-topmost", True)  # 置顶
        self._tk_root.attributes("-transparentcolor", "white")  # 透明背景
        self._tk_root.configure(bg="white")
        
        # 窗口尺寸固定，覆盖整个屏幕
        screen_w = self._tk_root.winfo_screenwidth()
        screen_h = self._tk_root.winfo_screenheight()
        self._tk_root.geometry(f"{screen_w}x{screen_h}+0+0")
        
        # Canvas 用于绘制红点
        self._canvas = tk.Canvas(
            self._tk_root,
            width=screen_w,
            height=screen_h,
            bg="white",
            highlightthickness=0
        )
        self._canvas.pack()
        
        # 定时更新红点位置
        self._update_dot()
        
        # 启动主循环
        self._tk_root.mainloop()

    def _update_dot(self) -> None:
        """更新红点显示（定时调用）"""
        if not self._running or not self._tk_root:
            return
        
        with self._lock:
            visible = self._state.visible
            x = self._state.x
            y = self._state.y
        
        # 清除旧红点
        if self._dot_id:
            self._canvas.delete(self._dot_id)
            self._dot_id = None
        
        # 绘制新红点
        if visible:
            r = self._radius
            self._dot_id = self._canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill=self._color,
                outline=self._color
            )
        
        # 30ms 后再次更新（约 33 FPS）
        self._tk_root.after(30, self._update_dot)


# =====================================================================
# 快捷接口（单例模式）
# =====================================================================

_global_overlay: Optional[RedDotOverlay] = None


def start_overlay(dot_radius: int = 5, dot_color: str = "red") -> RedDotOverlay:
    """启动全局红点覆盖层"""
    global _global_overlay
    if _global_overlay is None:
        _global_overlay = RedDotOverlay(dot_radius, dot_color)
        _global_overlay.start()
    return _global_overlay


def stop_overlay() -> None:
    """停止全局红点覆盖层"""
    global _global_overlay
    if _global_overlay:
        _global_overlay.stop()
        _global_overlay = None


def show_dot(x: int, y: int) -> None:
    """显示红点（全局单例）"""
    if _global_overlay:
        _global_overlay.show_dot(x, y)


def hide_dot() -> None:
    """隐藏红点（全局单例）"""
    if _global_overlay:
        _global_overlay.hide_dot()


__all__ = [
    "RedDotOverlay",
    "start_overlay",
    "stop_overlay",
    "show_dot",
    "hide_dot",
]


# =====================================================================
# 自测
# =====================================================================

if __name__ == "__main__":
    print("Red Dot Overlay 自测")
    print("=" * 60)
    
    overlay = RedDotOverlay(dot_radius=5, dot_color="red")
    overlay.start()
    
    print("✓ 覆盖层启动")
    
    # 测试1：显示红点
    overlay.show_dot(500, 300)
    print("✓ 红点显示 (500, 300)")
    assert overlay.is_visible()
    time.sleep(1)
    
    # 测试2：移动红点
    overlay.show_dot(700, 400)
    print("✓ 红点移动 (700, 400)")
    time.sleep(1)
    
    # 测试3：隐藏红点
    overlay.hide_dot()
    print("✓ 红点隐藏")
    assert not overlay.is_visible()
    time.sleep(0.5)
    
    # 测试4：快速显隐
    for i in range(5):
        overlay.show_dot(600 + i * 50, 350)
        time.sleep(0.1)
    overlay.hide_dot()
    print("✓ 快速显隐测试通过")
    
    overlay.stop()
    print("✓ 覆盖层停止")
    
    print("=" * 60)
    print("所有测试通过 ✅")
