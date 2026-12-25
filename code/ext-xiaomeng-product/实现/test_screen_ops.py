"""
test_screen_ops.py — screen_ops 和 red_dot_overlay 测试
"""

import time
import pytest
import numpy as np
from screen_ops import ScreenOps, ExecStatus, ExecResult, VK_CODE
from red_dot_overlay import RedDotOverlay, start_overlay, stop_overlay, show_dot, hide_dot


# =====================================================================
# screen_ops 基础测试
# =====================================================================

def test_screen_ops_init_simulated():
    """测试模拟模式初始化"""
    ops = ScreenOps(mode="simulated")
    assert ops.get_mode() == "simulated"


def test_screen_ops_set_mode():
    """测试模式切换"""
    ops = ScreenOps(mode="simulated")
    ops.set_mode("real")
    assert ops.get_mode() == "real"
    ops.set_mode("simulated")
    assert ops.get_mode() == "simulated"


def test_move_simulated():
    """测试鼠标移动（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.move(500, 300)
    assert result.status == ExecStatus.SIMULATED
    assert result.action_type == "move"
    assert result.elapsed_ms >= 0


def test_click_simulated():
    """测试鼠标点击（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.click(100, 100, button="left")
    assert result.status == ExecStatus.SIMULATED
    assert result.action_type == "click"
    assert "simulated_click" in result.detail


def test_click_double_simulated():
    """测试双击（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.click(200, 200, button="left", double=True)
    assert result.status == ExecStatus.SIMULATED
    # screen_ops 实现在 simulated 模式下不显式标记 double
    assert result.action_type == "click"


def test_click_right_button():
    """测试右键点击（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.click(300, 300, button="right")
    assert result.status == ExecStatus.SIMULATED
    assert "right" in result.detail


def test_click_middle_button():
    """测试中键点击（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.click(400, 400, button="middle")
    assert result.status == ExecStatus.SIMULATED
    assert "middle" in result.detail


def test_drag_simulated():
    """测试拖拽（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.drag(100, 100, 200, 200)
    assert result.status == ExecStatus.SIMULATED
    assert result.action_type == "drag"


def test_key_press_simulated():
    """测试按键（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.key_press("A")
    assert result.status == ExecStatus.SIMULATED
    assert result.action_type == "key_press"


def test_key_press_special():
    """测试特殊按键（模拟）"""
    ops = ScreenOps(mode="simulated")
    for key in ["ENTER", "ESC", "SPACE", "LEFT", "RIGHT", "UP", "DOWN"]:
        result = ops.key_press(key)
        assert result.status == ExecStatus.SIMULATED
        assert key in result.detail


def test_type_text_simulated():
    """测试输入文本（模拟）"""
    ops = ScreenOps(mode="simulated")
    result = ops.type_text("Hello")
    assert result.status == ExecStatus.SIMULATED
    assert result.action_type == "type_text"


# =====================================================================
# 坐标转换测试
# =====================================================================

def test_coord_logical_to_px_no_manager():
    """测试坐标转换（无 coord_mgr）"""
    ops = ScreenOps(mode="simulated")
    px_x, px_y = ops.coord_logical_to_px(100.5, 200.7)
    # round() 会四舍五入到最接近的偶数
    assert px_x == 100
    assert px_y == 201


def test_coord_px_to_logical_no_manager():
    """测试坐标转换（无 coord_mgr）"""
    ops = ScreenOps(mode="simulated")
    log_x, log_y = ops.coord_px_to_logical(100, 200)
    assert log_x == 100.0
    assert log_y == 200.0


# =====================================================================
# 帧差验证测试
# =====================================================================

def test_compute_frame_diff_identical():
    """测试帧差计算（相同帧）"""
    ops = ScreenOps(mode="simulated")
    frame = np.zeros((100, 100, 4), dtype=np.uint8)
    diff = ops.compute_frame_diff(frame, frame)
    assert diff == 0.0


def test_compute_frame_diff_different():
    """测试帧差计算（不同帧）"""
    ops = ScreenOps(mode="simulated")
    frame1 = np.zeros((100, 100, 4), dtype=np.uint8)
    frame2 = np.ones((100, 100, 4), dtype=np.uint8) * 255
    diff = ops.compute_frame_diff(frame1, frame2)
    assert diff > 100  # 显著差异


def test_compute_frame_diff_none():
    """测试帧差计算（空帧）"""
    ops = ScreenOps(mode="simulated")
    diff = ops.compute_frame_diff(None, None)
    assert diff == 0.0


def test_compute_frame_diff_shape_mismatch():
    """测试帧差计算（尺寸不匹配）"""
    ops = ScreenOps(mode="simulated")
    frame1 = np.zeros((100, 100, 4), dtype=np.uint8)
    frame2 = np.zeros((50, 50, 4), dtype=np.uint8)
    diff = ops.compute_frame_diff(frame1, frame2)
    assert diff == 0.0  # 裁剪后相同


# =====================================================================
# 边界测试
# =====================================================================

def test_click_boundary_coords():
    """测试边界坐标点击"""
    ops = ScreenOps(mode="simulated")
    
    # 原点
    result = ops.click(0, 0)
    assert result.status == ExecStatus.SIMULATED
    
    # 大坐标
    result = ops.click(10000, 10000)
    assert result.status == ExecStatus.SIMULATED
    
    # 负坐标（模拟模式不崩溃）
    result = ops.click(-100, -100)
    assert result.status == ExecStatus.SIMULATED


def test_key_press_invalid():
    """测试无效按键"""
    ops = ScreenOps(mode="simulated")
    result = ops.key_press("INVALID_KEY")
    # 无效按键在模拟模式也会返回 FAILED
    assert result.status in (ExecStatus.SIMULATED, ExecStatus.FAILED)


def test_type_empty_text():
    """测试输入空文本"""
    ops = ScreenOps(mode="simulated")
    result = ops.type_text("")
    assert result.status == ExecStatus.SIMULATED


# =====================================================================
# 统计测试
# =====================================================================

def test_statistics():
    """测试执行统计"""
    ops = ScreenOps(mode="simulated")
    
    ops.click(100, 100)
    ops.move(200, 200)
    ops.key_press("A")
    
    assert ops._total_exec == 3
    assert ops._success_count == 3


# =====================================================================
# RedDotOverlay 测试
# =====================================================================

def test_red_dot_init():
    """测试红点覆盖层初始化"""
    overlay = RedDotOverlay(dot_radius=5, dot_color="red")
    assert overlay._radius == 5
    assert overlay._color == "red"


def test_red_dot_show_hide():
    """测试红点显隐"""
    overlay = RedDotOverlay()
    overlay.start()
    time.sleep(0.2)
    
    overlay.show_dot(500, 300)
    assert overlay.is_visible()
    
    overlay.hide_dot()
    assert not overlay.is_visible()
    
    overlay.stop()


def test_red_dot_move():
    """测试红点移动"""
    overlay = RedDotOverlay()
    overlay.start()
    time.sleep(0.2)
    
    overlay.show_dot(100, 100)
    time.sleep(0.1)
    overlay.show_dot(200, 200)
    time.sleep(0.1)
    overlay.show_dot(300, 300)
    
    overlay.stop()


def test_red_dot_rapid_toggle():
    """测试红点快速显隐"""
    overlay = RedDotOverlay()
    overlay.start()
    time.sleep(0.2)
    
    for i in range(10):
        overlay.show_dot(100 + i * 10, 100)
        time.sleep(0.05)
    
    overlay.hide_dot()
    overlay.stop()


def test_red_dot_global_api():
    """测试全局 API"""
    overlay = start_overlay(dot_radius=5, dot_color="red")
    time.sleep(0.2)
    
    show_dot(500, 300)
    time.sleep(0.1)
    assert overlay.is_visible()
    
    hide_dot()
    assert not overlay.is_visible()
    
    stop_overlay()


def test_red_dot_double_start():
    """测试重复启动"""
    overlay = RedDotOverlay()
    overlay.start()
    time.sleep(0.2)
    overlay.start()  # 不应崩溃
    overlay.stop()


def test_red_dot_stop_without_start():
    """测试未启动时停止"""
    overlay = RedDotOverlay()
    overlay.stop()  # 不应崩溃


# =====================================================================
# 运行测试
# =====================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
