"""
2D 教学沙盒：可控移动物体 + 视觉反馈

目标：
- 只渲染像素，不暴露对象坐标/状态
- 虚拟键盘控制移动
- 动作产生可见的屏幕变化
- 为多模态学习提供因果闭环
"""

import pygame
import numpy as np
import time
from dataclasses import dataclass
from typing import Optional, Tuple
from enum import Enum


class ObjectType(Enum):
    """对象类型（内部使用，不暴露给智能体）"""
    PLAYER = "player"
    TARGET = "target"
    OBSTACLE = "obstacle"


@dataclass
class GameObject:
    """游戏对象（内部状态，不暴露）"""
    x: float
    y: float
    width: int
    height: int
    color: Tuple[int, int, int]
    obj_type: ObjectType
    velocity_x: float = 0.0
    velocity_y: float = 0.0


class TeachingSandbox2D:
    """
    2D 教学沙盒
    
    特性：
    - 只通过 get_frame() 输出 BGRA 像素
    - 通过 virtual_key_action() 接收虚拟键盘
    - 不暴露对象坐标、速度、类型
    - 支持三个阶段：静态图形、可控移动、碰撞交互
    """
    
    def __init__(self, width: int = 640, height: int = 480, mode: str = "movable"):
        """
        Args:
            width: 窗口宽度
            height: 窗口高度
            mode: 教学模式
                - "static": 静态图形（观察稳定性）
                - "movable": 可控移动（学习动作→变化）
                - "collision": 碰撞交互（学习因果与目标）
        """
        self.width = width
        self.height = height
        self.mode = mode
        
        # 初始化 pygame（无窗口，离屏渲染）
        pygame.init()
        self.surface = pygame.Surface((width, height))
        self.clock = pygame.time.Clock()
        
        # 内部对象（不暴露）
        self._objects = []
        self._player = None
        self._target = None
        self._score = 0
        self._frame_count = 0
        
        # 初始化场景
        self._init_scene()
        
        print(f"[Sandbox] 2D teaching sandbox initialized: {width}x{height}, mode={mode}")
    
    def _init_scene(self):
        """初始化场景对象"""
        if self.mode == "static":
            # 静态图形：三个不同颜色的矩形
            self._objects = [
                GameObject(100, 100, 80, 80, (255, 100, 100), ObjectType.OBSTACLE),
                GameObject(300, 200, 60, 60, (100, 255, 100), ObjectType.TARGET),
                GameObject(500, 150, 100, 50, (100, 100, 255), ObjectType.OBSTACLE),
            ]
        
        elif self.mode == "movable":
            # 可控移动：一个玩家方块 + 静态目标
            self._player = GameObject(50, 200, 40, 40, (255, 200, 50), ObjectType.PLAYER)
            self._target = GameObject(550, 200, 50, 50, (50, 200, 255), ObjectType.TARGET)
            self._objects = [self._player, self._target]
        
        elif self.mode == "collision":
            # 碰撞交互：玩家 + 目标 + 障碍物
            self._player = GameObject(50, 200, 40, 40, (255, 200, 50), ObjectType.PLAYER)
            self._target = GameObject(550, 200, 50, 50, (50, 255, 50), ObjectType.TARGET)
            obstacle = GameObject(300, 180, 30, 80, (255, 50, 50), ObjectType.OBSTACLE)
            self._objects = [self._player, self._target, obstacle]
    
    def virtual_key_action(self, key_name: str) -> bool:
        """
        接收虚拟键盘动作
        
        Args:
            key_name: 键名（"UP", "DOWN", "LEFT", "RIGHT", "SPACE"）
        
        Returns:
            动作是否有效
        """
        if self.mode == "static":
            return False  # 静态模式不响应动作
        
        if self._player is None:
            return False
        
        speed = 5.0
        
        if key_name == "UP":
            self._player.velocity_y = -speed
        elif key_name == "DOWN":
            self._player.velocity_y = speed
        elif key_name == "LEFT":
            self._player.velocity_x = -speed
        elif key_name == "RIGHT":
            self._player.velocity_x = speed
        elif key_name == "SPACE":
            # 停止
            self._player.velocity_x = 0
            self._player.velocity_y = 0
        else:
            return False
        
        return True
    
    def step(self, dt: float = 0.016) -> dict:
        """
        更新场景状态
        
        Args:
            dt: 时间步长（秒）
        
        Returns:
            内部状态（仅用于调试/测试，不暴露给智能体）
        """
        self._frame_count += 1
        
        # 更新玩家位置
        if self._player:
            self._player.x += self._player.velocity_x
            self._player.y += self._player.velocity_y
            
            # 边界限制
            self._player.x = max(0, min(self.width - self._player.width, self._player.x))
            self._player.y = max(0, min(self.height - self._player.height, self._player.y))
            
            # 衰减速度（摩擦）
            self._player.velocity_x *= 0.9
            self._player.velocity_y *= 0.9
            
            # 检测碰撞
            if self.mode == "collision" and self._target:
                if self._check_collision(self._player, self._target):
                    self._score += 1
                    # 重置目标位置
                    self._target.x = np.random.randint(100, self.width - 100)
                    self._target.y = np.random.randint(100, self.height - 100)
        
        return {
            "frame": self._frame_count,
            "score": self._score,
            "player_pos": (self._player.x, self._player.y) if self._player else None,
        }
    
    def _check_collision(self, obj1: GameObject, obj2: GameObject) -> bool:
        """检测矩形碰撞（内部使用）"""
        return (obj1.x < obj2.x + obj2.width and
                obj1.x + obj1.width > obj2.x and
                obj1.y < obj2.y + obj2.height and
                obj1.y + obj1.height > obj2.y)
    
    def get_frame(self) -> np.ndarray:
        """
        获取当前帧（BGRA 格式，唯一暴露接口）
        
        Returns:
            shape (height, width, 4), dtype uint8, BGRA 顺序
        """
        # 清空背景
        self.surface.fill((30, 30, 40))  # 深灰色背景
        
        # 渲染所有对象
        for obj in self._objects:
            pygame.draw.rect(
                self.surface,
                obj.color,
                (int(obj.x), int(obj.y), obj.width, obj.height)
            )
        
        # 渲染分数（仅 collision 模式）
        if self.mode == "collision" and self._score > 0:
            # 简单视觉反馈：屏幕顶部亮条
            bar_width = min(self._score * 50, self.width - 20)
            pygame.draw.rect(self.surface, (100, 255, 100), (10, 10, bar_width, 20))
        
        # 转换为 numpy 数组（RGB）
        frame_rgb = pygame.surfarray.array3d(self.surface)  # (width, height, 3)
        frame_rgb = np.transpose(frame_rgb, (1, 0, 2))  # (height, width, 3)
        
        # 添加 alpha 通道 -> BGRA
        h, w, _ = frame_rgb.shape
        frame_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        frame_bgra[:, :, 2] = frame_rgb[:, :, 0]  # R -> B
        frame_bgra[:, :, 1] = frame_rgb[:, :, 1]  # G -> G
        frame_bgra[:, :, 0] = frame_rgb[:, :, 2]  # B -> R
        frame_bgra[:, :, 3] = 255  # Alpha
        
        return frame_bgra
    
    def reset(self):
        """重置场景"""
        self._score = 0
        self._frame_count = 0
        self._init_scene()
    
    def close(self):
        """关闭沙盒"""
        pygame.quit()


def test_sandbox():
    """测试沙盒"""
    sandbox = TeachingSandbox2D(mode="movable")
    
    print("\n=== 测试可控移动模式 ===")
    
    # 初始帧
    frame0 = sandbox.get_frame()
    print(f"初始帧: {frame0.shape}, dtype={frame0.dtype}")
    
    # 向右移动
    sandbox.virtual_key_action("RIGHT")
    for _ in range(10):
        state = sandbox.step()
        frame = sandbox.get_frame()
    
    frame1 = sandbox.get_frame()
    diff = np.abs(frame1.astype(int) - frame0.astype(int)).sum()
    print(f"向右移动 10 步后，像素差异: {diff:,}")
    
    # 向上移动
    sandbox.virtual_key_action("UP")
    for _ in range(10):
        sandbox.step()
    
    frame2 = sandbox.get_frame()
    diff2 = np.abs(frame2.astype(int) - frame1.astype(int)).sum()
    print(f"向上移动 10 步后，像素差异: {diff2:,}")
    
    # 停止
    sandbox.virtual_key_action("SPACE")
    for _ in range(5):
        sandbox.step()
    
    frame3 = sandbox.get_frame()
    diff3 = np.abs(frame3.astype(int) - frame2.astype(int)).sum()
    print(f"停止 5 步后，像素差异: {diff3:,}")
    
    sandbox.close()
    
    assert diff > 100000, "动作应产生明显像素变化"
    assert diff3 < 50000, "停止后变化应很小"
    
    print("\n✅ 沙盒测试通过")


if __name__ == "__main__":
    test_sandbox()
