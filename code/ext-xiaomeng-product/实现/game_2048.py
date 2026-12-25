"""
2048游戏环境实现

这是DN-Growth 通用智能的第二个验证环境。
实现标准的2048游戏规则，作为真实的、复杂的测试环境。

特点：
- 完整的2048游戏规则
- 标准的gym-like接口
- 支持所有4个方向的移动
- 正确的合并和得分逻辑
- 完整的游戏状态检测
"""

import numpy as np
from typing import Tuple, List, Optional
import random


class Game2048:
    """
    2048游戏核心逻辑
    
    标准规则：
    - 4x4网格
    - 4个方向移动（上/下/左/右）
    - 相同数字合并
    - 每次移动后随机生成新瓦片（2或4）
    - 达到2048为胜利
    - 无法移动为失败
    """
    
    def __init__(self, size: int = 4):
        self.size = size
        self.board = np.zeros((size, size), dtype=int)
        self.score = 0
        self.game_over = False
        self.won = False
        
        # 初始化两个瓦片
        self._add_random_tile()
        self._add_random_tile()
    
    def reset(self) -> np.ndarray:
        """重置游戏"""
        self.board = np.zeros((self.size, self.size), dtype=int)
        self.score = 0
        self.game_over = False
        self.won = False
        
        # 初始化两个瓦片
        self._add_random_tile()
        self._add_random_tile()
        
        return self.board.copy()
    
    def step(self, action: int) -> Tuple[np.ndarray, int, bool, dict]:
        """
        执行动作
        
        参数：
        - action: 0=上, 1=右, 2=下, 3=左
        
        返回：
        - observation: 棋盘状态
        - reward: 得分增量
        - done: 游戏是否结束
        - info: 额外信息
        """
        if self.game_over:
            return self.board.copy(), 0, True, {"reason": "game_over"}
        
        # 记录移动前的状态
        old_board = self.board.copy()
        old_score = self.score
        
        # 执行移动
        moved = self._move(action)
        
        # 如果移动成功
        if moved:
            # 添加新瓦片
            self._add_random_tile()
            
            # 计算奖励（得分增量）
            reward = self.score - old_score
            
            # 检查游戏状态
            self._check_game_state()
            
            info = {
                "moved": True,
                "max_tile": int(np.max(self.board)),
                "empty_cells": int(np.sum(self.board == 0)),
            }
        else:
            # 移动无效
            reward = -1  # 惩罚无效移动
            info = {"moved": False}
        
        return self.board.copy(), reward, self.game_over, info
    
    def _move(self, action: int) -> bool:
        """
        执行移动并合并
        
        返回：是否成功移动
        """
        old_board = self.board.copy()
        
        if action == 0:  # 上
            self.board = self._move_up(self.board)
        elif action == 1:  # 右
            # 顺时针旋转90度 -> 向上移动 -> 逆时针旋转90度
            self.board = np.rot90(self._move_up(np.rot90(self.board, 1)), -1)
        elif action == 2:  # 下
            # 旋转180度 -> 向上移动 -> 旋转回来
            self.board = np.rot90(self._move_up(np.rot90(self.board, 2)), -2)
        elif action == 3:  # 左
            # 逆时针旋转90度 -> 向上移动 -> 顺时针旋转90度
            self.board = np.rot90(self._move_up(np.rot90(self.board, -1)), 1)
        
        # 检查是否有移动
        return not np.array_equal(old_board, self.board)
    
    def _move_up(self, board: np.ndarray) -> np.ndarray:
        """向上移动（核心算法）"""
        new_board = np.zeros_like(board)
        
        for col in range(self.size):
            # 提取该列的非零元素
            column = board[:, col]
            non_zero = column[column != 0]
            
            # 合并相同的相邻元素
            merged = []
            skip = False
            
            for i in range(len(non_zero)):
                if skip:
                    skip = False
                    continue
                
                if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                    # 合并
                    merged_value = non_zero[i] * 2
                    merged.append(merged_value)
                    self.score += merged_value
                    skip = True
                else:
                    merged.append(non_zero[i])
            
            # 填充到新棋盘
            for i, value in enumerate(merged):
                new_board[i, col] = value
        
        return new_board
    
    def _add_random_tile(self):
        """添加随机瓦片（2或4）"""
        # 找到空位置
        empty_cells = list(zip(*np.where(self.board == 0)))
        
        if empty_cells:
            # 随机选择一个空位置
            row, col = random.choice(empty_cells)
            
            # 90%概率生成2，10%概率生成4
            self.board[row, col] = 2 if random.random() < 0.9 else 4
    
    def _check_game_state(self):
        """检查游戏状态"""
        # 检查是否胜利
        if np.max(self.board) >= 2048:
            self.won = True
            self.game_over = True
            return
        
        # 检查是否还有空位
        if np.any(self.board == 0):
            return
        
        # 检查是否还能合并
        for action in range(4):
            test_board = self.board.copy()
            test_game = Game2048(self.size)
            test_game.board = test_board
            test_game.score = self.score
            
            if test_game._move(action):
                return  # 还能移动
        
        # 无法移动，游戏结束
        self.game_over = True
    
    def get_available_actions(self) -> List[int]:
        """获取可用动作"""
        if self.game_over:
            return []
        
        available = []
        for action in range(4):
            test_board = self.board.copy()
            test_game = Game2048(self.size)
            test_game.board = test_board
            
            if test_game._move(action):
                available.append(action)
        
        return available
    
    def render(self) -> str:
        """渲染棋盘（文本）"""
        lines = []
        lines.append(f"Score: {self.score}")
        lines.append(f"Max Tile: {int(np.max(self.board))}")
        lines.append("-" * 25)
        
        for row in self.board:
            line = "|"
            for cell in row:
                if cell == 0:
                    line += "    |"
                else:
                    line += f"{cell:4d}|"
            lines.append(line)
            lines.append("-" * 25)
        
        if self.game_over:
            if self.won:
                lines.append("YOU WON!")
            else:
                lines.append("GAME OVER")
        
        return "\n".join(lines)


class Game2048Env:
    """
    2048环境的Gym-like包装
    
    提供标准的强化学习接口
    """
    
    def __init__(self):
        self.game = Game2048()
        self.action_space_size = 4
        self.observation_space_shape = (4, 4)
    
    def reset(self) -> np.ndarray:
        """重置环境"""
        return self.game.reset()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """执行动作"""
        return self.game.step(action)
    
    def render(self) -> str:
        """渲染"""
        return self.game.render()
    
    def get_available_actions(self) -> List[int]:
        """获取可用动作"""
        return self.game.get_available_actions()
    
    @property
    def action_space(self):
        """动作空间"""
        class ActionSpace:
            def __init__(self, n):
                self.n = n
        return ActionSpace(self.action_space_size)
    
    @property
    def observation_space(self):
        """观察空间"""
        class ObservationSpace:
            def __init__(self, shape):
                self.shape = shape
        return ObservationSpace(self.observation_space_shape)
    
    def action_names(self) -> List[str]:
        """动作名称"""
        return ["UP", "RIGHT", "DOWN", "LEFT"]
