"""
2048游戏环境测试

全面测试2048游戏的所有核心功能。
确保游戏逻辑正确、可靠。
"""

import pytest
import numpy as np
from game_2048 import Game2048, Game2048Env


class TestGame2048Basic:
    """基本功能测试"""
    
    def test_initialization(self):
        """测试初始化"""
        game = Game2048()
        
        # 检查棋盘大小
        assert game.board.shape == (4, 4)
        
        # 检查初始分数
        assert game.score == 0
        
        # 检查初始状态
        assert not game.game_over
        assert not game.won
        
        # 检查初始瓦片数量（应该有2个）
        assert np.sum(game.board > 0) == 2
        
        # 检查初始瓦片值（只能是2或4）
        non_zero = game.board[game.board > 0]
        assert all(v in [2, 4] for v in non_zero)
    
    def test_reset(self):
        """测试重置功能"""
        game = Game2048()
        
        # 玩几步
        game.step(0)
        game.step(1)
        
        # 重置
        board = game.reset()
        
        # 检查状态
        assert game.score == 0
        assert not game.game_over
        assert not game.won
        assert np.sum(game.board > 0) == 2
        assert np.array_equal(board, game.board)


class TestGame2048Movement:
    """移动测试"""
    
    def test_move_up_simple(self):
        """测试向上移动（简单情况）"""
        game = Game2048()
        
        # 设置特定棋盘
        game.board = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
        ])
        
        # 向上移动
        old_score = game.score
        moved = game._move(0)
        
        # 检查移动成功
        assert moved
        
        # 检查第一列合并成4
        assert game.board[0, 0] == 4
        assert game.board[1, 0] == 0
        assert game.board[2, 0] == 0
        assert game.board[3, 0] == 0
        
        # 检查得分增加
        assert game.score == old_score + 4
    
    def test_move_right_simple(self):
        """测试向右移动"""
        game = Game2048()
        
        # 设置特定棋盘
        game.board = np.array([
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        # 向右移动
        old_score = game.score
        moved = game._move(1)
        
        # 检查移动成功
        assert moved
        
        # 检查第一行向右合并
        assert game.board[0, 3] == 4
        assert game.board[0, 0] == 0
        assert game.board[0, 1] == 0
        assert game.board[0, 2] == 0
        
        # 检查得分
        assert game.score == old_score + 4
    
    def test_move_down_simple(self):
        """测试向下移动"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        moved = game._move(2)
        assert moved
        assert game.board[3, 0] == 4
        assert game.board[0, 0] == 0
    
    def test_move_left_simple(self):
        """测试向左移动"""
        game = Game2048()
        
        game.board = np.array([
            [0, 0, 2, 2],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        moved = game._move(3)
        assert moved
        assert game.board[0, 0] == 4
        assert game.board[0, 3] == 0
    
    def test_no_move_possible(self):
        """测试无法移动的情况"""
        game = Game2048()
        
        # 设置一个已经靠左的棋盘
        game.board = np.array([
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        # 尝试向左移动
        moved = game._move(3)
        
        # 应该无法移动
        assert not moved


class TestGame2048Merging:
    """合并逻辑测试"""
    
    def test_single_merge(self):
        """测试单次合并"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        old_score = game.score
        game._move(3)  # 向左
        
        assert game.board[0, 0] == 4
        assert game.score == old_score + 4
    
    def test_multiple_merges(self):
        """测试多次合并"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 4, 4],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        old_score = game.score
        game._move(3)  # 向左
        
        # 应该合并成 [4, 8, 0, 0]
        assert game.board[0, 0] == 4
        assert game.board[0, 1] == 8
        assert game.board[0, 2] == 0
        assert game.board[0, 3] == 0
        
        # 得分增加 4 + 8 = 12
        assert game.score == old_score + 12
    
    def test_no_triple_merge(self):
        """测试不会三连合并"""
        game = Game2048()
        
        # 三个2不应该合并成8
        game.board = np.array([
            [2, 2, 2, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        game._move(3)  # 向左
        
        # 应该是 [4, 2, 0, 0]，而不是 [8, 0, 0, 0]
        assert game.board[0, 0] == 4
        assert game.board[0, 1] == 2
        assert game.board[0, 2] == 0
    
    def test_merge_with_gap(self):
        """测试有间隔的合并"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 2, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        game._move(3)  # 向左
        
        # 应该合并
        assert game.board[0, 0] == 4
        assert game.board[0, 1] == 0


class TestGame2048Scoring:
    """得分测试"""
    
    def test_score_accumulation(self):
        """测试得分累积"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 0, 0],
            [4, 4, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        initial_score = game.score
        game._move(3)  # 向左
        
        # 得分应该增加 4 + 8 = 12
        assert game.score == initial_score + 12
    
    def test_no_score_on_invalid_move(self):
        """测试无效移动不得分"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        old_score = game.score
        game._move(3)  # 向左（无效）
        
        # 得分不应该变化
        assert game.score == old_score


class TestGame2048GameState:
    """游戏状态测试"""
    
    def test_win_condition(self):
        """测试胜利条件"""
        game = Game2048()
        
        # 设置接近胜利的棋盘
        game.board = np.array([
            [1024, 1024, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        # 合并成2048
        game.step(3)  # 向左
        
        # 检查胜利
        assert game.won
        assert game.game_over
        assert np.max(game.board) == 2048
    
    def test_game_over_no_moves(self):
        """测试无可用移动的游戏结束"""
        game = Game2048()
        
        # 设置一个无法移动的棋盘
        game.board = np.array([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ])
        
        game._check_game_state()
        
        # 应该游戏结束
        assert game.game_over
        assert not game.won
    
    def test_not_game_over_with_empty_cells(self):
        """测试有空格时不会结束"""
        game = Game2048()
        
        game.board = np.array([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 0],
            [4, 2, 4, 2],
        ])
        
        game._check_game_state()
        
        # 不应该游戏结束
        assert not game.game_over


class TestGame2048Actions:
    """动作相关测试"""
    
    def test_get_available_actions_empty_board(self):
        """测试空棋盘的可用动作"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        actions = game.get_available_actions()
        
        # 左上角的瓦片可以向右和向下移动，但不能向上和向左
        assert len(actions) == 2
        assert 0 not in actions  # 不能向上（已经在顶部）
        assert 3 not in actions  # 不能向左（已经在左边）
        assert 1 in actions  # 可以向右
        assert 2 in actions  # 可以向下
    
    def test_get_available_actions_full_board(self):
        """测试满棋盘的可用动作"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 4, 4],
            [4, 4, 2, 2],
            [2, 2, 4, 4],
            [4, 4, 2, 2],
        ])
        
        actions = game.get_available_actions()
        
        # 应该有可用动作（可以合并）
        assert len(actions) > 0
    
    def test_no_available_actions(self):
        """测试无可用动作"""
        game = Game2048()
        
        game.board = np.array([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ])
        game.game_over = True
        
        actions = game.get_available_actions()
        
        # 游戏结束时无可用动作
        assert len(actions) == 0


class TestGame2048Step:
    """Step接口测试"""
    
    def test_step_valid_move(self):
        """测试有效移动"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        obs, reward, done, info = game.step(3)  # 向左
        
        # 检查返回值
        assert obs.shape == (4, 4)
        assert reward == 4  # 合并得到4分
        assert not done  # 游戏未结束
        assert info["moved"] == True
        assert info["max_tile"] >= 4
    
    def test_step_invalid_move(self):
        """测试无效移动"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        obs, reward, done, info = game.step(3)  # 向左（无效）
        
        # 无效移动应该有惩罚
        assert reward == -1
        assert info["moved"] == False
    
    def test_step_adds_tile(self):
        """测试移动后添加新瓦片"""
        game = Game2048()
        
        game.board = np.array([
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        
        old_tile_count = np.sum(game.board > 0)
        game.step(3)  # 向左
        new_tile_count = np.sum(game.board > 0)
        
        # 应该增加一个瓦片（2个合并成1个，然后添加1个）
        assert new_tile_count == old_tile_count


class TestGame2048Env:
    """环境包装测试"""
    
    def test_env_initialization(self):
        """测试环境初始化"""
        env = Game2048Env()
        
        assert env.action_space.n == 4
        assert env.observation_space.shape == (4, 4)
    
    def test_env_reset(self):
        """测试环境重置"""
        env = Game2048Env()
        
        obs = env.reset()
        
        assert obs.shape == (4, 4)
        assert np.sum(obs > 0) == 2
    
    def test_env_step(self):
        """测试环境step"""
        env = Game2048Env()
        env.reset()
        
        obs, reward, done, info = env.step(0)
        
        assert obs.shape == (4, 4)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(info, dict)
    
    def test_env_render(self):
        """测试环境渲染"""
        env = Game2048Env()
        env.reset()
        
        render_str = env.render()
        
        assert isinstance(render_str, str)
        assert "Score:" in render_str
    
    def test_env_action_names(self):
        """测试动作名称"""
        env = Game2048Env()
        
        names = env.action_names()
        
        assert len(names) == 4
        assert names == ["UP", "RIGHT", "DOWN", "LEFT"]


class TestGame2048EdgeCases:
    """边界情况测试"""
    
    def test_full_column_merge(self):
        """测试满列合并"""
        game = Game2048()
        
        game.board = np.array([
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [4, 0, 0, 0],
            [4, 0, 0, 0],
        ])
        
        game._move(0)  # 向上
        
        # 应该合并成 [4, 8, 0, 0]
        assert game.board[0, 0] == 4
        assert game.board[1, 0] == 8
        assert game.board[2, 0] == 0
        assert game.board[3, 0] == 0
    
    def test_render_output(self):
        """测试渲染输出"""
        game = Game2048()
        
        render_str = game.render()
        
        assert "Score:" in render_str
        assert "Max Tile:" in render_str
        assert "|" in render_str
    
    def test_render_game_over(self):
        """测试游戏结束时的渲染"""
        game = Game2048()
        game.game_over = True
        game.won = False
        
        render_str = game.render()
        
        assert "GAME OVER" in render_str
    
    def test_render_won(self):
        """测试胜利时的渲染"""
        game = Game2048()
        game.game_over = True
        game.won = True
        
        render_str = game.render()
        
        assert "YOU WON!" in render_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
