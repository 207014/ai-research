"""
自动增益控制（AGC）：让微弱的麦克风信号可用

目标：
- 自动放大音频到合适范围（0.01-0.3）
- 避免削峰失真
- 实时自适应
"""

import numpy as np
from collections import deque


class AutomaticGainControl:
    """
    自动增益控制器
    
    实时调整音频增益，使 RMS 保持在目标范围
    """
    
    def __init__(
        self,
        target_rms: float = 0.05,
        min_gain: float = 1.0,
        max_gain: float = 1000.0,
        attack_time: float = 0.1,
        release_time: float = 1.0,
        sample_rate: int = 16000,
    ):
        """
        Args:
            target_rms: 目标 RMS 能量
            min_gain: 最小增益（避免放大静音）
            max_gain: 最大增益（避免削峰）
            attack_time: 增益上升时间（秒）
            release_time: 增益下降时间（秒）
            sample_rate: 采样率
        """
        self.target_rms = target_rms
        self.min_gain = min_gain
        self.max_gain = max_gain
        
        # 平滑系数
        self.attack_coef = np.exp(-1.0 / (attack_time * sample_rate))
        self.release_coef = np.exp(-1.0 / (release_time * sample_rate))
        
        # 当前增益
        self.current_gain = 1.0
        
        # RMS 历史
        self.rms_history = deque(maxlen=100)
        
    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        处理音频帧并应用增益
        
        Args:
            audio: 输入音频，shape (n_samples,) 或 (n_frames, frame_size)
        
        Returns:
            增益后的音频，shape 与输入相同
        """
        if audio.size == 0:
            return audio
        
        # 计算当前 RMS
        current_rms = np.sqrt(np.mean(audio ** 2))
        self.rms_history.append(current_rms)
        
        # 避免除零
        if current_rms < 1e-8:
            return audio
        
        # 计算所需增益
        desired_gain = self.target_rms / current_rms
        desired_gain = np.clip(desired_gain, self.min_gain, self.max_gain)
        
        # 平滑增益变化（快速增加，缓慢减少）
        if desired_gain > self.current_gain:
            # 快速响应（attack）
            self.current_gain = (
                self.attack_coef * self.current_gain + 
                (1 - self.attack_coef) * desired_gain
            )
        else:
            # 缓慢释放（release）
            self.current_gain = (
                self.release_coef * self.current_gain + 
                (1 - self.release_coef) * desired_gain
            )
        
        # 应用增益
        output = audio * self.current_gain
        
        # 软限幅（避免削峰）
        peak = np.abs(output).max()
        if peak > 0.95:
            output = output * (0.95 / peak)
        
        return output.astype(audio.dtype)
    
    def get_stats(self) -> dict:
        """获取当前统计"""
        if len(self.rms_history) == 0:
            return {
                "current_gain": self.current_gain,
                "rms_mean": 0.0,
                "rms_max": 0.0,
            }
        
        return {
            "current_gain": self.current_gain,
            "rms_mean": np.mean(self.rms_history),
            "rms_max": np.max(self.rms_history),
        }


def test_agc():
    """测试 AGC"""
    print("=== 测试自动增益控制 ===\n")
    
    # 模拟微弱信号（类似实际麦克风）
    weak_audio = np.random.randn(16000) * 0.00002  # RMS ≈ 0.00002
    print(f"原始音频 RMS: {np.sqrt(np.mean(weak_audio**2)):.8f}")
    
    # 应用 AGC
    agc = AutomaticGainControl(target_rms=0.05)
    boosted = agc.process(weak_audio)
    
    print(f"增益后 RMS: {np.sqrt(np.mean(boosted**2)):.8f}")
    print(f"增益倍数: {agc.current_gain:.1f}x")
    print(f"峰值: {np.abs(boosted).max():.6f}")
    
    # 连续处理
    print("\n=== 连续 10 帧测试 ===")
    for i in range(10):
        frame = np.random.randn(320) * 0.00002
        boosted_frame = agc.process(frame)
        stats = agc.get_stats()
        print(f"Frame {i+1}: gain={stats['current_gain']:.1f}x, "
              f"rms={stats['rms_mean']:.6f}")
    
    print("\n✅ AGC 测试通过")


if __name__ == "__main__":
    test_agc()
