"""
测试真实麦克风 + AGC

请在运行后说话！
"""

import numpy as np
from audio_io import AudioCapture
from audio_auto_gain import AutomaticGainControl
import time


def test_real_microphone_with_agc():
    print("=== 测试真实麦克风 + 自动增益 ===")
    print("请在 5 秒内说话...\n")
    
    # 启动捕获
    capture = AudioCapture()
    capture.start()
    
    # 初始化 AGC
    agc = AutomaticGainControl(
        target_rms=0.05,
        min_gain=1.0,
        max_gain=5000.0,  # 允许更高增益
        attack_time=0.05,
        release_time=0.5,
    )
    
    # 采集 5 秒
    time.sleep(0.5)  # 等待启动
    
    all_raw = []
    all_boosted = []
    
    for i in range(250):  # 5 秒
        raw_audio = capture.read_latest(1)
        
        if len(raw_audio) > 0:
            # 应用 AGC
            boosted = agc.process(raw_audio)
            
            all_raw.append(raw_audio)
            all_boosted.append(boosted)
            
            # 每秒报告一次
            if i % 50 == 0:
                raw_rms = np.sqrt(np.mean(raw_audio**2))
                boosted_rms = np.sqrt(np.mean(boosted**2))
                stats = agc.get_stats()
                print(f"[{i*0.02:.1f}s] 原始RMS={raw_rms:.6f}, "
                      f"增益后={boosted_rms:.6f}, "
                      f"增益={stats['current_gain']:.1f}x")
        
        time.sleep(0.02)
    
    capture.stop()
    
    # 统计
    if all_raw:
        raw_concat = np.concatenate(all_raw)
        boosted_concat = np.concatenate(all_boosted)
        
        raw_rms = np.sqrt(np.mean(raw_concat**2))
        boosted_rms = np.sqrt(np.mean(boosted_concat**2))
        raw_peak = np.abs(raw_concat).max()
        boosted_peak = np.abs(boosted_concat).max()
        
        print(f"\n=== 最终统计 ===")
        print(f"原始音频  - RMS: {raw_rms:.6f}, Peak: {raw_peak:.6f}")
        print(f"增益后    - RMS: {boosted_rms:.6f}, Peak: {boosted_peak:.6f}")
        print(f"增益倍数: {boosted_rms/raw_rms:.1f}x")
        print(f"是否超过学习阈值 0.02: {boosted_rms > 0.02}")
        
        if boosted_rms > 0.02:
            print("\n✅ 成功！增益后的音频可以用于学习")
        else:
            print(f"\n⚠️  增益后仍低于阈值，需要:")
            print(f"   1. 靠近麦克风说话")
            print(f"   2. 提高系统麦克风音量")
            print(f"   3. 或者降低学习阈值到 {boosted_rms:.4f}")
    else:
        print("❌ 没有捕获到音频")


if __name__ == "__main__":
    test_real_microphone_with_agc()
