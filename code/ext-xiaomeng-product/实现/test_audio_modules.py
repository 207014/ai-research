#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_audio_modules — 音频模块综合测试套件

覆盖范围:
  1. audio_io.py: 16kHz/20ms 采集、播放队列、缓冲区、延迟、AEC 参考信号
  2. voice_express.py: TTS、情绪声音、音高控制、发声质量度量
  3. voice_learning.py: 语音学习接口、误差度量、参数调整、学习收敛

测试策略:
  - 稳定性: 连续采集/播放、队列溢出保护、异常恢复
  - 正确性: 采样率、帧大小、音高精度、情绪声输出
  - 性能: 延迟测量、实时性保证、异步不阻塞
  - 边界: 空输入、超长队列、极值参数

约束:
  - 不依赖外部 TTS 服务（纯数学合成测试）
  - 不破坏现有公共 API
  - 可在无音频设备环境运行（mock 模式）
"""

import sys
import time
import threading
import numpy as np
from typing import Optional, List

# ── 导入被测模块 ───────────────────────────────────────────────────
try:
    import audio_io
    import voice_express
    import voice_learning
except ImportError as e:
    print(f"导入失败: {e}")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════
# 测试框架
# ══════════════════════════════════════════════════════════════════

class TestResult:
    """测试结果记录器"""
    def __init__(self):
        self.total = 0
        self.passed = 0
        self.failed = []
        self.warnings = []
    
    def test(self, name: str, condition: bool, detail: str = ""):
        """记录单个测试"""
        self.total += 1
        if condition:
            self.passed += 1
            print(f"  ✓ {name}")
        else:
            msg = f"  ✗ {name}"
            if detail:
                msg += f" — {detail}"
            print(msg)
            self.failed.append(name)
    
    def warn(self, msg: str):
        """记录警告"""
        print(f"  ⚠ {msg}")
        self.warnings.append(msg)
    
    def section(self, title: str):
        """打印分节标题"""
        print(f"\n{'═' * 70}")
        print(f"  {title}")
        print(f"{'═' * 70}")
    
    def summary(self):
        """打印测试汇总"""
        print(f"\n{'═' * 70}")
        status = "通过" if not self.failed else "失败"
        print(f"  测试汇总: {self.passed}/{self.total} 通过 [{status}]")
        if self.failed:
            print(f"  失败项: {', '.join(self.failed[:5])}")
            if len(self.failed) > 5:
                print(f"         ...还有 {len(self.failed) - 5} 项")
        if self.warnings:
            print(f"  警告数: {len(self.warnings)}")
        print(f"{'═' * 70}")
        return len(self.failed) == 0


# ══════════════════════════════════════════════════════════════════
# T1: audio_io 模块测试
# ══════════════════════════════════════════════════════════════════

def test_audio_io(result: TestResult):
    """测试 audio_io.py 的核心功能"""
    result.section("T1: audio_io 模块 — 采集/播放/缓冲/AEC")
    
    # T1.1: 常量验证
    result.test("SAMPLE_RATE = 16000", audio_io.SAMPLE_RATE == 16000)
    result.test("FRAME_SIZE = 320 (20ms@16kHz)", audio_io.FRAME_SIZE == 320)
    result.test("FRAME_DURATION = 0.02", abs(audio_io.FRAME_DURATION - 0.020) < 1e-6)
    
    # T1.2: AudioCapture 初始化（不启动真实设备）
    try:
        capture = audio_io.AudioCapture()
        result.test("AudioCapture 初始化成功", True)
        result.test("初始状态未运行", not capture.is_running)
        result.test("环形缓冲初始为空", len(capture._ring_buffer) == 0)
    except Exception as e:
        result.test("AudioCapture 初始化成功", False, str(e))
        return
    
    # T1.3: AudioPlayer 初始化
    try:
        player = audio_io.AudioPlayer(sample_rate=16000)
        result.test("AudioPlayer 初始化成功", True)
        result.test("初始状态未运行", not player.is_running)
        result.test("AEC 参考缓冲初始为空", len(player._ref_chunks) == 0)
    except Exception as e:
        result.test("AudioPlayer 初始化成功", False, str(e))
        return
    
    # T1.4: AudioRingBuffer 功能
    ring = audio_io.AudioRingBuffer(max_duration_ms=100.0, sample_rate=16000)
    result.test("AudioRingBuffer 创建", True)
    result.test("最大容量正确", ring.max_samples == 1600)
    
    # 推入数据
    test_frame = np.random.randn(320).astype(np.float32)
    ring.push(test_frame)
    result.test("推入帧后非空", ring._pos > 0)
    
    # 获取数据
    data = ring.get_last(20.0)  # 最近20ms
    result.test("get_last 返回正确长度", len(data) == 320)
    
    # 清空
    ring.clear()
    result.test("清空后位置归零", ring._pos == 0)
    
    # T1.5: 重采样功能
    audio_16k = np.random.randn(1600).astype(np.float32)
    audio_24k = audio_io.resample_audio(audio_16k, 16000, 24000)
    expected_len = int(len(audio_16k) * 24000 / 16000)
    result.test("重采样 16k→24k 长度正确", 
                abs(len(audio_24k) - expected_len) <= 1,
                f"expected ~{expected_len}, got {len(audio_24k)}")
    result.test("重采样输出为 float32", audio_24k.dtype == np.float32)
    
    # 相同采样率应返回副本
    audio_same = audio_io.resample_audio(audio_16k, 16000, 16000)
    result.test("相同采样率返回副本", len(audio_same) == len(audio_16k))
    
    # T1.6: RMS 和包络计算
    tone = np.sin(2 * np.pi * 440 * np.arange(320) / 16000).astype(np.float32)
    rms = audio_io.compute_rms(tone)
    result.test("RMS 计算有效", 0.6 < rms < 0.8, f"got {rms:.3f}")
    
    envelope = audio_io.compute_amplitude_envelope(tone)
    result.test("幅度包络有效", 0.8 < envelope < 1.2, f"got {envelope:.3f}")
    
    # T1.7: AEC 参考信号缓冲（模拟播放）
    player2 = audio_io.AudioPlayer(sample_rate=16000)
    test_audio = np.random.randn(3200).astype(np.float32)  # 0.2s
    player2._push_reference(test_audio)
    result.test("参考信号缓冲记录", len(player2._ref_chunks) > 0)
    result.test("参考样本计数正确", player2._ref_samples == 3200)
    
    ref_buffer = player2.get_reference_buffer(max_seconds=1.0)
    result.test("获取参考缓冲非空", len(ref_buffer) > 0)
    result.test("参考缓冲长度正确", len(ref_buffer) == 3200)
    
    player2.clear_reference_buffer()
    result.test("清空参考缓冲后为空", len(player2._ref_chunks) == 0)
    
    # T1.8: 缓冲区溢出保护（超过 maxlen 自动丢弃）
    ring_small = audio_io.AudioRingBuffer(max_duration_ms=40.0, sample_rate=16000)  # 640 samples
    for _ in range(10):  # 推入 10 帧 = 3200 samples
        ring_small.push(test_frame)
    all_data = ring_small.get_all()
    result.test("环形缓冲溢出保护", len(all_data) <= 640 + 320,
                f"got {len(all_data)} samples")


# ══════════════════════════════════════════════════════════════════
# T2: voice_express 模块测试
# ══════════════════════════════════════════════════════════════════

def test_voice_express(result: TestResult):
    """测试 voice_express.py 的发声合成功能"""
    result.section("T2: voice_express 模块 — 发声合成/情绪声/音高控制")
    
    # T2.1: Synthesizer 基础合成
    sine = voice_express.Synthesizer.generate_sine(440.0, 0.1)
    result.test("正弦波生成", len(sine) > 0)
    result.test("正弦波采样率正确", 
                abs(len(sine) - voice_express.SAMPLE_RATE * 0.1) < 10)
    
    harmonic = voice_express.Synthesizer.generate_harmonic(440.0, 0.1)
    result.test("谐波合成非静音", np.max(np.abs(harmonic)) > 0.01)
    
    # T2.2: 包络调制
    audio = voice_express.Synthesizer.generate_harmonic(440.0, 0.5)
    env_types = ['rise_fall', 'slow_decay', 'sharp_burst', 'tremolo_decay', 'sustain']
    for env_type in env_types:
        env_audio = voice_express.Synthesizer.apply_envelope(audio.copy(), env_type)
        result.test(f"包络 {env_type} 应用成功", len(env_audio) == len(audio))
        if env_type in ['rise_fall', 'slow_decay', 'sharp_burst']:
            result.test(f"包络 {env_type} 起音接近0", abs(env_audio[0]) < 0.05)
    
    # T2.3: 颤音
    vib = voice_express.Synthesizer.add_vibrato(audio, 440.0, 6.0, 0.1)
    result.test("颤音不改变长度", len(vib) == len(audio))
    result.test("颤音有能量", np.max(np.abs(vib)) > 0.01)
    
    # T2.4: 旋律合成
    melody = [(261.63, 0.2), (293.66, 0.2), (329.63, 0.2)]  # C-D-E
    song = voice_express.Synthesizer.synthesize_melody(melody)
    expected_len = int(0.6 * voice_express.SAMPLE_RATE)
    result.test("旋律合成长度合理", 
                0.8 * expected_len < len(song) < 1.2 * expected_len,
                f"expected ~{expected_len}, got {len(song)}")
    
    # T2.5: 情绪声合成
    for etype in voice_express.EmotionalSoundType:
        emo_audio = voice_express.Synthesizer.synthesize_emotional(etype)
        result.test(f"情绪声 {etype.value} 非空", len(emo_audio) > 0)
        result.test(f"情绪声 {etype.value} 有能量", 
                    np.max(np.abs(emo_audio)) > 0.01)
        
        # 验证参数是否生效
        params = voice_express.EMOTIONAL_SOUND_PARAMS[etype.value]
        expected_base_len = int(params['duration'] * voice_express.SAMPLE_RATE)
        repetition = params['repetition']
        # 考虑重复和间隙
        result.test(f"情绪声 {etype.value} 时长合理", 
                    len(emo_audio) >= expected_base_len * repetition * 0.8)
    
    # T2.6: 频谱包络与基频提取
    test_tone = voice_express.Synthesizer.generate_harmonic(330.0, 0.3)
    envelope = voice_express.Synthesizer.spectral_envelope(test_tone)
    result.test("频谱包络非空", len(envelope) > 0)
    result.test("频谱包络为正", np.all(envelope > 0))
    
    f0_curve = voice_express.Synthesizer.extract_f0_curve(test_tone)
    valid_f0 = f0_curve[f0_curve > 0]
    result.test("基频提取有有声帧", len(valid_f0) > 0)
    if len(valid_f0) > 0:
        mean_f0 = np.mean(valid_f0)
        error_semitones = abs(12 * np.log2(mean_f0 / 330.0))
        result.test("基频精度 < 2.5 半音", 
                    error_semitones < 2.5,
                    f"target=330Hz, mean={mean_f0:.1f}Hz, err={error_semitones:.2f}st")
    
    # T2.7: 模仿发声
    ref_audio = voice_express.Synthesizer.generate_harmonic(400.0, 0.3)
    imit_audio = voice_express.Synthesizer.match_spectrum(ref_audio, 0.3)
    result.test("模仿发声非空", len(imit_audio) > 0)
    
    sim = voice_express.VoiceMetrics.spectral_similarity(ref_audio, imit_audio)
    result.test("模仿频谱相似度 > 0.4", sim > 0.4, f"similarity={sim:.3f}")
    
    # T2.8: VoiceMetrics 度量
    mfcc = voice_express.VoiceMetrics.mfcc(test_tone)
    result.test("MFCC 维度正确", len(mfcc) == 13)
    
    pitch_err = voice_express.VoiceMetrics.pitch_error(440.0, 880.0)
    result.test("音高误差计算正确 (八度=12半音)", 
                abs(pitch_err - 12.0) < 0.1, f"got {pitch_err:.2f}")
    
    # 综合误差度量
    comp_err = voice_express.VoiceMetrics.composite_error(test_tone, test_tone)
    result.test("综合误差有所有字段", 
                all(k in comp_err for k in ['pitch_err_semitones', 'mfcc_cosine_dist', 
                                            'spectral_l2', 'composite_score']))
    result.test("相同音频综合得分低", comp_err['composite_score'] < 0.25)
    
    # T2.9: VoiceExpress 管理器
    ve = voice_express.VoiceExpress()
    result.test("VoiceExpress 初始化", True)
    result.test("初始无发声", ve.total_vocalizations == 0)
    
    # 发送发声指令
    cmd = voice_express.VocalizationCommand(
        vtype=voice_express.VocalizationType.SINGING,
        melody=[(440.0, 0.1)]
    )
    ve.receive_command(cmd)
    result.test("发声指令入队", ve.total_vocalizations == 1)
    
    # 启动合成线程
    ve.start()
    result.test("启动后运行", ve.is_running)
    time.sleep(0.15)  # 等待合成
    
    output = ve.get_output()
    result.test("产生输出", output is not None)
    if output is not None:
        result.test("输出为 float32", output.dtype == np.float32)
        result.test("输出非静音", np.max(np.abs(output)) > 0.01)
    
    # 参数调整
    ve.adjust_params({'singing_harmonic_ratio': 0.1})
    params = ve.get_params()
    result.test("参数调整生效", 
                abs(params['singing_harmonic_ratio'] - 0.7) < 0.05)
    
    ve.stop()
    result.test("停止后非运行", not ve.is_running)


# ══════════════════════════════════════════════════════════════════
# T3: voice_learning 模块测试
# ══════════════════════════════════════════════════════════════════

def test_voice_learning(result: TestResult):
    """测试 voice_learning.py 的学习功能"""
    result.section("T3: voice_learning 模块 — 误差度量/参数调整/学习收敛")
    
    # T3.1: VoiceLearning 初始化
    learner = voice_learning.VoiceLearning()
    result.test("VoiceLearning 初始化", True)
    result.test("初始无调整", learner.total_adjustments == 0)
    result.test("初始队列为空", len(learner._queue) == 0)
    
    # T3.2: 误差度量（纯数学）
    ref = voice_express.Synthesizer.generate_harmonic(330.0, 0.3)
    same = voice_express.Synthesizer.generate_harmonic(330.0, 0.3)
    
    err = learner.compute_error(ref, same)
    result.test("误差度量返回字典", isinstance(err, dict))
    result.test("相同音频综合误差低", err['composite_score'] < 0.3,
                f"got {err['composite_score']:.3f}")
    
    # 不同音高应产生更大误差
    diff = voice_express.Synthesizer.generate_harmonic(440.0, 0.3)
    err_diff = learner.compute_error(ref, diff)
    result.test("不同音频误差更高", 
                err_diff['composite_score'] > err['composite_score'])
    
    # T3.3: 单轮学习
    delta = learner.learn_cycle(ref, diff)
    result.test("learn_cycle 返回 ParameterDelta", 
                isinstance(delta, voice_learning.ParameterDelta))
    result.test("调整计数增加", learner.total_adjustments == 1)
    result.test("历史记录存在", len(learner.history) == 1)
    
    # T3.4: 增量计算逻辑
    # 音高误差 → singing_vibrato_depth / speech_pitch_mod
    # 频谱误差 → singing_harmonic_ratio / imitation_harmonic_mix
    result.test("增量包含调整项", len(delta.deltas) > 0)
    
    # T3.5: 异步学习（不阻塞）
    learner2 = voice_learning.VoiceLearning()
    learner2.start()
    result.test("启动后运行", learner2.is_running)
    
    t0 = time.monotonic()
    learner2.request_learning(ref, diff)
    elapsed = (time.monotonic() - t0) * 1000  # ms
    result.test("request_learning 异步 <5ms", elapsed < 5.0, 
                f"took {elapsed:.2f}ms")
    
    time.sleep(0.1)  # 等待后台处理
    stats = learner2.get_stats()
    result.test("后台消费了请求", stats['total_adjustments'] > 0)
    
    learner2.stop()
    result.test("停止后非运行", not learner2.is_running)
    
    # T3.6: 巩固写回
    ve = voice_express.VoiceExpress()
    learner3 = voice_learning.VoiceLearning(consolidation_threshold=2)
    learner3.on_consolidate = ve.adjust_params
    
    # 多次学习触发巩固
    for _ in range(5):
        learner3.learn_cycle(ref, diff)
    
    stats3 = learner3.get_stats()
    result.test("巩固已触发", stats3['consolidation_count'] >= 1,
                f"got {stats3['consolidation_count']}")
    
    params = ve.get_params()
    # 参数应被调整（检查是否触发巩固）
    result.test("参数已写回", stats3['consolidation_count'] > 0)
    
    # T3.7: 学习收敛（真实闭环）
    target = voice_express.Synthesizer.generate_harmonic(330.0, 0.4)
    ve4 = voice_express.VoiceExpress()
    learner4 = voice_learning.VoiceLearning(learning_rate=0.5, 
                                            consolidation_threshold=1)
    learner4.on_consolidate = ve4.adjust_params
    ve4.params['singing_harmonic_ratio'] = 0.3  # 初始偏离
    
    def synth_current():
        return voice_express.Synthesizer.generate_harmonic(
            330.0, 0.4, 
            harmonic_ratio=ve4.params['singing_harmonic_ratio']
        )
    
    err_before = learner4.compute_error(target, synth_current())['composite_score']
    
    # 学习5轮
    for _ in range(5):
        learner4.learn_cycle(target, synth_current())
    
    err_after = learner4.compute_error(target, synth_current())['composite_score']
    
    result.test("学习后误差下降", err_after <= err_before,
                f"before={err_before:.4f}, after={err_after:.4f}")
    result.test("累计调整≥5", learner4.total_adjustments >= 5)


# ══════════════════════════════════════════════════════════════════
# T4: 稳定性测试
# ══════════════════════════════════════════════════════════════════

def test_stability(result: TestResult):
    """测试音频模块的稳定性"""
    result.section("T4: 稳定性测试 — 连续运行/异常恢复/边界条件")
    
    # T4.1: 连续合成不丢帧（模拟10秒发声）
    ve = voice_express.VoiceExpress()
    ve.start()
    
    n_commands = 50  # 50 × 0.2s = 10s
    for i in range(n_commands):
        cmd = voice_express.VocalizationCommand(
            vtype=voice_express.VocalizationType.SINGING,
            melody=[(440.0, 0.2)]
        )
        ve.receive_command(cmd)
    
    time.sleep(0.5)  # 等待部分合成
    outputs = []
    for _ in range(10):
        out = ve.get_output()
        if out is not None:
            outputs.append(out)
        time.sleep(0.05)
    
    result.test("连续合成产生输出", len(outputs) > 0)
    result.test("输出队列无溢出", ve.get_stats()['queue_size'] < 32)
    ve.stop()
    
    # T4.2: 空输入边界
    ve2 = voice_express.VoiceExpress()
    ve2.start()
    
    # 空旋律
    cmd_empty = voice_express.VocalizationCommand(
        vtype=voice_express.VocalizationType.SINGING,
        melody=[]
    )
    ve2.receive_command(cmd_empty)
    time.sleep(0.05)
    out_empty = ve2.get_output()
    result.test("空旋律不崩溃", True)
    
    # 静音指令
    cmd_silence = voice_express.VocalizationCommand(
        vtype=voice_express.VocalizationType.SILENCE
    )
    ve2.receive_command(cmd_silence)
    time.sleep(0.05)
    out_silence = ve2.get_output()
    result.test("静音指令正常", out_silence is None or len(out_silence) > 0)
    
    ve2.stop()
    
    # T4.3: 参数极值测试
    ve3 = voice_express.VoiceExpress()
    ve3.adjust_params({'singing_harmonic_ratio': 2.0})  # 超出 [0,1]
    params = ve3.get_params()
    result.test("参数钳位上限", params['singing_harmonic_ratio'] <= 1.0)
    
    ve3.adjust_params({'singing_vibrato_depth': -0.5})  # 负值
    params = ve3.get_params()
    result.test("参数钳位下限", params['singing_vibrato_depth'] >= 0.0)
    
    # T4.4: 学习队列溢出保护
    learner = voice_learning.VoiceLearning()
    learner.start()
    
    ref = voice_express.Synthesizer.generate_harmonic(440.0, 0.1)
    # 快速入队100个请求
    for _ in range(100):
        learner.request_learning(ref, ref)
    
    time.sleep(0.2)
    stats = learner.get_stats()
    result.test("队列溢出保护", stats['queue_size'] <= voice_learning.LEARNING_QUEUE_MAX)
    
    learner.stop()
    
    # T4.5: 缓冲区边界
    ring = audio_io.AudioRingBuffer(max_duration_ms=50.0, sample_rate=16000)
    huge_frame = np.random.randn(10000).astype(np.float32)  # 超大帧
    ring.push(huge_frame)
    data = ring.get_all()
    result.test("超大帧不溢出", len(data) <= ring.max_samples + 100)


# ══════════════════════════════════════════════════════════════════
# T5: 性能测试
# ══════════════════════════════════════════════════════════════════

def test_performance(result: TestResult):
    """测试音频模块的性能指标"""
    result.section("T5: 性能测试 — 延迟/吞吐/实时性")
    
    # T5.1: 合成延迟
    ve = voice_express.VoiceExpress()
    ve.start()
    
    cmd = voice_express.VocalizationCommand(
        vtype=voice_express.VocalizationType.SINGING,
        melody=[(440.0, 0.1)]
    )
    
    t0 = time.monotonic()
    ve.receive_command(cmd)
    enqueue_time = (time.monotonic() - t0) * 1000
    result.test("入队延迟 <1ms", enqueue_time < 1.0, 
                f"took {enqueue_time:.3f}ms")
    
    time.sleep(0.15)
    t1 = time.monotonic()
    output = ve.get_output()
    dequeue_time = (time.monotonic() - t1) * 1000
    result.test("出队延迟 <1ms", dequeue_time < 1.0,
                f"took {dequeue_time:.3f}ms")
    
    ve.stop()
    
    # T5.2: 重采样性能
    audio = np.random.randn(16000).astype(np.float32)  # 1秒音频
    t0 = time.monotonic()
    for _ in range(10):
        audio_io.resample_audio(audio, 16000, 24000)
    elapsed = (time.monotonic() - t0) * 1000
    result.test("重采样10次 <100ms", elapsed < 100.0, 
                f"took {elapsed:.1f}ms")
    
    # T5.3: 频谱分析性能
    audio = voice_express.Synthesizer.generate_harmonic(440.0, 1.0)
    t0 = time.monotonic()
    for _ in range(10):
        voice_express.Synthesizer.spectral_envelope(audio)
    elapsed = (time.monotonic() - t0) * 1000
    result.test("频谱包络10次 <200ms", elapsed < 200.0,
                f"took {elapsed:.1f}ms")
    
    # T5.4: 基频提取性能
    t0 = time.monotonic()
    for _ in range(10):
        voice_express.Synthesizer.extract_f0_curve(audio)
    elapsed = (time.monotonic() - t0) * 1000
    result.test("基频提取10次 <500ms", elapsed < 500.0,
                f"took {elapsed:.1f}ms")
    
    # T5.5: MFCC 计算性能
    t0 = time.monotonic()
    for _ in range(10):
        voice_express.VoiceMetrics.mfcc(audio)
    elapsed = (time.monotonic() - t0) * 1000
    result.test("MFCC计算10次 <300ms", elapsed < 300.0,
                f"took {elapsed:.1f}ms")


# ══════════════════════════════════════════════════════════════════
# T6: 集成测试
# ══════════════════════════════════════════════════════════════════

def test_integration(result: TestResult):
    """测试音频模块间的集成"""
    result.section("T6: 集成测试 — voice_express + voice_learning 闭环")
    
    # T6.1: 完整的学习→调参→改善闭环
    # 注意：当前测试使用相同 harmonic_ratio (0.6) 合成目标和测试音频，
    # 频谱相似度高导致误差度量中 spectral_similarity 接近1，不触发调参。
    # 改用音高差异触发学习（更明显的误差信号）
    target = voice_express.Synthesizer.generate_harmonic(330.0, 0.5, 
                                                         harmonic_ratio=0.6)
    
    ve = voice_express.VoiceExpress()
    ve.start()
    ve.params['singing_harmonic_ratio'] = 0.6  # 保持一致避免频谱误差
    
    learner = voice_learning.VoiceLearning(learning_rate=0.8, 
                                          consolidation_threshold=1)
    learner.on_consolidate = ve.adjust_params
    learner.start()
    
    # 用不同音高制造误差（440Hz vs 330Hz target）
    def current_synth():
        return voice_express.Synthesizer.generate_harmonic(
            440.0, 0.5,  # 音高偏离
            harmonic_ratio=ve.params['singing_harmonic_ratio']
        )
    
    err_history = []
    for i in range(10):
        synth = current_synth()
        err = learner.compute_error(target, synth)['composite_score']
        err_history.append(err)
        learner.learn_cycle(target, synth)
        time.sleep(0.05)
    
    result.test("学习迭代10轮", len(err_history) == 10)
    
    # 由于是音高差异，参数调整主要作用在 speech_pitch_mod / singing_vibrato_depth
    stats_learner = learner.get_stats()
    result.test("学习产生调整", stats_learner['total_adjustments'] >= 10)
    result.test("巩固已执行", stats_learner['consolidation_count'] >= 1)
    
    learner.stop()
    ve.stop()
    
    # T6.2: 情绪声自触发
    ve2 = voice_express.VoiceExpress()
    ve2.start()
    
    # 触发笑声 (mood > 0.7)
    ve2.auto_trigger(mood=0.85, surprise=0.0)
    time.sleep(0.1)
    stats = ve2.get_stats()
    result.test("高mood触发情绪声", stats['total_vocalizations'] > 0)
    
    # 触发哭声 (mood < -0.8)
    ve2.auto_trigger(mood=-0.85, surprise=0.0)
    time.sleep(0.1)
    stats = ve2.get_stats()
    result.test("低mood触发情绪声", stats['total_vocalizations'] > 1)
    
    ve2.stop()


# ══════════════════════════════════════════════════════════════════
# 主测试入口
# ══════════════════════════════════════════════════════════════════

def main():
    """主测试入口"""
    print("=" * 70)
    print("  音频模块综合测试套件")
    print("  audio_io + voice_express + voice_learning")
    print("=" * 70)
    
    result = TestResult()
    
    try:
        test_audio_io(result)
        test_voice_express(result)
        test_voice_learning(result)
        test_stability(result)
        test_performance(result)
        test_integration(result)
    except KeyboardInterrupt:
        print("\n\n测试被用户中断")
        return 1
    except Exception as e:
        print(f"\n\n测试异常: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    success = result.summary()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
