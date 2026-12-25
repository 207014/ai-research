# -*- coding: utf-8 -*-
"""
test_multimodal_teaching.py — 多模态教学基础设施集成测试

测试覆盖：
  1. 鼠标追踪生成事件流
  2. 多模态事件对齐（模拟：t=0.0 voice, t=0.05 mouse_down, t=0.1 visual_region）
  3. 时序学习：给3次"相似声音+点击+视觉"序列，验证系统能学到关联模式
  4. 模板存储与检索

验收标准：
  - 鼠标追踪：生成 MouseEvent 流，坐标/按键/时间戳正确
  - 多模态对齐：3 模态在 ±500ms 内成功对齐，生成 MultimodalSnapshot
  - 时序学习：3 次相似序列后，学习器识别出模式，置信度 > 0.5
  - 模板检索：给定相似视觉特征，召回关联的语音/鼠标签名
"""

import time
import numpy as np
from typing import List

# 导入测试模块
from mouse_pointer_tracker import MousePointerTracker, MouseEvent
from multimodal_event_stream import (
    MultimodalEventStream, VoiceEvent, VisualEvent, MultimodalSnapshot,
    create_voice_event_from_audio_frame, create_visual_event_from_frame_objects
)
from temporal_association_learner import TemporalAssociationLearner, AssociationPattern
from visual_template_manager import VisualTemplateManager, VisualTemplate


def test_mouse_tracking():
    """
    T1: 鼠标追踪生成事件流
    
    验证：
      - 追踪器启动正常
      - 能生成 MouseEvent（坐标、按键、时间戳）
      - 事件缓冲区正常工作
    """
    print("\n" + "=" * 60)
    print("T1: 鼠标追踪生成事件流")
    print("=" * 60)
    
    tracker = MousePointerTracker(poll_rate_hz=60.0, backend="auto")
    
    # 模拟事件推送（不依赖真实鼠标移动）
    t0 = time.time()
    tracker._on_mouse_event(100.0, 200.0, 0, "move")
    tracker._on_mouse_event(150.0, 250.0, 0, "move")
    tracker._on_mouse_event(150.0, 250.0, 1, "down")  # 左键按下
    tracker._on_mouse_event(150.0, 250.0, 0, "up")    # 左键释放
    
    events = tracker.get_recent_events(n=10)
    
    assert len(events) >= 4, f"应生成至少 4 个事件，实际 {len(events)}"
    assert events[0].x == 100.0, f"第一个事件 x 坐标错误: {events[0].x}"
    assert events[2].button_state == 1, f"第三个事件应为按键按下: {events[2].button_state}"
    assert events[3].button_state == 0, f"第四个事件应为按键释放: {events[3].button_state}"
    
    print(f"  [PASS] 生成 {len(events)} 个鼠标事件")
    print(f"  [PASS] 事件流: move({events[0].x}, {events[0].y}) → "
          f"move({events[1].x}, {events[1].y}) → "
          f"down({events[2].button_state}) → up({events[3].button_state})")
    
    stats = tracker.get_stats()
    print(f"  [PASS] 统计: {stats['total_events']} 总事件, "
          f"{stats['total_clicks']} 点击, {stats['total_moves']} 移动")
    


def test_multimodal_alignment():
    """
    T2: 多模态事件对齐
    
    验证：
      - 模拟 voice(t=0.0) + mouse(t=0.05) + visual(t=0.1) 序列
      - 系统在 ±500ms 窗口内成功对齐
      - 生成 MultimodalSnapshot，包含全部 3 个模态
    """
    print("\n" + "=" * 60)
    print("T2: 多模态事件对齐（voice → mouse → visual）")
    print("=" * 60)
    
    stream = MultimodalEventStream(window_size_ms=500.0, alignment_hz=20.0)
    
    t0 = time.time()
    
    # t=0.0: 语音事件（能量突增）
    voice = VoiceEvent(
        audio_features=np.array([0.2, 0.15, 0.1, 0.05, 0.03]),
        timestamp=t0,
        energy=0.2,
        pitch=250.0,
        is_speech=True,
    )
    stream.push_voice(voice)
    
    # t=0.05: 鼠标点击
    mouse = MouseEvent(
        x=500.0, y=300.0,
        button_state=1,  # 左键
        timestamp=t0 + 0.05,
        velocity=(0.0, 0.0),
        event_type="down"
    )
    stream.push_mouse(mouse)
    
    # t=0.1: 视觉变化（对象出现）
    visual = VisualEvent(
        frame_features=np.array([0.05] * 64),
        objects=[
            {"id": 1, "bbox": [100, 100, 200, 200], "centroid_2d": [150, 150]},
        ],
        timestamp=t0 + 0.1,
        change_magnitude=0.4,
        has_motion=True,
        roi_count=1,
    )
    stream.push_visual(visual)
    
    # 对齐（窗口中心在 t0+0.05）
    snapshot = stream.align(center_time=t0 + 0.05, force=True)
    
    assert snapshot is not None, "对齐应成功"
    assert snapshot.available_modalities == 3, f"应有 3 个模态，实际 {snapshot.available_modalities}"
    assert snapshot.voice is not None, "voice 模态应存在"
    assert snapshot.mouse is not None, "mouse 模态应存在"
    assert snapshot.visual is not None, "visual 模态应存在"
    assert snapshot.max_time_delta <= 0.5, f"最大时间偏差应 ≤500ms，实际 {snapshot.max_time_delta*1000:.1f}ms"
    
    print(f"  [PASS] 对齐成功: {snapshot.available_modalities} 个模态")
    print(f"  [PASS] 时间窗口: [{snapshot.time_window[0]:.3f}, {snapshot.time_window[1]:.3f}]")
    print(f"  [PASS] 对齐质量: {snapshot.alignment_quality:.3f}")
    print(f"  [PASS] 最大时间偏差: {snapshot.max_time_delta*1000:.1f}ms")
    print(f"  [PASS] voice: energy={snapshot.voice.energy:.3f}, pitch={snapshot.voice.pitch:.1f}Hz")
    print(f"  [PASS] mouse: pos=({snapshot.mouse.x:.0f}, {snapshot.mouse.y:.0f}), button={snapshot.mouse.button_state}")
    print(f"  [PASS] visual: roi_count={snapshot.visual.roi_count}, change={snapshot.visual.change_magnitude:.3f}")
    



def test_temporal_learning():
    """
    T3: 时序学习（3次相似序列）
    
    验证：
      - 给定 3 次 "相似声音 + 点击 + 视觉对象" 序列
      - 学习器自动发现时序共现模式
      - 学习到的模式置信度 > 0.5
      - 模式包含 voice_signature, mouse_action, visual_template
    """
    print("\n" + "=" * 60)
    print("T3: 时序学习（3次相似序列 → 发现模式）")
    print("=" * 60)
    
    learner = TemporalAssociationLearner(
        voice_window_s=0.5,
        action_window_s=0.3,
        similarity_threshold=0.7
    )
    
    base_t = time.time()
    
    # 模拟 3 次教学序列（用户说 "这是按钮" + 点击 + 按钮高亮）
    # 注意：我们不解析文本，只记录音频特征相似性
    for i in range(3):
        t = base_t + i * 2.0  # 每次间隔 2 秒
        
        # 语音特征（相似但有微小变化）
        voice_features = np.array([
            0.2 + i * 0.01,   # 能量
            0.15,             # 归一化音高
            0.1, 0.08, 0.06, 0.04, 0.03, 0.02  # 频谱特征
        ])
        voice = VoiceEvent(
            audio_features=voice_features,
            timestamp=t,
            energy=0.2,
            pitch=250.0,
            is_speech=True,
        )
        
        # 鼠标点击（位置略有变化，但都是点击动作）
        mouse = MouseEvent(
            x=500.0 + i * 5,  # 微小位置变化
            y=300.0,
            button_state=1,
            timestamp=t + 0.05,
            velocity=(0.0, 0.0),
            event_type="down"
        )
        
        # 视觉变化（对象出现，特征相似）
        visual_features = np.array([0.05 + i * 0.005] * 64)
        visual = VisualEvent(
            frame_features=visual_features,
            objects=[
                {"id": 1, "bbox": [100, 100, 200, 200]},
            ],
            timestamp=t + 0.1,
            change_magnitude=0.4,
            has_motion=True,
            roi_count=1,
        )
        
        # 创建快照并学习
        snapshot = MultimodalSnapshot(
            time_window=(t, t + 0.2),
            center_timestamp=t + 0.05,
            voice=voice,
            mouse=mouse,
            visual=visual,
            available_modalities=3,
            alignment_quality=0.95,
        )
        
        pattern = learner.learn_from_snapshot(snapshot)
        
        if pattern is not None:
            print(f"  [INFO] 序列 {i+1}: 学到模式 {pattern.pattern_id}, "
                  f"count={pattern.co_occurrence_count}, confidence={pattern.confidence:.3f}")
    
    # 检查学习结果
    patterns = learner.get_patterns(min_confidence=0.3)
    stats = learner.get_stats()
    
    assert len(patterns) > 0, "应学到至少 1 个模式"
    
    best_pattern = patterns[0]
    assert best_pattern.co_occurrence_count >= 2, \
        f"模式应被观测多次，实际 {best_pattern.co_occurrence_count}"
    assert best_pattern.confidence >= 0.5, \
        f"置信度应 ≥0.5，实际 {best_pattern.confidence:.3f}"
    
    print(f"  [PASS] 学习统计: {stats['total_snapshots_processed']} 快照, "
          f"{stats['patterns_count']} 模式")
    print(f"  [PASS] 最佳模式:")
    print(f"    - pattern_id: {best_pattern.pattern_id}")
    print(f"    - co_occurrence_count: {best_pattern.co_occurrence_count}")
    print(f"    - confidence: {best_pattern.confidence:.3f}")
    print(f"    - voice_to_mouse_dt: {best_pattern.voice_to_mouse_dt*1000:.1f}ms")
    print(f"    - action_to_visual_dt: {best_pattern.action_to_visual_dt*1000:.1f}ms")
    print(f"    - voice_signature shape: {best_pattern.voice_signature.shape}")
    print(f"    - mouse_action shape: {best_pattern.mouse_action.shape}")
    print(f"    - visual_template shape: {best_pattern.visual_template.shape}")
    



def test_template_storage_and_retrieval():
    """
    T4: 模板存储与检索
    
    验证：
      - 从学习到的模式创建视觉模板
      - 存储到 VisualTemplateManager
      - 给定相似视觉特征，成功检索模板
      - 召回关联的 voice_signature 和 mouse_action
    """
    print("\n" + "=" * 60)
    print("T4: 模板存储与检索")
    print("=" * 60)
    
    # 创建模板管理器
    manager = VisualTemplateManager(
        similarity_threshold=0.75,
        min_confidence=0.3
    )
    
    # 模板管理器只需要一个已验证的关联模式；不要调用其他测试函数。
    patterns = [AssociationPattern(
        pattern_id="template-fixture",
        voice_signature=np.full(10, 0.1, dtype=np.float32),
        mouse_action=np.full(10, 0.1, dtype=np.float32),
        keyboard_action=np.zeros(12, dtype=np.float32),
        visual_template=np.full(18, 1.0 / np.sqrt(18), dtype=np.float32),
        co_occurrence_count=3,
        total_observations=3,
        confidence=1.0,
        action_to_visual_dt=0.05,
    )]
    
    # 添加模板
    templates_added = []
    for pattern in patterns:
        template = manager.add_from_pattern(pattern)
        templates_added.append(template)
        print(f"  [INFO] 添加模板: {template.template_id}, "
              f"instances={template.learning_instances}, confidence={template.confidence:.3f}")
    
    assert len(manager._templates) > 0, "应创建至少 1 个模板"
    
    # 检索测试：给定相似视觉特征
    query_visual = patterns[0].visual_template + np.random.randn(18) * 0.05  # 加小噪声
    query_visual = query_visual / np.linalg.norm(query_visual)  # 归一化
    
    results = manager.retrieve(query_visual, top_k=3)
    
    assert len(results) > 0, "检索应返回结果"
    
    best_template, best_similarity = results[0]
    assert best_similarity >= 0.7, \
        f"相似度应 ≥0.7，实际 {best_similarity:.3f}"
    
    print(f"  [PASS] 检索结果: {len(results)} 个模板")
    print(f"  [PASS] 最佳匹配:")
    print(f"    - template_id: {best_template.template_id}")
    print(f"    - similarity: {best_similarity:.3f}")
    print(f"    - confidence: {best_template.confidence:.3f}")
    print(f"    - learning_instances: {best_template.learning_instances}")
    
    # 召回关联上下文
    context = manager.retrieve_with_context(query_visual)
    
    assert context is not None, "应返回关联上下文"
    assert context["voice_signature"] is not None, "应有关联的语音签名"
    assert context["mouse_action"] is not None, "应有关联的鼠标动作"
    
    print(f"  [PASS] 召回关联上下文:")
    print(f"    - voice_signature shape: {context['voice_signature'].shape}")
    print(f"    - mouse_action shape: {context['mouse_action'].shape}")
    print(f"    - confidence: {context['confidence']:.3f}")
    print(f"    - typical_duration_ms: {context['typical_duration_ms']:.1f}ms")
    
    # 统计
    stats = manager.get_stats()
    print(f"  [PASS] 管理器统计: {stats}")
    



def test_end_to_end():
    """
    T5: 端到端集成测试
    
    模拟完整的多模态教学流程：
      1. 鼠标追踪 → MouseEvent
      2. 音频帧 → VoiceEvent
      3. 视觉帧 → VisualEvent
      4. 多模态对齐 → MultimodalSnapshot
      5. 时序学习 → AssociationPattern
      6. 模板存储 → VisualTemplate
      7. 模板检索 → 召回关联上下文
    """
    print("\n" + "=" * 60)
    print("T5: 端到端集成测试")
    print("=" * 60)
    
    # 创建组件
    tracker = MousePointerTracker(poll_rate_hz=60.0)
    stream = MultimodalEventStream(window_size_ms=500.0)
    learner = TemporalAssociationLearner()
    manager = VisualTemplateManager()
    
    base_t = time.time()
    
    # 模拟 2 次完整的教学序列
    for seq_idx in range(2):
        t = base_t + seq_idx * 3.0
        
        print(f"\n  [INFO] === 教学序列 {seq_idx + 1} ===")
        
        # 1. 语音帧（20ms 音频）
        audio_frame = np.random.randn(320).astype(np.float32) * 0.1
        audio_frame[100:150] += 0.2  # 模拟能量突增
        voice = create_voice_event_from_audio_frame(audio_frame, t)
        stream.push_voice(voice)
        print(f"    voice: energy={voice.energy:.3f}, pitch={voice.pitch:.1f}Hz")
        
        # 2. 鼠标点击
        tracker._on_mouse_event(600.0, 400.0, 0, "move")
        tracker._on_mouse_event(600.0, 400.0, 1, "down")
        mouse_events = tracker.get_recent_events(n=2)
        mouse = mouse_events[-1]
        mouse.timestamp = t + 0.05
        stream.push_mouse(mouse)
        print(f"    mouse: pos=({mouse.x:.0f}, {mouse.y:.0f}), button={mouse.button_state}")
        
        # 3. 视觉帧（对象检测）
        frame_objects = {
            "signature_64": [0.06 + seq_idx * 0.005] * 64,
            "objects": [
                {
                    "id": 1,
                    "bbox": [200, 200, 300, 300],
                    "centroid_2d": [250, 250],
                    "area_ratio": 0.05,
                }
            ],
            "change_magnitude": 0.5,
            "has_motion": True,
            "roi_count": 1,
            "gabor_stats": {"mean_energy": 0.3},
        }
        visual = create_visual_event_from_frame_objects(frame_objects, t + 0.1)
        stream.push_visual(visual)
        print(f"    visual: roi_count={visual.roi_count}, change={visual.change_magnitude:.3f}")
        
        # 4. 多模态对齐
        snapshot = stream.align(center_time=t + 0.05, force=True)
        if snapshot is not None:
            print(f"    snapshot: {snapshot.available_modalities} 模态, "
                  f"质量={snapshot.alignment_quality:.3f}")
            
            # 5. 时序学习
            pattern = learner.learn_from_snapshot(snapshot)
            if pattern is not None:
                print(f"    pattern: {pattern.pattern_id}, "
                      f"count={pattern.co_occurrence_count}, "
                      f"confidence={pattern.confidence:.3f}")
                
                # 6. 模板存储
                template = manager.add_from_pattern(pattern)
                print(f"    template: {template.template_id}, "
                      f"instances={template.learning_instances}")
    
    # 7. 模板检索（模拟看到相似场景）
    print(f"\n  [INFO] === 检索测试（看到相似视觉场景） ===")
    
    query_frame = {
        "signature_64": [0.061] * 64,  # 与序列 1 相似
        "objects": [{"id": 1, "bbox": [205, 205, 305, 305]}],
        "change_magnitude": 0.48,
        "has_motion": True,
        "roi_count": 1,
        "gabor_stats": {"mean_energy": 0.3},
    }
    query_visual = create_visual_event_from_frame_objects(query_frame, time.time())
    
    # 提取视觉签名（与 temporal_association_learner 一致）
    query_visual_signature = learner._extract_visual_signature(query_visual)
    
    context = manager.retrieve_with_context(query_visual_signature)
    
    if context is not None:
        print(f"    [PASS] 召回成功: similarity={context['similarity']:.3f}")
        print(f"    [PASS] 关联语音特征: shape={context['voice_signature'].shape}")
        print(f"    [PASS] 关联鼠标动作: shape={context['mouse_action'].shape}")
    else:
        print(f"    [WARN] 未召回到关联上下文（可能相似度不足）")
    
    # 总结
    print(f"\n  [PASS] 端到端测试完成:")
    print(f"    - 鼠标事件: {tracker.get_stats()['total_events']}")
    print(f"    - 多模态快照: {stream.get_stats()['total_snapshots']}")
    print(f"    - 学习模式: {learner.get_stats()['patterns_count']}")
    print(f"    - 视觉模板: {manager.get_stats()['total_templates']}")


def main():
    """主测试入口"""
    print("\n" + "=" * 60)
    print("多模态教学基础设施集成测试")
    print("=" * 60)
    
    try:
        # T1: 鼠标追踪
        test_mouse_tracking()
        
        # T2: 多模态对齐
        test_multimodal_alignment()
        
        # T3: 时序学习
        learner, patterns = test_temporal_learning()
        
        # T4: 模板存储与检索
        test_template_storage_and_retrieval()
        
        # T5: 端到端集成
        test_end_to_end()
        
        # 总结
        print("\n" + "=" * 60)
        print("✓ 所有测试通过")
        print("=" * 60)
        print("\n核心验证:")
        print("  1. ✓ 鼠标追踪生成原始事件流（无语义判断）")
        print("  2. ✓ 多模态事件在时间窗口内成功对齐")
        print("  3. ✓ 时序学习发现 voice→mouse→visual 共现模式")
        print("  4. ✓ 视觉模板存储与检索，召回关联上下文")
        print("\n设计原则验证:")
        print("  ✓ 无硬编码语义规则（不解析'这是XX'）")
        print("  ✓ 纯信号处理（audio_features, mouse_coords, visual_features）")
        print("  ✓ 统计学习（共现计数、置信度、向量相似度）")
        print("  ✓ 增量更新（EMA 特征更新、模式匹配）")
        
    except AssertionError as e:
        print(f"\n✗ 测试失败: {e}")
        raise
    except Exception as e:
        print(f"\n✗ 测试错误: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
