"""
独立屏幕教学训练循环：完整的感知-动作-验证-学习闭环

直接在真实桌面运行：
- 真实屏幕捕获（dxcam）
- GPU 视觉前端（gray + gabor）
- 虚拟动作执行器 + 像素验证
- 真实麦克风音频采集
- 统一事件日志
"""
import time
import argparse
from pathlib import Path
from typing import Optional
from persistent_gpu_visual import PersistentGPUVisualPipeline, AsyncGPUVisualThread
from unified_event_logger import UnifiedEventLogger
from unified_perception_contracts import VisualFrame, AudioSegment, ActionRecord, VerificationEvidence
from action_executor import ActionExecutor, ActionType
from audio_io import AudioCapture
from audio_auto_gain import AutomaticGainControl
from multimodal_event_stream import MultimodalEventStream
from temporal_association_learner import TemporalAssociationLearner
from visual_template_manager import VisualTemplateManager
from pinyin_char_learner import PinyinCharLearner
import numpy as np

try:
    import dxcam
except ImportError:
    dxcam = None


class ScreenTeachingTrainingLoop:
    """
    独立的屏幕教学训练循环
    
    核心流程：
    1. 真实屏幕捕获（dxcam 60 FPS）
    2. GPU 视觉前端处理最新帧（15 FPS）
    3. 虚拟动作执行 + 像素验证
    4. 真实麦克风音频持续采集
    5. 所有事件写入统一日志
    """
    
    def __init__(
        self,
        log_dir: Path,
        width: int = None,
        height: int = None,
        enable_real_capture: bool = True,
        enable_audio: bool = True,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 统一事件日志器
        self.logger = UnifiedEventLogger(self.log_dir / "events")
        
        # 真实屏幕捕获（先初始化以获取分辨率）
        self.camera = None
        self.enable_real_capture = enable_real_capture
        if enable_real_capture:
            if dxcam is None:
                raise RuntimeError("dxcam not available, cannot enable real capture")
            self.camera = dxcam.create(output_color="BGRA")
            # 使用实际屏幕分辨率
            if width is None:
                width = self.camera.width
            if height is None:
                height = self.camera.height
            print(f"[Capture] dxcam initialized: {width}x{height}")
        else:
            # 模拟捕获时使用传入或默认分辨率
            if width is None:
                width = 1920
            if height is None:
                height = 1080
            print(f"[Capture] Synthetic mode: {width}x{height}")
        
        # GPU 视觉流水线（使用实际分辨率）
        self.visual_pipeline = PersistentGPUVisualPipeline(width, height, ring_size=4)
        self.visual_thread = AsyncGPUVisualThread(self.visual_pipeline)
        
        # 虚拟动作执行器
        self.action_executor = ActionExecutor(
            real_injection_enabled=False,  # 默认只用虚拟键鼠，不污染用户输入
        )
        
        # 音频捕获 + 自动增益控制
        self.audio_capture = None
        self.agc = None
        self.enable_audio = enable_audio
        if enable_audio:
            try:
                # AudioCapture() 不需要 device_name 参数
                self.audio_capture = AudioCapture()
                # 初始化 AGC：目标 RMS 0.05，最大增益 5000x
                self.agc = AutomaticGainControl(
                    target_rms=0.05,
                    min_gain=1.0,
                    max_gain=5000.0,
                    attack_time=0.1,
                    release_time=1.0,
                    sample_rate=16000,
                )
                print(f"[Audio] Capture + AGC initialized (target_rms=0.05, max_gain=5000x)")
            except Exception as e:
                print(f"[Audio] Failed to initialize: {e}")
                self.enable_audio = False
        
        # 多模态学习系统
        self.multimodal_stream = MultimodalEventStream()
        self.temporal_learner = TemporalAssociationLearner()
        self.template_manager = VisualTemplateManager()
        
        # 拼音学习器
        self.pinyin_learner = PinyinCharLearner(dataset_dir="pinyin_chars_data")
        try:
            self.pinyin_learner.load_dataset()
            self.pinyin_learner.learn_all(repeat=5)
            print(f"[Pinyin] 学习完成: {len(self.pinyin_learner.all_pinyins)} 个拼音")
        except Exception as e:
            print(f"[Pinyin] 加载失败: {e}")
            self.pinyin_learner = None
        
        print(f"[Learning] Multimodal stream + temporal learner + template manager + pinyin learner initialized")
        
        # 统计
        self.frame_count = 0
        self.action_count = 0
        self.audio_count = 0
        self.learning_count = 0
        self.pattern_count = 0
        self.start_time_ns = None
        self._last_capture_pixels = None
        
        # 音频统计（用于诊断 AGC 效果）
        self.raw_audio_rms_sum = 0.0
        self.boosted_audio_rms_sum = 0.0
        self.audio_gain_sum = 0.0
    
    def start(self):
        """启动训练循环"""
        print(f"[Training] Starting screen teaching training loop")
        print(f"[Training] Log dir: {self.log_dir}")
        print(f"[Training] GPU backend: {self.visual_pipeline.backend_name}")
        print(f"[Training] Backend healthy: {self.visual_pipeline.backend_healthy}")
        print(f"[Training] Real capture: {self.enable_real_capture}")
        print(f"[Training] Audio: {self.enable_audio}")
        
        self.start_time_ns = time.monotonic_ns()
        
        # 启动 GPU 视觉处理线程
        self.visual_thread.start()
        
        # 启动音频捕获
        if self.audio_capture:
            self.audio_capture.start()
        
        print(f"[Training] All subsystems started")
    
    def capture_and_feed_frame(self) -> Optional[str]:
        """
        捕获并喂入新帧
        
        返回 frame_id，如果捕获失败返回 None
        """
        t_start = time.perf_counter()
        
        mono_ns = time.monotonic_ns()
        frame_id = f"frame_{self.frame_count}"
        
        t0 = time.perf_counter()
        # 捕获屏幕
        if self.camera:
            pixels = self.camera.grab()
            if pixels is None:
                if self.frame_count < 3:  # 只打印前几次
                    print(f"[Warning] Frame {self.frame_count}: dxcam.grab() returned None")
                return None
            t1 = time.perf_counter()
            
            # 如果 GPU 支持完整流水线，直接传 uint8（零拷贝）
            if hasattr(self.visual_pipeline, 'gpu_full_pipeline') and self.visual_pipeline.gpu_full_pipeline:
                # 保持 uint8，让 GPU 处理
                pass
            else:
                # 回退：CPU 转 float32
                if pixels.dtype == np.uint8:
                    if not hasattr(self, '_frame_buffer') or self._frame_buffer.shape != pixels.shape:
                        self._frame_buffer = np.empty(pixels.shape, dtype=np.float32)
                    np.multiply(pixels, 1.0/255.0, out=self._frame_buffer, casting='unsafe')
                    pixels = self._frame_buffer
            t2 = time.perf_counter()
        else:
            t1 = t0
            rng = np.random.default_rng(self.frame_count)
            pixels = rng.random((1080, 1920, 4), dtype=np.float32)
            t2 = time.perf_counter()
        
        self._last_capture_pixels = pixels
        
        t3 = time.perf_counter()
        # 送入 GPU 视觉线程
        self.visual_thread.feed_frame(pixels, frame_id, mono_ns)
        t4 = time.perf_counter()
        
        # 异步记录到事件日志
        visual_frame = VisualFrame(
            frame_id=frame_id,
            mono_ns=mono_ns,
            width=pixels.shape[1],
            height=pixels.shape[0],
            color_format="BGRA",
            source="dxcam" if self.camera else "synthetic",
        )
        self.logger.log_visual(visual_frame)
        
        # 推送视觉事件到多模态流
        from multimodal_event_stream import create_visual_event_from_frame_objects
        from visual_learner_v2 import FrameObjects
        # 创建简单的视觉事件（暂不等待 GPU 视觉结果）
        frame_objects_dict = {
            "objects": [],
            "signature_64": [0.0] * 64,
            "change_magnitude": 0.0,
            "has_motion": False,
            "roi_count": 0,
            "gabor_stats": {},
            "frame_ts": mono_ns / 1e9,
        }
        visual_event = create_visual_event_from_frame_objects(
            frame_objects_dict,
            timestamp=mono_ns / 1e9,
            frame_ref=frame_id
        )
        self.multimodal_stream.push_visual(visual_event)
        
        t5 = time.perf_counter()
        
        self.frame_count += 1
        
        # 诊断输出（每 100 帧）
        if self.frame_count % 100 == 0:
            print(f"[Timing] grab={((t1-t0)*1000):.1f}ms convert={((t2-t1)*1000):.1f}ms feed={((t4-t3)*1000):.1f}ms log={((t5-t4)*1000):.1f}ms total={((t5-t_start)*1000):.1f}ms")
        
        return frame_id
    
    def execute_action(self, action_type: ActionType, parameters: dict = None) -> dict:
        """
        执行虚拟动作并获取像素验证
        
        返回：
        {
            "action_id": str,
            "verification": VerificationEvidence,
            "action_result": dict,
        }
        """
        if parameters is None:
            parameters = {}
        
        mono_ns = time.monotonic_ns()
        action_id = f"action_{self.action_count}"
        
        # 执行动作并获取像素验证
        action_result = self.action_executor.execute_action(action_type, parameters)
        
        # 记录动作
        action_record = ActionRecord(
            action_id=action_id,
            mono_ns=mono_ns,
            action_code=action_type.value if isinstance(action_type.value, int) else hash(action_type.value) % 10000,
            parameters=parameters,
            before_frame_id=str(action_result.verification.frame_id_before) if action_result.verification and action_result.verification.frame_id_before else None,
            after_frame_id=str(action_result.verification.frame_id_after) if action_result.verification and action_result.verification.frame_id_after else None,
        )
        self.logger.log_action(action_record)
        
        # 推送鼠标/键盘事件到多模态流
        if action_type == ActionType.MOUSE_MOVE:
            from virtual_mouse import MouseDeltaEvent, MovementPattern
            mouse_event = MouseDeltaEvent(
                delta_x=parameters.get("delta_x", 0.0),
                delta_y=parameters.get("delta_y", 0.0),
                buttons=[],
                timestamp=mono_ns / 1e9,
                velocity=0.0,
                direction=0.0,
                acceleration=0.0,
                pattern=MovementPattern.STATIONARY,
                sequence_id=self.action_count,
            )
            self.multimodal_stream.push_mouse(mouse_event)
        elif action_type in (ActionType.KEY_UP, ActionType.KEY_DOWN, ActionType.KEY_LEFT, ActionType.KEY_RIGHT, ActionType.KEY_SPACE):
            from virtual_keyboard import VirtualKeyEvent, KeyCode, KeyState
            key_map = {
                ActionType.KEY_UP: KeyCode.UP,
                ActionType.KEY_DOWN: KeyCode.DOWN,
                ActionType.KEY_LEFT: KeyCode.LEFT,
                ActionType.KEY_RIGHT: KeyCode.RIGHT,
                ActionType.KEY_SPACE: KeyCode.SPACE,
            }
            key_code = key_map.get(action_type, KeyCode.SPACE)
            keyboard_event = VirtualKeyEvent(
                key_code=key_code.value,
                key_name=key_code.name,
                state=KeyState.PRESSED,
                modifiers={"shift": False, "ctrl": False, "alt": False, "win": False},
                timestamp=mono_ns / 1e9,
                sequence_id=self.action_count,
            )
            self.multimodal_stream.push_keyboard(keyboard_event)
        
        # verification 已包含在 action_result 中，不需要单独记录
        # （logger 的 verification 序列化期望 action_id 字段，但 VerificationEvidence 没有）
        
        self.action_count += 1
        
        return {
            "action_id": action_id,
            "verification": action_result.verification,
            "action_result": action_result,
        }
    
    def get_audio_segments(self) -> list:
        """获取音频段（如果启用）并应用 AGC"""
        if not self.audio_capture or not self.audio_capture.is_running:
            return []
        
        # 读取最新音频帧
        audio_frames = self.audio_capture.read_latest(n_frames=10)
        if audio_frames is None or len(audio_frames) == 0:
            return []
        
        segments = []
        mono_ns = time.monotonic_ns()
        duration_ns = int(len(audio_frames) * 20e6)  # 每帧 20ms
        
        # 合并音频帧为单个 PCM 数组
        combined_audio = np.concatenate(audio_frames) if len(audio_frames) > 1 else audio_frames[0]
        
        # 应用 AGC 增益
        raw_rms = np.sqrt(np.mean(combined_audio ** 2))
        boosted_audio = self.agc.process(combined_audio) if self.agc else combined_audio
        boosted_rms = np.sqrt(np.mean(boosted_audio ** 2))
        gain_applied = boosted_rms / raw_rms if raw_rms > 1e-9 else 1.0
        
        # 累积统计
        self.raw_audio_rms_sum += raw_rms
        self.boosted_audio_rms_sum += boosted_rms
        self.audio_gain_sum += gain_applied
        
        # 诊断输出（每 50 个音频段）
        if self.audio_count % 50 == 0 and self.audio_count > 0:
            avg_raw = self.raw_audio_rms_sum / self.audio_count
            avg_boosted = self.boosted_audio_rms_sum / self.audio_count
            avg_gain = self.audio_gain_sum / self.audio_count
            print(f"[Audio Stats] raw_rms={avg_raw:.6f} boosted_rms={avg_boosted:.6f} avg_gain={avg_gain:.1f}x threshold=0.02")
        
        # 记录音频段（只记录元数据，PCM 暂不持久化）
        audio_segment = AudioSegment(
            segment_id=f"audio_{self.audio_count}",
            start_ns=mono_ns - duration_ns,
            end_ns=mono_ns,
            sample_rate=16000,
            channels=1,
            dtype="float32",
            pcm_ref=None,  # 暂不持久化 PCM
        )
        self.logger.log_audio(audio_segment)
        
        # 推送音频事件到多模态流（使用增强后的音频）
        from multimodal_event_stream import create_voice_event_from_audio_frame
        voice_event = create_voice_event_from_audio_frame(
            audio_frame=boosted_audio,  # 使用 AGC 增强后的音频
            timestamp=mono_ns / 1e9,
            sample_rate=16000,
        )
        self.multimodal_stream.push_voice(voice_event)
        
        segments.append(audio_segment)
        self.audio_count += 1
        
        return segments
    
    def align_and_learn(self):
        """
        多模态对齐与时序学习
        
        从事件流中对齐最新的 voice/mouse/keyboard/visual 事件，
        并进行时序关联学习
        """
        # 对齐所有模态事件（500ms 窗口）
        snapshots = self.multimodal_stream.align_all()
        
        if not snapshots:
            return
        
        # 对每个对齐的快照进行时序学习
        for snapshot in snapshots:
            # 拼音识别（如果快照里有语音）
            if snapshot.voice is not None and self.pinyin_learner is not None:
                # 提取语音的原始 PCM（从 voice_event 的 raw_audio）
                if hasattr(snapshot.voice, 'raw_audio') and snapshot.voice.raw_audio is not None:
                    try:
                        # 识别拼音
                        results = self.pinyin_learner.recognize_pinyin(snapshot.voice.raw_audio, top_k=3)
                        if results:
                            pinyin, similarity, chars = results[0]
                            # 每10个语音快照输出一次识别结果
                            if self.learning_count % 10 == 0:
                                print(f"[Pinyin] {pinyin} ({similarity:.2f}) → {', '.join(chars[:5])}")
                    except Exception as e:
                        if self.learning_count < 5:  # 只打印前几次错误
                            print(f"[Pinyin] 识别失败: {e}")
            
            # 学习时序关联模式
            self.temporal_learner.learn_from_snapshot(snapshot)
            self.learning_count += 1
        
        # 获取新发现的稳定模式
        patterns = self.temporal_learner.get_patterns(min_confidence=0.5)
        
        # 将稳定模式转为视觉模板并持久化
        for pattern in patterns:
            if pattern.confidence >= 0.7 and pattern.co_occurrence_count >= 3:
                # 为高置信度模式创建视觉模板
                try:
                    # 使用视觉特征作为模板
                    template_name = f"pattern_{self.pattern_count}"
                    self.template_manager.add_template(
                        name=template_name,
                        feature_vec=pattern.visual_template,
                        metadata={
                            "confidence": pattern.confidence,
                            "observations": pattern.co_occurrence_count,
                            "voice_signature_shape": pattern.voice_signature.shape if pattern.voice_signature is not None else None,
                        }
                    )
                    self.pattern_count += 1
                except Exception as e:
                    # 模板添加失败不阻塞学习
                    if self.pattern_count < 5:  # 只打印前几次错误
                        print(f"[Learning] Template add failed: {e}")
        
        # 定期输出学习统计
        if self.learning_count % 100 == 0:
            patterns = self.temporal_learner.get_patterns(min_confidence=0.5)
            debug_stats = self.temporal_learner.get_debug_stats()
            print(f"[Learning] Snapshots: {self.learning_count}, Patterns: {len(patterns)}, Templates: {self.pattern_count}")
            if self.learning_count % 1000 == 0:
                print(f"[Learning Debug] no_action={debug_stats['no_action']}, no_voice={debug_stats['no_voice']}, no_visual={debug_stats['no_visual']}, created={debug_stats['patterns_created']}, threshold={debug_stats['voice_threshold']:.6f}")
    
    def get_stats(self) -> dict:
        """获取训练统计"""
        elapsed_ns = time.monotonic_ns() - self.start_time_ns
        elapsed_s = elapsed_ns / 1e9
        
        visual_stats = self.visual_pipeline.get_stats()
        logger_stats = self.logger.get_stats()
        
        stats = {
            "elapsed_s": elapsed_s,
            "frames_captured": self.frame_count,
            "frames_processed": visual_stats["processed_frames"],
            "actions_executed": self.action_count,
            "audio_segments": self.audio_count,
            "capture_fps": self.frame_count / elapsed_s if elapsed_s > 0 else 0,
            "visual_fps": visual_stats["processed_frames"] / elapsed_s if elapsed_s > 0 else 0,
            "avg_gpu_ms": visual_stats["avg_gpu_ms"],
            "backend": visual_stats["backend"],
            "logger_events": logger_stats["total_events"],
            "learning_snapshots": self.learning_count,
            "discovered_patterns": self.pattern_count,
        }
        
        # 添加音频 AGC 统计
        if self.audio_count > 0:
            stats["avg_raw_rms"] = self.raw_audio_rms_sum / self.audio_count
            stats["avg_boosted_rms"] = self.boosted_audio_rms_sum / self.audio_count
            stats["avg_gain"] = self.audio_gain_sum / self.audio_count
        
        return stats
    
    def stop(self):
        """停止训练循环"""
        print(f"[Training] Stopping...")
        
        # 停止音频
        if self.audio_capture:
            self.audio_capture.stop()
        
        # 停止视觉
        self.visual_thread.stop()
        self.visual_pipeline.shutdown()
        
        # 停止捕获
        if self.camera:
            del self.camera
        
        stats = self.get_stats()
        print(f"[Training] Final stats:")
        print(f"  Elapsed: {stats['elapsed_s']:.1f}s")
        print(f"  Captured: {stats['frames_captured']} frames ({stats['capture_fps']:.1f} FPS)")
        print(f"  Processed: {stats['frames_processed']} frames ({stats['visual_fps']:.1f} FPS)")
        print(f"  Actions: {stats['actions_executed']}")
        print(f"  Audio segments: {stats['audio_segments']}")
        if 'avg_raw_rms' in stats:
            print(f"  Audio raw RMS: {stats['avg_raw_rms']:.6f}")
            print(f"  Audio boosted RMS: {stats['avg_boosted_rms']:.6f}")
            print(f"  Audio avg gain: {stats['avg_gain']:.1f}x")
        print(f"  Avg GPU: {stats['avg_gpu_ms']:.2f} ms")
        print(f"  Backend: {stats['backend']}")
        print(f"  Logger events: {stats['logger_events']}")
        print(f"  Learning snapshots: {stats['learning_snapshots']}")
        print(f"  Discovered patterns: {stats['discovered_patterns']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0, help="Training duration")
    parser.add_argument("--log-dir", type=str, default="./training_logs", help="Event log directory")
    parser.add_argument("--no-capture", action="store_true", help="Disable real screen capture (synthetic frames)")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio capture")
    parser.add_argument("--action-interval", type=float, default=2.0, help="Seconds between random actions")
    args = parser.parse_args()
    
    print(f"=== 通用智能 Screen Teaching Training Loop ===")
    print(f"Duration: {args.seconds}s")
    print(f"Real capture: {not args.no_capture}")
    print(f"Audio: {not args.no_audio}")
    print(f"Action interval: {args.action_interval}s")
    print()
    
    loop = ScreenTeachingTrainingLoop(
        log_dir=Path(args.log_dir),
        enable_real_capture=not args.no_capture,
        enable_audio=not args.no_audio,
    )
    
    try:
        loop.start()
        
        # 主循环：持续捕获帧 + 定期执行随机动作
        target_fps = 30  # 捕获目标 FPS
        frame_interval = 1.0 / target_fps
        
        next_action_time = time.time() + args.action_interval
        end_time = time.time() + args.seconds
        
        # 定义可用的测试动作
        test_actions = [
            (ActionType.KEY_UP, {}),
            (ActionType.KEY_DOWN, {}),
            (ActionType.KEY_LEFT, {}),
            (ActionType.KEY_RIGHT, {}),
            (ActionType.KEY_SPACE, {}),
            (ActionType.MOUSE_MOVE, {"delta_x": 10, "delta_y": 0}),
            (ActionType.MOUSE_MOVE, {"delta_x": -10, "delta_y": 0}),
            (ActionType.MOUSE_MOVE, {"delta_x": 0, "delta_y": 10}),
            (ActionType.MOUSE_MOVE, {"delta_x": 0, "delta_y": -10}),
            (ActionType.NOOP, {}),
        ]
        
        action_index = 0
        
        while time.time() < end_time:
            t_loop_start = time.perf_counter()
            
            # 捕获帧
            frame_id = loop.capture_and_feed_frame()
            t1 = time.perf_counter()
            
            # 定期执行动作
            if time.time() >= next_action_time and frame_id:
                action_type, params = test_actions[action_index % len(test_actions)]
                result = loop.execute_action(action_type, params)
                
                verified = result["verification"].status.value
                print(f"[Action {action_index}] {action_type.value} -> {verified}")
                
                action_index += 1
                next_action_time = time.time() + args.action_interval
            elif time.time() >= next_action_time and not frame_id:
                # 诊断：动作时间到了但没有 frame_id
                if action_index == 0:  # 只打印第一次
                    print(f"[Warning] Action ready but frame_id is None")
            t2 = time.perf_counter()
            
            # 采集音频段
            if loop.enable_audio:
                loop.get_audio_segments()
            t3 = time.perf_counter()
            
            # 多模态对齐与学习
            loop.align_and_learn()
            t4 = time.perf_counter()
            
            # 诊断输出（每 100 帧）
            if loop.frame_count % 100 == 0:
                print(f"[Loop] capture={(t1-t_loop_start)*1000:.1f}ms action={(t2-t1)*1000:.1f}ms audio={(t3-t2)*1000:.1f}ms learn={(t4-t3)*1000:.1f}ms total={(t4-t_loop_start)*1000:.1f}ms")
            
            # 全速运行，无帧率限制
    
    except KeyboardInterrupt:
        print("\n[Training] Interrupted by user")
    finally:
        loop.stop()


if __name__ == "__main__":
    main()
