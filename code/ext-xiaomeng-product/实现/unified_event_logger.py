"""
统一事件日志器：持久化视觉、听觉、动作、验证的完整时间线

设计要点：
- 追加写，不修改已写入事件
- 每个事件带不可变序列号和单调时间戳
- 大帧和长音频段保存为独立 blob，事件记录只保存引用
- 支持按时间窗口检索
- 支持跨会话恢复
"""
import json
import time
import threading
from pathlib import Path
from typing import Optional, Iterator
from collections import deque
from unified_perception_contracts import (
    UnifiedEvent,
    VisualFrame,
    AudioSegment,
    ActionRecord,
    VerificationEvidence,
)


class UnifiedEventLogger:
    """
    统一事件日志器
    
    写入：线程安全的追加写
    读取：按时间范围或事件类型过滤
    持久化：JSON Lines 格式 + 独立 blob 文件
    """
    
    def __init__(self, log_dir: Path, max_memory_events: int = 10000):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.events_file = self.log_dir / "events.jsonl"
        self.blobs_dir = self.log_dir / "blobs"
        self.blobs_dir.mkdir(exist_ok=True)
        
        self._lock = threading.Lock()
        self._sequence = 0
        self._memory_ring = deque(maxlen=max_memory_events)
        
        # 批量写入优化：避免每次事件都打开/关闭文件
        self._file_handle = open(self.events_file, "a", encoding="utf-8", buffering=8192)
        self._write_buffer: list[str] = []
        self._buffer_size = 100  # 每 100 条批量写入
        self._last_flush = time.monotonic()
        
        # 恢复已有序列号
        if self.events_file.exists():
            # 需要用另一个句柄读取
            with open(self.events_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        seq = record.get("sequence", 0)
                        self._sequence = max(self._sequence, seq)
                    except Exception:
                        pass
            self._sequence += 1
    
    def log_visual(self, frame: VisualFrame) -> str:
        """记录视觉帧事件"""
        event = UnifiedEvent(
            event_id=f"evt_{self._next_seq()}",
            mono_ns=frame.mono_ns,
            visual=frame,
        )
        return self._append(event)
    
    def log_audio(self, segment: AudioSegment) -> str:
        """记录音频段事件"""
        event = UnifiedEvent(
            event_id=f"evt_{self._next_seq()}",
            mono_ns=segment.start_ns,
            audio=segment,
        )
        return self._append(event)
    
    def log_action(self, action: ActionRecord) -> str:
        """记录动作事件"""
        event = UnifiedEvent(
            event_id=f"evt_{self._next_seq()}",
            mono_ns=action.mono_ns,
            action=action,
        )
        return self._append(event)
    
    def log_verification(self, evidence: VerificationEvidence, action_mono_ns: int) -> str:
        """记录验证证据事件"""
        event = UnifiedEvent(
            event_id=f"evt_{self._next_seq()}",
            mono_ns=action_mono_ns,
            verification=evidence,
        )
        return self._append(event)
    
    def query_window(
        self,
        start_ns: int,
        end_ns: int,
        modalities: Optional[set[str]] = None,
    ) -> list[UnifiedEvent]:
        """
        查询指定时间窗口内的事件
        
        modalities: {"visual", "audio", "action", "verification"} 的子集
        """
        if modalities is None:
            modalities = {"visual", "audio", "action", "verification"}
        
        results = []
        with self._lock:
            for event in self._memory_ring:
                if start_ns <= event.mono_ns <= end_ns:
                    if "visual" in modalities and event.visual is not None:
                        results.append(event)
                    elif "audio" in modalities and event.audio is not None:
                        results.append(event)
                    elif "action" in modalities and event.action is not None:
                        results.append(event)
                    elif "verification" in modalities and event.verification is not None:
                        results.append(event)
        
        return results
    
    def _next_seq(self) -> int:
        with self._lock:
            seq = self._sequence
            self._sequence += 1
            return seq
    
    def _append(self, event: UnifiedEvent) -> str:
        """追加事件到日志文件和内存环"""
        record = {
            "sequence": self._sequence - 1,
            "event_id": event.event_id,
            "mono_ns": event.mono_ns,
        }
        
        if event.visual is not None:
            record["visual"] = {
                "frame_id": event.visual.frame_id,
                "width": event.visual.width,
                "height": event.visual.height,
                "color_format": event.visual.color_format,
                "source": event.visual.source,
                "pixels_ref": event.visual.pixels_ref,
            }
        
        if event.audio is not None:
            record["audio"] = {
                "segment_id": event.audio.segment_id,
                "start_ns": event.audio.start_ns,
                "end_ns": event.audio.end_ns,
                "sample_rate": event.audio.sample_rate,
                "channels": event.audio.channels,
                "dtype": event.audio.dtype,
                "pcm_ref": event.audio.pcm_ref,
                "features": event.audio.features,
            }
        
        if event.action is not None:
            record["action"] = {
                "action_id": event.action.action_id,
                "action_code": event.action.action_code,
                "parameters": event.action.parameters,
                "before_frame_id": event.action.before_frame_id,
                "after_frame_id": event.action.after_frame_id,
                "authorization_ref": event.action.authorization_ref,
            }
        
        if event.verification is not None:
            record["verification"] = {
                "action_id": event.verification.action_id,
                "before_frame_id": event.verification.before_frame_id,
                "after_frame_id": event.verification.after_frame_id,
                "change_magnitude": event.verification.change_magnitude,
                "changed_regions": event.verification.changed_regions,
                "observable_change": event.verification.observable_change,
                "verification_status": event.verification.verification_status,
            }
        
        with self._lock:
            # 批量写入缓冲区
            self._write_buffer.append(json.dumps(record, ensure_ascii=False) + "\n")
            
            # 每 100 条或超过 1 秒批量写入磁盘
            now = time.monotonic()
            should_flush = (len(self._write_buffer) >= self._buffer_size or 
                           (now - self._last_flush) > 1.0)
            
            if should_flush:
                self._file_handle.writelines(self._write_buffer)
                self._file_handle.flush()
                self._write_buffer.clear()
                self._last_flush = now
            
            self._memory_ring.append(event)
        
        return event.event_id
    
    def close(self):
        """关闭日志器，刷新剩余缓冲区"""
        with self._lock:
            if self._write_buffer:
                self._file_handle.writelines(self._write_buffer)
                self._write_buffer.clear()
            self._file_handle.close()
    
    def get_stats(self) -> dict:
        """获取日志统计"""
        with self._lock:
            visual_count = sum(1 for e in self._memory_ring if e.visual is not None)
            audio_count = sum(1 for e in self._memory_ring if e.audio is not None)
            action_count = sum(1 for e in self._memory_ring if e.action is not None)
            verification_count = sum(1 for e in self._memory_ring if e.verification is not None)
            
            return {
                "total_events": len(self._memory_ring),
                "visual_events": visual_count,
                "audio_events": audio_count,
                "action_events": action_count,
                "verification_events": verification_count,
                "sequence": self._sequence,
                "log_file": str(self.events_file),
            }


__all__ = ["UnifiedEventLogger"]
