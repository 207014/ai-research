"""
Audio capture integration for unified temporal timeline.

Wires AudioCapture (audio_io.py) into the multimodal event stream with monotonic
timestamps, creating audio segments that align with visual frames and actions.

Design:
- Captures 20ms audio frames at 16kHz from AudioCapture
- Buffers frames into larger segments (200ms default) for feature extraction
- Stamps each segment with monotonic nanosecond timestamps
- Pushes AudioPacket to the multimodal learning runtime
- No semantic extraction, transcription, or command detection

Thread safety:
- Audio capture runs in a daemon thread (from AudioCapture)
- Segment buffering and event emission are protected by locks
"""

import time
import threading
import uuid
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional, Callable

from audio_io import AudioCapture, SAMPLE_RATE, FRAME_SIZE, FRAME_DURATION
from screen_teaching_contracts import AudioPacket


@dataclass
class AudioFrameBuffer:
    """Buffers 20ms frames into larger segments for multimodal alignment."""
    frames: list[np.ndarray]
    start_mono_ns: int
    frame_count: int = 0
    
    def add_frame(self, frame: np.ndarray, mono_ns: int):
        """Add a 20ms frame to the buffer."""
        self.frames.append(frame.copy())
        self.frame_count += 1
    
    def to_packet(self, episode_id: str) -> AudioPacket:
        """Convert buffer to AudioPacket."""
        pcm = np.concatenate(self.frames).astype(np.float32)
        # Calculate end time from actual PCM duration
        duration_ns = int((len(pcm) / SAMPLE_RATE) * 1_000_000_000)
        end_mono_ns = self.start_mono_ns + duration_ns
        return AudioPacket(
            episode_id=episode_id,
            start_mono_ns=self.start_mono_ns,
            end_mono_ns=end_mono_ns,
            pcm=pcm,
            sample_rate=SAMPLE_RATE,
            metadata={"frame_count": self.frame_count}
        )
    
    def duration_ns(self, current_ns: int) -> int:
        """Return buffer duration in nanoseconds."""
        return current_ns - self.start_mono_ns


class AudioCaptureIntegration:
    """
    Integrates AudioCapture into the unified temporal timeline.
    
    Captures 20ms frames, buffers them into segments, and emits AudioPacket
    events with monotonic timestamps aligned to visual frames and actions.
    """
    
    def __init__(self, 
                 segment_duration_ms: float = 200.0,
                 clock_ns: Callable[[], int] = time.monotonic_ns):
        """
        Args:
            segment_duration_ms: Target segment duration (ms). Default 200ms = 10 frames.
            clock_ns: Monotonic clock function (for testing injection)
        """
        self.segment_duration_ms = segment_duration_ms
        self.segment_duration_ns = int(segment_duration_ms * 1_000_000)
        self._clock_ns = clock_ns
        
        # Unique session ID to avoid episode_id collisions across runtime instances
        self._session_id = uuid.uuid4().hex[:8]
        
        # Audio capture
        self._capture: Optional[AudioCapture] = None
        self._running = False
        
        # Segment buffering
        self._lock = threading.Lock()
        self._current_buffer: Optional[AudioFrameBuffer] = None
        self._segment_counter = 0
        self._frame_counter = 0
        
        # Event callback
        self._on_segment: Optional[Callable[[AudioPacket], None]] = None
        
        # Statistics
        self.total_frames_captured = 0
        self.total_segments_emitted = 0
        self.total_samples_captured = 0
        
    def start(self, 
              on_segment: Callable[[AudioPacket], None],
              device_id: Optional[int] = None):
        """
        Start audio capture and segment emission.
        
        Args:
            on_segment: Callback invoked when a segment is complete
            device_id: Audio input device ID (None = default)
        """
        if self._running:
            return
        
        self._on_segment = on_segment
        self._running = True
        
        # Initialize first buffer
        with self._lock:
            self._current_buffer = AudioFrameBuffer(
                frames=[],
                start_mono_ns=self._clock_ns()
            )
        
        # Start audio capture
        self._capture = AudioCapture(sample_rate=SAMPLE_RATE, frame_size=FRAME_SIZE)
        self._capture.start(callback=self._on_audio_frame, device_id=device_id)
    
    def stop(self):
        """Stop audio capture and flush any remaining buffer."""
        if not self._running:
            return
        
        self._running = False
        
        # Stop capture
        if self._capture:
            self._capture.stop()
            self._capture = None
        
        # Flush remaining buffer
        self._flush_buffer()
        
        self._on_segment = None
    
    def _on_audio_frame(self, frame: np.ndarray):
        """
        Callback invoked by AudioCapture for each 20ms frame.
        
        Buffers frames and emits segments when duration threshold is reached.
        """
        if not self._running:
            return
        
        mono_ns = self._clock_ns()
        
        with self._lock:
            if self._current_buffer is None:
                self._current_buffer = AudioFrameBuffer(
                    frames=[],
                    start_mono_ns=mono_ns
                )
            
            self._current_buffer.add_frame(frame, mono_ns)
            self._frame_counter += 1
            self.total_frames_captured += 1
            self.total_samples_captured += len(frame)
            
            # Check if segment is complete
            buffer_duration_ns = self._current_buffer.duration_ns(mono_ns)
            
            if buffer_duration_ns >= self.segment_duration_ns:
                self._emit_segment(mono_ns)
    
    def _emit_segment(self, current_mono_ns: int):
        """Emit current buffer as AudioPacket (caller must hold lock)."""
        if self._current_buffer is None or len(self._current_buffer.frames) == 0:
            return
        
        # Use session_id to make episode_id unique across runtime instances
        episode_id = f"audio_{self._session_id}_{self._segment_counter:06d}"
        self._segment_counter += 1
        
        try:
            packet = self._current_buffer.to_packet(episode_id)
            
            # Reset buffer for next segment (use current time as new start)
            self._current_buffer = AudioFrameBuffer(
                frames=[],
                start_mono_ns=current_mono_ns
            )
            
            self.total_segments_emitted += 1
            
            # Prepare callback outside lock
            callback = self._on_segment
            
        except Exception as e:
            # Reset buffer even on error to avoid stuck state
            self._current_buffer = AudioFrameBuffer(
                frames=[],
                start_mono_ns=current_mono_ns
            )
            print(f"[WARN] Failed to create audio packet: {e}")
            import traceback
            traceback.print_exc()
            return
        
        # Release lock before invoking callback to avoid deadlock
        self._lock.release()
        try:
            if callback:
                callback(packet)
        except Exception as e:
            print(f"[WARN] Audio segment callback failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._lock.acquire()
    
    def _flush_buffer(self):
        """Flush any remaining buffered frames as a final segment."""
        with self._lock:
            if self._current_buffer and len(self._current_buffer.frames) > 0:
                mono_ns = self._clock_ns()
                self._emit_segment(mono_ns)
            self._current_buffer = None
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    def get_stats(self) -> dict:
        """Get capture statistics."""
        with self._lock:
            return {
                "running": self._running,
                "total_frames_captured": self.total_frames_captured,
                "total_segments_emitted": self.total_segments_emitted,
                "total_samples_captured": self.total_samples_captured,
                "sample_rate": SAMPLE_RATE,
                "frame_size": FRAME_SIZE,
                "segment_duration_ms": self.segment_duration_ms,
                "expected_frames_per_segment": int(self.segment_duration_ms / (FRAME_DURATION * 1000)),
            }


__all__ = ["AudioCaptureIntegration", "AudioFrameBuffer"]
