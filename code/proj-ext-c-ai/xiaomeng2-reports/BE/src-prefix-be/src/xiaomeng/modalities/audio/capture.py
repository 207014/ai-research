"""Real Windows microphone and WASAPI loopback capture.

This module is deliberately an adapter only: it never creates audio when a
device is unavailable.  The adapter is stopped by default and may be attached
to the runtime organ registry when the user grants the corresponding scope.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np

from xiaomeng.environments.screen_contracts import AudioPacket

try:
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover - scipy is a project dependency, but optional at import time
    resample_poly = None

SAMPLE_RATE = 16_000
DEFAULT_BLOCK_FRAMES = 320  # 20 ms at the learning rate
CaptureSource = Literal["microphone", "loopback"]


class CaptureState(str, Enum):
    DISABLED = "DISABLED"
    UNAVAILABLE = "UNAVAILABLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class AudioDevice:
    source: CaptureSource
    name: str
    backend: str
    identifier: str
    sample_rate: int
    channels: int
    is_default: bool = False


@dataclass(frozen=True)
class CaptureStatus:
    source: CaptureSource
    state: CaptureState
    backend: str | None
    device: str | None
    error: str | None
    packets: int
    dropped_packets: int
    reconnects: int
    real_samples: int

    @property
    def device_id(self) -> str | None:
        """Compatibility alias for runtime status consumers."""
        return self.device


def _mono(values: Any) -> np.ndarray:
    data = np.asarray(values, dtype=np.float32)
    if data.ndim == 1:
        return np.ascontiguousarray(data)
    if data.ndim != 2 or data.shape[1] < 1:
        raise ValueError("audio backend returned an invalid frame shape")
    return np.ascontiguousarray(data.mean(axis=1, dtype=np.float32))


def _resample(values: np.ndarray, rate: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if rate == SAMPLE_RATE:
        return np.ascontiguousarray(values)
    if rate <= 0:
        raise ValueError("audio backend returned an invalid sample rate")
    if resample_poly is None:
        # This path remains real-device data, but is intentionally conservative.
        count = max(1, round(values.size * SAMPLE_RATE / rate))
        indexes = np.linspace(0, values.size - 1, count).astype(np.int64)
        return np.ascontiguousarray(values[indexes])
    return np.ascontiguousarray(resample_poly(values.astype(np.float64), SAMPLE_RATE, rate).astype(np.float32))


def enumerate_devices(source: CaptureSource | None = None) -> tuple[AudioDevice, ...]:
    """Enumerate physical endpoints; failures return an empty tuple."""
    found: list[AudioDevice] = []
    try:
        import soundcard as sc

        if source in (None, "microphone"):
            for mic in sc.all_microphones(include_loopback=False):
                found.append(AudioDevice("microphone", str(mic.name), "soundcard-wasapi", str(mic.name), SAMPLE_RATE, 2, mic == sc.default_microphone()))
        if source in (None, "loopback"):
            default_name = str(sc.default_speaker().name)
            for mic in sc.all_microphones(include_loopback=True):
                if getattr(mic, "isloopback", False):
                    found.append(AudioDevice("loopback", str(mic.name), "soundcard-wasapi-loopback", str(mic.name), SAMPLE_RATE, 2, str(mic.name) == default_name))
        if found:
            return tuple(found)
    except Exception:
        pass
    try:
        import sounddevice as sd
        for index, dev in enumerate(sd.query_devices()):
            name = str(dev.get("name", ""))
            channels = int(dev.get("max_input_channels", 0) or 0)
            if source in (None, "microphone") and channels:
                found.append(AudioDevice("microphone", name, "sounddevice", str(index), int(dev.get("default_samplerate", SAMPLE_RATE)), channels, index == sd.default.device[0]))
    except Exception:
        pass
    return tuple(found)


class AudioCapture:
    """Threaded real-device capture with bounded, non-blocking packet access."""

    def __init__(self, source: CaptureSource, *, device: str | None = None,
                 block_frames: int = DEFAULT_BLOCK_FRAMES, queue_size: int = 128,
                 retry_seconds: float = 1.0, enabled: bool = False,
                 device_id: str | None = None, block_duration: float | None = None,
                 max_packets: int | None = None) -> None:
        if source not in ("microphone", "loopback"):
            raise ValueError("source must be microphone or loopback")
        if block_frames <= 0 or queue_size <= 0:
            raise ValueError("block_frames and queue_size must be positive")
        self.source = source
        self.requested_device = device if device is not None else device_id
        if block_duration is not None:
            block_frames = max(1, round(float(block_duration) * SAMPLE_RATE))
        if max_packets is not None:
            queue_size = max_packets
        if block_frames <= 0 or queue_size <= 0:
            raise ValueError("block_frames and queue_size must be positive")
        self.block_frames = int(block_frames)
        self.retry_seconds = max(0.1, float(retry_seconds))
        self._queue: queue.Queue[AudioPacket] = queue.Queue(maxsize=int(queue_size))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._state = CaptureState.DISABLED if not enabled else CaptureState.STOPPED
        self._backend: str | None = None
        self._device: str | None = None
        self._error: str | None = None
        self._packets = self._dropped = self._reconnects = self._real_samples = 0
        self._sample_cursor = 0
        if enabled:
            self.start()

    @property
    def status(self) -> CaptureStatus:
        with self._lock:
            return CaptureStatus(self.source, self._state, self._backend, self._device,
                                 self._error, self._packets, self._dropped,
                                 self._reconnects, self._real_samples)

    def start(self) -> bool:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self._state in (CaptureState.RUNNING, CaptureState.STARTING, CaptureState.DEGRADED)
            self._stop.clear()
            self._state = CaptureState.STARTING
            self._error = None
            self._thread = threading.Thread(target=self._run, name=f"xiaomeng-audio-{self.source}", daemon=True)
            self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._state = CaptureState.STOPPED

    def poll(self) -> AudioPacket | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def drain(self, limit: int | None = None, *, max_packets: int | None = None) -> list[AudioPacket]:
        if limit is None:
            limit = max_packets
        packets: list[AudioPacket] = []
        while limit is None or len(packets) < limit:
            packet = self.poll()
            if packet is None:
                break
            packets.append(packet)
        return packets

    def _run(self) -> None:
        while not self._stop.is_set():
            stream = None
            try:
                stream, rate, backend, name = self._open()
                with self._lock:
                    self._backend, self._device, self._state, self._error = backend, name, CaptureState.RUNNING, None
                while not self._stop.is_set():
                    raw = stream.record(numframes=self.block_frames) if backend.startswith("soundcard") else stream.read(self.block_frames)[0]
                    block = _resample(_mono(raw), rate)
                    if block.size:
                        self._push(block, backend, name)
            except Exception as error:
                with self._lock:
                    self._state = CaptureState.DEGRADED if self._packets else CaptureState.UNAVAILABLE
                    self._error = f"{type(error).__name__}: {error}"
                if self._stop.wait(self.retry_seconds):
                    break
                with self._lock:
                    self._reconnects += 1
            finally:
                if stream is not None:
                    try:
                        if hasattr(stream, "__exit__"):
                            stream.__exit__(None, None, None)
                        else:
                            stream.stop(); stream.close()
                    except Exception:
                        pass
        with self._lock:
            if self._state is not CaptureState.DISABLED:
                self._state = CaptureState.STOPPED

    def _open(self):
        try:
            import soundcard as sc
            if self.source == "microphone":
                candidates = list(sc.all_microphones(include_loopback=False))
                default = sc.default_microphone()
                backend = "soundcard-wasapi-microphone"
            else:
                candidates = [mic for mic in sc.all_microphones(include_loopback=True) if getattr(mic, "isloopback", False)]
                default_name = str(sc.default_speaker().name)
                default = next((mic for mic in candidates if str(mic.name) == default_name), candidates[0] if candidates else None)
                backend = "soundcard-wasapi-loopback"
            chosen = next((d for d in candidates if self.requested_device and str(d.name) == self.requested_device), None) or default
            if chosen is None:
                raise RuntimeError(f"no {self.source} device available")
            recorder = chosen.recorder(samplerate=SAMPLE_RATE, channels=2, blocksize=self.block_frames)
            recorder.__enter__()
            return recorder, SAMPLE_RATE, backend, str(chosen.name)
        except Exception:
            # sounddevice is a genuine microphone backend.  PortAudio has no
            # portable loopback API, so never pretend it can provide one.
            if self.source != "microphone":
                raise
            import sounddevice as sd
            device = self.requested_device
            if device is None:
                device = sd.default.device[0]
            info = sd.query_devices(device, "input")
            rate = int(info.get("default_samplerate", SAMPLE_RATE))
            stream = sd.InputStream(device=device, samplerate=rate, channels=max(1, min(2, int(info.get("max_input_channels", 1)))),
                                    dtype="float32", blocksize=self.block_frames)
            stream.start()
            return stream, rate, "sounddevice-microphone", str(info.get("name", device))

    def _push(self, block: np.ndarray, backend: str, device: str) -> None:
        # Resampling can return a non-multiple block; retain only complete packets.
        usable = (block.size // self.block_frames) * self.block_frames
        for offset in range(0, usable, self.block_frames):
            chunk = np.ascontiguousarray(block[offset:offset + self.block_frames], dtype=np.float32)
            start = time.monotonic_ns()
            with self._lock:
                cursor = self._sample_cursor
                self._sample_cursor += chunk.size
                self._real_samples += chunk.size
                # Each packet is an immutable evidence episode.  Keeping the
                # identity unique prevents the durable store from binding one
                # episode id to multiple different PCM blocks.
                episode_id = f"audio-{self.source}-{uuid.uuid4().hex}"
                packet = AudioPacket(episode_id, start, start + round(chunk.size * 1_000_000_000 / SAMPLE_RATE), chunk,
                                     metadata={"source": self.source, "backend": backend, "device": device,
                                               "sequence": cursor // self.block_frames, "real_capture": True})
                self._packets += 1
            try:
                self._queue.put_nowait(packet)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(packet)
                except queue.Full:
                    pass
                with self._lock:
                    self._dropped += 1


MicrophoneCapture = AudioCapture
LoopbackCapture = AudioCapture
LiveAudioCapture = AudioCapture
