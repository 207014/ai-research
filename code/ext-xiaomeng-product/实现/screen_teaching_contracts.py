"""Immutable evidence contracts for screen-only teaching episodes.

The cognitive side may only consume these packets. Environment-specific state
belongs behind the renderer/action sink boundary and is deliberately absent.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional

import numpy as np


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _freeze_metadata(metadata: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping or None")
    copied: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise TypeError("metadata keys must be strings")
        if isinstance(value, (str, int, float, bool)) or value is None:
            copied[key] = value
        else:
            raise TypeError("metadata values must be JSON scalar values")
    return MappingProxyType(copied)


@dataclass(frozen=True)
class FramePacket:
    """A captured BGRA frame with immutable pixels and monotonic identity."""

    frame_id: str
    mono_ns: int
    pixels: np.ndarray
    source: str = "screen"
    color_order: str = "BGRA"

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame_id cannot be empty")
        if not isinstance(self.mono_ns, int) or isinstance(self.mono_ns, bool) or self.mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        if self.color_order != "BGRA":
            raise ValueError("screen teaching frames must use BGRA")
        pixels = np.asarray(self.pixels)
        if pixels.ndim != 3 or pixels.shape[2] != 4 or pixels.size == 0:
            raise ValueError("pixels must be a non-empty HxWx4 BGRA image")
        if pixels.dtype != np.uint8:
            raise TypeError("pixels must use uint8")
        frozen_pixels = np.array(pixels, dtype=np.uint8, copy=True, order="C")
        frozen_pixels.setflags(write=False)
        object.__setattr__(self, "pixels", frozen_pixels)

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def evidence_ref(self) -> str:
        return f"frame:{self.frame_id}:{_digest(self.pixels)[:16]}"


@dataclass(frozen=True)
class AudioPacket:
    """A contiguous raw-audio episode; it carries no decoded text."""

    episode_id: str
    start_mono_ns: int
    end_mono_ns: int
    pcm: np.ndarray
    sample_rate: int = 16000
    metadata: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.episode_id, str) or not self.episode_id:
            raise ValueError("episode_id cannot be empty")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (self.start_mono_ns, self.end_mono_ns)):
            raise TypeError("audio monotonic bounds must be integers")
        if self.start_mono_ns < 0 or self.end_mono_ns < self.start_mono_ns:
            raise ValueError("audio monotonic bounds are invalid")
        if not isinstance(self.sample_rate, int) or isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if self.sample_rate != 16_000:
            raise ValueError("acoustic learning packets must be resampled to 16000 Hz")
        pcm = np.asarray(self.pcm, dtype=np.float32)
        if pcm.ndim != 1 or pcm.size == 0 or not np.isfinite(pcm).all():
            raise ValueError("pcm must be a non-empty finite mono waveform")
        expected_duration_ns = round(pcm.size * 1_000_000_000 / self.sample_rate)
        if abs((self.end_mono_ns - self.start_mono_ns) - expected_duration_ns) > max(1, round(1_000_000_000 / self.sample_rate)):
            raise ValueError("audio bounds must match contiguous PCM duration within one sample")
        frozen_pcm = np.array(pcm, dtype=np.float32, copy=True, order="C")
        frozen_pcm.setflags(write=False)
        object.__setattr__(self, "pcm", frozen_pcm)
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))

    @property
    def evidence_ref(self) -> str:
        metadata = f"{self.episode_id}:{self.start_mono_ns}:{self.end_mono_ns}:{self.sample_rate}"
        return f"audio:{hashlib.sha256(metadata.encode('utf-8') + self.pcm.tobytes()).hexdigest()[:24]}"
