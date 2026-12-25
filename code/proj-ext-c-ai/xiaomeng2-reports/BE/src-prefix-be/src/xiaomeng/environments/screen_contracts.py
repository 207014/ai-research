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


def bgra_triple(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Pack a human-readable RGB triple into the BGRA order frames publish here.

    Every :class:`FramePacket` declares ``color_order`` "BGRA" and real desktop
    capture really is BGRA.  A renderer that writes RGB triples straight into
    that buffer silently swaps the red and blue channels, so the same object
    carries a different colour in rendered and captured evidence.  Renderers
    keep their palette in RGB and convert exactly once, here.
    """
    r, g, b = rgb
    return (b, g, r)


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


def _checked_payload(
    pixels: Any, *, payload_kind: str, color_order: str,
) -> np.ndarray:
    """Validate one frame payload against its **declared** kind.

    ``"bgra-image"`` keeps the historical rule verbatim.  Any other kind is a
    body-declared raw payload (see ``runtime.observation_encoding``): it must be
    a non-empty uint8 byte array and must carry its own non-empty payload label;
    it is never validated as, nor relabelled into, a colour image.
    """
    if not isinstance(payload_kind, str) or not payload_kind.strip():
        raise ValueError("frame payload_kind cannot be empty")
    if payload_kind == IMAGE_PAYLOAD_KIND:
        if color_order != "BGRA":
            raise ValueError("screen teaching frames must use BGRA")
        array = np.asarray(pixels)
        if array.ndim != 3 or array.shape[2] != 4 or array.size == 0:
            raise ValueError("pixels must be a non-empty HxWx4 BGRA image")
        if array.dtype != np.uint8:
            raise TypeError("pixels must use uint8")
        return array
    if not isinstance(color_order, str) or not color_order.strip():
        raise ValueError(
            "a declared non-image frame payload must carry its own non-empty "
            "payload label instead of an empty one")
    array = np.asarray(pixels)
    if array.ndim < 1 or array.size == 0:
        raise ValueError("a declared non-image frame payload must be a non-empty array")
    if array.dtype != np.uint8:
        raise TypeError("a declared non-image frame payload must use uint8 bytes")
    return array


@dataclass(frozen=True)
class FrameSequence:
    """The capture **arrival sequence** a frame carries within one named stream.

    ``source`` names both the counting authority and the physical stream it
    counted (for example ``"wgc-arrival:hwnd=0xf00d"`` or
    ``"dxgi-present-ticks:dev0:out0:0,0,1920,1080"``).  ``value`` is that
    stream's own counter.  The contract the producer must honour:

    * within one run, a value never decreases for one ``source``;
    * a value that stays equal means "the same captured surface was read
      again"; a strictly larger value means "a newer frame arrived";
    * two sequences are comparable **only** when their ``source`` is
      identical.  A different counter (another backend, another display, a
      rebound stream) is a different stream: it must be refused, never
      relabelled or rescaled into a made-up common number.

    The sequence is deliberately not a clock.  The host monotonic clock on
    Windows can have a ~16 ms granularity, so a real action's effect and the
    dispatch can share one clock reading; an arrival counter still orders them.
    """

    source: str
    value: int

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("frame sequence source cannot be empty")
        if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
            raise ValueError("frame sequence value must be a non-negative integer")

    @property
    def label(self) -> str:
        """Compact, JSON-scalar evidence of the sequence (never a substitution)."""
        return f"{self.source}#{self.value}"


# 帧载荷种类。``"bgra-image"`` 是既有的屏幕画面载荷（规则逐字不变）；
# 其它取值只允许由**已登记的观察编码声明**使用（见
# `xiaomeng.runtime.observation_encoding`）：一个文字身体声明
# ``payload_kind="unicode-code-points-utf32le"`` 时，``pixels`` 字段承载的就是
# 原始码位字节（每个码位 4 字节、小端），而不是假装成画面。载荷种类由发送方
# 逐字声明并被持久化，恢复时据此选回同一条编码器。
IMAGE_PAYLOAD_KIND = "bgra-image"


@dataclass(frozen=True)
class FramePacket:
    """A captured frame payload with immutable bytes and monotonic identity.

    ``payload_kind`` declares what the ``pixels`` array really is.  The default
    ``"bgra-image"`` keeps the historical screen contract exactly (HxWx4 BGRA
    uint8, ``color_order == "BGRA"``).  A body that declares another observation
    encoding (``BodyDescriptor.observation_encoding``) may carry its own raw
    payload kind, and then ``color_order`` is that encoding's own declared
    payload label (for example ``"UTF-32LE"`` for raw code-point bytes) -- never
    relabelled as a colour order it is not.

    ``source`` is the *capture transport* label (which backend produced the
    pixels).  ``target_id`` is the **declared target identity** of the body
    that captured it, derived from the body's own ``target_scope`` declaration
    (see ``xiaomeng.core.target_identity``); it is what durable evidence and
    cross-target comparisons use.  It is empty when the packet was not produced
    by a body that declared its target -- never a transport label standing in
    for an identity.  ``mono_ns`` stays the capture's own monotonic reading and
    is diagnostic only: causal ordering is expressed by ``sequence``
    (:class:`FrameSequence`), which the transport itself counted.  ``sequence``
    is ``None`` when the transport exposes no arrival counter; a consumer that
    needs causal order must then fail closed instead of falling back to the
    clock.
    """

    frame_id: str
    mono_ns: int
    pixels: np.ndarray
    source: str = "screen"
    color_order: str = "BGRA"
    target_id: str = ""
    sequence: "FrameSequence | None" = None
    payload_kind: str = IMAGE_PAYLOAD_KIND

    @classmethod
    def from_owned_pixels(
        cls,
        *,
        frame_id: str,
        mono_ns: int,
        pixels: np.ndarray,
        source: str = "screen",
        color_order: str = "BGRA",
        target_id: str = "",
        sequence: "FrameSequence | None" = None,
        payload_kind: str = IMAGE_PAYLOAD_KIND,
    ) -> "FramePacket":
        """Freeze a newly allocated local capture buffer without a second copy.

        This is intentionally narrower than the normal constructor. It is for
        an adapter that just allocated the array and retains no mutable alias;
        captured desktop buffers continue through the copying constructor.
        """
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("frame_id cannot be empty")
        if not isinstance(mono_ns, int) or isinstance(mono_ns, bool) or mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        owned_pixels = _checked_payload(
            pixels, payload_kind=payload_kind, color_order=color_order)
        if not isinstance(target_id, str):
            raise TypeError("frame target_id must be a string")
        if sequence is not None and not isinstance(sequence, FrameSequence):
            raise TypeError("frame sequence must be a FrameSequence or None")
        if not owned_pixels.flags.c_contiguous or not owned_pixels.flags.owndata or not owned_pixels.flags.writeable:
            raise ValueError("owned frame pixels must be a writable contiguous allocation")
        owned_pixels.setflags(write=False)
        packet = object.__new__(cls)
        object.__setattr__(packet, "frame_id", frame_id)
        object.__setattr__(packet, "mono_ns", mono_ns)
        object.__setattr__(packet, "pixels", owned_pixels)
        object.__setattr__(packet, "source", source)
        object.__setattr__(packet, "color_order", color_order)
        object.__setattr__(packet, "target_id", target_id)
        object.__setattr__(packet, "sequence", sequence)
        object.__setattr__(packet, "payload_kind", payload_kind)
        return packet

    @classmethod
    def from_frozen_pixels(
        cls,
        *,
        frame_id: str,
        mono_ns: int,
        pixels: np.ndarray,
        source: str = "screen",
        color_order: str = "BGRA",
        target_id: str = "",
        sequence: "FrameSequence | None" = None,
        payload_kind: str = IMAGE_PAYLOAD_KIND,
    ) -> "FramePacket":
        """Reuse an existing immutable capture buffer without copying it.

        The continuous observer already establishes the read-only, contiguous
        pixel boundary. This constructor is limited to that exact boundary so
        a later evidence wrapper cannot add another native-frame copy.
        """
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("frame_id cannot be empty")
        if not isinstance(mono_ns, int) or isinstance(mono_ns, bool) or mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        frozen_pixels = _checked_payload(
            pixels, payload_kind=payload_kind, color_order=color_order)
        if not isinstance(target_id, str):
            raise TypeError("frame target_id must be a string")
        if sequence is not None and not isinstance(sequence, FrameSequence):
            raise TypeError("frame sequence must be a FrameSequence or None")
        if frozen_pixels.flags.writeable or not frozen_pixels.flags.c_contiguous:
            raise ValueError("frozen frame pixels must be a read-only contiguous allocation")
        packet = object.__new__(cls)
        object.__setattr__(packet, "frame_id", frame_id)
        object.__setattr__(packet, "mono_ns", mono_ns)
        object.__setattr__(packet, "pixels", frozen_pixels)
        object.__setattr__(packet, "source", source)
        object.__setattr__(packet, "color_order", color_order)
        object.__setattr__(packet, "target_id", target_id)
        object.__setattr__(packet, "sequence", sequence)
        object.__setattr__(packet, "payload_kind", payload_kind)
        return packet

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame_id cannot be empty")
        if not isinstance(self.mono_ns, int) or isinstance(self.mono_ns, bool) or self.mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        if not isinstance(self.payload_kind, str) or not self.payload_kind.strip():
            raise ValueError("frame payload_kind cannot be empty")
        if not isinstance(self.target_id, str):
            raise TypeError("frame target_id must be a string")
        if self.sequence is not None and not isinstance(self.sequence, FrameSequence):
            raise TypeError("frame sequence must be a FrameSequence or None")
        pixels = _checked_payload(
            self.pixels, payload_kind=self.payload_kind,
            color_order=self.color_order)
        frozen_pixels = np.array(pixels, dtype=np.uint8, copy=True, order="C")
        frozen_pixels.setflags(write=False)
        object.__setattr__(self, "pixels", frozen_pixels)

    @property
    def width(self) -> int:
        shape = self.pixels.shape
        return int(shape[1]) if len(shape) >= 2 else int(shape[-1])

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
