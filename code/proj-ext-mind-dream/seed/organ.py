"""Universal passive byte/signal I/O; no interpretation or fixed storage hats.

Presence and channel ranges are the wire format, not installed skills. Real
external effects pass a thin permission boundary; passive in-memory I/O does
not. Memory/OS failures propagate to the shell instead of silently dropping data.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Mapping, Protocol


def _finite_bounded(value, lo: float = -1.0, hi: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a finite number")
    result = float(value)
    if not math.isfinite(result) or not lo <= result <= hi:
        raise ValueError(f"number outside [{lo}, {hi}]")
    return result


def _nonneg_int(value) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


@dataclass(frozen=True)
class CapabilitySpec:
    """Declared wire channels and action codes, not a limit on learned ability."""

    organ_id: str
    observation_channels: tuple[str, ...]
    action_limits: Mapping[str, tuple[float, float]]
    action_values: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    targets: Mapping[str, float] = field(default_factory=dict)
    # An optional result is valid when its marker in execute's returned
    # observation is +1. Both ports remain ordinary observable inputs.
    result_presence: Mapping[str, str] = field(default_factory=dict)
    # Physical feedback paths: actuator -> result -> optional positive enable wire.
    action_returns: Mapping[str, Mapping[str, str | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.organ_id, str) or not self.organ_id:
            raise ValueError("invalid organ identity")
        channels = self.observation_channels
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("observation channels must be nonempty and unique")
        if any(not isinstance(channel, str) or not channel for channel in channels):
            raise ValueError("invalid observation channel")
        for channel, bounds in self.action_limits.items():
            if not isinstance(channel, str) or not channel:
                raise ValueError("invalid action channel")
            try:
                if len(bounds) != 2:
                    raise ValueError("invalid action range")
                lo, hi = float(bounds[0]), float(bounds[1])
            except (TypeError, IndexError):
                raise ValueError("invalid action range") from None
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError("invalid action range")
        if set(self.action_values) - set(self.action_limits):
            raise ValueError("action codes refer to an undeclared channel")
        resolved = {}
        for channel, (lo, hi) in self.action_limits.items():
            values = self.action_values.get(channel)
            if values is None:
                values = tuple(lo + (hi - lo) * i / 16 for i in range(17))
            values = tuple(_finite_bounded(value, lo, hi) for value in values)
            if not values or len(set(values)) != len(values):
                raise ValueError("action code set must be finite, nonempty, and unique")
            resolved[channel] = values
        object.__setattr__(self, "action_values", resolved)
        if set(self.targets) - set(channels):
            raise ValueError("goals must address observed result channels")
        object.__setattr__(self, "targets", {
            channel: _finite_bounded(value) for channel, value in self.targets.items()})
        presence = dict(self.result_presence)
        if (set(presence) | set(presence.values())) - set(channels) or presence.keys() & presence.values():
            raise ValueError("result presence requires distinct declared observation ports")
        object.__setattr__(self, "result_presence", presence)
        paths = {axis: dict(routes) for axis, routes in self.action_returns.items()}
        for axis, routes in paths.items():
            if (axis not in self.action_limits or set(routes) - set(channels) or
                    any(g is not None and (g == axis or g not in self.action_limits) for g in routes.values())):
                raise ValueError("invalid physical action return path")
        object.__setattr__(self, "action_returns", paths)

    def state_dict(self) -> dict:
        return {"organ_id": self.organ_id,
                "observation_channels": list(self.observation_channels),
                "action_limits": {k: list(v) for k, v in self.action_limits.items()},
                "action_values": {k: list(v) for k, v in self.action_values.items()},
                "targets": dict(self.targets),
                "result_presence": dict(self.result_presence),
                "action_returns": {a: dict(r) for a, r in self.action_returns.items()}}


class Organ(Protocol):
    """execute returns the actual next observation, including action consequences."""

    def describe(self) -> CapabilitySpec: ...
    def observe(self): ...
    def execute(self, actions: Mapping[str, float]): ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
    def push(self, payload) -> None: ...
    def input_state(self, payload) -> dict: ...
    def input_semantics(self) -> dict: ...


class EffectBoundary(Protocol):
    """Removable permission/scope/budget/life check for real external effects."""

    def permit(self, channel: str, value: float) -> bool: ...


@dataclass
class PassiveBoundary:
    def permit(self, channel: str, value: float) -> bool:
        return True


@dataclass
class EventOrgan:
    """Passive event/command plumbing; queue sizes are limited by actual memory."""

    organ_id: str = "port.events"
    channels: int = 4
    queue: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    cursor: int = 0
    clock: int = 0

    def __post_init__(self):
        if not isinstance(self.organ_id, str) or not self.organ_id:
            raise ValueError("invalid event organ identity")
        if _nonneg_int(self.channels) < 1:
            raise ValueError("invalid event channels")
        _nonneg_int(self.cursor)
        _nonneg_int(self.clock)
        if (not isinstance(self.queue, list) or not isinstance(self.outputs, list)
                or self.cursor > len(self.queue)):
            raise ValueError("invalid event port state")

    def describe(self) -> CapabilitySpec:
        return CapabilitySpec(
            self.organ_id, tuple(f"input.{i}" for i in range(self.channels)),
            {f"output.{i}": (-1.0, 1.0) for i in range(self.channels)})

    def input_semantics(self) -> dict:
        return {channel: {"kind": "level", "neutral": 0.0}
                for channel in self.describe().observation_channels}

    @property
    def unread_count(self):
        return len(self.queue) - self.cursor

    def push(self, payload) -> None:
        queued = self.queue[self.cursor:] + [copy.deepcopy(payload)]
        self.queue, self.cursor = queued, 0

    def input_state(self, payload) -> dict:
        preview = type(self)(**self.state_dict())
        preview.push(payload)
        return preview.state_dict()

    def observe(self):
        return copy.deepcopy(self.queue[self.cursor]) if self.unread_count else None

    def execute(self, actions: Mapping[str, float]):
        spec = self.describe()
        if set(actions) - set(spec.action_limits):
            raise ValueError("unknown event output channel")
        values = {key: _finite_bounded(value, *spec.action_limits[key])
                  for key, value in actions.items()}
        self.outputs.append(values)
        self.cursor += int(self.unread_count > 0)
        self.clock += 1
        return self.observe()

    def drain_outputs(self):
        result = self.outputs
        self.outputs = []
        return result

    def state_dict(self) -> dict:
        return asdict(self)

    def load_state_dict(self, state) -> None:
        candidate = type(self)(**copy.deepcopy(state))
        self.__dict__.update(candidate.__dict__)


@dataclass
class CharacterOrgan(EventOrgan):
    """Raw bytes on eight data wires and one presence wire in each direction."""

    organ_id: str = "port.characters"
    channels: int = 9
    bytes_read: int = 0
    silence: int = 0
    sink = None
    boundary = None

    def __post_init__(self):
        super().__post_init__()
        _nonneg_int(self.bytes_read)
        _nonneg_int(self.silence)
        if self.channels != 9 or self.bytes_read < self.cursor:
            raise ValueError("invalid character port counters")
        if any(type(byte) is not int or not 0 <= byte <= 255
               for values in (self.queue, self.outputs) for byte in values):
            raise ValueError("character port requires raw bytes")

    def describe(self) -> CapabilitySpec:
        actions = (*[f"write.bit.{i}" for i in range(8)], "write.present")
        return CapabilitySpec(
            self.organ_id,
            (*[f"read.bit.{i}" for i in range(8)], "read.present", "read.clock", "read.silence"),
            {key: (-1.0, 1.0) for key in actions},
            {key: (-1.0, 1.0) for key in actions})

    def input_semantics(self) -> dict:
        """Presence keeps byte zero distinct from no input; wires hold until consumed.
        Time wires report clock phase and elapsed heartbeats without byte input."""
        semantics = {channel: {"kind": "level", "neutral": -1.0}
                     for channel in self.describe().observation_channels}
        semantics["read.clock"] = {"kind": "phase", "neutral": 0.0}
        semantics["read.silence"] = {"kind": "level", "neutral": -1.0}
        return semantics

    def feed(self, data: bytes) -> None:
        if not isinstance(data, bytes):
            raise ValueError("feed requires bytes; encode text as UTF-8 at the boundary")
        queued = self.queue[self.cursor:] + list(data)
        self.queue, self.cursor = queued, 0
        if data:
            self.silence = 0

    def push(self, payload) -> None:
        if (not isinstance(payload, list)
                or any(type(v) is not int or not 0 <= v <= 255 for v in payload)):
            raise ValueError("character input requires a list of byte integers")
        self.feed(bytes(payload))

    def read(self) -> bytes:
        return bytes(self.queue[self.cursor:self.cursor + 1])

    def write(self, data: bytes) -> None:
        if not isinstance(data, bytes):
            raise ValueError("write requires bytes")
        if data and self.sink is not None:
            if self.boundary is not None and any(
                    not self.boundary.permit("write", float(byte)) for byte in data):
                raise PermissionError("effect boundary denied the write")
            self.sink(data)
        self.outputs.extend(data)

    def _advance_clock(self, input_present: bool) -> None:
        """Count one heartbeat using input presence before advancing the stream."""
        self.clock += 1
        self.silence = 0 if input_present else self.silence + 1

    def _time_wires(self):
        return {"read.clock": ((self.clock % 64) / 32.0) - 1.0,
                "read.silence": min(1.0, self.silence / 32.0) * 2.0 - 1.0}

    def observe(self):
        data = self.read()
        return self.byte_signals(data) | self._time_wires()

    @staticmethod
    def byte_signals(data):
        if not data:
            return ({f"read.bit.{i}": -1.0 for i in range(8)}
                    | {"read.present": -1.0})
        byte = data[0]
        return ({f"read.bit.{i}": 1.0 if byte & (1 << i) else -1.0 for i in range(8)}
                | {"read.present": 1.0})

    def execute(self, actions: Mapping[str, float]):
        if set(actions) - set(self.describe().action_limits):
            raise ValueError("unknown character output channel")
        values = {key: _finite_bounded(value) for key, value in actions.items()}
        if values.get("write.present", -1.0) > 0.0:
            byte = sum(1 << i for i in range(8)
                       if values.get(f"write.bit.{i}", -1.0) > 0.0)
            self.write(bytes([byte]))
        input_present = self.unread_count > 0
        if input_present:
            self.cursor += 1
            self.bytes_read += 1
        self._advance_clock(input_present)
        return self.observe()

    def drain_outputs(self) -> bytes:
        """Receive passive emissions without retaining an unbounded output history."""
        out = bytes(self.outputs)
        self.outputs.clear()
        return out
