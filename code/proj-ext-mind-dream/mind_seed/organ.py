"""One organ protocol with passive numeric, event, and byte adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
from typing import Mapping, Protocol

from .gate import SafetyGate
from .schema import Event, bounded_float, canonical_bytes, nonnegative_int


@dataclass(frozen=True)
class CapabilitySpec:
    organ_id: str
    observation_channels: tuple[str, ...]
    action_limits: Mapping[str, tuple[float, float]]
    action_values: Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.organ_id, str) or not self.organ_id:
            raise ValueError("invalid organ identity")
        channels = self.observation_channels
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("observation channels must be nonempty and unique")
        if any(not isinstance(channel, str) or not channel for channel in channels):
            raise ValueError("invalid observation channel")
        SafetyGate(self.action_limits)
        if set(self.action_values) - set(self.action_limits):
            raise ValueError("action codes refer to an undeclared channel")
        resolved = {}
        for channel, (lo, hi) in self.action_limits.items():
            values = self.action_values.get(channel)
            if values is None:
                values = tuple(lo + (hi - lo) * i / 16 for i in range(17))
            values = tuple(bounded_float(value, *self.action_limits[channel]) for value in values)
            if not values or len(set(values)) != len(values):
                raise ValueError("action code set must be finite, nonempty, and unique")
            resolved[channel] = values
        object.__setattr__(self, "action_values", resolved)

    def state_dict(self) -> dict:
        return {
            "organ_id": self.organ_id,
            "observation_channels": list(self.observation_channels),
            "action_limits": {key: list(value) for key, value in self.action_limits.items()},
            "action_values": {key: list(value) for key, value in self.action_values.items()},
        }


class Organ(Protocol):
    def describe(self) -> CapabilitySpec: ...
    def observe(self) -> dict[str, float] | Event: ...
    def execute(self, actions: Mapping[str, float]) -> dict[str, float] | Event: ...
    # Lifecycle operations restore adapter state, never replay external commands.
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
    def settled_state(self, command_ids) -> dict: ...
    # Optional asynchronous body: accept a command durably and return None; its
    # result later arrives through query_command(command_id) as status "done".
    def start_command(self, command_id: str, actions: Mapping[str, float]) -> None: ...
    def push(self, payload) -> None: ...
    def input_state(self, payload) -> dict: ...
    # Optional §2 input physics per observation channel: {"kind": "level"|"pulse",
    # "neutral": float}. Absent declaration means level wires with neutral 0.
    def input_semantics(self) -> dict: ...


@dataclass
class EventOrgan:
    """A passive finite event/command port; encodes data without interpreting it."""
    organ_id: str = "port.events"
    channels: int = 4
    queue: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    cursor: int = 0
    clock: int = 0
    commands: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.organ_id, str) or not self.organ_id or len(self.organ_id) > 256:
            raise ValueError("invalid event organ identity")
        if not 1 <= nonnegative_int(self.channels) <= 64:
            raise ValueError("invalid event channel capacity")
        nonnegative_int(self.cursor)
        nonnegative_int(self.clock)
        if (not isinstance(self.queue, list) or len(self.queue) > 4096
                or not isinstance(self.outputs, list) or len(self.outputs) > 4096
                or self.cursor > len(self.queue) or len(canonical_bytes(asdict(self))) > 1048576):
            raise ValueError("event port storage exceeds capacity")

    def describe(self):
        return CapabilitySpec(
            self.organ_id, tuple(f"input.{i}" for i in range(self.channels)),
            {f"output.{i}": (-1.0, 1.0) for i in range(self.channels)},
        )

    def push(self, payload):
        Event(self.clock, self.organ_id, "observation", payload, self.organ_id)
        if len(self.queue) >= 4096:
            raise ValueError("event inbox is full")
        self.queue.append(copy.deepcopy(payload))
        if len(canonical_bytes(asdict(self))) > 1048576:
            self.queue.pop()
            raise ValueError("event inbox byte capacity is full")

    def input_state(self, payload):
        """Pure inbox admission; installing the result belongs to Runtime."""
        preview = type(self)(**self.state_dict())
        preview.push(payload)
        return preview.state_dict()

    def observe(self):
        payload = self.queue[self.cursor] if self.cursor < len(self.queue) else None
        return Event(self.clock, self.organ_id,
                     "observation" if payload is not None else "clock",
                     copy.deepcopy(payload), self.organ_id)

    def execute(self, actions):
        spec = self.describe()
        if set(actions) - set(spec.action_limits):
            raise ValueError("unknown event output channel")
        values = {key: bounded_float(value) for key, value in actions.items()}
        if len(self.outputs) >= 4096:
            raise ValueError("event output port is full")
        self.outputs.append(values)
        self.cursor += int(self.cursor < len(self.queue))
        self.clock += 1
        return self.observe()

    def check_command(self, command_id):
        if command_id in self.commands:
            return
        if len(self.commands) >= 4096:
            raise ValueError("event command journal is full")
        if len(canonical_bytes(asdict(self))) + 65536 > 1048576:
            raise ValueError("insufficient event-port receipt reserve")

    def execute_command(self, command_id, actions):
        if command_id in self.commands:
            known = self.commands[command_id]
            if known["status"] != "done":
                raise RuntimeError("event-port outcome is unresolved")
            return Event(**known["result"])
        self.check_command(command_id)
        self.commands[command_id] = {"status": "started"}
        result = self.execute(actions)
        self.commands[command_id] = {"status": "done", "result": result.state_dict()}
        return result

    def query_command(self, command_id):
        raw = copy.deepcopy(self.commands.get(command_id, {"status": "unknown"}))
        if raw["status"] == "done":
            raw["result"] = Event(**raw["result"])
        return raw

    def settled_state(self, command_ids):
        """Preview retirement; Runtime persists this state before installing it."""
        state = self.state_dict()
        state["commands"] = {
            key: value for key, value in state["commands"].items()
            if key not in command_ids or value.get("status") != "done"
        }
        # Uncommitted commands retain their buffers until their result is accepted.
        if not state["commands"]:
            state["queue"] = state["queue"][state["cursor"]:]
            state["cursor"] = 0
            state["outputs"] = []
        return state

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        candidate = type(self)(**copy.deepcopy(state))
        self.__dict__.update(candidate.__dict__)


@dataclass
class CharacterOrgan(EventOrgan):
    """Raw bytes on eight data wires and one presence wire in each direction."""

    organ_id: str = "port.characters"
    channels: int = 9
    bytes_read: int = 0
    # A host output destination is deliberately absent from serialized fields.
    sink = None

    def __post_init__(self):
        super().__post_init__()
        nonnegative_int(self.bytes_read)
        if self.channels != 9 or self.bytes_read < self.cursor:
            raise ValueError("invalid character port counters")
        if any(type(byte) is not int or not 0 <= byte <= 255
               for byte in (*self.queue, *self.outputs)):
            raise ValueError("character port requires raw bytes")
        if not isinstance(self.commands, dict) or len(self.commands) > 4096:
            raise ValueError("invalid character command journal")
        for command_id, receipt in self.commands.items():
            if (not isinstance(command_id, str) or not command_id or len(command_id) > 256
                    or not isinstance(receipt, dict)
                    or receipt.get("status") not in ("started", "done")):
                raise ValueError("invalid character command receipt")
            if receipt["status"] == "done":
                event = Event(**receipt["result"])
                if event.source != self.organ_id or event.provenance != self.organ_id:
                    raise ValueError("character receipt origin mismatch")

    def describe(self):
        return CapabilitySpec(
            self.organ_id, (*[f"read.bit.{i}" for i in range(8)], "read.present"),
            {key: (-1.0, 1.0) for key in (
                *[f"write.bit.{i}" for i in range(8)], "write.present")},
            {key: (-1.0, 1.0) for key in (
                *[f"write.bit.{i}" for i in range(8)], "write.present")},
        )

    def input_semantics(self):
        """§2: the latched byte wires are level — each holds its last real value
        until the byte is consumed; presence (-1 absent / +1 present) keeps byte 0
        distinct from absent. The declared neutral is the absent encoding."""
        return {channel: {"kind": "level", "neutral": -1.0}
                for channel in self.describe().observation_channels}

    def feed(self, data: bytes):
        if not isinstance(data, bytes):
            raise ValueError("feed requires bytes; encode text as UTF-8 at the boundary")
        queued = self.queue[self.cursor:] + list(data)
        if len(queued) > 4096:
            raise ValueError("character inbox is full; input was not accepted")
        state = self.state_dict()
        state.update(queue=queued, cursor=0)
        if len(canonical_bytes(state)) > 1048576:
            raise ValueError("character inbox byte capacity is full")
        self.queue, self.cursor = queued, 0

    def push(self, payload):
        # JSON wire representation of raw bytes, with no text interpretation.
        if (not isinstance(payload, list) or any(type(v) is not int or not 0 <= v <= 255 for v in payload)):
            raise ValueError("character input requires a list of byte integers")
        self.feed(bytes(payload))

    def read(self) -> bytes:
        return bytes(self.queue[self.cursor:self.cursor + 1])

    def write(self, data: bytes):
        if not isinstance(data, bytes):
            raise ValueError("write requires bytes")
        if len(self.outputs) + len(data) > 4096:
            raise ValueError("character output port is full")
        state = self.state_dict()
        state["outputs"].extend(data)
        if len(canonical_bytes(state)) > 1048576:
            raise ValueError("character output byte capacity is full")
        if data and self.sink is not None:
            self.sink(data)
        self.outputs.extend(data)

    def observe(self):
        data = self.read()
        byte = data[0] if data else 0
        payload = {f"read.bit.{i}": 1.0 if byte & (1 << i) else -1.0
                   for i in range(8)}
        payload["read.present"] = 1.0 if data else -1.0
        return Event(self.clock, self.organ_id, "observation" if data else "clock",
                     payload, self.organ_id)

    def execute(self, actions):
        if set(actions) - set(self.describe().action_limits):
            raise ValueError("unknown character output channel")
        values = {key: bounded_float(value) for key, value in actions.items()}
        if values.get("write.present", -1.0) > 0.0:
            byte = sum(1 << i for i in range(8)
                       if values.get(f"write.bit.{i}", -1.0) > 0.0)
            self.write(bytes([byte]))
        if self.read():
            self.cursor += 1
            self.bytes_read += 1
        self.clock += 1
        return self.observe()


@dataclass
class ToySignalOrgan:
    """A bounded test actuator; its dynamics are never supplied to the core."""

    signal: float = 0.0
    drift: float = 0.03
    action_gain: float = 0.10
    step_index: int = 0
    commands: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.signal = bounded_float(self.signal)
        self.drift = bounded_float(self.drift)
        self.action_gain = bounded_float(self.action_gain)
        self.step_index = nonnegative_int(self.step_index)
        if not isinstance(self.commands, dict) or len(self.commands) > 4096:
            raise ValueError("invalid command journal")
        for command_id, value in self.commands.items():
            if (not isinstance(command_id, str) or not isinstance(value, dict)
                    or value.get("status") not in ("started", "done")):
                raise ValueError("invalid command receipt")
            if value["status"] == "done" and not isinstance(value.get("result"), dict):
                raise ValueError("invalid command result")

    def describe(self) -> CapabilitySpec:
        return CapabilitySpec("toy.signal", ("obs.signal",), {"act.motor": (-1.0, 1.0)},
                             {"act.motor": tuple(-1.0 + i / 8 for i in range(17))})

    def observe(self) -> dict[str, float]:
        return {"obs.signal": self.signal}

    def execute(self, actions: Mapping[str, float]) -> dict[str, float]:
        if set(actions) - {"act.motor"}:
            raise ValueError("unknown toy actuator")
        motor = bounded_float(actions.get("act.motor", 0.0))
        self.signal = max(-1.0, min(1.0, self.signal + self.drift + self.action_gain * motor))
        self.step_index += 1
        return self.observe()

    def check_command(self, command_id):
        if command_id not in self.commands and len(self.commands) >= 4096:
            raise ValueError("test-organ command journal is full")

    def execute_command(self, command_id: str, actions: Mapping[str, float]):
        if command_id in self.commands:
            known = self.commands[command_id]
            if known["status"] == "done":
                return copy.deepcopy(known["result"])
            raise RuntimeError("command outcome unresolved")
        self.check_command(command_id)
        self.commands[command_id] = {"status": "started"}
        result = self.execute(actions)
        self.commands[command_id] = {"status": "done", "result": copy.deepcopy(result)}
        return result

    def query_command(self, command_id: str):
        return copy.deepcopy(self.commands.get(command_id, {"status": "unknown"}))

    def settled_state(self, command_ids):
        state = self.state_dict()
        state["commands"] = {
            key: value for key, value in state["commands"].items()
            if key not in command_ids or value.get("status") != "done"
        }
        return state

    def state_dict(self) -> dict:
        return asdict(self)

    def load_state_dict(self, state: dict) -> None:
        candidate = type(self)(**state)
        self.signal = candidate.signal
        self.drift = candidate.drift
        self.action_gain = candidate.action_gain
        self.step_index = candidate.step_index
        self.commands = copy.deepcopy(candidate.commands)


@dataclass
class ChoiceOrgan:
    """Three-action information-value port; the teacher sets the context."""

    organ_id: str = "port.choice"
    context: float = 0.0
    pending: bool = False
    clock: int = 0
    outputs: list = field(default_factory=list)
    commands: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.context = bounded_float(self.context)
        self.clock = nonnegative_int(self.clock)
        if type(self.pending) is not bool:
            raise ValueError("invalid choice-port phase")
        if (not isinstance(self.outputs, list) or len(self.outputs) > 4096
                or not isinstance(self.commands, dict) or len(self.commands) > 4096
                or any(not isinstance(value, float) for value in self.outputs)):
            raise ValueError("invalid choice-port storage")
        if len(canonical_bytes(asdict(self))) > 1048576:
            raise ValueError("choice-port storage exceeds capacity")

    def describe(self) -> CapabilitySpec:
        return CapabilitySpec(self.organ_id, ("context",), {"choice": (-1.0, 1.0)},
                              {"choice": (-1.0, 0.0, 1.0)})

    def observe(self) -> dict[str, float]:
        return {"context": self.context}

    def execute(self, actions: Mapping[str, float]) -> dict[str, float]:
        if set(actions) - {"choice"}:
            raise ValueError("unknown choice output channel")
        value = bounded_float(actions.get("choice", 0.0))
        if len(self.outputs) >= 4096:
            raise ValueError("choice output port is full")
        self.outputs.append(value)
        self.pending = False
        self.clock += 1
        return self.observe()

    def input_state(self, payload) -> dict:
        preview = type(self)(**self.state_dict())
        preview.context = bounded_float(payload)
        preview.pending = True
        return preview.state_dict()

    def check_command(self, command_id):
        if command_id not in self.commands and len(self.commands) >= 4096:
            raise ValueError("choice command journal is full")

    def execute_command(self, command_id: str, actions: Mapping[str, float]):
        if command_id in self.commands:
            known = self.commands[command_id]
            if known["status"] == "done":
                return copy.deepcopy(known["result"])
            raise RuntimeError("choice command outcome unresolved")
        self.check_command(command_id)
        self.commands[command_id] = {"status": "started"}
        result = self.execute(actions)
        self.commands[command_id] = {"status": "done", "result": copy.deepcopy(result)}
        return result

    def query_command(self, command_id: str):
        return copy.deepcopy(self.commands.get(command_id, {"status": "unknown"}))

    def settled_state(self, command_ids):
        state = self.state_dict()
        state["commands"] = {
            key: value for key, value in state["commands"].items()
            if key not in command_ids or value.get("status") != "done"
        }
        return state

    def state_dict(self) -> dict:
        return asdict(self)

    def load_state_dict(self, state: dict) -> None:
        candidate = type(self)(**copy.deepcopy(state))
        self.__dict__.update(candidate.__dict__)


def passive_port_type(name):
    """The local adapters whose serialized dynamics have no host handles."""
    types = {cls.__name__: cls for cls in (ToySignalOrgan, EventOrgan, CharacterOrgan, ChoiceOrgan)}
    if name not in types:
        raise ValueError("adapter has no pure local transition semantics")
    return types[name]


def passive_port_outcome(name, request):
    """An explicitly authorized known-device law, on data only.

    No live device or sink is copied. This describes passive I/O mechanics;
    it does not choose an action or teach the Core a task solution.
    """
    port = passive_port_type(name)(**copy.deepcopy(request["port"]))
    phase = request["kind"]
    methods = {"observe": lambda: port.observe(),
               "check": lambda: port.check_command(request["command_id"]),
               "execute": lambda: port.execute_command(request["command_id"], request["actions"]),
               "settle": lambda: port.settled_state(request["command_ids"]),
               "query": lambda: port.query_command(request["command_id"]),
               "receive": lambda: port.input_state(request["payload"])}
    try:
        result = methods[phase]()
    except (ValueError, RuntimeError) as exc:
        return {"error": type(exc).__name__, "state": port.state_dict()}
    def wire(value):
        if isinstance(value, Event):
            return value.state_dict()
        if isinstance(value, dict):
            return {key: wire(item) for key, item in value.items()}
        return value
    return {"result": wire(result), "event": isinstance(result, Event), "state": port.state_dict()}
