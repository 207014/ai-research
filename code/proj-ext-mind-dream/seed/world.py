"""Minimal closed-loop world organ (environment law, not seed intelligence).

Charter §4/§10: world event -> core state -> action -> organ execution -> NEW
event. Here the subject's emission causally changes what she receives next:
  * emission == the next stream byte  -> the story continues faster (advance 2)
  * emission != the next stream byte  -> the story stalls (hold, repeat)
  * no emission                        -> stream advances 1 when a byte is present
The existing time wires report clock phase and elapsed heartbeats without
byte input. An emission itself does not interrupt input silence.
The world defines physics only; no answer strategy is installed into the core.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import random
from typing import Mapping

from seed.organ import CapabilitySpec, CharacterOrgan, _finite_bounded


REACTION_BEATS = 2  # two subsequent state updates before action resolves


@dataclass
class ClosedWorldOrgan:
    """Passive byte wires + time wires + a minimal response law."""

    organ_id: str = "port.closedworld"
    inner: CharacterOrgan = field(default_factory=CharacterOrgan)
    repeats: int = 0
    advances: int = 0
    stalls: int = 0
    last_motion: int | None = None
    stream_training: bool = False
    agreement: float | None = None
    stream_emissions: int = 0
    visitor: dict | None = None
    last_emission: int | None = None

    def describe(self) -> CapabilitySpec:
        base = self.inner.describe()
        if self.stream_training:
            result = "read.agreement"
            return replace(base, organ_id=self.organ_id,
                           observation_channels=(*base.observation_channels, "read.motion", "read.motion.present",
                                                 result, "read.agreement.present", "read.self"),
                           targets={result: 1.0},
                           result_presence={result: "read.agreement.present", "read.motion": "read.motion.present"},
                           action_returns={a: {result: None if a == "write.present" else "write.present"}
                                           for a in base.action_limits})
        return replace(base, organ_id=self.organ_id,
                       observation_channels=(*base.observation_channels, "read.motion", "read.motion.present"),
                       targets={"read.motion": 1.0} if self.unread_count >= 2 else {},
                       result_presence={"read.motion": "read.motion.present"},
                       action_returns={axis: {"read.motion": None if axis == "write.present" else "write.present"}
                                       for axis in base.action_limits})

    @property
    def unread_count(self):
        return self.inner.unread_count

    @property
    def bytes_read(self):
        return self.inner.bytes_read

    @property
    def clock(self):
        return self.inner.clock

    @property
    def silence(self):
        return self.inner.silence

    @property
    def queue(self):
        return self.inner.queue

    @property
    def cursor(self):
        return self.inner.cursor

    @property
    def outputs(self):
        return self.inner.outputs

    def feed(self, data: bytes) -> None:
        self.inner.feed(data)

    def push(self, payload) -> None:
        self.inner.push(payload)

    def read(self) -> bytes:
        return self.inner.read()

    def observe(self):
        sensed = self.inner.observe()
        if self.stream_training:
            source = self._visitor_byte() if self.visitor is not None else self.read()
            echo = not source and self.last_emission is not None
            sensed.update(self.inner.byte_signals(bytes([self.last_emission]) if echo else source))
            sensed["read.self"] = 1.0 if echo else -1.0
        return sensed | {
            "read.motion": float(self.last_motion - 1) if self.last_motion is not None else 0.0,
            "read.motion.present": 1.0 if self.last_motion is not None else -1.0,
        } | ({"read.agreement": self.agreement if self.agreement is not None else 0.,
              "read.agreement.present": 1. if self.agreement is not None else -1.} if self.stream_training else {})

    def input_semantics(self):
        return self.inner.input_semantics() | {
            "read.motion": {"kind": "level", "neutral": 0.0},
            "read.motion.present": {"kind": "level", "neutral": -1.0},
        } | ({"read.agreement": {"kind": "level", "neutral": 0.},
              "read.agreement.present": {"kind": "level", "neutral": -1.},
              "read.self": {"kind": "level", "neutral": -1.}} if self.stream_training else {})

    def _visitor_byte(self):
        turn = self.visitor
        index = turn["elapsed"]
        return bytes(turn["input"][index:index + 1])

    def input_state(self, payload):
        preview = type(self)()
        preview.load_state_dict(self.state_dict())
        preview.push(payload)
        return preview.state_dict()

    def drain_outputs(self):
        return self.inner.drain_outputs()

    def _consume(self, n: int):
        for _ in range(n):
            if self.inner.unread_count:
                self.inner.cursor += 1
                self.inner.bytes_read += 1

    def execute(self, actions: Mapping[str, float]):
        spec = self.describe()
        if set(actions) - set(spec.action_limits):
            raise ValueError("unknown closed-world output channel")
        values = {key: _finite_bounded(value, *spec.action_limits[key]) for key, value in actions.items()}
        self._move(values)
        return self.observe()

    def _move(self, values):
        before = self.bytes_read
        emitted = None
        if values.get("write.present", -1.0) > 0.0:
            emitted = sum(1 << i for i in range(8)
                          if values.get(f"write.bit.{i}", -1.0) > 0.0)
            self.inner.write(bytes([emitted]))
        current = self.inner.read()
        nxt = bytes(self.inner.queue[self.inner.cursor + 1:self.inner.cursor + 2])
        if self.stream_training:
            self.last_emission = emitted
            if self.visitor is not None:
                current = self._visitor_byte()
                self.visitor["elapsed"] += 1
                nxt = self._visitor_byte()
            else:
                self._consume(1)
            self.last_motion = self.bytes_read - before if current and self.visitor is None else None
            self.stream_emissions += int(emitted is not None)
            # The source advances independently. Only the newly arrived sample and
            # the already transmitted waveform enter this scalar correlation.
            self.agreement = (None if not nxt else 0.0 if emitted is None else
                              1.0 - (emitted ^ nxt[0]).bit_count() / 4.0)
            self.inner._advance_clock(bool(current))
            return
        if emitted is not None and nxt and emitted == nxt[0]:
            self._consume(2)
            self.advances += 1
        elif emitted is not None and nxt:
            self.stalls += 1  # hold: the story waits for her
        elif emitted is None:
            self._consume(1)
        self.last_motion = self.bytes_read - before if current and (nxt or emitted is None) else None
        if nxt and self.inner.unread_count and self.inner.read() == current and emitted is not None:
            self.repeats += 1
        self.inner._advance_clock(bool(current))

    def state_dict(self) -> dict:
        return {"organ_id": self.organ_id, "inner": self.inner.state_dict(),
                "repeats": self.repeats, "advances": self.advances, "stalls": self.stalls,
                "last_motion": self.last_motion} | ({"stream_training": True, "agreement": self.agreement,
                "stream_emissions": self.stream_emissions, "last_emission": self.last_emission,
                "visitor": copy.deepcopy(self.visitor)} if self.stream_training else {})

    def load_state_dict(self, state) -> None:
        state = copy.deepcopy(state)
        self.inner = CharacterOrgan()
        # Legacy lives saved a bare CharacterOrgan state; wrap it (continuity).
        self.inner.load_state_dict(state["inner"] if "inner" in state else state)
        self.repeats = state.get("repeats", 0)
        self.advances = state.get("advances", 0)
        self.stalls = state.get("stalls", 0)
        motion = state.get("last_motion")
        if motion is not None and (type(motion) is not int or motion not in (0, 1, 2)):
            raise ValueError("invalid stream displacement")
        self.last_motion = motion
        self.stream_training = state.get("stream_training", False)
        self.agreement = state.get("agreement")
        self.stream_emissions = state.get("stream_emissions", 0)
        self.visitor = copy.deepcopy(state.get("visitor"))
        self.last_emission = state.get("last_emission")


@dataclass(frozen=True)
class WorldTrial:
    """Environment-only facts; neither instance identity nor answer is a sensor.

    cue/instruction are signs: instruction +1 means same, -1 means opposite.
    Distractors are raw bytes, preserving discrete identity on eight wires.
    timing defaults to the old hidden-cue behavior, including legacy custom
    distractor lengths. Mixed schedules use visible/short/delayed for 0/1/2.
    """

    instance_id: str
    cue: int
    instruction: int
    distractors: tuple[int, ...]
    timing: str = "delayed"

    def __post_init__(self):
        if not isinstance(self.instance_id, str) or not self.instance_id:
            raise ValueError("trial requires an instance identity")
        if type(self.cue) is not int or self.cue not in (-1, 1):
            raise ValueError("cue must be a sign")
        if type(self.instruction) is not int or self.instruction not in (-1, 1):
            raise ValueError("instruction must be a sign")
        if self.timing not in ("visible", "short", "delayed"):
            raise ValueError("unknown cue timing")
        noise = tuple(self.distractors)
        if any(type(value) is not int or not 0 <= value <= 255 for value in noise):
            raise ValueError("distractors must be raw bytes")
        if ((self.timing == "visible" and noise)
                or (self.timing == "short" and len(noise) != 1)
                or (self.timing == "delayed" and not noise)):
            raise ValueError("distractors do not match cue timing")
        object.__setattr__(self, "distractors", noise)

    def beats(self, *, reaction_window=False):
        return len(self.distractors) + 3 + (REACTION_BEATS if reaction_window else 0)


def balanced_trials(blocks=1, *, seed=0, split="evaluation", distractors=2,
                    noise_alphabet=tuple(range(256))):
    """Generate four cells per independent instance, with matched nuisance bytes.

    A block crosses both cue signs with both instruction signs. Its four cells
    share nuisance bytes, so nuisance cannot predict the successful action.
    split namespaces both instance identities and nuisance generation. Callers
    needing strictly disjoint nuisance sets supply disjoint noise_alphabet sets;
    different RNG seeds alone do not prove byte-content disjointness. Order is
    shuffled independently of the signs. No balancing schedule is a sensor.
    """
    if type(blocks) is not int or blocks < 0:
        raise ValueError("blocks must be nonnegative")
    if type(distractors) is not int or distractors < 1:
        raise ValueError("distractors must be positive")
    if type(seed) is not int or not isinstance(split, str) or not split:
        raise ValueError("invalid trial namespace")
    alphabet = tuple(noise_alphabet)
    if not alphabet or any(type(value) is not int or not 0 <= value <= 255 for value in alphabet):
        raise ValueError("noise alphabet must contain raw bytes")
    rng = random.Random(hashlib.sha256(f"{seed}:{split}".encode()).digest())
    trials = []
    for block in range(blocks):
        noise = tuple(rng.choice(alphabet) for _ in range(distractors))
        trials.extend(WorldTrial(f"{split}:{seed}:{block}:{cue}:{instruction}",
                                 cue, instruction, noise)
                      for cue in (-1, 1) for instruction in (-1, 1))
    rng.shuffle(trials)
    return trials


def mixed_trials(blocks, *, seed, split, noise_alphabet):
    """Four cells per single-timing block; three blocks cover all timings.

    ``blocks`` must be a nonnegative multiple of three: a partial group is an
    error, never silently rounded or dropped. Each group shuffles the three
    timings; each block shuffles only its four cue/instruction cells, keeping
    blocks contiguous. Matched nuisance and balanced signs prevent timing from
    identifying the answer. IDs occupy a separate namespace from C16 trials.

    Runner API: trial.timing is ``visible`` (no distractor, cue still visible at
    query), ``short`` (one distractor), or ``delayed`` (the original two). This
    label is metadata, not a new sensor or an actuator target. C16WorldOrgan
    runs all three through the same phase/execute interface and sensor wires.
    """
    if type(blocks) is not int or blocks < 0 or blocks % 3:
        raise ValueError("mixed blocks must be a nonnegative multiple of three")
    alphabet = tuple(noise_alphabet)
    # Reuse the legacy namespace/byte validation without changing its schedule.
    balanced_trials(0, seed=seed, split=split, noise_alphabet=alphabet)
    rng = random.Random(hashlib.sha256(f"{seed}:{split}:mixed".encode()).digest())
    trials = []
    for group in range(blocks // 3):
        timings = [("visible", 0), ("short", 1), ("delayed", 2)]
        rng.shuffle(timings)
        for offset, (timing, count) in enumerate(timings):
            block = group * 3 + offset
            noise = tuple(rng.choice(alphabet) for _ in range(count))
            cells = [WorldTrial(f"{split}:{seed}:mixed:{block}:{cue}:{instruction}",
                                cue, instruction, noise, timing)
                     for cue in (-1, 1) for instruction in (-1, 1)]
            rng.shuffle(cells)
            trials.extend(cells)
    return trials


def practice_trials(index: int, *, split: str, repetitions: int) -> list[WorldTrial]:
    """Return two adjacent visible pairs per repetition, or no trials at zero.

    One pair varies cue, the other instruction, with the other sign held at
    +1. Order is local to this practice namespace. IDs are world metadata.
    """
    if type(repetitions) is not int or repetitions not in (0, 1, 2):
        raise ValueError("practice repetitions must be 0, 1, or 2")
    if type(index) is not int or not isinstance(split, str) or not split:
        raise ValueError("invalid practice namespace")
    namespace = f"{split}:{index}:practice"
    sign_order = random.Random(f"{namespace}:sign-order")
    pair_order = random.Random(f"{namespace}:pair-order")
    trials = []
    for _ in range(repetitions):
        pairs = [[(-1, 1), (1, 1)], [(1, -1), (1, 1)]]
        for pair in pairs:
            sign_order.shuffle(pair)
        pair_order.shuffle(pairs)
        for pair in pairs:
            for cue, instruction in pair:
                trials.append(WorldTrial(f"{namespace}:{len(trials)}", cue,
                                         instruction, (), "visible"))
    return trials


@dataclass
class C16WorldOrgan(ClosedWorldOrgan):
    """Removable cue -> nuisance -> query -> actual action -> visible result.

    Only execute at query time changes world.result. Earlier movements have no
    delayed effect; timing never depends on the answer. Query inputs hide the
    cue except for the explicit ``visible`` timing condition.
    The live reaction window announces the raw instruction after the nuisance
    and removes it before query. The intervening beat can move the body left
    or right, with that position visible at query. Query scores only its own
    displacement. Experiments without the window keep the original physics.
    The body carries the old CharacterOrgan wires, stream, emissions and clock,
    including C14's correct-byte acceleration / wrong-byte stall / silent advance.
    For query-only leakage controls use no text or matched exogenous text: an
    agent can legitimately leave cue-dependent traces through its text actions.

    Isolation API: trials=balanced_trials(...), LiveShell(world, save_path=None),
    load_state_dict(copy_of_life), then step_once(adapt=False) for a frozen arm.
    At query time the movement result is also a goal; desired actuator
    values and instance IDs are never passed to core. Evaluators may
    read last_outcome, but must not feed it back as an extra observation.
    Remove via shell.attach_organ(world.detach()) to retain the C14 text world;
    world.inner is also available for attaching raw CharacterOrgan I/O instead.
    No file/network/OS action exists here; the default inner has no external sink.
    """

    organ_id: str = "port.c16world"
    trials: list[WorldTrial] = field(default_factory=list)
    trial_index: int = 0
    phase_index: int = 0
    last_result: float = 0.0
    last_outcome: dict = field(default_factory=dict)
    reaction_window: bool = False
    position: int = 0

    def __post_init__(self):
        self.trials = [trial if isinstance(trial, WorldTrial) else WorldTrial(**trial)
                       for trial in self.trials]
        if len({trial.instance_id for trial in self.trials}) != len(self.trials):
            raise ValueError("trial identities must be unique")
        if type(self.trial_index) is not int or not 0 <= self.trial_index <= len(self.trials):
            raise ValueError("invalid trial cursor")
        if type(self.reaction_window) is not bool:
            raise ValueError("invalid reaction window")
        if (type(self.phase_index) is not int or self.phase_index < 0
                or self.phase_index >= (self.trial.beats(reaction_window=self.reaction_window)
                                        if self.trial else 1)):
            raise ValueError("invalid trial phase")
        travel = {"query": 1, "result": 2}.get(self.phase, 0) if self.reaction_window else 0
        if type(self.position) is not int or abs(self.position) > travel:
            raise ValueError("invalid body position for trial phase")
        self.last_result = _finite_bounded(self.last_result)

    @property
    def trial(self):
        return self.trials[self.trial_index] if self.trial_index < len(self.trials) else None

    @property
    def phase(self):
        trial = self.trial
        if trial is None:
            return "idle"
        if self.phase_index == 0:
            return "cue"
        if self.phase_index <= len(trial.distractors):
            return "noise"
        query_index = trial.beats(reaction_window=self.reaction_window) - 2
        if self.phase_index == query_index:
            return "query"
        if self.phase_index < query_index:
            return "instruction" if self.phase_index == query_index - REACTION_BEATS else "reaction"
        return "result"

    @property
    def choice_axis(self):
        """The sole result-dependent actuator axis, never its successful value."""
        return "world.act" if self.phase == "query" else None

    @property
    def choice_result(self):
        return "world.result" if self.phase == "query" else None

    def describe(self):
        base = super().describe()
        world = ("world.cue", "world.instruction", "world.noise.present",
                 *(f"world.noise.bit.{i}" for i in range(8)),
                 *(f"world.phase.{phase}" for phase in ("cue", "noise", "query", "result")),
                 "world.result", "world.result.present")
        if self.reaction_window:
            world += ("world.position",)
        return CapabilitySpec(
            self.organ_id, base.observation_channels + world,
            dict(base.action_limits) | {"world.act": (-1.0, 1.0)},
            dict(base.action_values) | {"world.act": (-1.0, 0.0, 1.0)},
            dict(base.targets) | ({"world.result": 1.0} if self.phase == "query" else {}),
            result_presence={**base.result_presence, "world.result": "world.result.present"},
            action_returns={**base.action_returns, "world.act": {"world.result": None}})

    def input_semantics(self):
        return super().input_semantics() | {
            channel: {"kind": "level", "neutral": 0.0 if channel in (
                "world.cue", "world.instruction", "world.result", "world.position") else -1.0}
            for channel in self.describe().observation_channels
            if channel.startswith("world.")}

    def observe(self):
        phase, trial = self.phase, self.trial
        noise = trial.distractors[self.phase_index - 1] if phase == "noise" else 0
        cue_visible = phase == "cue" or (phase in ("instruction", "reaction", "query")
                                        and trial.timing == "visible")
        instruction_visible = phase == ("instruction" if self.reaction_window else "query")
        return super().observe() | {
            "world.cue": float(trial.cue) if cue_visible else 0.0,
            "world.instruction": float(trial.instruction) if instruction_visible else 0.0,
            "world.noise.present": 1.0 if phase == "noise" else -1.0,
            **{f"world.noise.bit.{i}": 1.0 if noise & (1 << i) else -1.0
               for i in range(8)},
            **{f"world.phase.{name}": 1.0 if phase == name else -1.0
               for name in ("cue", "noise", "query", "result")},
            "world.result": self.last_result if phase == "result" else 0.0,
            "world.result.present": 1.0 if phase == "result" else -1.0,
        } | ({"world.position": self.position / 2} if self.reaction_window else {})

    def _move(self, values):
        phase, trial = self.phase, self.trial
        super()._move(values)
        if phase in ("reaction", "query"):
            voltage = values.get("world.act", 0.0)
            movement = 1 if voltage > 0 else -1 if voltage < 0 else 0
            if self.reaction_window:
                self.position += movement
        if phase == "query":
            # Score the displacement of this action, not the starting position
            # or the sum of earlier actions. No unexecuted result is delivered.
            self.last_result = float(movement * trial.cue * trial.instruction)
            self.last_outcome = {"instance_id": trial.instance_id,
                                 "action": movement, "result": self.last_result}
        if phase == "result":
            self.trial_index += 1
            self.phase_index = 0
            self.position = 0
        elif trial is not None:
            self.phase_index += 1

    def detach(self):
        """Remove only C16; retain the same live text body and its C14 physics."""
        return ClosedWorldOrgan(inner=self.inner, repeats=self.repeats,
                                advances=self.advances, stalls=self.stalls, last_motion=self.last_motion,
                                stream_training=self.stream_training, agreement=self.agreement,
                                stream_emissions=self.stream_emissions, visitor=copy.deepcopy(self.visitor),
                                last_emission=self.last_emission)

    def state_dict(self):
        return super().state_dict() | {
            "trials": [asdict(trial) for trial in self.trials],
            "trial_index": self.trial_index, "phase_index": self.phase_index,
            "last_result": self.last_result, "last_outcome": copy.deepcopy(self.last_outcome),
        } | ({"reaction_window": True, "position": self.position} if self.reaction_window else {})

    def load_state_dict(self, state):
        # Old character/closed-world snapshots retain their complete byte/time
        # state while this constructor's new trials join the same existing life.
        candidate = type(self)(
            trials=copy.deepcopy(state.get("trials", self.trials)),
            trial_index=state.get("trial_index", 0), phase_index=state.get("phase_index", 0),
            last_result=state.get("last_result", 0.0),
            last_outcome=copy.deepcopy(state.get("last_outcome", {})),
            reaction_window=state.get("reaction_window", False),
            position=state.get("position", 0))
        ClosedWorldOrgan.load_state_dict(candidate, state)
        self.__dict__.update(candidate.__dict__)
