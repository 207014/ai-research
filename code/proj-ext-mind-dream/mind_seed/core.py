"""A persistent recurrent graph with numeric learning and bounded growth."""

from __future__ import annotations

import copy
import hashlib
import math
import json
import base64
import random
import zlib
from dataclasses import asdict, dataclass, field, fields, replace
from fractions import Fraction
from itertools import product
from typing import Iterable, Mapping

import numpy as np

from .gate import ActionProposal
from .schema import (Event, FrozenDict, bounded_float, canonical_bytes, finite_float, nonnegative_int,
                     sha256_json, freeze_json, thaw_json, capacity_contract)
from .machine import execute, number, in_proof_context, MachineResult
from . import growth_policy, kernel, wide
from .credit import CreditRef, DEFAULT_CREDIT_STORE, OwnedCreditStage
from .history import (DEFAULT_HISTORY_STORE, EMPTY_SEGMENTS, ContextRope, checked_event,
                      migrate_archive)


DEFAULT_PROGRAM = [["input", 0, "activation"], ["tanh", 0, 0],
                   ["emit", "state", 0], ["halt"]]

# Experience uses the measured room in the one authorized Core container.
# Historical budget_share values remain request metadata, never a hidden cap.
GROWTH_RECENT = 16
GROWTH_CATEGORIES = ("learning", "parameter", "connect", "disconnect", "nodes",
                     "memory", "experience", "experience_program", "program",
                     "learning_program", "prediction", "selection", "proposal",
                     "memory_rule", "joint", "other")
# Birth feature program of the growth policy (§8 phi(context, c)): the candidate's
# own category record in the growth ledger plus its descriptor. Replaceable data,
# never a read of the policy (h, W) itself.
POLICY_FEATURES = ("category_accept_rate", "category_mean_delta", "category_novelty",
                   "candidate_value", "candidate_size")
# L genes with no meaningful ceiling: the born learning family doubles or halves
# them relative to their current value (growth_amplitude_ratio stays a ratio <= 1).
RELATIVE_GENES = tuple((field, double) for field in (
    "weight_limit", "credit_clip", "growth_amplitude_ratio", "proposal_pool")
    for double in (True, False))


def _u01(seed: int, *parts: object) -> float:
    digest = hashlib.blake2b(canonical_bytes([seed, *parts]), digest_size=8).digest()
    return int.from_bytes(digest, "little") / float(1 << 64)


def name_code(name: str) -> int:
    """Stable small integer for a feature name, usable as a VM input."""
    return int(hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:8], 16) % 256


@dataclass(frozen=True)
class CoreConfig:
    seed: int = 0
    initial_nodes: int = 16
    initial_edges: int = 32
    max_nodes: int = 4096
    max_edges: int = 16384
    state_decay: float = 0.85
    learning_rate: float = 0.04
    trace_decay: float = 0.9
    weight_limit: float = 3.0
    # L (learned) birth genes: the subject may rewrite these via the learning op,
    # so they are not capability ceilings. Defaults reproduce the current law.
    # credit_clip bounds the remote-credit gradient; growth_amplitude_ratio sets
    # the Net2Wider birth mutation as a fraction of weight_limit.
    credit_clip: float = 1.0
    growth_amplitude_ratio: float = 0.01
    # L birth gene: generator opportunities per growth draw (§8 pool size B). The
    # actual pool is also bounded by the granted budget; two is the smallest pool
    # in which the growth policy has a choice to learn from at birth.
    proposal_pool: int = 2
    # Replaceable birth policy, not an external action override. It is also the
    # growth-pool exploration floor eps of p = (1-eps)q + eps/|pool|.
    exploration: float = 0.4
    tick_cost: float = 0.25
    action_cost: float = 0.05
    machine_fuel: int = 64
    memory_capacity: int = 4096
    event_capacity: int = 4096
    encoding_capacity: int = capacity_contract()["core_default_bytes"]
    # Gated plasticity (metaplasticity, BIO_GROWTH_REFERENCE law 1): a per-node
    # gate from contribution history scales the remote-credit update. Default
    # off reproduces the prior law exactly (p == 1); zero-drift and exploration
    # are preserved for any legal gate (GATED_PLASTICITY_THEORY.md).
    plasticity_gate: bool = False
    plasticity_min: float = 0.15
    plasticity_c0: float = 0.01
    plasticity_reopen: float = 0.5
    plasticity_ema: float = 0.05
    plasticity_shuffle: bool = False
    # S0.1 multiplicative gated transition enable. Default True reproduces the
    # current law byte-for-byte. False disables the gate term and freezes g_ic
    # at zero, giving the additive control (SEED_LEARNING_THEORY §14, A123).
    gated_transition: bool = True

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name in ("initial_nodes", "initial_edges", "max_nodes", "max_edges",
                     "machine_fuel", "memory_capacity", "event_capacity"):
            nonnegative_int(getattr(self, name))
        contract = capacity_contract()
        if not contract["core_default_bytes"] <= nonnegative_int(self.encoding_capacity) <= contract["core_max_bytes"]:
            raise ValueError("invalid authorized state encoding capacity")
        if not 1 <= self.initial_nodes <= self.max_nodes:
            raise ValueError("invalid node capacity or growth patience")
        if self.initial_edges > min(self.max_edges, self.initial_nodes ** 2):
            raise ValueError("initial edges exceed unique graph capacity")
        for name in ("state_decay", "learning_rate", "trace_decay", "exploration"):
            bounded_float(getattr(self, name), 0.0, 1.0)
        if finite_float(self.weight_limit) <= 0.0:
            raise ValueError("weight limit must be positive")
        if finite_float(self.credit_clip) < 0.0:
            raise ValueError("credit clip must be nonnegative")
        if not 0.0 <= finite_float(self.growth_amplitude_ratio) <= 1.0:
            raise ValueError("growth amplitude ratio must be in [0,1]")
        if type(self.proposal_pool) is not int or self.proposal_pool < 1:
            raise ValueError("proposal pool must be a positive integer")
        for name in ("tick_cost", "action_cost"):
            bounded_float(getattr(self, name), 0.0, float("inf"))
        if self.tick_cost <= 0.0:
            raise ValueError("every tick must have a positive resource cost")
        if not 1 <= self.machine_fuel <= 10000 or self.event_capacity < 1:
            raise ValueError("invalid compute quantum or event capacity")
        if type(self.plasticity_gate) is not bool or type(self.plasticity_shuffle) is not bool:
            raise ValueError("plasticity flags must be boolean")
        if type(self.gated_transition) is not bool:
            raise ValueError("gated_transition must be boolean")
        if not 0.0 < self.plasticity_min <= 1.0:
            raise ValueError("plasticity floor must be in (0,1]")
        if finite_float(self.plasticity_c0) <= 0.0:
            raise ValueError("plasticity contribution scale must be positive")
        if finite_float(self.plasticity_reopen) < 0.0:
            raise ValueError("plasticity reopen weight must be nonnegative")
        if not 0.0 < self.plasticity_ema <= 1.0:
            raise ValueError("plasticity EMA rate must be in (0,1]")


@dataclass
class Node:
    node_id: int
    state: float = 0.0
    bias: float = 0.0
    program: list = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROGRAM))
    machine_state: dict | None = None
    machine_inputs: dict = field(default_factory=dict)
    # Stable identity (protocol §3). node_id is the dense execution coordinate
    # and reindexes on delete; uid is allocated once by the persistent Core
    # allocator and never regresses or is reused, so identity survives a shift.
    uid: int = -1


@dataclass
class Edge:
    source: int
    target: int
    weight: float
    trace: float = 0.0
    # Stable identity; source/target are dense execution coordinates that shift
    # when a node is deleted, while uid stays bound to this connection.
    uid: int = -1


@dataclass(frozen=True)
class RewriteProposal:
    base_digest: str
    operations: list[dict]
    certificate: dict | None = None
    source: str = "external"  # adaptive_experience | fixed_grammar | proposal_rule
                                 # | byte_enumeration | learned_program
                                 # | short_code_enumeration | external


PROPOSAL_SOURCES = frozenset({
    "adaptive_experience", "fixed_grammar", "proposal_rule",
    "byte_enumeration", "learned_program",
    "short_code_enumeration", "local_program_mutation", "external",
})


def _validate_source(source):
    if not isinstance(source, str) or source not in PROPOSAL_SOURCES:
        raise ValueError(f"invalid proposal source: {source!r}")
    return source


def _pair(a, b):
    diagonal = a + b
    return diagonal * (diagonal + 1) // 2 + b


def _unpair(value):
    diagonal = (math.isqrt(8 * value + 1) - 1) // 2
    second = value - diagonal * (diagonal + 1) // 2
    return diagonal - second, second


_REGISTER_WRITES = frozenset({
    "const", "input", "load", "recall", "context_size", "add", "sub",
    "mul", "div", "mod", "lt", "eq", "xor", "and", "or", "tanh",
})


def _instruction_registers(instruction):
    """Read register operands using the VM's operand positions, not integers in data."""
    op, *args = instruction
    if op in ("const", "input", "load", "context_size", "jz"):
        result = [args[0]]
    elif op in ("recall", "tanh"):
        result = args[:2]
    elif op in ("store", "emit"):
        result = [args[1]]
    elif op in ("add", "sub", "mul", "div", "mod", "lt", "eq", "xor", "and", "or"):
        result = args[:3]
    else:
        result = []
    key = (args[1] if op in ("input", "load") else
           args[0] if op in ("store", "emit", "erase") else None)
    if isinstance(key, list) and len(key) == 1:
        result += key
    return result


def _rebase_program(code, map_target):
    result = thaw_json(code)
    for instruction in result:
        if instruction[0] == "jump" and len(instruction) == 2:
            instruction[1] = map_target(instruction[1])
        elif instruction[0] == "jz" and len(instruction) == 3:
            instruction[2] = map_target(instruction[2])
    return result


def _reject_legacy_inputs(code, where):
    # Pre-v14 dumped parameter.<slot>/parameter.present.<slot>/state.<index>
    # inputs; restored they would silently read 0. A dynamic [reg] key can only
    # name a number string, so scanning literal input keys is complete.
    for pc, instruction in enumerate(code):
        if (isinstance(instruction, list) and len(instruction) == 3
                and instruction[0] == "input" and isinstance(instruction[2], str)):
            name = instruction[2]
            if name.startswith("parameter.") or (
                    name.startswith("state.") and name[6:].isdigit() and name[6:].isascii()):
                raise ValueError(
                    f"saved {where} instruction {pc} reads removed input {name!r}; "
                    "rewrite it to ref_load through a §12 migration")


def _guard_program(code, flag):
    """Compile a call guard, preserving every original jump including its end target."""
    used = {register for instruction in code
            for register in _instruction_registers(instruction)}
    register = next((index for index in range(64) if index not in used), None)
    if register is None or len(code) + 2 > 4096:
        return None
    return ([["input", register, flag], ["jz", register, len(code) + 2]]
            + _rebase_program(code, lambda target: target + 2))


def _proposal_literal_program(operations):
    raw = canonical_bytes(operations)
    if len(raw) > 256:
        return None
    code = []
    for index, value in enumerate(raw):
        code += [["const", 0, value], ["emit", f"rewrite.{index}", 0]]
    return code + [["halt"]]


def _keep(value):
    return value


def _shallow_list(value):
    return None if value is None else list(value)


def _thaw_memory(value):
    # Only experience_model is nested-mutated; wrap it in CoW so a write batch
    # re-serializes just the changed sub-tree while unchanged branches stay
    # frozen and are shared by identity on re-freeze (avoids O(memory) refreeze).
    from .cow import thaw_cow
    mem = dict(value)
    model = mem.get("experience_model")
    if isinstance(model, FrozenDict):
        mem["experience_model"] = thaw_cow(model)
    return mem


_NODE_FIELDS = tuple(item.name for item in fields(Node))
_EDGE_FIELDS = tuple(item.name for item in fields(Edge))
# Fields mirrored by the committed view (§11:79). A sealed Core holds them as
# shared immutable branches and re-owns one on first access with this thaw:
# _keep for immutable values (frozen programs/frames included), shallow for
# containers of immutable items, thaw_json where nested data is written.
_LAZY = {
    "config": _keep, "prediction_channels": _keep, "action_channels": _keep,
    "result_channels": _keep, "step_index": _keep, "neural_clock": _keep,
    "_next_uid": _keep, "credit_ref": _keep, "pending": _keep, "last_error": _keep,
    "search_cursor": _keep, "rewrite_count": _keep, "event_segments": _keep,
    "learning_program": _keep, "learning_state": _keep, "learning_inputs": _keep,
    "learning_refs": _keep,
    "nodes": lambda items: [Node(**item) for item in items],
    "edges": lambda items: [Edge(**item) for item in items],
    "input_weights": thaw_json, "gate_weights": thaw_json, "prediction_weights": thaw_json,
    "prediction_bias": dict, "action_effects": thaw_json, "observation_effects": thaw_json,
    "conditional_effects": thaw_json, "rules": dict,
    "last_predictions": dict, "last_actions": dict, "last_observations": dict,
    "previous_state": list, "contribution_ema": list, "default_nodes": _shallow_list,
    "parameter_layout": _shallow_list, "memory": _thaw_memory, "events": list,
    "evidence": thaw_json, "program_actions": dict, "growth_state": thaw_json,
}
# Container fields whose frozen view branch is the sealed value.
_MIRRORED = ("nodes", "edges", "input_weights", "gate_weights", "prediction_weights",
             "prediction_bias", "action_effects", "observation_effects",
             "conditional_effects", "rules", "last_predictions", "last_actions",
             "last_observations", "previous_state", "memory", "events", "evidence",
             "learning_program", "learning_state", "learning_inputs", "program_actions")
_EMPTY_VIEW = freeze_json({})
# One entry keyed by the head segment cid: the materialized archived prefix is a
# pure function of that content address, so every Core of a life shares it.
_ARCHIVED = {}


def _legacy_archive_events(archive):
    """Decode and validate a schema-1 packed archive; used only by migration."""
    raw = base64.b64decode(archive, validate=True)
    decoder = zlib.decompressobj()
    # DEFLATE emits at most 258 bytes per length/distance pair, consuming at
    # least two bits: decoded bytes <= compressed bytes * 8 * 258 / 2. Literals
    # consume at least one bit per byte; stored blocks use a byte.
    decoded_limit = len(raw) * 1032
    decoded = decoder.decompress(raw, decoded_limit + 1)
    if len(decoded) > decoded_limit or not decoder.eof or decoder.unused_data:
        raise ValueError("event archive exceeds format bound or is incomplete")
    archived = json.loads(decoded.decode("utf-8"))
    if not isinstance(archived, list):
        raise ValueError("invalid event archive")
    events = [checked_event(event) for event in archived]
    if any(a["time"] > b["time"] for a, b in zip(events, events[1:])):
        raise ValueError("archived event order is inconsistent")
    return events


class SeedCore:
    """One homogeneous recurrent graph with online action-conditioned prediction."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        *,
        prediction_channels: Iterable[str] = ("obs.signal",),
        action_channels: Iterable[str] = ("act.motor",),
    ) -> None:
        self.config = config or CoreConfig()
        # Persistent monotonic UID allocator (protocol §3). Every node, edge and
        # parameter slot draws a stable identity from this high-water mark; it
        # only increases, so a retired UID is never reused. The Runtime keeps it
        # from regressing across a growth-trial reject (_copy_life).
        self._next_uid = 0
        self.nodes = [
            Node(i, bias=(_u01(self.config.seed, "bias", i) - 0.5) * 0.02)
            for i in range(self.config.initial_nodes)
        ]
        count = len(self.nodes)
        self.edges = [
            Edge(i % count, (i % count + 1 + i // count) % count,
                 (_u01(self.config.seed, "edge", i) - 0.5) * 0.1)
            for i in range(self.config.initial_edges)
        ]
        for node in self.nodes:
            node.uid = self._alloc_uid()
        for edge in self.edges:
            edge.uid = self._alloc_uid()
        self.input_weights: dict[str, list[float]] = {}
        # Multiplicative gated transition (SEED_CONTRACT S0.1): gate_weights[c][i]
        # is g_ic, the input-modulated recurrent self-gain. Same shape as
        # input_weights, zero at birth so a fresh seed starts purely additive and
        # the gate emerges from credit instead of being designed.
        self.gate_weights: dict[str, list[float]] = {}
        self.prediction_weights: dict[str, list[float]] = {}
        self.prediction_bias: dict[str, float] = {}
        self.action_effects: dict[str, dict[str, float]] = {}
        self.observation_effects: dict[str, dict[str, float]] = {}
        self.conditional_effects: dict[str, dict[str, list[float]]] = {}
        # None preserves the byte encoding of legacy states until a layout edit.
        self.parameter_layout: list[list | None] | None = None
        self.result_channels: tuple[str, ...] = ()
        self.rules: dict[str, list] = {}
        self.prediction_channels: tuple[str, ...] = ()
        self.action_channels: tuple[str, ...] = ()
        self.step_index = 0
        # neural_clock counts completed whole-graph neural state steps (think and
        # tick alike). It is its own identity, never the event order (sequence) or
        # an external transaction (command_id); step_index still counts action ticks.
        self.neural_clock = 0
        # Transient single-Clock guard: state_step sets it, the same-Clock tick
        # consumes it so one authorized Clock forwards exactly once. Not durable.
        self._state_stepped = False
        self.last_predictions: dict[str, float] = {}
        self.last_actions: dict[str, float] = {}
        self.last_observations: dict[str, float] = {}
        self.previous_state = [0.0 for _ in self.nodes]
        # Metaplasticity: slow mean-square readout-credit history per node. A new
        # node starts at 0 (high-plasticity window); established contribution
        # lowers its gate. Inert while plasticity_gate is off.
        self.contribution_ema = [0.0 for _ in self.nodes]
        # Full-RTRL state-sensitivity traces live in one immutable chunked credit
        # anchor (mind_seed.credit); the Core holds only a shared CreditRef, never
        # a deep-copyable E array. None is the empty trace before first activation.
        # E[e][j]=dx_j/dw_e, E_u[c][i][k]=dx_k/du_ci, E_g[c][i][k]=dx_k/dg_ic,
        # E_b[i][k]=dx_k/db_i, all advanced by the complete recurrent Jacobian.
        self.credit_ref: CreditRef | None = None
        self.default_nodes = None
        self.pending = False
        self.last_error = 0.0
        self.memory: dict = {}
        self.events: list[dict] = []
        self.evidence = {"models": [], "weights": [], "normalizer": "1", "status": "EMPTY"}
        self.search_cursor = 0
        self.rewrite_count = 0
        self.learning_program: list | None = None
        self.learning_state: dict | None = None
        self.learning_inputs: dict = {}
        self.learning_refs: dict | None = None
        self.event_segments = EMPTY_SEGMENTS
        self.program_actions: dict[str, float] = {}
        # Tick diagnostics; Runtime persists them with the actual command.
        self.last_selection: dict = {}
        # The growth ledger and the growth policy learned from it (§8/§9 under
        # "policy"). Shared life between live and the concurrent baseline: a
        # reject changes computation, never the subject's growth experience.
        self.growth_state: dict = {}
        self.bind_channels(prediction_channels, action_channels)

    @property
    def node_count(self) -> int:
        return len(self._peek("nodes"))

    @property
    def edge_count(self) -> int:
        return len(self._peek("edges"))

    def _alloc_uid(self) -> int:
        """Draw the next stable identity and advance the persistent high-water mark."""
        uid = self._next_uid
        self._next_uid += 1
        return uid

    @staticmethod
    def _channels(values: Iterable[str], *, allow_empty: bool = False) -> tuple[str, ...]:
        result = tuple(values)
        if (not result and not allow_empty) or len(set(result)) != len(result):
            raise ValueError("channels must be unique and nonempty")
        if any(not isinstance(value, str) or not value for value in result):
            raise ValueError("invalid channel name")
        return result

    def bind_channels(
        self, prediction_channels: Iterable[str], action_channels: Iterable[str]
    ) -> None:
        if self.pending:
            raise ValueError("cannot rebind channels during an unsettled tick")
        if self.learning_state and not self.learning_state["halted"]:
            raise ValueError("finish or migrate the learning computation before rebinding channels")
        observations = self._channels(prediction_channels)
        actions = self._channels(action_channels, allow_empty=True)
        if set(observations) & set(self.result_channels):
            raise ValueError("result and observation channels overlap")
        known_inputs = set(self.input_weights) | set(observations)
        known_actions = set(actions)
        for effects in self.action_effects.values():
            known_actions.update(effects)
        adds_parameters = (not set(observations) <= set(self.input_weights)
                           or not set(observations) <= set(self.prediction_weights)
                           or any(set(row) != known_inputs for row in self.observation_effects.values())
                           or any(set(row) != known_actions for row in self.action_effects.values()))
        if adds_parameters and (self.input_weights or self.prediction_weights):
            self._ensure_parameter_layout()
        for channel in observations:
            if channel not in self.input_weights:
                self.input_weights[channel] = [
                    (_u01(self.config.seed, "input", channel, i) - 0.5) * 0.4
                    for i in range(self.node_count)
                ]
            if channel not in self.gate_weights:
                # Zero birth (not _u01): the additive drive is the starting
                # point, the multiplicative gate is learned from credit.
                self.gate_weights[channel] = [0.0] * self.node_count
        self.prediction_channels = observations
        self.action_channels = actions
        for channel in observations:
            self._ensure_output_channel(channel)
        for channel in self.prediction_weights:
            self._ensure_output_channel(channel)
        if self.parameter_layout is not None:
            self._ensure_parameter_layout()
        self.last_predictions = {}
        self.last_actions = {}
        self.last_observations = {}

    def _observations(self, values: Mapping[str, float]) -> dict[str, float]:
        if set(values) != set(self.prediction_channels):
            raise ValueError("observation channels differ from the bound capability")
        return {channel: bounded_float(values[channel]) for channel in self.prediction_channels}

    def validate_goals(self, goals: Mapping[str, float]) -> dict[str, float]:
        if set(goals) - set(self.output_channels):
            raise ValueError("goal refers to an unavailable observation channel")
        return {channel: bounded_float(goals[channel]) for channel in sorted(goals)}

    @property
    def output_channels(self):
        return self.prediction_channels + self.result_channels

    def add_result_channel(self, channel):
        channel, = self._channels((channel,))
        if channel in self.output_channels:
            return
        if self.pending:
            raise ValueError("cannot add a result while a prediction is pending")
        if self.learning_state and not self.learning_state["halted"]:
            raise ValueError("finish or migrate the learning computation before rebinding channels")
        self._ensure_parameter_layout()
        self._ensure_output_channel(channel)
        self.result_channels += (channel,)
        self._ensure_parameter_layout()
        self.last_predictions = {}
        self.last_actions = {}
        self.last_observations = {}

    def _ensure_output_channel(self, channel):
        """Extend output storage across all retained input and action columns."""
        known_actions = set(self.action_channels)
        for effects in self.action_effects.values():
            known_actions.update(effects)
        if channel not in self.prediction_weights:
            self.prediction_weights[channel] = [
                (_u01(self.config.seed, "readout", channel, i) - 0.5) * 0.2
                for i in range(self.node_count)]
            self.prediction_bias[channel] = 0.0
            self.observation_effects[channel] = {}
            self.action_effects[channel] = {}
            self.conditional_effects[channel] = {}
        for source in self.input_weights:
            self.observation_effects[channel].setdefault(source, 0.0)
        for action in sorted(known_actions):
            self.action_effects[channel].setdefault(action, 0.0)
            self.conditional_effects[channel].setdefault(action, [0.0] * self.node_count)

    def capture_context(self):
        """Actual pre-action features, independent of feedback arrival time.

        The credit trace is bound as the shared immutable CreditRef; deepcopy
        leaves it by identity, so no whole-E copy enters the action context.
        """
        return copy.deepcopy({
            "observations": self.last_observations,
            "states": [n.state for n in self.nodes], "previous": self.previous_state,
            "actions": self.last_actions,
            "credit_ref": self.credit_ref,
            "default_nodes": (self.default_nodes if self.default_nodes is not None else
                              [node.program == DEFAULT_PROGRAM for node in self.nodes]),
        })

    def _zero_families(self):
        return OwnedCreditStage.zeros(
            n=self.node_count, edge_count=len(self.edges),
            input_channels=tuple(sorted(self.input_weights)),
            gate_channels=tuple(sorted(self.gate_weights))).families

    def _publish_credit(self, families, terminal_clock=None):
        return DEFAULT_CREDIT_STORE.publish(
            families, n=self.node_count, edge_count=len(self.edges),
            input_channels=tuple(sorted(self.input_weights)),
            gate_channels=tuple(sorted(self.gate_weights)),
            terminal_clock=self.step_index if terminal_clock is None else terminal_clock,
            edge_uids=[edge.uid for edge in self.edges],
            node_uids=[node.uid for node in self.nodes])

    def _credit_snapshot(self):
        """Trace rows keyed by stable UID, captured before a graph edit mutates layout."""
        ref = self.credit_ref
        if ref is None:
            return None
        return {
            "node_uids": [node.uid for node in self.nodes],
            "edge": {edge.uid: list(row) for edge, row in zip(self.edges, ref.rows("edge"))},
            "bias": {node.uid: list(row) for node, row in zip(self.nodes, ref.rows("bias"))},
            "input": {c: {node.uid: list(row) for node, row in zip(self.nodes, ref.rows("input", c))}
                      for c in ref["input_channels"]},
            "gate": {c: {node.uid: list(row) for node, row in zip(self.nodes, ref.rows("gate", c))}
                     for c in ref["gate_channels"]},
        }

    def _migrate_credit(self, before):
        """Rebuild trace families for the edited graph by UID, never by dense index.

        Both axes are identities: a row belongs to a parameter (edge or node UID)
        and column k is dx_k for node k, so columns are re-addressed by node UID as
        well. A surviving (row, column) pair keeps its value verbatim; a column for
        a new node is zero (it had no sensitivity at t-1); a new row starts at zero;
        a deleted row or column is dropped. This is the declared new-epoch init
        (protocol §3): it preserves x and learned theta, not an exact historical
        gradient transport across the rewrite.
        """
        if before is None:
            return self._publish_credit(self._zero_families())
        n = self.node_count
        old_column = {uid: k for k, uid in enumerate(before["node_uids"])}
        columns = [old_column.get(node.uid) for node in self.nodes]

        def carry(row):
            if row is None:
                return [0.0] * n
            return [0.0 if k is None else row[k] for k in columns]

        families = {
            "edge": [carry(before["edge"].get(edge.uid)) for edge in self.edges],
            "bias": [carry(before["bias"].get(node.uid)) for node in self.nodes],
            "input": {c: [carry(before["input"].get(c, {}).get(node.uid)) for node in self.nodes]
                      for c in sorted(self.input_weights)},
            "gate": {c: [carry(before["gate"].get(c, {}).get(node.uid)) for node in self.nodes]
                     for c in sorted(self.gate_weights)},
        }
        return self._publish_credit(families)

    def _credit_families(self):
        """Current trace rows, zero-initialized per family where the stored layout
        no longer matches the live graph (the same repair the recursion always did)."""
        ref = self.credit_ref
        if ref is None:
            return self._zero_families()
        n = self.node_count
        same_n = ref["n"] == n
        edge_ok = same_n and ref["edge_count"] == len(self.edges)
        input_ok = same_n and tuple(ref["input_channels"]) == tuple(sorted(self.input_weights))
        gate_ok = same_n and tuple(ref["gate_channels"]) == tuple(sorted(self.gate_weights))
        zeros = self._zero_families()
        return {
            "edge": ref.rows("edge") if edge_ok else zeros["edge"],
            "bias": ref.rows("bias") if same_n else zeros["bias"],
            "input": {c: (ref.rows("input", c) if input_ok else zeros["input"][c])
                      for c in zeros["input"]},
            "gate": {c: (ref.rows("gate", c) if gate_ok else zeros["gate"][c])
                     for c in zeros["gate"]},
        }

    def _context_credit_families(self, context):
        """Resolve the trace bound in an action context (immutable ref or legacy array)."""
        ref = context.get("credit_ref")
        if ref is not None:
            resolved = ref if isinstance(ref, CreditRef) else DEFAULT_CREDIT_STORE.resolve(ref)
            return {"edge": resolved.rows("edge"), "bias": resolved.rows("bias"),
                    "input": {c: resolved.rows("input", c) for c in resolved["input_channels"]},
                    "gate": {c: resolved.rows("gate", c) for c in resolved["gate_channels"]}}
        if any(key in context for key in ("edge_eligibility", "bias_eligibility",
                                          "input_eligibility", "gate_eligibility")):
            return {"edge": context.get("edge_eligibility"),
                    "bias": context.get("bias_eligibility"),
                    "input": context.get("input_eligibility"),
                    "gate": context.get("gate_eligibility")}
        return None

    @staticmethod
    def _valid_rows(rows, count, width):
        if rows is None:
            return None
        try:
            if len(rows) != count or any(len(row) != width for row in rows):
                return None
        except TypeError:
            return None
        return rows

    def _traces_for_learning(self, context):
        """Per-family all-or-nothing selection of the context's captured trace.

        Protocol §3 initial-trace rule: when the context eligibility shape does
        not match the live graph (a cross-epoch action whose old E cannot be
        transported to the new graph), remote credit uses the new epoch's DECLARED
        zero init -- never the current advanced E. The graph migration preserves x
        and learned theta; the historical gradient is honestly not carried across
        a rewrite, and there is no reparameterization Jacobian to transport it.
        """
        n = self.node_count
        ctx = self._context_credit_families(context)
        zeros = self._zero_families()
        bias = self._valid_rows(ctx.get("bias") if ctx else None, n, n)
        if bias is None:
            bias = zeros["bias"]
        edge = self._valid_rows(ctx.get("edge") if ctx else None, len(self.edges), n)
        if edge is None:
            edge = zeros["edge"]
        ctx_input = ctx.get("input") if ctx else None
        input_ok = (isinstance(ctx_input, dict) and set(ctx_input) == set(self.input_weights)
                    and all(self._valid_rows(ctx_input[c], n, n) is not None
                            for c in self.input_weights))
        ctx_gate = ctx.get("gate") if ctx else None
        gate_ok = (isinstance(ctx_gate, dict) and set(ctx_gate) == set(self.gate_weights)
                   and all(self._valid_rows(ctx_gate[c], n, n) is not None
                           for c in self.gate_weights))
        input_rows = {c: (ctx_input[c] if input_ok else zeros["input"][c]) for c in self.input_weights}
        gate_rows = {c: (ctx_gate[c] if gate_ok else zeros["gate"][c]) for c in self.gate_weights}
        return bias, input_rows, gate_rows, edge

    def rule_call_contract(self):
        """Canonical description of rule fuel allocation and selection sequencing.

        This dict is the single authoritative source for role-specific fuel
        numbers and the selection-input specification.  ``_rule_fuel`` reads
        from it so the 256-floor appears exactly once; ``rewrite_certificate_context``
        includes it so a changed contract (e.g. a different ``machine_fuel``)
        automatically invalidates certificates that were issued under the old one.
        """
        selection_floor = max(self.config.machine_fuel, 256)
        return {
            "version": 14,
            "fuel": {
                "selection": selection_floor,
                "prediction": max(self.config.machine_fuel, 3 * len(self.output_channels) + 3),
                "proposal": max(self.config.machine_fuel, 2 * 256 + 1),
                "default": self.config.machine_fuel,
            },
            # Inputs visible to the selection rule. ``current.*`` are the
            # base-policy actions computed before selection runs; ``step`` is
            # the Core's current step index. Parameters and node states are read
            # on demand through the §8 RawRef roles below, not dumped as inputs.
            "selection_inputs": [
                "observations", "goal.*", "current.*",
                "sample.*", "explore.rate", "step",
                "growth.*", "resource.*", "self.*",
            ],
            "refs": {
                "roles": ["parameters", "states"],
                "parameters": "stable-slot list (_parameter_bindings order); live slot [value], retired []; presence=ref_size ['parameters',slot], value=ref_load ['parameters',slot,0]",
                "states": "node-state list (node order); prediction/learning use the context states, selection the current node states",
                "provision": "lazy: only roles the program reads; a dynamic [reg] role gets both; no ref instruction -> refs=None (binding byte-identical)",
                "resume": "the learning frame re-supplies its frozen start snapshot (consistent read); machine recomputes the CID and rejects a mismatch",
                "exclusion": "growth_state policy (h,W) derivation source is never in any ref; verified by CID invariance",
            },
            # ``current.*`` is the base-policy result (after goals/objective),
            # never a teacher answer.
            "current_definition": "birth_policy_actions_including_core_exploration_before_selection",
            "selection_outputs": ["action.<channel>", "explore.<channel>"],
            "explore_definition": "program_requested_sampling_probability_using_sample_inputs",
            "action_order": ["base_policy", "birth_exploration", "selection",
                             "selection_requested_exploration", "node_outputs",
                             "exploration_floor"],
            "learning_default": "birth_gradient_unless_completed_learner_emits_nonpositive_learn.default",
            "learning_write_order": ["birth_gradient", "learner_set_outputs"],
            "prediction_default": "birth_logit_plus_program_outputs_unless_nonpositive_predict.default",
            "prediction_learning": "local_birth_gradient_holding_program_outputs_fixed;explicit_replacement_owns_learning",
            "prediction_missing_output": "zero_residual;explicit_replacement_requires_all_channels",
            "node_state": "birth_activation_unless_completed_program_emits_state",
            "full_RTRL_all_state_params": "error_free_eligibility_E[e][j]=dx_j/dw_e;E_u[c][i][k]=dx_k/du_ci;E_g[c][i][k]=dx_k/dg_ic;E_b[i][k]=dx_k/db_i;all_advanced_by_full_recurrent_jacobian((kappa+gate_k)*delta_kj+w_j_to_k);edge_input_gate_bias_update=rate*sum_i(credit_i*E_snapshot);gate_update=rate*sum_k(credit_k*E_g_snapshot);readout_P_A_J_O_beta_exact_single_step;no_loss_gradient_accumulation",
            "gated_transition": "gate_i(t)=sum_c(g_ic*o_c(t));z_i=b_i+kappa*x_i(t-1)+sum_e(w_e*x_s(t-1))+sum_c(u_ci*o_c(t))+gate_i(t)*x_i(t-1);effective_self_gain=kappa+w_ii+gate_i(t);g_ic_zero_at_birth_same_shape_as_input_weights_learned_by_the_same_remote_credit",
            "function_preserving_growth": "add_node=Net2WiderNet;child_inherits_parent_input_gate_bias_incoming_edges_plus_mutation;outgoing_recurrent_edges_and_readout_P_J_split_parent_child_each_half;parent_self_loop_splits_four_way(parent_self,child_self,parent_to_child,child_to_parent_each_w/2);total_drive_to_existing_nodes_unchanged_at_birth;child_alive_nonzero_credit_differentiates_through_credit",
            "feedback_order": "single_channel=unsquashed_composite_logit_or_inverse_tanh_of_explicit_replacement;single_channel_exact_endpoints=inf;multi_channel_default_score_hat=0.5+sum_c_tanh(z_c)/(2m)_ranked_by_sum_predictions_not_sum_logits;exploration_floor=birth_exploration_reasserted_after_programs_cannot_be_zeroed",
            "read_context": "complete_retained_history_and_memory_when_program_reads_it;bytes=canonical({events:history[:N],memory});read_on_demand_from_segments;frame_commits{events:N,head,live,memory,length};resume_rebuilds_history_prefix_and_pinned_memory_or_rejects",
            "birth_gradient": {
                "loss": "log(2*cosh(z))-target*z",
                "delta": "target-tanh(z)",
                "rate": "learning_rate/joint_readout_feature_squared_norm",
            },
            "experience_budget": "actual_memory_and_encoding_room_after_other_state",
            "budget_share": "historical_request_metadata_not_a_capacity_ceiling",
            "growth_feedback": {"recent": GROWTH_RECENT,
                                "inputs": ["growth.*", "resource.*", "self.*"],
                                "scores": "larger_is_better"},
            "memory_call_inputs": "one_growth_inputs_snapshot_per_experience_observation_call;shared_by_policy_pair_retention_and_experience_program_inputs;forgetting_budget_enforced_on_live_bytes",
            "proposal_generation": {
                "version": 8,
                "scope": "birth_schedule_only_for_none_or_feedback_contract",
                "invalid_byte_slot": "local_program_mutation(cursor//2)",
                "implicit_output_register": "last_written_register_or_zero",
                "grammar": "fixed_23_families_with_empty_slots_preserved",
                "grammar_ordinal": "cursor//4_when_cursor%4==0",
                "grammar_category": "ordinal%23",
                "grammar_local_rank": "ordinal//23",
                "learning_family": "even_rank=absolute_[0,1]_table(exploration,learning_rate,state_decay,trace_decay);odd_rank=double_or_halve_current(" + ",".join(dict.fromkeys(f for f, _ in RELATIVE_GENES)) + ")",
                "short_code_ordinal": "cursor//4",
                "role_order": ["node", "learning", "experience", "prediction",
                               "selection", "proposal", "memory"],
                "role_schedule": "role=ordinal%7;target_rank,code_rank=unpair(ordinal//7)",
                "short_code_body": "stream=code_rank%2;length_rank,word_rank=unpair(code_rank//2);length=1+length_rank",
                "streams": ["implicit_outputs", "explicit_emit"],
                "explicit_emit_registers": [0, 1],
                "proposal_output_limit": 256,
                "parameter_addresses": "stable_slots;birth_targets_filter_current_enabled_domains",
                "memory_scopes": ["policy", "pair", "retention"],
                "learning_scope": "implicit_target.present_guard;explicit_cross_target_allowed",
                "local_mutation": "role=ordinal%7;local=ordinal//7;kind=local%7;variant=local//7",
                "context_atoms": ["context_size", "recall"],
                "rule_cache": "same_call_static_input_reads;disabled_in_proof_context",
            },
            # §8/§9: an uncertified growth opportunity draws from a pool of the
            # generator's next opportunities instead of taking the first one.
            "growth_policy": {
                "version": 1,
                "scope": "uncertified_cohort_growth(develop);certified_search_keeps_its_single_generator_opportunity",
                "pool": "min(proposal_pool,floor(budget/tick_cost))_consecutive_generator_opportunities;each_costs_tick_cost",
                "score": "s=h[growth_category]+w.phi;phi=bounded(" + ",".join(POLICY_FEATURES) + ")",
                "source_scope": "pool_and_phi_read_generator_growth_inputs_and_descriptors_only;policy_never_a_program_input",
                "draw": "p=(1-exploration)q+exploration/|pool|;q=softmax(s);inverse_cdf_on_u01(seed,growth.draw,step,cursor)",
                "credit": "G=A*step*sum_t_beta_t(onehot-q_family,phi_chosen-E_q_phi);block_norm_cap=cap;step,cap=learning_rate,credit_clip_at_first_draw;never_divided_by_T",
                "settlement": "once_per_cohort_in_its_verdict_transaction;A=group_delta;paused=UNKNOWN_no_update;idle_filtered_draw=UNKNOWN",
                "sharing": "growth_ledger_shared_life_survives_reject",
            },
        }

    def _rule_fuel(self, name):
        """Role quantum, including enough fuel to emit every prediction."""
        contract = self.rule_call_contract()
        return contract["fuel"].get(name, contract["fuel"]["default"])

    def _prepare_rule(self, name, inputs, *, states=None):
        """Prepare immutable inputs once for a single read-only rule comparison."""
        code = self.rules.get(name)
        if code is None:
            return None
        inputs = {**self.growth_inputs(), **inputs}
        fuel, capacity = self._rule_fuel(name), self.config.memory_capacity
        context = self._program_context(code)
        if states is None:
            states = [node.state for node in self.nodes]
        refs = self._program_refs(code, states)
        literal_reads = set()
        dynamic = False
        for instruction in code:
            if isinstance(instruction, list) and len(instruction) == 3 and instruction[0] == "input":
                if isinstance(instruction[2], str):
                    literal_reads.add(instruction[2])
                else:
                    dynamic = True
        read_keys = sorted(literal_reads)
        base_keys = set(inputs)
        base_bytes = len(canonical_bytes(inputs))
        code_bytes = len(canonical_bytes(code))
        cache = {}

        def run(extra):
            # Proof invocations retain their own full input binding and tape.
            if in_proof_context():
                result = execute(code, {**inputs, **extra}, fuel=fuel,
                                 capacity=capacity, context=context, refs=refs)
                if result.status != "Done":
                    raise ValueError(f"{name} rule did not complete in its authorized quantum")
                return result.outputs
            size = (len(canonical_bytes({**inputs, **extra})) if base_keys.intersection(extra)
                    else base_bytes + (len(canonical_bytes(extra)) - 2 + bool(inputs) if extra else 0))
            if code_bytes > 262144 or size > 262144:
                raise ValueError("machine input encoding exceeds capacity")
            key = None if dynamic else canonical_bytes([
                extra.get(name, inputs.get(name, 0)) for name in read_keys])
            if key is not None and key in cache:
                return dict(cache[key])
            result = execute(code, {**inputs, **extra}, fuel=fuel,
                             capacity=capacity, context=context, refs=refs)
            if result.status != "Done":
                raise ValueError(f"{name} rule did not complete in its authorized quantum")
            if key is not None:
                cache[key] = dict(result.outputs)
            return dict(result.outputs)

        return run

    def _rule(self, name, inputs):
        run = self._prepare_rule(name, inputs)
        return None if run is None else run({})

    def _action_samples(self, limits, action_values=None):
        """Reproducible optional input data, with no authority to execute actions."""
        samples = {"sample.unit": _u01(self.config.seed, "explore.choice", self.step_index)}
        for channel, (lo, hi) in limits.items():
            unit = _u01(self.config.seed, "explore.action", self.step_index, channel)
            values = (action_values or {}).get(channel)
            value = (values[min(int(unit * len(values)), len(values) - 1)]
                     if values else lo + (hi - lo) * unit)
            samples[f"sample.{channel}"] = bounded_float(value, lo, hi)
        return samples

    def state_step(self, observations: Mapping[str, float], *, samples=None,
                   vm_inputs=None, fuel=None) -> MachineResult:
        """One complete whole-graph neural state step: the single main-loop
        activation shared by think and tick. Every node gets its recurrent,
        input and gate drive plus its VM program, then the full-RTRL eligibility
        traces recurse once. Returns node 0's program result for the think
        receipt; one authorized Clock calls this exactly once."""
        self.program_actions = {}
        self.previous_state = [node.state for node in self.nodes]
        self.default_nodes = []
        sums = [0.0] * self.node_count
        for edge in self.edges:
            sums[edge.target] += edge.weight * self.previous_state[edge.source]
        node_fuel = self.config.machine_fuel if fuel is None else fuel
        extra = dict(vm_inputs or {})
        primary = MachineResult("Done", {"outputs": {}}, 0)
        for index, node in enumerate(self.nodes):
            drive = sum(self.input_weights[channel][index] * value
                        for channel, value in observations.items())
            # Input-modulated recurrent self-gain: gate_i(t) = sum_c g_ic*o_c(t).
            gate = (sum(self.gate_weights[channel][index] * value
                        for channel, value in observations.items())
                    if self.config.gated_transition else 0.0)
            activation = (node.bias + self.config.state_decay * self.previous_state[index]
                          + sums[index] + drive + gate * self.previous_state[index])
            default_state = math.tanh(activation)
            uses_default = True
            if node.program == DEFAULT_PROGRAM and node.machine_state is None:
                # A compiled form of the exact same four-instruction program.
                node.state = default_state
            else:
                continuing = node.machine_state is not None and not node.machine_state["halted"]
                result = self.compute(
                    {**observations, **(samples or {}), **extra, "activation": activation,
                     "previous": self.previous_state[index], "bias": node.bias},
                    node=index, fuel=node_fuel,
                )
                if index == 0:
                    primary = result
                if result.status in ("Invalid", "MemoryLimit"):
                    raise ValueError(f"node {index} computation returned {result.status}")
                if result.status == "Done" and "state" in result.outputs:
                    node.state = max(-1.0, min(1.0, float(number(result.outputs["state"]))))
                    uses_default = node.program == DEFAULT_PROGRAM and not continuing
                else:
                    node.state = default_state
                if result.status == "Done":
                    for key, value in result.outputs.items():
                        if key.startswith("action."):
                            channel = key[len("action."):]
                            if channel in self.action_channels:
                                self.program_actions[channel] = bounded_float(float(number(value)))
            self.default_nodes.append(uses_default)
        self._advance_edge_eligibility(observations)
        self.neural_clock += 1
        self._state_stepped = True
        return primary

    def _advance_edge_eligibility(self, observations: Mapping[str, float]) -> None:
        """Advance error-free full-RTRL state-sensitivity traces once per step.

        Every parameter that drives the hidden state carries its own trace:
          E[e][j]    = d x_j(t) / d w_e   for edge e=(s->i),
          E_u[c][i][k] = d x_k(t) / d u_ci for input channel c, node i,
          E_g[c][i][k] = d x_k(t) / d g_ic for gate channel c, node i,
          E_b[i][k]  = d x_k(t) / d b_i   for node bias i.
        All obey the same recursion with the complete recurrent Jacobian
        J_kj = (kappa + gate_k)*delta_kj + w_{j->k}:
          E_row[k](t) = phi'_k * ( direct_k(t) + sum_j J_kj * E_row[j](t-1) )
        where direct is x_s(t-1) at the edge target, o_c(t) at the input
        target, o_c(t)*x_i(t-1) at the gate target, and 1 at the bias target.
        The traces carry no error term: when the current error is zero, old
        errors no longer push weights.
        VM program nodes have phi'=0 (credit goes through the ES probe path).
        """
        n = self.node_count
        kappa = self.config.state_decay
        previous = self.previous_state
        # gate[k] = sum_c g_ck*o_c(t), the input-modulated part of the self-gain
        # shared by every trace's recurrent propagation. It must match the
        # forward dynamics (state_step): zero when gated_transition is off, so
        # leftover gate_weights stay inert in the additive control arm.
        gate = ([sum(values[k] * observations.get(channel, 0.0)
                     for channel, values in self.gate_weights.items())
                 for k in range(n)]
                if self.config.gated_transition else [0.0] * n)
        states = [node.state for node in self.nodes]
        phi = [(1.0 - states[k] ** 2) if self.default_nodes[k] else 0.0
               for k in range(n)]
        # incoming[k] = nonzero weights of the unique edge j->k, sources ascending;
        # a later duplicate (j,k) overwrites an earlier one, as a dense Wmat would.
        by_target = [{} for _ in range(n)]
        for edge in self.edges:
            by_target[edge.target][edge.source] = edge.weight
        incoming = [[(j, w) for j, w in sorted(sources.items()) if w != 0.0]
                    for sources in by_target]

        # Per-row numeric kernel. The plain binary64 recursion is used only where
        # wide.fast_path_ok proves it bit-identical to the wide kernel; a row whose
        # band leaves that range is advanced in wide (mantissa, exponent) arithmetic
        # with the SAME accumulation order. Coefficients (kappa+gate, incoming
        # weights) and phi' are shared by every row this step.
        coeff_band = wide.exponent_band(
            [kappa + gate[k] for k in range(n)]
            + [w for edges in incoming for _, w in edges])
        phi_min_exp = min((math.frexp(abs(p))[1] for p in phi if p), default=0)

        def propagate_plain(row, direct_index, direct_value):
            new_row = [0.0] * n
            for k in range(n):
                m = (kappa + gate[k]) * row[k]
                for j, w in incoming[k]:
                    m += w * row[j]
                direct = direct_value if k == direct_index else 0.0
                new_row[k] = phi[k] * (direct + m)
            return new_row

        def propagate_wide(cells, direct_index, direct_value):
            direct_wide = wide.from_float(direct_value)
            new_row = []
            for k in range(n):
                m = wide.mul(cells[k], kappa + gate[k])
                for j, w in incoming[k]:
                    m = wide.add(m, wide.mul(cells[j], w))
                if k == direct_index:
                    m = wide.add(m, direct_wide)
                new_row.append(wide.mul(m, phi[k]))
            return new_row

        def propagate(row, direct_index, direct_value):
            values = list(row)
            # The direct sensitivity enters the same sum as one more row term
            # (coefficient 1), so it must lie in the same proven band; a tiny or
            # subnormal direct value sends the row to the wide kernel.
            band = wide.band_of([*(wide.cell(v) for v in values), wide.from_float(direct_value)])
            if wide.fast_path_ok(band, coeff_band, phi_min_exp, n):
                floats = [v if isinstance(v, float) else wide.to_float(v) for v in values]
                return propagate_plain(floats, direct_index, direct_value)
            return propagate_wide([wide.cell(v) for v in values], direct_index, direct_value)

        # Compiled rows run the same plain recursion where the shared coefficient
        # and phi' bands hold and the row's own band holds (kernel._rows_in_band);
        # every other row, and any family stored with a W64 chunk, takes the
        # reference per-row path above.
        shared_ok = wide.fast_path_ok(None, coeff_band, phi_min_exp, n)
        coef = np.array([kappa + gate[k] for k in range(n)], dtype=np.float64)
        phi_arr = np.array(phi, dtype=np.float64)
        ptr = np.zeros(n + 1, dtype=np.int64)
        for k, edges in enumerate(incoming):
            ptr[k + 1] = ptr[k] + len(edges)
        src = np.array([j for edges in incoming for j, _ in edges], dtype=np.int64)
        weights = np.array([w for edges in incoming for _, w in edges], dtype=np.float64)
        ref = self.credit_ref
        same_n = ref is not None and ref["n"] == n

        def advance(family, channel, count, layout_ok, direct_index, direct_value):
            # A stored layout that no longer matches the live graph restarts this
            # family at the zero trace (the same repair _credit_families applies).
            matrix = ref.matrix(family, channel) if layout_ok else np.zeros((count, n))
            if matrix is None or not shared_ok:
                rows = ref.rows(family, channel) if matrix is None else matrix.tolist()
                return [propagate(row, di, dv)
                        for row, di, dv in zip(rows, direct_index, direct_value)]
            out, ok = kernel.propagate(matrix, coef, ptr, src, weights, phi_arr,
                                       np.array(direct_index, dtype=np.int64),
                                       np.array(direct_value, dtype=np.float64))
            if ok.all():
                return out
            rows = list(out)
            for r in np.flatnonzero(~ok).tolist():
                rows[r] = propagate(matrix[r].tolist(), direct_index[r], direct_value[r])
            return rows

        input_ok = same_n and tuple(ref["input_channels"]) == tuple(sorted(self.input_weights))
        gate_ok = same_n and tuple(ref["gate_channels"]) == tuple(sorted(self.gate_weights))
        nodes = list(range(n))
        new_families = {
            "edge": advance("edge", None, len(self.edges),
                            same_n and ref["edge_count"] == len(self.edges),
                            [edge.target for edge in self.edges],
                            [previous[edge.source] for edge in self.edges]),
            "bias": advance("bias", None, n, same_n, nodes, [1.0] * n),
            "input": {channel: advance("input", channel, n, input_ok, nodes,
                                       [observations.get(channel, 0.0)] * n)
                      for channel in sorted(self.input_weights)},
            # The gate enters node i's activation as gate_i(t)*x_i(t-1), so its
            # direct sensitivity is o_c(t)*x_i(t-1) at k==i.
            "gate": {channel: advance("gate", channel, n, gate_ok, nodes,
                                      [observations.get(channel, 0.0) * previous[index]
                                       for index in range(n)])
                     for channel in sorted(self.gate_weights)},
        }
        # The owned stage carries the mutable write; committing publishes a new
        # immutable anchor and leaves every previously shared ref untouched.
        self.credit_ref = OwnedCreditStage(new_families).commit(
            terminal_clock=self.step_index,
            edge_uids=[edge.uid for edge in self.edges],
            node_uids=[node.uid for node in self.nodes])

    def _predict(self, actions: Mapping[str, float], context=None) -> dict[str, float]:
        return self._prediction_evaluator(context)(actions)[0]

    def _prediction_evaluator(self, context=None):
        """One state/input snapshot, with only candidate actions varying."""
        states = context["states"] if context is not None else [n.state for n in self.nodes]
        observations = context["observations"] if context is not None else self.last_observations
        program = self._prepare_rule("prediction", {**observations}, states=states)
        # Preserve the original addition order and prepare the dot products
        # once. Nothing is cached across a mutation or a different context.
        terms = {
            channel: (
                self.prediction_bias[channel]
                + sum(weight * state for weight, state
                      in zip(self.prediction_weights[channel], states)),
                {action: self.action_effects[channel][action]
                 + sum(w * state for w, state in
                       zip(self.conditional_effects[channel][action], states))
                 for action in self.action_channels},
                sum(self.observation_effects[channel][source] * value
                    for source, value in observations.items()),
            )
            for channel in self.output_channels
        }

        def predict(actions):
            custom = {} if program is None else program(
                {f"action.{key}": value for key, value in actions.items()})
            default = number(custom.pop("predict.default", 1)) > 0
            if (set(custom) - set(self.output_channels)
                    or not default and set(custom) != set(self.output_channels)):
                raise ValueError("prediction rule output channels differ from the result space")
            if not default:
                return ({key: bounded_float(float(number(value)))
                         for key, value in custom.items()}, None)
            logits = {
                channel: (base + sum(coefficients[action] * value
                                     for action, value in actions.items()) + observed)
                         + finite_float(float(number(custom.get(channel, 0))))
                for channel, (base, coefficients, observed) in terms.items()
            }
            return {key: math.tanh(value) for key, value in logits.items()}, logits

        return predict

    def _choose_actions(
        self, goals: Mapping[str, float], limits: Mapping[str, tuple[float, float]],
        objective=None, action_values=None, *, samples=None,
    ) -> dict[str, float]:
        samples = self._action_samples(limits, action_values) if samples is None else samples
        # Base actions are computed before the selection rule runs so the rule
        # receives them as ``current.<channel>`` inputs. A selection rule
        # certified against a pre-9a9ed1f call site reads ``current.*`` and
        # transforms them; without real base actions those inputs are zero,
        # which makes the rule output zero regardless of fuel. ``current.*``
        # is the Core's own base policy result, never a teacher answer.
        actions = {channel: max(lo, min(hi, 0.0)) for channel, (lo, hi) in limits.items()}
        origins = {channel: "birth_neutral" for channel in limits}
        if goals or objective is not None and objective.kind not in ("none", "agreement", "history"):
            origins = {channel: "birth_goal" for channel in limits}
            from .gate import GoalSpec
            goal = objective or GoalSpec("targets", dict(goals), referent="Authorized numerical target")
            axes = [list((action_values or {}).get(channel) or
                         tuple(lo + (hi - lo) * i / 16 for i in range(17)))
                    for channel, (lo, hi) in limits.items()]
            if math.prod(map(len, axes)) > 4096:
                # The bounded proposer has no complete certificate for this
                # product domain. Keep the subject active inside Gate and sample
                # the full admitted interval; never pretend this is an argmax.
                actions = {channel: lo + (hi - lo) * _u01(
                    self.config.seed, "wide.objective", self.step_index, channel)
                    for channel, (lo, hi) in limits.items()}
                origins = {channel: "birth_wide_sample" for channel in limits}
            else:
                predict = self._prediction_evaluator()
                candidates = (dict(zip(limits, values)) for values in product(*axes))
                if goal.kind == "feedback":
                    channels = goal.result_channels

                    def score(candidate):
                        predictions, logits = predict(candidate)
                        if len(channels) == 1:
                            # v12 single-channel monotonic shortcut (§7/§13 keep
                            # it): score_hat = 0.5 + tanh(z)/2 is strictly
                            # increasing in z, so rank on the unsquashed scale --
                            # the composite logit, or atanh(p) for an explicit
                            # replacement. This preserves exact-endpoint priority
                            # even when tanh saturates (tanh(28)==tanh(32)==1 yet
                            # 32>28), which a squashed sum would tie away.
                            channel = channels[0]
                            if logits is not None:
                                return logits[channel]
                            p = predictions[channel]
                            return (math.atanh(p) if -1 < p < 1
                                    else math.copysign(math.inf, p))
                        # Multi-channel default score_hat = 0.5 + sum_c tanh(z_c)/(2m)
                        # (§7/§13: never sum of logits). 0.5 and 1/(2m) are positive
                        # constants, so its argmax is the argmax of sum_c prediction_c
                        # (= sum_c tanh(z_c); predictions are present even when
                        # logits=None is UNAVAILABLE). Summing the squashed core keeps
                        # saturation order-independent, unlike sum-logits or sum-atanh
                        # which hit inf-inf at opposite endpoints.
                        return sum(predictions[ch] for ch in channels)

                    actions = max(candidates, key=score)
                else:
                    actions = max(candidates, key=lambda candidate: goal.score(predict(candidate)[0]))
        # Exploration belongs to the Core's birth policy. A replacement sees
        # its result and owns the final choice, including explicit sampling.
        exploring = samples["sample.unit"] < self.config.exploration
        if exploring:
            actions = {channel: samples[f"sample.{channel}"] for channel in limits}
            origins = {channel: "birth_sample" for channel in limits}
        model = self._peek("memory").get("experience_model", {})
        observations_seen = int(model.get("updates", 0)) if isinstance(model, dict) else 0
        explore_rate = max(self.config.exploration, 1.0 / math.sqrt(1 + observations_seen))
        custom = self._rule("selection", {
            **self.last_observations,
            **{f"goal.{key}": value for key, value in goals.items()},
            **{f"current.{key}": value for key, value in actions.items()},
            "step": self.step_index, "explore.rate": explore_rate,
            **samples,
        })
        if custom is not None:
            for key, (lo, hi) in limits.items():
                actions[key] = bounded_float(float(number(custom.get(f"action.{key}", actions[key]))), lo, hi)
                if f"action.{key}" in custom:
                    origins[key] = "selection"
                probability = bounded_float(float(number(custom.get(f"explore.{key}", 0))), 0, 1)
                if samples["sample.unit"] < probability:
                    actions[key] = samples[f"sample.{key}"]
                    origins[key] = "selection_sample"
        for channel, value in self.program_actions.items():
            lo, hi = limits[channel]
            actions[channel] = max(lo, min(hi, value))
            origins[channel] = "node"
        # Protocol §7: the birth exploration rate is a floor enforced at the
        # FINAL legal-action stage. A selection/node program may shape the choice
        # but can never override the birth exploration to a deterministic action:
        # whenever the birth policy samples (unit < exploration), the sampled
        # legal value stands regardless of program overrides. The 1/sqrt(1+N)
        # term above stays a hint (explore.rate) for programs, not a hard floor,
        # so a zero exploration gene still admits deterministic program takeover
        # (§8). This re-asserts the birth sample only on program-owned channels.
        if samples["sample.unit"] < self.config.exploration:
            for channel in limits:
                if origins[channel] in ("selection", "selection_sample", "node"):
                    actions[channel] = samples[f"sample.{channel}"]
                    origins[channel] = "floor_sample"
        self.last_selection = {
            "policy": "selection" if any(value in ("selection", "selection_sample")
                                          for value in origins.values()) else "birth",
            "birth_rate": self.config.exploration,
            "program_sampled_channels": [key for key, value in origins.items() if value == "selection_sample"],
            "node_channels": sorted(key for key, value in origins.items() if value == "node"),
            "birth_sampled_channels": [key for key, value in origins.items()
                                       if value in ("birth_sample", "birth_wide_sample", "floor_sample")],
            "wide_sampled_channels": [key for key, value in origins.items() if value == "birth_wide_sample"],
            "channel_origins": origins,
            "sample_digest": sha256_json(samples),
        }
        return actions

    def tick(
        self, observations: Mapping[str, float], *,
        goals: Mapping[str, float] | None = None,
        action_limits: Mapping[str, tuple[float, float]] | None = None,
        forced_actions: Mapping[str, float] | None = None,
        objective=None,
        action_values=None,
    ) -> tuple[dict[str, float], list[ActionProposal]]:
        if self.pending:
            raise ValueError("settle the previous tick with learn before advancing")
        observations = self._observations(observations)
        if objective is not None and objective.kind == "feedback":
            for channel in objective.result_channels:
                self.add_result_channel(channel)
        goals = self.validate_goals(goals or {})
        limits = dict(action_limits) if action_limits is not None else {
            channel: (-1.0, 1.0) for channel in self.action_channels
        }
        if set(limits) != set(self.action_channels):
            raise ValueError("action capability mismatch")
        for lo, hi in limits.values():
            if bounded_float(lo) > bounded_float(hi):
                raise ValueError("reversed action bounds")
        if forced_actions is not None:
            if set(forced_actions) != set(limits):
                raise ValueError("forced action channels differ from the capability")
            actions = {key: bounded_float(value, *limits[key])
                       for key, value in forced_actions.items()}
        else:
            actions = None
        samples = self._action_samples(limits, action_values)
        # One authorized Clock forwards once: if think already ran the state step
        # on this Clock, tick only selects/prepares and never re-activates.
        if not self._state_stepped:
            self.state_step(observations, samples=samples)
        self._state_stepped = False
        self.last_observations = observations
        if actions is None:
            actions = self._choose_actions(goals, limits, objective, action_values, samples=samples)
        else:
            self.last_selection = {"policy": "forced", "node_channels": [],
                                   "birth_sampled_channels": [],
                                   "channel_origins": {key: "forced" for key in actions}}
        self.last_actions = actions
        self.last_predictions = self._predict(actions)
        self.pending = True
        self.step_index += 1
        return dict(self.last_predictions), [
            ActionProposal(channel, value, self.config.action_cost)
            for channel, value in actions.items()
        ]

    def _weight(self, value: float) -> float:
        limit = self.config.weight_limit
        return bounded_float(max(-limit, min(limit, finite_float(value))), -limit, limit)

    def learn(self, next_observations: Mapping[str, float], *, update: bool = True) -> float:
        return self.learn_action(next_observations, self.capture_context(), update=update)

    def learn_action(self, next_observations, context, *, update: bool = True) -> float:
        """Settle the pending prediction from its action-time context.

        The Core may have kept thinking while the action was in flight; the
        sensory result is credited to the traces and features of the moment the
        action was chosen, the same delayed-credit rule as teacher feedback.
        """
        if not self.pending:
            raise ValueError("no unsettled prediction to learn from")
        targets = self._observations(next_observations)
        self.last_error = self._learn_values(targets, context, update=update)
        self.pending = False
        return self.last_error

    def withdraw_prediction(self) -> None:
        """Drop a pending prediction whose command the organ never executed."""
        if not self.pending:
            raise ValueError("no unsettled prediction to withdraw")
        self.pending = False

    def _parameters(self):
        result = [(self.prediction_bias, key) for key in sorted(self.prediction_bias)]
        for container in (self.input_weights, self.gate_weights, self.prediction_weights):
            for key in sorted(container):
                result.extend((container[key], i) for i in range(len(container[key])))
        for container in (self.observation_effects, self.action_effects):
            for key in sorted(container):
                result.extend((container[key], source) for source in sorted(container[key]))
        for key in sorted(self.conditional_effects):
            for action in sorted(self.conditional_effects[key]):
                vector = self.conditional_effects[key][action]
                result.extend((vector, i) for i in range(len(vector)))
        result.extend((node.__dict__, "bias") for node in self.nodes)
        result.extend((edge.__dict__, "weight") for edge in self.edges)
        return result

    def _parameter_descriptors(self):
        """Stable UID coordinates in the original live numeric parameter order.

        Node/edge identities are UIDs, not dense indices (protocol §3): a slot
        keeps meaning the same parameter when a graph edit shifts dense positions.
        Channel-keyed coordinates (bias/effects) already carry stable names.
        """
        node_uids = [node.uid for node in self.nodes]
        result = [["prediction_bias", key] for key in sorted(self.prediction_bias)]
        for name in ("input_weights", "gate_weights", "prediction_weights"):
            container = getattr(self, name)
            for key in sorted(container):
                result.extend([name, key, node_uids[i]] for i in range(len(container[key])))
        for name in ("observation_effects", "action_effects"):
            container = getattr(self, name)
            for key in sorted(container):
                result.extend([name, key, source] for source in sorted(container[key]))
        for key in sorted(self.conditional_effects):
            for action in sorted(self.conditional_effects[key]):
                result.extend(["conditional_effects", key, action, node_uids[i]]
                              for i in range(len(self.conditional_effects[key][action])))
        result.extend(["nodes", uid, "bias"] for uid in node_uids)
        result.extend(["edges", edge.uid, "weight"] for edge in self.edges)
        return result

    def _ensure_parameter_layout(self):
        descriptors = self._parameter_descriptors()
        if self.parameter_layout is None:
            self.parameter_layout = descriptors
            return
        present = {tuple(path) for path in self.parameter_layout if path is not None}
        self.parameter_layout.extend(path for path in descriptors if tuple(path) not in present)

    def _parameter_bindings(self):
        bindings = self._parameters()
        if self.parameter_layout is None:
            return bindings
        live = dict(zip(map(tuple, self._parameter_descriptors()), bindings))
        return [None if path is None else live[tuple(path)] for path in self.parameter_layout]

    def _parameters_snapshot(self):
        # §8 "parameters" role: stable-slot list; live slot [value], retired [].
        return [[binding[0][binding[1]]] if binding is not None else []
                for binding in self._parameter_bindings()]

    def _program_refs(self, code, states):
        # §8 lazy provision: give only the roles the program reads; a dynamic [reg]
        # role gets both; no ref instruction -> None so the binding stays identical.
        roles, dynamic = set(), False
        for instruction in code:
            if (isinstance(instruction, list) and len(instruction) == 4
                    and instruction[0] in ("ref_size", "ref_load")):
                if isinstance(instruction[2], str):
                    roles.add(instruction[2])
                else:
                    dynamic = True
        if dynamic:
            roles = {"parameters", "states"}
        refs = {}
        if "parameters" in roles:
            refs["parameters"] = self._parameters_snapshot()
        if "states" in roles:
            refs["states"] = list(states)
        return refs or None

    def _generation_refs(self, role):
        slots = (tuple(i for i, binding in enumerate(self._parameter_bindings())
                       if binding is not None) if role in (1, 3, 4, 5) else ())
        return slots, (self.node_count if role in (1, 3, 4) else 0)

    def _write_parameter_slot(self, slot, value):
        bindings = self._parameter_bindings()
        if type(slot) is not int or not 0 <= slot < len(bindings):
            raise ValueError("learning program wrote an absent parameter")
        binding = bindings[slot]
        if binding is None:
            return False
        container, key = binding
        container[key] = self._weight(value)
        return True

    def _remap_parameter_layout(self, operation):
        """Retire slots whose stable UID left the graph; survivors keep identity.

        With UID coordinates (protocol §3) a surviving slot never shifts meaning:
        only slots bound to a deleted node or a removed edge are retired. This is
        identity-based, replacing the old dense-index decrement that could silently
        rebind a slot to a different node when positions shifted.
        """
        if self.parameter_layout is None:
            return
        live_nodes = {node.uid for node in self.nodes}
        live_edges = {edge.uid for edge in self.edges}
        node_uid_index = {"input_weights": 2, "gate_weights": 2, "prediction_weights": 2,
                          "conditional_effects": 3, "nodes": 1}
        for slot, path in enumerate(self.parameter_layout):
            if path is None:
                continue
            field = path[0]
            if field == "edges":
                if path[1] not in live_edges:
                    self.parameter_layout[slot] = None
            elif field in node_uid_index and path[node_uid_index[field]] not in live_nodes:
                self.parameter_layout[slot] = None

    def learn_result(self, context, targets):
        if self.pending:
            raise ValueError("settle the actual sensory result before delayed feedback")
        if set(targets) - set(self.output_channels) or not targets:
            raise ValueError("feedback addresses an unavailable result channel")
        targets = {key: bounded_float(value) for key, value in targets.items()}
        return self._learn_values(targets, context, update=True)

    def _learn_values(self, targets, context, *, update):
        states, observations = context["states"], context["observations"]
        actions, previous = context["actions"], context["previous"]
        if len(states) != self.node_count or len(previous) != self.node_count:
            raise ValueError("experience requires its certified graph migration")
        predictions, logits = self._prediction_evaluator(context)(actions)
        errors = {channel: value - predictions[channel] for channel, value in targets.items()}
        default_learning = True
        program_changes = []
        if update and self.learning_program is not None:
            inputs = {**self.growth_inputs(), **{f"error.{key}": value for key, value in errors.items()}}
            inputs.update({f"target.{key}": value for key, value in targets.items()})
            inputs.update({f"target.present.{key}": int(key in targets) for key in self.output_channels})
            inputs.update({f"prediction.{key}": value for key, value in predictions.items()})
            inputs["learning.rate"] = self.config.learning_rate
            parameters = self._parameter_bindings()
            inputs.update({f"observation.{k}": v for k, v in observations.items()})
            inputs.update({f"action.{k}": v for k, v in actions.items()})
            continuing = self.learning_state is not None and not self.learning_state["halted"]
            self.learning_inputs = self.learning_inputs if continuing else inputs
            self.learning_refs = (self.learning_refs if continuing
                                  else self._program_refs(self.learning_program, states))
            vm_context = self._frame_context(self.learning_state, self.learning_program)
            result = execute(
                self.learning_program, self.learning_inputs,
                state=self.learning_state if continuing else None,
                memory=self.learning_state["memory"] if self.learning_state else {},
                fuel=self.config.machine_fuel, capacity=self.config.memory_capacity,
                context=vm_context,
                refs=self.learning_refs,
            )
            self._pin_context(result.state, vm_context)
            self.learning_state = result.state
            if result.status in ("Invalid", "MemoryLimit"):
                raise ValueError(f"learning computation returned {result.status}")
            if result.status == "Done":
                default_learning = continuing or number(result.outputs.get("learn.default", 1)) > 0
                try:
                    changes = []
                    for key, value in result.outputs.items():
                        if not key.startswith("set."):
                            continue
                        suffix = key[4:]
                        if not suffix.isascii() or not suffix.isdecimal():
                            raise ValueError("invalid learning parameter address")
                        index = int(suffix)
                        if not 0 <= index < len(parameters):
                            raise ValueError("learning program wrote an absent parameter")
                        changes.append((parameters[index], self._weight(float(number(value)))))
                    program_changes = changes
                except (ValueError, TypeError, OverflowError):
                    pass  # Bad proposals leave all numerical parameters untouched.
        if update and default_learning and logits is not None:
            # Partial VM learners compose with the differentiable birth graph.
            # An explicit nonpositive learn.default replaces that update.
            # Program residuals are held fixed in this local gradient; this
            # does not claim a derivative through arbitrary VM instructions.
            # The tanh cross-entropy derivative is prediction-target, including
            # saturated predictions. Normalize by the exact joint readout
            # feature norm so graph size does not multiply the logit step.
            deltas = errors
            feature_norm = ((1.0 + sum(state * state for state in states))
                            * (1.0 + sum(value * value for value in actions.values()))
                            + sum(value * value for value in observations.values()))
            default_nodes = context.get("default_nodes", [
                node.program == DEFAULT_PROGRAM for node in self.nodes])
            # Readout credit is the exact local gradient (clipped), before the
            # activation derivative. Every state-driving parameter (edges,
            # input weights, gate weights, node biases) is updated by the full
            # remote sum sum_i credit_i * d x_i / d theta from its error-free
            # eligibility snapshot; readout parameters stay exact single-step.
            credit = [
                max(-self.config.credit_clip, min(self.config.credit_clip, sum(deltas[key] * (
                    self.prediction_weights[key][index]
                    + sum(actions[a] * self.conditional_effects[key][a][index] for a in actions))
                    for key in deltas)))
                if default_nodes[index] else 0.0
                for index in range(self.node_count)
            ]
            rate = self.config.learning_rate / feature_norm
            for channel, delta in deltas.items():
                self.prediction_bias[channel] = self._weight(
                    self.prediction_bias[channel] + rate * delta
                )
                for index, state in enumerate(states):
                    weights = self.prediction_weights[channel]
                    weights[index] = self._weight(weights[index] + rate * delta * state)
                for action, value in actions.items():
                    self.action_effects[channel][action] = self._weight(
                        self.action_effects[channel][action] + rate * delta * value
                    )
                    vector = self.conditional_effects[channel][action]
                    for index, state in enumerate(states):
                        vector[index] = self._weight(vector[index] + rate * delta * value * state)
                for source, value in observations.items():
                    self.observation_effects[channel][source] = self._weight(
                        self.observation_effects[channel][source] + rate * delta * value
                    )
            # Remote credit: current readout credit times the state-sensitivity
            # eligibility captured when the action happened (full RTRL). No
            # loss-gradient EMA accumulation, so zero current error means zero
            # update of every state-driving parameter. edge.trace is retained
            # for encoding compatibility only and is no longer used.
            n = self.node_count
            # Gated plasticity: scale each node's remote-credit update by a gate
            # from its own contribution history (young/unsettled -> plastic,
            # established -> protected), reopened by sustained global error.
            # p == 1 when off; zero error still gives zero update for any gate.
            if self.config.plasticity_gate:
                pressure = (sum(abs(d) for d in deltas.values()) / len(deltas)) / 2.0
                c0 = self.config.plasticity_c0
                pmin = self.config.plasticity_min
                gamma = self.config.plasticity_reopen
                gate = [min(1.0, pmin + (1.0 - pmin) * (
                    c0 / (self.contribution_ema[i] + c0) + gamma * pressure))
                    for i in range(n)]
                if self.config.plasticity_shuffle:
                    random.Random(self.step_index).shuffle(gate)
                alpha = self.config.plasticity_ema
                self.contribution_ema = [
                    (1.0 - alpha) * self.contribution_ema[i] + alpha * credit[i] * credit[i]
                    for i in range(n)]
            else:
                gate = [1.0] * n
            bias_rows, input_rows, gate_rows, edge_rows = self._traces_for_learning(context)
            for index, node in enumerate(self.nodes):
                row = bias_rows[index] if bias_rows is not None else None
                gradient = (sum(credit[k] * row[k] for k in range(n))
                            if row is not None else 0.0)
                node.bias = self._weight(node.bias + gate[index] * rate * gradient)
                for channel in observations:
                    weights = self.input_weights[channel]
                    rows = input_rows.get(channel)
                    gradient = (sum(credit[k] * rows[index][k] for k in range(n))
                                if rows is not None else 0.0)
                    weights[index] = self._weight(weights[index] + gate[index] * rate * gradient)
                    # The gate is one more state-driving parameter in the same
                    # remote-credit sum: dg_ic = rate * sum_k credit_k*E_g[c][i][k].
                    gates = self.gate_weights[channel]
                    rows = gate_rows.get(channel)
                    gradient = (sum(credit[k] * rows[index][k] for k in range(n))
                                if rows is not None else 0.0)
                    if self.config.gated_transition:
                        gates[index] = self._weight(gates[index] + gate[index] * rate * gradient)
            for e_index, edge in enumerate(self.edges):
                row = edge_rows[e_index] if edge_rows is not None else None
                # Complete RTRL sum over ALL nodes, not just the edge target.
                gradient = (sum(credit[i] * row[i] for i in range(n))
                            if row is not None else 0.0)
                edge.trace = 0.0
                edge.weight = self._weight(edge.weight + gate[edge.target] * rate * gradient)
        # Compose against the exact pre-update gradient, then let the Core's
        # explicit set.i outputs own their requested parameter values.
        for binding, value in program_changes:
            if binding is not None:
                container, key = binding
                container[key] = value
        return sum(abs(value) for value in errors.values()) / len(errors)

    def __getattr__(self, name):
        # Only reached for a field a sealed Core has not re-owned yet.
        sealed = self.__dict__.get("_sealed")
        if sealed is None or name not in sealed:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        value = _LAZY[name](sealed[name])
        self.__dict__[name] = value
        return value

    def _peek(self, name):
        """Read a field without re-owning it; a sealed branch is returned frozen."""
        state = self.__dict__
        return state[name] if name in state else state["_sealed"][name]

    def _sealed_values(self, view):
        get = self._peek
        sealed = {name: get(name) for name, thaw in _LAZY.items() if thaw is _keep}
        sealed.update((name, view[name]) for name in _MIRRORED)
        sealed["learning_refs"] = view.get("learning_refs")
        sealed["parameter_layout"] = view.get("parameter_layout")
        sealed["default_nodes"] = view.get("default_nodes")
        sealed["growth_state"] = view.get("growth_state", _EMPTY_VIEW)
        ema = view.get("contribution_ema")
        sealed["contribution_ema"] = ema if ema is not None else freeze_json(get("contribution_ema"))
        return sealed

    def _seal(self, view):
        """Adopt ``view``, which must be this Core's current view, as its owned state.

        Callers seal only at a transaction boundary, where no alias into the
        mutable fields survives; later writes re-own a field from the view.
        """
        state = self.__dict__
        sealed = self._sealed_values(view)
        for name in _LAZY:
            state.pop(name, None)
        state["_sealed"], state["_view"] = sealed, view

    def _state_view(self) -> dict:
        state = self.__dict__
        sealed = state.get("_sealed")
        if sealed is not None and all(state.get(name, value) is value
                                      for name, value in sealed.items()):
            return state["_view"]
        view = self._build_view()
        state["_view"] = view
        return view

    def _build_view(self) -> dict:
        get = self._peek
        sealed = self.__dict__.get("_sealed")
        core_config = get("config")
        config = asdict(core_config)
        if config["encoding_capacity"] == capacity_contract()["core_default_bytes"]:
            config.pop("encoding_capacity")
        nodes, edges = get("nodes"), get("edges")
        if sealed is None or nodes is not sealed["nodes"]:
            nodes = [{name: getattr(node, name) for name in _NODE_FIELDS} for node in nodes]
        if sealed is None or edges is not sealed["edges"]:
            edges = [{name: getattr(edge, name) for name in _EDGE_FIELDS} for edge in edges]
        layout, default_nodes, refs = (get("parameter_layout"), get("default_nodes"),
                                       get("learning_refs"))
        growth_state = get("growth_state")
        return freeze_json({
            "schema": 2,
            "config": config,
            "prediction_channels": list(get("prediction_channels")),
            "action_channels": list(get("action_channels")),
            "nodes": nodes,
            "edges": edges,
            "input_weights": get("input_weights"),
            "gate_weights": get("gate_weights"),
            "prediction_weights": get("prediction_weights"),
            "prediction_bias": get("prediction_bias"),
            "action_effects": get("action_effects"),
            "observation_effects": get("observation_effects"),
            "conditional_effects": get("conditional_effects"),
            **({"parameter_layout": layout} if layout is not None else {}),
            "result_channels": list(get("result_channels")), "rules": get("rules"),
            "step_index": get("step_index"),
            "neural_clock": get("neural_clock"),
            "next_uid": get("_next_uid"),
            "last_predictions": get("last_predictions"),
            "last_actions": get("last_actions"),
            "last_observations": get("last_observations"),
            "previous_state": get("previous_state"),
            **({"default_nodes": default_nodes} if default_nodes is not None else {}),
            "credit_ref": get("credit_ref"),
            "pending": get("pending"),
            "last_error": get("last_error"),
            "memory": get("memory"), "events": get("events"), "evidence": get("evidence"),
            "search_cursor": get("search_cursor"), "rewrite_count": get("rewrite_count"),
            "learning_program": get("learning_program"), "learning_state": get("learning_state"),
            "learning_inputs": get("learning_inputs"),
            **({"learning_refs": refs} if refs is not None else {}),
            "event_segments": get("event_segments"),
            "program_actions": get("program_actions"),
            **({"contribution_ema": get("contribution_ema")} if core_config.plasticity_gate else {}),
            **({"growth_state": growth_state} if growth_state else {}),
        })

    def state_dict(self) -> dict:
        return thaw_json(self._state_view())

    def state_digest(self) -> str:
        return sha256_json(self._state_view())

    def clone(self) -> SeedCore:
        # The twin shares every committed branch and re-owns one only on access.
        view = self._state_view()
        twin = object.__new__(type(self))
        twin.__dict__.update({name: copy.deepcopy(value) for name, value in self.__dict__.items()
                              if name not in _LAZY and name not in ("_sealed", "_view")})
        twin.__dict__["_sealed"], twin.__dict__["_view"] = self._sealed_values(view), view
        return twin

    def compute(self, inputs: Mapping[str, object], *, node: int = 0, fuel: int | None = None):
        item = self.nodes[nonnegative_int(node)]
        frame = item.machine_state
        continuing = frame is not None and not frame["halted"]
        bound_inputs = item.machine_inputs if continuing else {**self.growth_inputs(), **dict(inputs)}
        context = self._frame_context(frame, item.program)
        result = execute(
            item.program, bound_inputs, state=frame if continuing else None,
            memory=frame["memory"] if frame is not None else {},
            fuel=self.config.machine_fuel if fuel is None else fuel,
            capacity=self.config.memory_capacity,
            context=context,
        )
        self._pin_context(result.state, context)
        item.machine_state = result.state
        item.machine_inputs = copy.deepcopy(bound_inputs)
        return result

    def _program_context(self, code):
        # A program with no read instruction cannot observe these bytes.
        return (self.retained_context() if any(
            instruction and instruction[0] in ("recall", "context_size")
            for instruction in code) else b"")

    def retained_context(self):
        """The complete retained history and memory as one byte-addressable
        value (§26.3); bytes are read on demand, never concatenated."""
        memory = freeze_json(self._peek("memory"))
        return ContextRope(DEFAULT_HISTORY_STORE, self._peek("event_segments")["head"],
                           self._peek("events"), memory.encoded(), memory.digest())

    def _resume_context(self, saved):
        """Rebuild a suspended frame's exact opening-time context: its first N
        events from the append-only history, its memory from the pinned blob."""
        store = DEFAULT_HISTORY_STORE
        head, count = saved["head"], nonnegative_int(saved["events"])
        archived = 0
        if head is not None:
            segment = store.resolve(head)
            archived = segment["count_before"] + len(segment["items"])
            if not store.is_ancestor(head, self._peek("event_segments")["head"]):
                raise ValueError("resumed machine context history changed")
        if not archived <= count <= self.history_length():
            raise ValueError("resumed machine context history changed")
        tail = self.history_slice(archived, count)
        return ContextRope(store, head, tail, store.blob(saved["memory"]), saved["memory"])

    def _frame_context(self, frame, code):
        """Context for one VM call: the frame's own on resume, else fresh."""
        if frame is not None and not frame["halted"]:
            saved = frame.get("context")
            return self._resume_context(saved) if isinstance(saved, dict) else b""
        return self._program_context(code)

    @staticmethod
    def _pin_context(state, context):
        # Only a suspended frame needs its opening-time memory later.
        if (isinstance(context, ContextRope) and state is not None and not state.get("halted")
                and isinstance(state.get("context"), dict)):
            DEFAULT_HISTORY_STORE.put_blob(context.memory_cid, context.memory)

    def history_slice(self, start, stop):
        """Events [start, stop) of the whole history, oldest first."""
        segments, live = self._peek("event_segments"), self._peek("events")
        archived = segments["count"]
        if not 0 <= start <= stop <= archived + len(live):
            raise ValueError("history slice outside the life")
        out = []
        if start < archived:
            out.extend(DEFAULT_HISTORY_STORE.archived_slice(segments["head"], start,
                                                            min(stop, archived)))
        lo, hi = max(start, archived) - archived, stop - archived
        if hi > lo:
            out.extend(live[lo:hi])
        return out

    def integrate_event(self, event: Event):
        if not isinstance(event, Event):
            raise ValueError("event must have a verified finite envelope")
        events = self._peek("events")
        last = events[-1]["time"] if events else self._peek("event_segments")["last_time"]
        if last is not None and event.time < last:
            raise ValueError("event clock moved backwards")
        if len(events) >= self.config.event_capacity:
            raise ValueError("event storage exhausted; retain state and request resources")
        checked = freeze_json(event.state_dict())
        checked._event_checked = True
        self.events.append(checked)

    def history_length(self):
        return self._peek("event_segments")["count"] + len(self._peek("events"))

    def iter_history_reversed(self):
        """The whole history newest first; cost is the distance actually read."""
        yield from reversed(self._peek("events"))
        yield from DEFAULT_HISTORY_STORE.iter_reversed(self._peek("event_segments")["head"])

    def same_history(self, other):
        """Semantic equality of two Cores' histories, O(live events) when they
        share the same segment chain (the normal case)."""
        if self._peek("event_segments") == other._peek("event_segments"):
            return list(self._peek("events")) == list(other._peek("events"))
        return self._history_view() == other._history_view()

    def history_extends(self, prefix):
        """Whether this Core's history starts with ``prefix``'s whole history."""
        mine, theirs = self._peek("event_segments"), prefix._peek("event_segments")
        live, before = list(self._peek("events")), list(prefix._peek("events"))
        if mine == theirs:
            return live[:len(before)] == before
        history = prefix._history_view()
        return self._history_view()[:len(history)] == history

    def _history_view(self):
        """The complete history materialized (O(history); not for hot paths)."""
        head = self._peek("event_segments")["head"]
        cached = _ARCHIVED.get("view")
        if head is None:
            archived = ()
        elif cached is not None and cached[0] == head:
            archived = cached[1]
        else:
            archived = DEFAULT_HISTORY_STORE.events(head)
            _ARCHIVED["view"] = (head, archived)
        return freeze_json([*archived, *self._peek("events")])

    def all_events(self):
        return thaw_json(self._history_view())

    def semantic_digest(self):
        state = self.state_dict()
        state["events"] = self.all_events()
        state["event_segments"] = thaw_json(EMPTY_SEGMENTS)
        state["rewrite_count"] = 0
        return sha256_json(state)

    @staticmethod
    def rewrite_category(proposal):
        operations = proposal.operations if isinstance(proposal, RewriteProposal) else proposal
        if len(operations) != 1:
            return "joint"
        operation = operations[0]
        if not isinstance(operation, Mapping):
            return "other"
        op = operation.get("op", "other")
        if op in ("add_node", "delete_node"):
            return "nodes"
        if op == "rule":
            name = operation.get("name")
            return "memory_rule" if name == "memory" else name if name in GROWTH_CATEGORIES else "other"
        return op if op in GROWTH_CATEGORIES else "other"

    def record_growth_result(self, proposal, *, accepted, reason,
                             before_score=None, after_score=None, cost=0):
        """Retain real same-subject trial feedback, not a separate optimizer."""
        category = self.rewrite_category(proposal)
        cost = bounded_float(float(number(cost)), 0, float("inf"))
        entry = {"step": self.step_index, "cursor": self.search_cursor,
                 "category": category, "accepted": bool(accepted),
                 "reason": str(reason)[:256], "cost": cost}
        if before_score is not None:
            entry["before"] = finite_float(before_score)
        if after_score is not None:
            entry["after"] = finite_float(after_score)
        delta = (entry["after"] - entry["before"]
                 if "before" in entry and "after" in entry else 0.0)
        state = self.growth_state
        state["attempts"] = state.get("attempts", 0) + 1
        state["accepted"] = state.get("accepted", 0) + int(bool(accepted))
        stats = state.setdefault("categories", {}).setdefault(
            category, {"attempts": 0, "accepted": 0, "delta": 0.0, "cost": 0.0})
        stats["attempts"] += 1
        stats["accepted"] += int(bool(accepted))
        stats["delta"] += delta
        stats["cost"] += cost
        state["recent"] = [*state.get("recent", []), entry][-GROWTH_RECENT:]
        return copy.deepcopy(entry)

    def growth_inputs(self):
        """Numeric state shared by all rewriteable Core computations."""
        state = self._peek("growth_state")
        memory = self._peek("memory")
        used = memory.byte_length if isinstance(memory, FrozenDict) else len(canonical_bytes(memory))
        limit = self.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]
        inputs = {"growth.attempts": state.get("attempts", 0),
                  "growth.accepted": state.get("accepted", 0),
                  "growth.rejected": state.get("attempts", 0) - state.get("accepted", 0),
                  "resource.memory_used": used, "resource.memory_limit": limit,
                  "resource.memory_free": max(0, limit - used),
                  "resource.max_nodes": self.config.max_nodes,
                  "resource.max_edges": self.config.max_edges,
                  "resource.encoding_limit": self.config.encoding_capacity,
                  "self.nodes": self.node_count, "self.edges": self.edge_count,
                  "self.step": self.step_index, "self.error": self.last_error,
                  "self.rewrites": self.rewrite_count,
                  "self.learning_program": int(self.learning_program is not None)}
        for category in GROWTH_CATEGORIES:
            stats = state.get("categories", {}).get(category, {})
            for key in ("attempts", "accepted", "delta", "cost"):
                inputs[f"growth.{category}.{key}"] = stats.get(key, 0)
        rules = self._peek("rules")
        for name in ("prediction", "selection", "proposal", "memory"):
            inputs[f"self.rule.{name}"] = int(name in rules)
        for i, entry in enumerate(reversed(state.get("recent", []))):
            for key in ("step", "cursor", "accepted", "cost", "before", "after"):
                value = entry.get(key, 0)
                inputs[f"growth.recent.{i}.{key}"] = int(value) if isinstance(value, bool) else value
            inputs[f"growth.recent.{i}.reason"] = name_code(entry["reason"])
            inputs[f"growth.recent.{i}.category"] = GROWTH_CATEGORIES.index(entry["category"])
        if state.get("recent"):
            last = state["recent"][-1]
            inputs.update({"growth.last.accepted": int(last["accepted"]),
                           "growth.last.reason": name_code(last["reason"]),
                           "growth.last.delta": last.get("after", 0) - last.get("before", 0)})
        return inputs

    def causal_model_programs(self):
        """Core-grown causal-port data; PriorSpec checks the existing contract."""
        models = self._peek("memory").get("world_models", [])
        return thaw_json(models) if isinstance(models, list) else []

    def ensure_experience(self):
        """Return or form the Core's general finite experience model."""
        from .experience import MODEL_KIND, new_state
        model = self.memory.get("experience_model")
        if not isinstance(model, dict) or model.get("kind") != MODEL_KIND:
            model = new_state()
            self.memory["experience_model"] = model
        elif isinstance(model, FrozenDict):
            # Memory is re-owned shallowly; the model is wrapped in CoW to be written.
            from .cow import thaw_cow
            model = self.memory["experience_model"] = thaw_cow(model)
        if model.get("program") is not None:
            model["program_fuel"] = self.config.machine_fuel
            model["program_capacity"] = self.config.memory_capacity
            model["program_inputs"] = self.growth_inputs()
        return model

    def _freeze_memory(self):
        """§26.6: re-own the memory as a fresh FrozenDict after a write batch.

        Called once after all nested mutations of an observe complete. Updates
        the sealed memory and pops the live branch so the next access re-owns
        (thaws) it, then synchronously rebuilds the cached view. _state_view thus
        reuses the frozen memory by identity instead of re-serializing the whole
        growing memory on every call. Value-preserving: same content -> same
        canonical bytes/digest.
        """
        memory = self.__dict__.get("memory")
        if memory is None or isinstance(memory, FrozenDict):
            return
        if self.__dict__.get("_sealed") is None:
            self._seal(self._build_view())
            return
        self.__dict__["_sealed"]["memory"] = freeze_json(memory)
        self.__dict__.pop("memory", None)
        self.__dict__["_view"] = self._build_view()

    def experience_budget_bytes(self) -> int:
        """Actual bytes remaining after every other persisted state component.

        The memory and complete-state encoding bounds are both real limits.
        The experience value is subtracted from each measured encoding; its
        JSON key, separators and every other component stay charged. There is
        no fractional ceiling, invented reserve, or minimum beyond real room.
        """
        state = self._state_view()
        memory = state["memory"]
        if "experience_model" not in self._peek("memory"):
            memory = freeze_json({**memory, "experience_model": None})
            state = freeze_json({**state, "memory": memory})
        model = memory["experience_model"]
        learner = (model.byte_length if isinstance(model, (dict, list))
                   else len(canonical_bytes(model)))
        memory_rest = memory.byte_length - learner
        encoding_rest = state.byte_length - learner
        memory_limit = self.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]
        return max(0, min(memory_limit - memory_rest,
                          self.config.encoding_capacity - encoding_rest))

    def _program_call_inputs(self, role, values, growth=None):
        inputs = {**(self.growth_inputs() if growth is None else growth), **values}
        if role in ("policy", "pair", "retention"):
            inputs.update({f"call.{name}": int(role == name)
                           for name in ("policy", "pair", "retention")})
        return inputs

    def memory_policy(self, growth=None) -> dict:
        """Memory-organization coefficients from the Core's own rule.

        ``rules["memory"]`` is a finite VM program executed by the same machine
        and limited by the same fuel/capacity as every other rule. It emits
        bounded coefficients that decide which memories are formed and which
        are evicted first; it cannot change what forgetting means, only what
        is kept and which candidate goes first (see
        docs/THEORY_ALIGNMENT_PLAN.md). Without the rule the seed's
        default organization is used, so deleting it returns to the seed.
        """
        base = {"singles": 1.0, "pairs": 1.0, "seed": 1.0,
                "views": 0.0, "sharp": 1.0}
        bounds = {"views": (-256.0, 256.0), "sharp": (0.125, 8.0)}
        code = self.rules.get("memory")
        if code is None:
            return base
        model = self.memory.get("experience_model")
        known = isinstance(model, dict)
        submodels = []
        if known:
            for item in model.get("modes", {}).values():
                submodels.extend(item.get("submodels", {}).values())
        inputs = {
            "state.updates": int(model.get("updates", 0)) if known else 0,
            "state.bytes": len(canonical_bytes(model)) if known else 0,
            "state.budget": int(self.experience_budget_bytes()),
            "state.forgetting": int(model.get("forgetting", 0)) if known else 0,
            "state.context_dropped": int(model.get("context_dropped", 0)) if known else 0,
            "state.views": sum(len(sub.get("views", {})) for sub in submodels),
            "state.programs": sum(len(sub.get("programs", [])) for sub in submodels),
            "state.modes": len(model.get("modes", {})) if known else 0,
        }
        inputs = self._program_call_inputs("policy", inputs, growth)
        try:
            result = execute(code, inputs, fuel=self.config.machine_fuel,
                             capacity=self.config.memory_capacity)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
            return base
        if result.status != "Done":
            return base
        policy = {}
        for name, default in base.items():
            output = f"r.{name}" if name in ("views", "sharp") else f"w.{name}"
            try:
                value = float(number(result.outputs[output]))
            except (KeyError, ValueError, TypeError, OverflowError):
                value = default
            if not math.isfinite(value):
                value = default
            low, high = bounds.get(name, (-8.0, 8.0))
            policy[name] = max(low, min(high, value))
        return policy

    @staticmethod
    def _install_retrieval(model, policy) -> None:
        """Persist the retrieval part of the policy with the learned model.

        Retrieval is part of how this model is read, so it travels with the
        model and its future snapshots; the kernel and the learner therefore
        use the same reading rule.
        """
        model["retrieval"] = {"views": int(policy.get("views", 0)),
                              "sharp": float(policy.get("sharp", 1.0))}

    def pair_decider(self, growth=None):
        """Per-pair formation decision from the Core's memory rule.

        The rule runs once per candidate pair at formation time with a bounded
        description of the two single-feature views it would join. `pair.keep`
        decides acceptance (>0 keeps; a missing output keeps, as the seed does)
        and `pair.weight` scales the pair's formation weight. Without the rule
        there is no per-pair decision and every pair is formed.
        """
        code = self.rules.get("memory")
        if code is None:
            return None

        def decide(left, right, left_view, right_view):
            left_view = left_view or {}
            right_view = right_view or {}
            inputs = {
                "pair.left": name_code(left),
                "pair.right": name_code(right),
                "pair.left.support": int(left_view.get("total", 0)),
                "pair.right.support": int(right_view.get("total", 0)),
                "pair.left.weight": float(left_view.get("weight", 0.0)),
                "pair.right.weight": float(right_view.get("weight", 0.0)),
            }
            inputs = self._program_call_inputs("pair", inputs, growth)
            try:
                result = execute(code, inputs, fuel=self.config.machine_fuel,
                                 capacity=self.config.memory_capacity)
            except (ValueError, KeyError, TypeError, IndexError,
                    OverflowError, RecursionError):
                return None
            if result.status != "Done":
                return None
            try:
                keep = float(number(result.outputs["pair.keep"])) > 0
            except (KeyError, ValueError, TypeError, OverflowError):
                keep = True
            try:
                strength = float(number(result.outputs.get("pair.weight", "1")))
            except (KeyError, ValueError, TypeError, OverflowError):
                strength = 1.0
            if not math.isfinite(strength):
                strength = 1.0
            return keep, max(0.0, min(8.0, strength))

        return decide

    def memory_decider(self, growth=None):
        """Per-record decisions from the Core's memory rule (bounded).

        The rule sees at most MEMORY_DECISIONS forgettable candidates, each
        described by its count, how far it predicts from its view aggregate,
        and its decision value. It may veto a candidate with
        `mem.<i>.keep` < 0; a missing output keeps it. Without the rule there
        is no per-record decision and the substrate applies its own bounds.
        """
        code = self.rules.get("memory")
        if code is None:
            return None

        def decide(summaries):
            summaries = list(summaries)[:16]
            inputs = {"mem.n": len(summaries)}
            for index, (count, deviation, value) in enumerate(summaries):
                inputs[f"mem.{index}.count"] = int(count)
                inputs[f"mem.{index}.deviation"] = float(deviation)
                inputs[f"mem.{index}.value"] = float(value)
            inputs = self._program_call_inputs("retention", inputs, growth)
            try:
                result = execute(code, inputs, fuel=self.config.machine_fuel,
                                 capacity=self.config.memory_capacity)
            except (ValueError, KeyError, TypeError, IndexError,
                    OverflowError, RecursionError):
                return None
            if result.status != "Done":
                return None
            decisions = []
            for index in range(len(summaries)):
                try:
                    decisions.append(float(number(result.outputs[f"mem.{index}.keep"])) >= 0)
                except (KeyError, ValueError, TypeError, OverflowError):
                    decisions.append(True)
            return decisions

        return decide

    def _observation_policy(self, policy):
        # One observation transaction reads one growth-input snapshot: the
        # policy, every pair/retention decision and experience programs agree.
        growth = self.growth_inputs()
        chosen = dict(self.memory_policy(growth) if policy is None else policy)
        chosen["_inputs"] = growth
        decider = self.pair_decider(growth)
        if decider is not None:
            chosen["_pair"] = decider
        memory = self.memory_decider(growth)
        if memory is not None:
            chosen["_memory"] = memory
        return chosen

    def experience_observe_data(self, chunk, *, shape=None, source="stream",
                                budget_bytes=None, policy=None):
        from .experience import observe_data
        budget = self.experience_budget_bytes() if budget_bytes is None else budget_bytes
        chosen = self._observation_policy(policy)
        model = self.ensure_experience()
        self._install_retrieval(model, chosen)
        result = observe_data(model, chunk, shape=shape, source=source,
                              budget_bytes=budget, policy=chosen)
        self._freeze_memory()
        return result

    def experience_observe_evaluation(self, value, observations, actions, *, previous=None,
                                      previous_observations=None, previous_actions=None,
                                      policy=None):
        from .experience import observe_evaluation
        chosen = self._observation_policy(policy)
        model = self.ensure_experience()
        self._install_retrieval(model, chosen)
        result = observe_evaluation(model, value, observations, actions,
                                    previous=previous,
                                    previous_observations=previous_observations,
                                    previous_actions=previous_actions,
                                    budget_bytes=self.experience_budget_bytes(),
                                    policy=chosen)
        self._freeze_memory()
        return result

    def experience_observe_action(self, result, observations, actions, *, previous=None,
                                  policy=None):
        from .experience import observe_action_sequence
        chosen = self._observation_policy(policy)
        model = self.ensure_experience()
        self._install_retrieval(model, chosen)
        result = observe_action_sequence(model, result, observations, actions,
                                         previous=previous,
                                         budget_bytes=self.experience_budget_bytes(),
                                         policy=chosen)
        self._freeze_memory()
        return result

    def set_prior(self, models: list[dict[str, str]], weights=None):
        if self.evidence["models"]:
            raise ValueError("an existing prior cannot be silently overwritten")
        if not models or len(models) > 256:
            raise ValueError("finite prior has invalid size")
        parsed = []
        for model in models:
            if set(model) == {"program"}:
                if not isinstance(model["program"], list) or len(model["program"]) > 4096:
                    raise ValueError("invalid conditional prior program")
                parsed.append(copy.deepcopy(model))
                continue
            values = {k: str(number(v)) for k, v in model.items()}
            if any(number(v) < 0 for v in values.values()) or sum(map(number, values.values())) != 1:
                raise ValueError("model probabilities must be nonnegative and normalized")
            parsed.append(values)
        mass = ([Fraction(1, len(models))] * len(models) if weights is None
                else [number(v) for v in weights])
        if len(mass) != len(models) or any(v < 0 for v in mass) or sum(mass) != 1:
            raise ValueError("prior mass must be normalized")
        self.evidence = {"models": parsed, "weights": list(map(str, mass)),
                         "normalizer": "1", "status": "VALID"}

    def observe_symbol(self, symbol: str, inputs=None):
        models = self.evidence["models"]
        if not models:
            return
        if self.evidence["status"] != "VALID":
            raise ValueError("cannot update a falsified model class without authorization")
        likelihoods = []
        for model in models:
            if set(model) == {"program"}:
                result = execute(model["program"], inputs or {}, fuel=self.config.machine_fuel,
                                 capacity=self.config.memory_capacity)
                if result.status != "Done":
                    self.evidence = {**self.evidence, "status": "UNRESOLVED_SUPPORT"}
                    return
                masses = {k: number(v) for k, v in result.outputs.items()}
                if any(value < 0 for value in masses.values()):
                    self.evidence = {**self.evidence, "status": "UNRESOLVED_SUPPORT"}
                    return
                total = sum(masses.values(), Fraction(0))
                if total == 0:
                    self.evidence = {**self.evidence, "status": "UNRESOLVED_SUPPORT"}
                    return
                model = {k: str(v / total) for k, v in masses.items()}
            likelihoods.append(number(model.get(symbol, model.get("*", "0"))))
        products = [number(w) * p for w, p in zip(self.evidence["weights"], likelihoods)]
        z = sum(products)
        if not z:
            self.evidence = {**self.evidence, "normalizer": "0", "status": "MODEL_CLASS_FALSIFIED"}
        else:
            self.evidence = {**self.evidence, "weights": [str(p / z) for p in products],
                             "normalizer": str(z), "status": "VALID"}

    def propose_rewrite(self, operations: list[dict] | dict, *, source: str = "external") -> RewriteProposal:
        _validate_source(source)
        certificate = None
        if isinstance(operations, dict):
            if set(operations) != {"operations", "certificate"}:
                raise ValueError("joint rewrite requires operations and a certificate")
            operations, certificate = operations["operations"], operations["certificate"]
            if not isinstance(certificate, dict):
                raise ValueError("rewrite certificate must be finite data")
        if (self.pending or not isinstance(operations, list) or not operations
                or len(canonical_bytes(operations)) > 262144
                or len(canonical_bytes(certificate)) > self.config.encoding_capacity):
            raise ValueError("rewrite requires a settled state and bounded operations")
        return RewriteProposal(self.state_digest(), copy.deepcopy(operations), copy.deepcopy(certificate), source=source)

    def _active_parameter_slots(self):
        """Birth search targets enabled domains while preserving all stored addresses."""
        layout = (self._parameter_descriptors() if self.parameter_layout is None
                  else self.parameter_layout)
        return [slot for slot, (path, binding) in enumerate(zip(layout, self._parameter_bindings()))
                if binding is not None and self._parameter_path_active(path)]

    def _parameter_path_active(self, path):
        field, *keys = path
        outputs, inputs, actions = self.output_channels, self.prediction_channels, self.action_channels
        if field in ("prediction_bias", "prediction_weights"):
            return keys[0] in outputs
        if field in ("input_weights", "gate_weights"):
            return keys[0] in inputs
        if field == "observation_effects":
            return keys[0] in outputs and keys[1] in inputs
        if field in ("action_effects", "conditional_effects"):
            return keys[0] in outputs and keys[1] in actions
        return field in ("nodes", "edges")

    def _program_generation_spec(self, role, target_rank=0, *, explicit=False):
        """Describe actual inputs and one selected output without mutating Core state."""
        observed = list(self.prediction_channels)
        actions = [f"action.{key}" for key in self.action_channels]
        flag, extra = None, []
        if role == 0:
            nodes = sorted(self.nodes, key=lambda node: node.node_id)
            if not nodes:
                return None
            operation = {"op": "program", "node": nodes[target_rank % len(nodes)].node_id}
            inputs = observed + ["activation", "previous", "bias", "sample.unit"]
            inputs += [f"sample.{key}" for key in self.action_channels]
            outputs = ["state"] + (actions if explicit else [])
        elif role == 1:
            targets = [(slot, channel) for slot in self._active_parameter_slots()
                       for channel in self.output_channels]
            if not targets:
                return None
            slot, channel = targets[target_rank % len(targets)]
            channels = list(self.output_channels) if explicit else [channel]
            operation = {"op": "learning_program"}
            inputs = ([f"error.{key}" for key in channels]
                      + [f"observation.{key}" for key in observed] + actions
                      + [f"target.{key}" for key in channels]
                      + [f"prediction.{key}" for key in channels] + ["learning.rate"])
            extra = [f"target.present.{key}" for key in channels]
            outputs = [f"set.{slot}"] + (["learn.default"] if explicit else [])
            flag = None if explicit else f"target.present.{channel}"
        elif role == 2:
            from .experience import observed_program_input_names
            model = self.memory.get("experience_model", {})
            targets = [(mode, index) for mode, item in sorted(model.get("modes", {}).items())
                       for index in range(item["size"])]
            if not targets and not explicit:
                return None
            operation = {"op": "experience_program"}
            inputs = observed_program_input_names(model)
            if not model.get("modes"):
                inputs = sorted(["phase", "mode", "target", "target.value", "size"])
            if targets:
                mode, index = targets[target_rank % len(targets)]
                outputs, flag = [f"p.{index}"], None if explicit else f"mode.{mode}"
            else:
                outputs = ["p.0"]
        elif role == 3:
            if not self.output_channels:
                return None
            operation = {"op": "rule", "name": "prediction"}
            inputs = observed + actions
            outputs = (list(self.output_channels) if explicit else
                       [self.output_channels[target_rank % len(self.output_channels)]])
            extra = []
        elif role == 4:
            if not self.action_channels:
                return None
            operation = {"op": "rule", "name": "selection"}
            inputs = observed + ["sample.unit"]
            inputs += [f"sample.{key}" for key in self.action_channels]
            inputs += [f"goal.{key}" for key in self.output_channels]
            inputs += [f"current.{key}" for key in self.action_channels]
            inputs += ["step", "explore.rate"]
            outputs = (actions + [f"explore.{key}" for key in self.action_channels] if explicit else
                       [actions[target_rank % len(actions)]])
            extra = []
        elif role == 5:
            operation = {"op": "rule", "name": "proposal"}
            inputs = ["cursor", "step"]
            outputs = [f"rewrite.{i}" for i in range(256)]
            extra = []
        elif role == 6:
            policy_outputs = ["w.singles", "w.pairs", "w.seed", "r.views", "r.sharp"]
            pair_outputs = ["pair.keep", "pair.weight"]
            targets = ([("policy", key) for key in policy_outputs]
                       + [("pair", key) for key in pair_outputs]
                       + [("retention", f"mem.{i}.keep") for i in range(16)])
            scope, output = targets[target_rank % len(targets)]
            operation = {"op": "rule", "name": "memory"}
            if scope == "policy":
                inputs = [f"state.{key}" for key in (
                    "updates", "bytes", "budget", "forgetting", "context_dropped",
                    "views", "programs", "modes")]
            elif scope == "pair":
                inputs = [f"pair.{key}" for key in (
                    "left", "right", "left.support", "right.support", "left.weight", "right.weight")]
            else:
                inputs = ["mem.n"] + [f"mem.{i}.{key}" for i in range(16)
                                       for key in ("count", "deviation", "value")]
            outputs = [output]
            extra = ["call.policy", "call.pair", "call.retention"]
            flag = f"call.{scope}"
        else:
            raise ValueError("unknown program generation role")
        inputs = list(dict.fromkeys(inputs + extra + sorted(self.growth_inputs())))
        if role == 2:
            inputs.sort()
        return operation, inputs, outputs, flag

    @staticmethod
    def _program_atoms(inputs, outputs=(), *, parameter_slots=(), state_count=0):
        atoms = [["input", reg, key] for key in inputs for reg in (0, 1)]
        atoms += [["load", reg, "0"] for reg in (0, 1)]
        atoms += [["store", "0", reg] for reg in (0, 1)]
        atoms += [["const", reg, value] for value in (-1, 0, 1) for reg in (0, 1)]
        atoms += [[op, dest, left, right] for op in ("add", "sub", "mul")
                  for dest in (0, 1) for left in (0, 1) for right in (0, 1)]
        atoms += [["context_size", reg] for reg in (0, 1)]
        atoms += [["recall", dest, address] for dest in (0, 1) for address in (0, 1)]
        atoms += [["ref_load", reg, "parameters", [slot, 0]]
                  for slot in parameter_slots for reg in (0, 1)]
        atoms += [["ref_size", reg, "parameters", [slot]]
                  for slot in parameter_slots for reg in (0, 1)]
        atoms += [["ref_load", reg, "states", [i]] for i in range(state_count) for reg in (0, 1)]
        atoms += [["emit", key, reg] for key in outputs for reg in (0, 1)]
        return atoms

    @staticmethod
    def _decode_program_body(rank, atoms, *, suffix_length=0):
        length_rank, word_rank = _unpair(rank)
        length = 1 + length_rank
        if length + suffix_length > 4096 or word_rank >= len(atoms) ** length:
            return None
        body = []
        for _ in range(length):
            body.append(copy.deepcopy(atoms[word_rank % len(atoms)]))
            word_rank //= len(atoms)
        return body

    def _short_program_rewrite(self, ordinal):
        role, local = ordinal % 7, ordinal // 7
        target_rank, code_rank = _unpair(local)
        explicit = bool(code_rank % 2)
        if role == 5 and not explicit:
            structured = self._structured_rewrite(code_rank // 2)
            if structured is None:
                return None
            code = _proposal_literal_program(structured.operations)
            if code is None:
                return None
            operation = {"op": "rule", "name": "proposal", "code": code}
        else:
            spec = self._program_generation_spec(role, target_rank, explicit=explicit)
            if spec is None:
                return None
            operation, inputs, outputs, flag = spec
            suffix_length = 1 + (0 if explicit else len(outputs)) + (2 if flag else 0)
            ref_slots, ref_states = self._generation_refs(role)
            atoms = self._program_atoms(inputs, outputs if explicit else (),
                                        parameter_slots=ref_slots, state_count=ref_states)
            code = self._decode_program_body(code_rank // 2, atoms, suffix_length=suffix_length)
            if code is None:
                return None
            if not explicit:
                register = next((ins[1] for ins in reversed(code)
                                 if ins[0] in _REGISTER_WRITES), 0)
                code += [["emit", key, register] for key in outputs]
            code += [["halt"]]
            if flag:
                code = _guard_program(code, flag)
                if code is None:
                    return None
            operation["code"] = code
        return self.propose_rewrite([operation], source="short_code_enumeration")

    def _local_program_rewrite(self, ordinal):
        role, local = ordinal % 7, ordinal // 7
        kind, variant = local % 7, local // 7
        if role == 0:
            node_rank, variant = _unpair(variant)
            nodes = sorted(self.nodes, key=lambda node: node.node_id)
            if not nodes:
                return None
            node = nodes[node_rank % len(nodes)]
            operation, original = {"op": "program", "node": node.node_id}, node.program
        elif role == 1:
            operation, original = {"op": "learning_program"}, self.learning_program
        elif role == 2:
            operation = {"op": "experience_program"}
            original = self.memory.get("experience_model", {}).get("program")
        else:
            name = ("prediction", "selection", "proposal", "memory")[role - 3]
            operation, original = {"op": "rule", "name": name}, self.rules.get(name)
        if kind == 6:
            operation["code"] = (copy.deepcopy(DEFAULT_PROGRAM) if role == 0 else
                                 None if role == 2 else [])
            return self.propose_rewrite([operation], source="local_program_mutation")
        if not original:
            return None
        code = thaw_json(original)
        if kind in (0, 1, 2):
            a, b = _unpair(variant)
            opcode = ("input", "emit", "const")[kind]
            positions = [i for i, ins in enumerate(code)
                         if ins[0] == opcode and (kind != 0 or isinstance(ins[2], str))]
            if not positions:
                return None
            position = positions[a % len(positions)]
            if kind == 0:
                # All real call scopes are eligible for existing general programs.
                ranks = range(23) if role == 6 else range(1)
                specs = [self._program_generation_spec(role, rank, explicit=True) for rank in ranks]
                inputs = sorted({key for spec in specs if spec is not None for key in spec[1]})
                if not inputs:
                    return None
                code[position][2] = inputs[b % len(inputs)]
            elif kind == 1:
                registers = sorted({ins[1] for ins in code[:position] if ins[0] in _REGISTER_WRITES})
                if not registers:
                    return None
                code[position][2] = registers[b % len(registers)]
            else:
                values = [0, 1, -1, "1/2", "-1/2", 2, -2]
                code[position][2] = values[b % len(values)]
        elif kind == 3:
            flags = (["call.policy", "call.pair", "call.retention"] if role == 6 else
                     [f"target.present.{key}" for key in self.output_channels] if role == 1 else [])
            if not flags:
                return None
            code = _guard_program(code, flags[variant % len(flags)])
            if code is None:
                return None
        elif kind == 4:
            ranks = range(23) if role == 6 else range(1)
            specs = [self._program_generation_spec(role, rank, explicit=True) for rank in ranks]
            inputs = list(dict.fromkeys(key for spec in specs if spec is not None for key in spec[1]))
            ref_slots, ref_states = self._generation_refs(role)
            body = self._decode_program_body(variant, self._program_atoms(
                inputs, parameter_slots=ref_slots, state_count=ref_states),
                                             suffix_length=len(code))
            if body is None:
                return None
            position = len(code) - 1 if code[-1] == ["halt"] else len(code)
            code = _rebase_program(code, lambda target: target + len(body) if target >= position else target)
            code[position:position] = body
        elif kind == 5:
            position = variant % len(code)
            code = _rebase_program(code, lambda target: target - 1 if target > position else target)
            del code[position]
        if len(code) > 4096:
            return None
        operation["code"] = code
        return self.propose_rewrite([operation], source="local_program_mutation")

    def _grammar_rewrite(self, index):
        """Compatibility entry for callers that pass the persistent global cursor."""
        return self._structured_rewrite(index // 4)

    def _structured_rewrite(self, ordinal):
        """One fixed structural family per birth slot; empty families retain their place."""
        family_names = (
            "learning", "prediction_bias", "input_weights", "prediction_weights",
            "action_effects", "observation_effects", "conditional_effects",
            "disconnect", "connect", "add_node", "delete_node", "memory", "program",
            "learning_program", "prediction_rule", "selection_rule", "proposal_rule",
            "memory_rule", "experience_program", "experience_capacity", "experience_law",
            "predictor_and_learning", "world_models_memory",
            "gate_weights", "nodes", "edges",
        )
        name, rank = family_names[ordinal % len(family_names)], ordinal // len(family_names)
        weights = [float(Fraction(n, 8)) for n in range(-24, 25)]
        values = [0.0, 1.0] + [float(Fraction(n, 100)) for n in range(99, 0, -1)]
        fields = ("exploration", "learning_rate", "state_decay", "trace_decay")
        if name == "learning":
            if rank % 2 == 0:
                # Genes whose meaning bounds them to [0,1]: an absolute table.
                slot = (rank // 2) % (len(fields) * len(values))
                operation = {"op": "learning", "field": fields[slot % len(fields)],
                             "value": values[slot // len(fields)]}
            else:
                # Genes with no meaningful ceiling move relative to their current
                # value, so no birth table bounds how far they can grow (§8 L genes).
                field, double = RELATIVE_GENES[(rank // 2) % len(RELATIVE_GENES)]
                current = getattr(self.config, field)
                if field == "proposal_pool":
                    value = current * 2 if double else max(1, current // 2)
                else:
                    value = current * 2.0 if double else current / 2.0
                    if field == "growth_amplitude_ratio":
                        value = min(1.0, value)
                operation = {"op": "learning", "field": field, "value": value}
        elif name in ("prediction_bias", "input_weights", "gate_weights", "prediction_weights",
                      "action_effects", "observation_effects", "conditional_effects", "nodes", "edges"):
            paths = sorted(path for path in self._parameter_descriptors()
                           if path[0] == name and self._parameter_path_active(path))
            if not paths:
                return None
            slot = rank % (len(paths) * len(weights))
            path, value = paths[slot // len(weights)], weights[slot % len(weights)]
            operation = {"op": "parameter", "field": name, "key": path[1], "value": value}
            if name in ("input_weights", "prediction_weights", "gate_weights"):
                operation["index"] = path[2]
            elif name in ("action_effects", "observation_effects", "conditional_effects"):
                operation["source"] = path[2]
                if name == "conditional_effects":
                    operation["index"] = path[3]
        elif name == "disconnect":
            edges = sorted(self.edges, key=lambda edge: (edge.source, edge.target))
            if not edges:
                return None
            edge = edges[rank % len(edges)]
            operation = {"op": "disconnect", "source": edge.source, "target": edge.target}
        elif name == "connect":
            connected = {(edge.source, edge.target) for edge in self.edges}
            pairs = [(source, target) for source in range(self.node_count)
                     for target in range(self.node_count) if (source, target) not in connected]
            if not pairs:
                return None
            pair, value = divmod(rank % (len(pairs) * len(weights)), len(weights))
            source, target = pairs[pair]
            operation = {"op": "connect", "source": source, "target": target, "weight": weights[value]}
        elif name == "add_node":
            operation = {"op": "add_node"}
        elif name == "delete_node":
            if self.node_count <= 1:
                return None
            nodes = sorted(self.nodes, key=lambda node: node.node_id)
            operation = {"op": "delete_node", "node": nodes[rank % len(nodes)].node_id}
        elif name == "memory":
            memories = sorted(key for key in self.memory if key != "experience_model")
            slot = rank % (len(memories) + 2)
            operation = ({"op": "memory", "key": memories[slot], "delete": True} if slot < len(memories)
                         else {"op": "memory", "key": "scratch", "value": slot - len(memories)})
        elif name == "program":
            nodes = sorted(self.nodes, key=lambda node: node.node_id)
            slot = rank % (len(nodes) * 2)
            node, variant = divmod(slot, 2)
            code = (DEFAULT_PROGRAM if variant == 0 else
                    [["input", 0, "previous"], ["emit", "state", 0], ["halt"]])
            operation = {"op": "program", "node": nodes[node].node_id, "code": copy.deepcopy(code)}
        elif name == "learning_program":
            code = [["const", 0, 1], ["emit", "learn.default", 0], ["halt"]] if rank % 2 == 0 else []
            operation = {"op": "learning_program", "code": code}
        elif name.endswith("_rule"):
            role = name.removesuffix("_rule")
            if rank % 2:
                code = []
            elif role == "selection":
                code = ([["input", 0, "explore.rate"]]
                        + [["emit", f"explore.{key}", 0] for key in self.action_channels] + [["halt"]])
            elif role == "prediction":
                layout = self._parameter_descriptors() if self.parameter_layout is None else self.parameter_layout
                indices = {path[1]: slot for slot, path in enumerate(layout)
                           if path is not None and path[0] == "prediction_bias"}
                code = []
                for key in self.output_channels:
                    code += [["ref_load", 0, "parameters", [indices[key], 0]], ["tanh", 0, 0], ["emit", key, 0]]
                code += [["halt"]]
            elif role == "memory":
                code = [["input", 0, "growth.last.delta"], ["emit", "w.seed", 0], ["halt"]]
            else:
                code = [["input", 0, "growth.attempts"], ["store", "attempts", 0], ["halt"]]
            operation = {"op": "rule", "name": role, "code": code}
        elif name == "experience_program":
            code = [["input", 0, "target"], ["store", "last", 0], ["halt"]] if rank % 2 == 0 else None
            operation = {"op": "experience_program", "code": code}
        elif name == "experience_capacity":
            model = self.memory.get("experience_model")
            if model is None:
                return None
            capacity_fields = ("max_views", "max_programs", "max_keys", "max_stream", "buffer_size", "refresh")
            choices = [(field, value) for field in capacity_fields
                       for value in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
                       if value != model[field]]
            field, value = choices[rank % len(choices)]
            operation = {"op": "experience", "field": field, "value": value}
        elif name == "experience_law":
            if "experience_model" not in self.memory:
                return None
            choices = [("alpha", "1/4"), ("alpha", "1/2"), ("alpha", "1"), ("alpha", "2"),
                       ("epsilon", "1/1000"), ("epsilon", "1/100"), ("epsilon", "1/20"), ("epsilon", "1/10"),
                       ("max_order", 1), ("max_order", 2), ("max_order", 4), ("max_order", 8),
                       ("budget_share", "1/4"), ("budget_share", "1/3"), ("budget_share", "1/2"),
                       ("budget_share", "3/4"), ("budget_share", "1")]
            field, value = choices[rank % len(choices)]
            operation = {"op": "experience", "field": field, "value": value}
        elif name == "predictor_and_learning":
            layout = self._parameter_descriptors() if self.parameter_layout is None else self.parameter_layout
            indices = [(path[1], slot) for slot, path in enumerate(layout) if path is not None
                       and path[0] == "prediction_bias" and path[1] in self.output_channels]
            code = [["const", 0, 0], ["emit", "predict.default", 0]]
            update = [["const", 0, 0], ["emit", "learn.default", 0]]
            for key, slot in indices:
                code += [["ref_load", 0, "parameters", [slot, 0]], ["tanh", 0, 0], ["emit", key, 0]]
                update += [["input", 0, f"prediction.{key}"], ["mul", 0, 0, 0],
                           ["const", 1, 1], ["sub", 0, 1, 0], ["input", 1, f"error.{key}"],
                           ["mul", 0, 0, 1], ["input", 1, "learning.rate"], ["mul", 0, 0, 1],
                           ["ref_load", 1, "parameters", [slot, 0]], ["add", 0, 0, 1], ["emit", f"set.{slot}", 0]]
            operation = [{"op": "rule", "name": "prediction", "code": code + [["halt"]]},
                         {"op": "learning_program", "code": update + [["halt"]]}]
        else:
            operation = {"op": "memory", "key": "world_models", "value": []}
        return self.propose_rewrite(operation if isinstance(operation, list) else [operation],
                                    source="fixed_grammar")

    def _strict_program_rewrite(self, contract, index):
        """Preserve the existing non-feedback sample/node enumeration."""
        rank = index // 2
        inputs = sorted({key for case in contract.samples for key in case["inputs"]})
        outputs = sorted({key for case in contract.samples for key in case["outputs"]})
        atoms = [["input", reg, key] for key in inputs for reg in (0, 1)]
        atoms += [["load", reg, "0"] for reg in (0, 1)]
        atoms += [["store", "0", reg] for reg in (0, 1)]
        atoms += [["const", reg, value] for value in (-1, 0, 1) for reg in (0, 1)]
        atoms += [[op, dest, left, right] for op in ("add", "sub", "mul")
                  for dest in (0, 1) for left in (0, 1) for right in (0, 1)]
        length = 1
        while rank >= len(atoms) ** length:
            rank -= len(atoms) ** length
            length += 1
        if length + len(outputs) + 1 > 4096:
            return None
        code = []
        for _ in range(length):
            code.append(copy.deepcopy(atoms[rank % len(atoms)]))
            rank //= len(atoms)
        register = next((ins[1] for ins in reversed(code) if ins[0] in _REGISTER_WRITES), 0)
        code += [["emit", key, register] for key in outputs] + [["halt"]]
        return self.propose_rewrite([{"op": "program", "node": contract.node, "code": code}],
                                    source="short_code_enumeration")

    def next_rewrite(self, contract) -> RewriteProposal | None:
        """Advance one persistent opportunity, preserving learned proposal priority."""
        feedback = contract is None or contract.entry == "feedback"
        index = self.search_cursor
        self.search_cursor += 1
        if index % 2:
            cursor = index // 2
            length = 0
            while cursor >= 256 ** length:
                cursor -= 256 ** length
                length += 1
            try:
                if length <= 262144:
                    raw = cursor.to_bytes(length, "big") if length else b""
                    return self.propose_rewrite(json.loads(raw.decode("utf-8")), source="byte_enumeration")
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
                pass
            if not feedback:
                return None
            try:
                return self._local_program_rewrite(index // 2)
            except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
                return None
        try:
            custom = self._rule("proposal", {"cursor": index, "step": self.step_index})
            if custom is not None:
                keys = [key for key in custom if key.startswith("rewrite.")]
                if keys:
                    raw = bytes(int(number(custom[f"rewrite.{i}"])) for i in range(len(keys)))
                    return self.propose_rewrite(json.loads(raw.decode("utf-8")), source="proposal_rule")
        except (ValueError, KeyError, TypeError, UnicodeError, OverflowError, RecursionError):
            pass
        if feedback or index % 4 == 2:
            for node in sorted(self.nodes, key=lambda node: node.node_id):
                frame = node.machine_state
                if frame is None or not frame["halted"]:
                    continue
                outputs = frame["outputs"]
                keys = [key for key in outputs if key.startswith("rewrite.")]
                if not keys:
                    continue
                try:
                    raw = bytes(int(number(outputs[f"rewrite.{i}"])) for i in range(len(keys)))
                    return self.propose_rewrite(json.loads(raw.decode("utf-8")), source="learned_program")
                except (ValueError, KeyError, TypeError, UnicodeError, OverflowError, RecursionError):
                    continue
        if not feedback:
            return self._strict_program_rewrite(contract, index)
        try:
            if index % 4 == 0:
                return self._structured_rewrite(index // 4)
            return self._short_program_rewrite(index // 4)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
            return None

    def _growth_policy(self):
        """The Core's growth policy (§8 source block): born uniform (h = w = 0).

        It lives in the growth ledger, so it is shared life with the concurrent
        baseline and survives a reject. It is materialized, with a stable UID,
        at the first draw; an absent policy is exactly the born zero policy.
        """
        policy = self.growth_state.get("policy")
        if policy is None:
            policy = {"uid": self._alloc_uid(), "revision": 0,
                      "h": [0.0] * len(GROWTH_CATEGORIES), "w": [0.0] * len(POLICY_FEATURES)}
            self.growth_state["policy"] = policy
        return policy

    def _policy_features(self, proposal, context):
        """phi(context, c): the candidate's category record and its descriptor.

        Reads only the growth inputs and the proposal; never the policy (§8).
        """
        category = self.rewrite_category(proposal)
        attempts = context[f"growth.{category}.attempts"]
        tries = max(1, attempts)
        value = 0.0
        if len(proposal.operations) == 1:
            operation = proposal.operations[0]
            try:
                value = math.tanh(float(number(operation.get("value", operation.get("weight", 0)))))
            except (ValueError, TypeError, OverflowError):
                value = 0.0
        size = len(canonical_bytes(proposal.operations)) / max(1, context["resource.encoding_limit"])
        raw = [context[f"growth.{category}.accepted"] / tries,
               math.tanh(context[f"growth.{category}.delta"] / tries),
               1.0 / (1 + attempts), value, min(1.0, size)]
        return GROWTH_CATEGORIES.index(category), growth_policy.bounded(raw)

    def draw_rewrite(self, pool_size):
        """One growth opportunity (§8/§9): pool_size generator opportunities,
        scored by this Core's growth policy, one trusted draw.

        The pool comes from the persistent generator (current program
        inheritance, local mutation and full grammar exploration interleave in
        next_rewrite) and its features from the growth ledger and descriptors
        only, so neither reads the policy and the default score-gradient holds.
        The draw uses p = (1-eps)q + eps/|pool| with eps = exploration and the
        Core's own RNG key; no program-reported probability is trusted. Returns
        (proposal, draw) with the chosen proposal re-based on the current state,
        or (None, None) when no opportunity yields a candidate. The draw is
        credited once, at its cohort's settlement.
        """
        pool_size = nonnegative_int(pool_size)
        policy = self._growth_policy()
        context = self.growth_inputs()
        start = self.search_cursor
        pool = [proposal for proposal in (self.next_rewrite(None) for _ in range(pool_size))
                if proposal is not None]
        if not pool:
            return None, None
        families, features = [], []
        for proposal in pool:
            family, phi = self._policy_features(proposal, context)
            families.append(family)
            features.append(phi)
        eps = self.config.exploration
        unit = _u01(self.config.seed, "growth.draw", self.step_index, start)
        q, p = growth_policy.probabilities(policy["h"], policy["w"], families, features, eps)
        chosen = growth_policy.draw(p, unit)
        draw = {"draw_id": sha256_json([policy["uid"], policy["revision"], self.step_index,
                                        start, chosen]),
                "source_uid": policy["uid"], "source_revision": policy["revision"],
                "cursor": [start, self.search_cursor], "pool_size": pool_size,
                "pool_cid": sha256_json([[item.source, item.operations, item.certificate]
                                         for item in pool]),
                "context_cid": sha256_json(context),
                "families": families, "features": features, "exploration": eps,
                "step": self.config.learning_rate, "cap": self.config.credit_clip,
                "random_key": unit, "chosen": chosen, "p_selected": p[chosen],
                "status": "drawn"}
        return replace(pool[chosen], base_digest=self.state_digest()), draw

    def settle_growth_policy(self, draws, advantage):
        """§9 exactly-once cohort update of this Core's growth policy.

        G = A * step * sum_t g_t over every real draw of the cohort, installed or
        filtered, never divided by the draw count. step = learning_rate and the
        whole-block cap = credit_clip as recorded at the cohort's first draw: the
        Core's bounds for every default gradient learner, fixed before the outcome
        (a member that rewrites them does not set its own cohort's update). Each
        draw must be bound to the pinned policy revision and its recomputed p must
        equal its trusted record. A is the cohort's authorized objective delta;
        None (UNKNOWN) records the dispositions without a numeric update, and
        A == 0 leaves (h, w) exactly unchanged.
        """
        receipt = {"draw_count": len(draws),
                   "draws": [{"draw_id": d["draw_id"], "status": d["status"]} for d in draws],
                   "return": None if advantage is None else float(advantage),
                   "status": "UNKNOWN" if advantage is None else "APPLIED"}
        if not draws:
            return {**receipt, "changed": False, "clipped": False}
        if len({d["draw_id"] for d in draws}) != len(draws):
            raise ValueError("a growth draw is credited at most once")
        policy = self._growth_policy()
        gradients = []
        for draw in draws:
            if (draw["source_uid"], draw["source_revision"]) != (policy["uid"], policy["revision"]):
                raise ValueError("growth draw is not bound to the pinned policy revision")
            q, p = growth_policy.probabilities(policy["h"], policy["w"], draw["families"],
                                               draw["features"], draw["exploration"])
            if p[draw["chosen"]] != draw["p_selected"]:
                raise ValueError("growth draw probability differs from its trusted record")
            gradients.append(growth_policy.draw_gradient(
                q, p, draw["chosen"], draw["features"], draw["families"],
                len(GROWTH_CATEGORIES), draw["exploration"]))
        sum_h, sum_w, update, clipped = growth_policy.cohort_update(
            gradients, advantage, num_families=len(GROWTH_CATEGORIES),
            feature_dim=len(POLICY_FEATURES), step=draws[0]["step"], cap=draws[0]["cap"])
        receipt.update(source_uid=policy["uid"], source_revision=policy["revision"],
                       sum_trace_cid=sha256_json([sum_h, sum_w]), clipped=clipped,
                       changed=False)
        if update is not None and (any(update[0]) or any(update[1])):
            policy["h"] = [h + g for h, g in zip(policy["h"], update[0])]
            policy["w"] = [w + g for w, g in zip(policy["w"], update[1])]
            policy["revision"] += 1
            receipt["changed"] = True
        receipt["target_revision"] = policy["revision"]
        return receipt

    def rewrite_candidate(self, proposal: RewriteProposal) -> SeedCore:
        if proposal.base_digest != self.state_digest():
            raise ValueError("stale rewrite base state")
        candidate = self.clone()
        for operation in proposal.operations:
            op = operation["op"]
            # A suspended learner's set.i outputs address its original ordered
            # parameter layout. Graph edits need migration even if they leave
            # the node count unchanged (edge removal shifts later weights).
            if (op in ("add_node", "delete_node", "connect", "disconnect") and candidate.learning_state
                    and not candidate.learning_state["halted"]):
                raise ValueError("finish or migrate the running learning computation before changing its layout")
            if op in ("add_node", "delete_node", "connect", "disconnect"):
                candidate._ensure_parameter_layout()
                credit_before = candidate._credit_snapshot()
            if op == "parameter":
                name = operation["field"]
                if name not in ("prediction_bias", "input_weights", "gate_weights", "prediction_weights",
                                "action_effects", "observation_effects", "conditional_effects",
                                "nodes", "edges"):
                    raise ValueError("unauthorized parameter field")
                if name in ("nodes", "edges"):
                    items = candidate.nodes if name == "nodes" else candidate.edges
                    attr = "bias" if name == "nodes" else "weight"
                    item = next((x for x in items if x.uid == operation["key"]), None)
                    if item is None:
                        raise ValueError("unknown parameter uid")
                    setattr(item, attr, candidate._weight(operation["value"]))
                else:
                    container = getattr(candidate, name)
                    key = operation["key"]
                    if key not in container:
                        raise ValueError("unknown parameter channel")
                    target = container[key]
                    if "source" in operation:
                        target = target[operation["source"]]
                    if "index" in operation:
                        target[nonnegative_int(operation["index"])] = candidate._weight(operation["value"])
                    elif "source" in operation:
                        container[key][operation["source"]] = candidate._weight(operation["value"])
                    else:
                        if not isinstance(container[key], (float, int)):
                            raise ValueError("indexed parameter update required")
                        container[key] = candidate._weight(operation["value"])
            elif op == "learning":
                if operation["field"] not in ("learning_rate", "trace_decay", "state_decay",
                                              "exploration", "weight_limit", "credit_clip",
                                              "growth_amplitude_ratio", "proposal_pool"):
                    raise ValueError("learning rewrite cannot expand its own permission")
                candidate.config = replace(candidate.config, **{operation["field"]: operation["value"]})
            elif op == "experience":
                # Capacity, statistical law and executable program are all
                # Core data, changed through this one rewrite path.
                from .experience import MODEL_KIND, REWRITE_CAPACITY_LIMITS, compact_state
                field = operation["field"]
                model = candidate.memory.get("experience_model")
                if not isinstance(model, dict) or model.get("kind") != MODEL_KIND:
                    raise ValueError("no experience model to reshape")
                if isinstance(model, FrozenDict):
                    model = candidate.memory["experience_model"] = thaw_json(model)
                if field in ("alpha", "epsilon"):
                    value = number(operation["value"])
                    if field == "alpha":
                        if not 0 < value <= 8:
                            raise ValueError("experience alpha out of finite range")
                    elif not 0 < value < 1:
                        raise ValueError("experience epsilon out of finite range")
                    model[field] = float(value)
                elif field == "budget_share":
                    declared = number(operation["value"])
                    if not 0 < declared <= 1:
                        raise ValueError("experience budget share out of finite range")
                    model["budget_share"] = str(Fraction(declared))
                elif field == "max_order":
                    value = nonnegative_int(operation["value"])
                    if not 1 <= value <= 16:
                        raise ValueError("experience order out of finite range")
                    model["max_order"] = value
                else:
                    value = nonnegative_int(operation["value"])
                    if field not in REWRITE_CAPACITY_LIMITS:
                        raise ValueError("unknown experience field")
                    lower, upper = REWRITE_CAPACITY_LIMITS[field]
                    if not lower <= value <= upper:
                        raise ValueError("experience capacity out of finite range")
                    model[field] = value
                compact_state(model, budget_bytes=candidate.experience_budget_bytes(),
                              policy=candidate._observation_policy(None))
                if len(canonical_bytes(candidate.memory)) > candidate.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]:
                    raise ValueError("memory capacity exceeded")
            elif op == "experience_program":
                from .experience import compact_state
                code = copy.deepcopy(operation["code"])
                if code is not None and (not isinstance(code, list) or len(canonical_bytes(code)) > 262144):
                    raise ValueError("invalid experience program")
                model = candidate.ensure_experience()
                memory = copy.deepcopy(operation.get("memory", model.get("program_memory", {})))
                if code is not None:
                    check = execute(code, {}, memory=memory, fuel=0,
                                    capacity=candidate.config.memory_capacity)
                    if check.status == "MemoryLimit":
                        raise ValueError("experience program memory exceeds capacity")
                model["program"], model["program_memory"] = code, memory
                model["program_fuel"] = candidate.config.machine_fuel
                model["program_capacity"] = candidate.config.memory_capacity
                compact_state(model, budget_bytes=candidate.experience_budget_bytes(),
                              policy=candidate._observation_policy(None))
            elif op == "learning_program":
                code = copy.deepcopy(operation["code"])
                if not isinstance(code, list) or len(canonical_bytes(code)) > 262144:
                    raise ValueError("invalid learning program")
                if candidate.learning_state and not candidate.learning_state["halted"]:
                    raise ValueError("cannot discard unfinished learning computation")
                candidate.learning_program, candidate.learning_state = code, None
                candidate.learning_inputs = {}
                candidate.learning_refs = None
            elif op == "rule":
                name, code = operation["name"], copy.deepcopy(operation["code"])
                if name not in ("prediction", "selection", "proposal", "memory"):
                    raise ValueError("unknown replaceable computation")
                if not isinstance(code, list) or len(canonical_bytes(code)) > 262144:
                    raise ValueError("invalid rule program")
                if code:
                    candidate.rules[name] = code
                else:
                    candidate.rules.pop(name, None)
            elif op == "program":
                item = candidate.nodes[nonnegative_int(operation["node"])]
                code = copy.deepcopy(operation["code"])
                if not isinstance(code, list) or len(canonical_bytes(code)) > 262144:
                    raise ValueError("invalid program encoding")
                if item.machine_state is not None and not item.machine_state["halted"]:
                    if operation.get("suspend") is not True:
                        raise ValueError("preserve the running computation before replacement")
                    candidate.memory[f"suspended.{item.node_id}.{candidate.rewrite_count}"] = {
                        "program": item.program, "state": item.machine_state, "inputs": item.machine_inputs}
                memory = item.machine_state["memory"] if item.machine_state else {}
                item.program, item.machine_inputs = code, {}
                item.machine_state = None
                if memory:
                    initial = execute(code, {}, memory=memory, fuel=0,
                                      capacity=candidate.config.memory_capacity)
                    item.machine_state = {**initial.state, "halted": True}
            elif op == "memory":
                key = operation["key"]
                if not isinstance(key, str) or not key or len(key) > 256:
                    raise ValueError("invalid memory address")
                if key == "experience_model":
                    # The belief is not free-form memory: replacing or deleting
                    # it here would bypass validation, compaction accounting and
                    # the recorded forgetting counters. It changes only through
                    # the experience operation.
                    raise ValueError("the belief model changes only through the experience operation")
                if operation.get("delete", False):
                    candidate.memory.pop(key, None)
                else:
                    candidate.memory[key] = copy.deepcopy(operation["value"])
                if len(canonical_bytes(candidate.memory)) > candidate.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]:
                    raise ValueError("memory capacity exceeded")
            elif op == "pack_events":
                # O(live events): one new immutable segment after the chain head.
                if candidate.events:
                    candidate.event_segments = DEFAULT_HISTORY_STORE.append(
                        candidate.events, candidate.event_segments)
                    candidate.events = []
            elif op == "connect":
                source, target = nonnegative_int(operation["source"]), nonnegative_int(operation["target"])
                if max(source, target) >= candidate.node_count:
                    raise ValueError("edge refers to missing node")
                if any((e.source, e.target) == (source, target) for e in candidate.edges):
                    raise ValueError("duplicate connection")
                candidate.edges.append(Edge(source, target, candidate._weight(operation["weight"]),
                                            uid=candidate._alloc_uid()))
            elif op == "disconnect":
                candidate.edges = [e for e in candidate.edges
                                   if (e.source, e.target) != (operation["source"], operation["target"])]
            elif op == "add_node":
                # Net2WiderNet function-preserving growth (SEED_CONTRACT §10):
                # the child inherits one parent's mechanism -- program, bias,
                # input weights, gate weights, incoming edges and the activation
                # -- plus a small deterministic mutation (1% of weight_limit).
                # Outgoing connections (recurrent edges and readout P/J) are
                # SPLIT between parent and child (each half) so the total drive
                # to every existing node is unchanged at birth: growth preserves
                # the inherited function (birth function-neutrality) while the
                # child immediately contributes and can differentiate through
                # credit. Parent choice is a deterministic rotation (no designed
                # fitness). Replaces the old silent-readout birth, which left
                # inherited outgoing edges intact and doubled downstream drive.
                index = candidate.node_count
                seed = candidate.config.seed
                parent_index = candidate.rewrite_count % index
                parent = candidate.nodes[parent_index]
                amplitude = candidate.config.growth_amplitude_ratio * candidate.config.weight_limit

                def mutate(*parts):
                    return (_u01(seed, "inherit", index, *parts) - 0.5) * 2.0 * amplitude

                candidate.nodes.append(Node(
                    index, state=parent.state,
                    bias=candidate._weight(parent.bias + mutate("bias")),
                    program=copy.deepcopy(parent.program), uid=candidate._alloc_uid()))
                candidate.previous_state.append(parent.state)
                candidate.contribution_ema.append(0.0)
                if candidate.default_nodes is not None:
                    candidate.default_nodes.append(parent.program == DEFAULT_PROGRAM)
                for channel, values in candidate.input_weights.items():
                    values.append(candidate._weight(
                        values[parent_index] + mutate("input", channel)))
                for channel, values in candidate.gate_weights.items():
                    values.append(candidate._weight(
                        values[parent_index] + mutate("gate", channel)))
                # Net2WiderNet function-preserving growth (SEED_CONTRACT §10):
                # the readout contribution of the parent is split between parent
                # and child (each half), so the total readout drive is unchanged
                # at birth (child state ~= parent state) and the child immediately
                # contributes -- it is alive (nonzero credit), not a dead silent
                # zero-fixed-point. The input/gate mutation breaks symmetry so the
                # child can differentiate through credit.
                for channel, values in candidate.prediction_weights.items():
                    half = candidate._weight(values[parent_index] / 2.0)
                    values[parent_index] = half
                    values.append(half)
                for effects in candidate.conditional_effects.values():
                    for vector in effects.values():
                        half = candidate._weight(vector[parent_index] / 2.0)
                        vector[parent_index] = half
                        vector.append(half)
                # Net2WiderNet edge splitting (SEED_CONTRACT §10): incoming edges
                # are copied so the child reads the same sources as the parent
                # (+mutation); outgoing edges are split parent/child each half so
                # every existing target's total drive is unchanged at birth. A
                # parent self-loop splits four ways (parent-self, child-self,
                # parent->child, child->parent each w/2), preserving both the
                # parent's and the child's self-excitation. The post-operation
                # block migrates every eligibility family by stable UID.
                for edge in list(candidate.edges):
                    if edge.source == parent_index and edge.target == parent_index:
                        half = candidate._weight(edge.weight / 2.0)
                        edge.weight = half
                        candidate.edges.append(Edge(index, index, half, uid=candidate._alloc_uid()))
                        candidate.edges.append(Edge(parent_index, index, half, uid=candidate._alloc_uid()))
                        candidate.edges.append(Edge(index, parent_index, half, uid=candidate._alloc_uid()))
                    elif edge.target == parent_index:
                        candidate.edges.append(Edge(edge.source, index, candidate._weight(
                            edge.weight + mutate("edge.in", edge.source)), uid=candidate._alloc_uid()))
                    elif edge.source == parent_index:
                        half = candidate._weight(edge.weight / 2.0)
                        edge.weight = half
                        candidate.edges.append(Edge(index, edge.target, half, uid=candidate._alloc_uid()))
            elif op == "delete_node":
                index = nonnegative_int(operation["node"])
                if candidate.node_count <= 1 or index >= candidate.node_count:
                    raise ValueError("cannot delete last or absent node")
                item = candidate.nodes[index]
                if item.machine_state and not item.machine_state["halted"]:
                    raise ValueError("cannot discard an unfinished computation")
                candidate.nodes.pop(index)
                candidate.previous_state.pop(index)
                candidate.contribution_ema.pop(index)
                if candidate.default_nodes is not None:
                    candidate.default_nodes.pop(index)
                for values in (*candidate.input_weights.values(), *candidate.gate_weights.values(),
                               *candidate.prediction_weights.values()):
                    values.pop(index)
                for effects in candidate.conditional_effects.values():
                    for vector in effects.values():
                        vector.pop(index)
                candidate.edges = [
                    Edge(e.source - (e.source > index), e.target - (e.target > index), e.weight, e.trace,
                         uid=e.uid)
                    for e in candidate.edges if index not in (e.source, e.target)
                ]
                for node_id, item in enumerate(candidate.nodes):
                    item.node_id = node_id
            else:
                raise ValueError("unknown rewrite operation")
            if op in ("add_node", "delete_node", "connect", "disconnect"):
                candidate._remap_parameter_layout(operation)
                candidate._ensure_parameter_layout()
                # Identity-preserving migration: surviving UIDs keep their trace
                # rows, new columns/rows start at zero, deleted identities drop.
                candidate.credit_ref = candidate._migrate_credit(credit_before)
        if (candidate.node_count > self.config.max_nodes or candidate.edge_count > self.config.max_edges
                or candidate.node_count < 1):
            raise ValueError("rewrite exceeds graph capacity")
        candidate.rewrite_count += 1
        return type(self).from_state_dict(candidate._state_view())

    @staticmethod
    def migrate_legacy_history(data):
        """Schema-1 Core dict -> schema 2: the packed archive becomes segments.

        Only the explicit runtime history migration (§26.4) calls this; restore
        never converts a legacy Core silently.
        """
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise ValueError("history migration expects a schema-1 core")
        data = thaw_json(data)
        archive = data.pop("event_archive", "")
        if not isinstance(archive, str):
            raise ValueError("invalid saved event archive")
        archived = _legacy_archive_events(archive) if archive else []
        capacity = nonnegative_int(data["config"]["event_capacity"])
        segments = (migrate_archive(archived, EMPTY_SEGMENTS, capacity, DEFAULT_HISTORY_STORE)
                    if archived else EMPTY_SEGMENTS)
        data["event_segments"] = thaw_json(segments)
        data["schema"] = 2
        return data

    @staticmethod
    def check_state_capacity(data: dict) -> None:
        """Check the same canonical byte bounds before writing and restoring."""
        if not isinstance(data, dict) or data.get("schema") != 2:
            raise ValueError("unsupported core schema")
        data = freeze_json(data)
        contract = capacity_contract()
        capacity = nonnegative_int(data["config"].get("encoding_capacity", contract["core_default_bytes"]))
        if capacity > contract["core_max_bytes"] or data.byte_length > capacity:
            raise ValueError("core state exceeds finite encoding capacity")
        memory = data.get("memory", freeze_json({}))
        memory_capacity = nonnegative_int(data["config"]["memory_capacity"])
        if not isinstance(memory, dict) or memory.byte_length > memory_capacity * contract["memory_bytes_per_unit"]:
            raise ValueError("invalid checkpoint memory")

    @staticmethod
    def _legacy_matrix(raw, count, width, name):
        # Missing or empty legacy traces carry no history: declared zero init.
        if raw is None or (isinstance(raw, list) and len(raw) == 0):
            return [[0.0] * width for _ in range(count)]
        # A populated trace whose shape does not match the graph is rejected a
        # priori; it is never zero-filled and passed off as an equal migration.
        if (not isinstance(raw, list) or len(raw) != count
                or any(not isinstance(row, list) or len(row) != width for row in raw)):
            raise ValueError("legacy %s eligibility shape does not match the graph" % name)
        return [[finite_float(value) for value in row] for row in raw]

    @staticmethod
    def _legacy_channels(raw, weights, width, name):
        channels = tuple(sorted(weights))
        if raw is None or (isinstance(raw, dict) and len(raw) == 0):
            return {channel: [[0.0] * width for _ in range(width)] for channel in channels}
        if (not isinstance(raw, dict) or set(raw) != set(channels)
                or any(not isinstance(rows, list) or len(rows) != width
                       or any(not isinstance(row, list) or len(row) != width for row in rows)
                       for rows in raw.values())):
            raise ValueError("legacy %s eligibility shape does not match the graph" % name)
        return {channel: [[finite_float(value) for value in row] for row in raw[channel]]
                for channel in channels}

    @classmethod
    def _load_legacy_credit(cls, data, core):
        """Import a pre-CreditStore archive after a priori raw-trace validation."""
        for name in ("edge", "input", "gate", "bias"):
            version = data.get(name + "_eligibility_version")
            if version is not None and version != 1:
                raise ValueError("unsupported %s eligibility version" % name)
        raw = {"edge": data.get("edge_eligibility"), "bias": data.get("bias_eligibility"),
               "input": data.get("input_eligibility"), "gate": data.get("gate_eligibility")}
        if all(value is None or (isinstance(value, (list, dict)) and len(value) == 0)
               for value in raw.values()):
            return None
        n = core.node_count
        families = {
            "edge": cls._legacy_matrix(raw["edge"], len(core.edges), n, "edge"),
            "bias": cls._legacy_matrix(raw["bias"], n, n, "bias"),
            "input": cls._legacy_channels(raw["input"], core.input_weights, n, "input"),
            "gate": cls._legacy_channels(raw["gate"], core.gate_weights, n, "gate"),
        }
        return core._publish_credit(families)

    @classmethod
    def from_state_dict(cls, data: dict) -> SeedCore:
        cls.check_state_capacity(data)
        # Lifetime history and memory are not thawed: events are validated per
        # envelope below and memory is deep-copied (shared when frozen), so the
        # load costs O(graph + new history), not a full copy of the whole past.
        data = {key: (value if key in ("events", "memory") else thaw_json(value))
                for key, value in data.items()}
        core = cls(
            CoreConfig(**{key: value for key, value in data["config"].items()
                          if key not in ("growth_threshold", "growth_patience",
                                         "growth_node_cost", "growth_edge_cost")}),
            prediction_channels=data["prediction_channels"],
            action_channels=data["action_channels"],
        )
        core.result_channels = cls._channels(data.get("result_channels", ()), allow_empty=True)
        if set(core.result_channels) & set(core.prediction_channels):
            raise ValueError("result and observation channels overlap")
        core.rules = copy.deepcopy(data.get("rules", {}))
        if (set(core.rules) - {"prediction", "selection", "proposal", "memory"}
                or any(not isinstance(p, list) or len(canonical_bytes(p)) > 262144
                       for p in core.rules.values())):
            raise ValueError("invalid saved computation rules")
        for name, program in core.rules.items():
            _reject_legacy_inputs(program, f"{name} rule")
        count = len(data["nodes"])
        if not 1 <= count <= core.config.max_nodes:
            raise ValueError("checkpoint node count exceeds capacity")
        limit = core.config.weight_limit
        core.nodes = []
        for index, item in enumerate(data["nodes"]):
            if nonnegative_int(item["node_id"]) != index:
                raise ValueError("checkpoint node identity mismatch")
            # A pre-UID archive carries no uid: its identity is established at
            # load from the dense position (the only identity it ever had).
            uid = nonnegative_int(item["uid"]) if "uid" in item else index
            node = Node(index, bounded_float(item["state"]), bounded_float(item["bias"], -limit, limit),
                        copy.deepcopy(item.get("program", DEFAULT_PROGRAM)),
                        copy.deepcopy(item.get("machine_state")), copy.deepcopy(item.get("machine_inputs", {})),
                        uid=uid)
            if not isinstance(node.program, list) or len(canonical_bytes(node.program)) > 262144:
                raise ValueError("invalid saved node program")
            if node.machine_state is not None:
                result = execute(node.program, node.machine_inputs, state=node.machine_state,
                                 fuel=0, capacity=core.config.memory_capacity, context=None)
                if result.status == "MemoryLimit":
                    raise ValueError("invalid saved machine capacity")
            core.nodes.append(node)
        if len(data["edges"]) > core.config.max_edges:
            raise ValueError("checkpoint edge count exceeds capacity")
        core.edges = []
        seen = set()
        for edge_index, item in enumerate(data["edges"]):
            source, target = nonnegative_int(item["source"]), nonnegative_int(item["target"])
            if source >= count or target >= count or (source, target) in seen:
                raise ValueError("invalid or duplicate checkpoint edge")
            seen.add((source, target))
            uid = nonnegative_int(item["uid"]) if "uid" in item else count + edge_index
            core.edges.append(Edge(source, target, bounded_float(item["weight"], -limit, limit),
                                   finite_float(item["trace"]), uid=uid))
        # Stable identity validation (protocol §3): UIDs are unique and below the
        # persistent high-water mark, so a restored allocator can never reissue a
        # live or retired identity. A legacy archive derives its mark from them.
        all_uids = [node.uid for node in core.nodes] + [edge.uid for edge in core.edges]
        if len(set(all_uids)) != len(all_uids):
            raise ValueError("checkpoint UID identity is duplicated")
        core._next_uid = (nonnegative_int(data["next_uid"]) if "next_uid" in data
                          else max(all_uids, default=-1) + 1)
        if any(uid >= core._next_uid for uid in all_uids):
            raise ValueError("checkpoint UID exceeds its allocator high-water mark")
        for name in ("input_weights", "prediction_weights"):
            vectors = data[name]
            cls._channels(vectors)
            if not set(core.prediction_channels) <= set(vectors):
                raise ValueError("checkpoint is missing channel weights")
            parsed = {}
            for channel, values in vectors.items():
                if len(values) != count:
                    raise ValueError("checkpoint vector length mismatch")
                parsed[channel] = [bounded_float(value, -limit, limit) for value in values]
            setattr(core, name, parsed)
        # The gate mirrors input_weights channel for channel (S0.1). An archive
        # written before the gated transition carries no gate field: it loads
        # with g == 0, which is exactly its original additive dynamics.
        raw_gate = data.get("gate_weights")
        if raw_gate is None:
            core.gate_weights = {channel: [0.0] * count for channel in core.input_weights}
        else:
            cls._channels(raw_gate)
            if set(raw_gate) != set(core.input_weights):
                raise ValueError("checkpoint gate channels differ")
            core.gate_weights = {}
            for channel, values in raw_gate.items():
                if len(values) != count:
                    raise ValueError("checkpoint gate vector length mismatch")
                core.gate_weights[channel] = [bounded_float(value, -limit, limit)
                                              for value in values]
        inputs, outputs = set(core.input_weights), set(core.prediction_weights)
        if not inputs <= outputs or not set(core.output_channels) <= outputs:
            raise ValueError("checkpoint channel projections differ")
        if set(data["prediction_bias"]) != outputs:
            raise ValueError("checkpoint prediction biases differ")
        core.prediction_bias = {key: bounded_float(value, -limit, limit)
                                for key, value in data["prediction_bias"].items()}
        if set(data["observation_effects"]) != outputs:
            raise ValueError("checkpoint observation effects differ")
        core.observation_effects = {}
        for channel, effects in data["observation_effects"].items():
            if set(effects) != set(core.input_weights):
                raise ValueError("checkpoint observation effect channels differ")
            core.observation_effects[channel] = {
                key: bounded_float(value, -limit, limit) for key, value in effects.items()
            }
        if set(data["action_effects"]) != outputs:
            raise ValueError("checkpoint action effects differ")
        core.action_effects = {}
        known_actions: set[str] | None = None
        for channel, effects in data["action_effects"].items():
            cls._channels(effects, allow_empty=True)
            if not set(core.action_channels) <= set(effects):
                raise ValueError("checkpoint is missing action effects")
            if known_actions is not None and known_actions != set(effects):
                raise ValueError("checkpoint effect channels differ")
            known_actions = set(effects)
            core.action_effects[channel] = {key: bounded_float(value, -limit, limit)
                                            for key, value in effects.items()}
        raw_conditional = data.get("conditional_effects", {
            key: {action: [0.0] * count for action in effects}
            for key, effects in core.action_effects.items()})
        if set(raw_conditional) != set(core.action_effects):
            raise ValueError("conditional projection channels differ")
        core.conditional_effects = {}
        for channel, effects in raw_conditional.items():
            if set(effects) != set(core.action_effects[channel]):
                raise ValueError("conditional action channels differ")
            core.conditional_effects[channel] = {}
            for action, vector in effects.items():
                if len(vector) != count:
                    raise ValueError("conditional vector length differs")
                core.conditional_effects[channel][action] = [
                    bounded_float(v, -limit, limit) for v in vector]
        core.step_index = nonnegative_int(data["step_index"])
        # A pre-neural_clock archive completed one whole-graph step per action
        # tick, so its honest neural count is its tick count; new archives carry
        # the explicit counter (think steps included).
        core.neural_clock = nonnegative_int(data.get("neural_clock", core.step_index))
        if type(data["pending"]) is not bool:
            raise ValueError("invalid checkpoint phase")
        core.pending = data["pending"]
        for name, keys in (("last_predictions", core.output_channels),
                           ("last_actions", core.action_channels),
                           ("last_observations", core.prediction_channels)):
            values = data[name]
            if set(values) not in (set(), set(keys)) or (core.pending and set(values) != set(keys)):
                raise ValueError("checkpoint pending channels differ")
            setattr(core, name, {key: bounded_float(value) for key, value in values.items()})
        if len(data["previous_state"]) != count:
            raise ValueError("checkpoint previous state length mismatch")
        core.previous_state = [bounded_float(value) for value in data["previous_state"]]
        raw_contribution = data.get("contribution_ema")
        if raw_contribution is not None:
            if len(raw_contribution) != count:
                raise ValueError("checkpoint contribution history length mismatch")
            core.contribution_ema = [max(0.0, finite_float(value)) for value in raw_contribution]
        else:
            core.contribution_ema = [0.0] * count
        core.default_nodes = copy.deepcopy(data.get("default_nodes"))
        if core.default_nodes is not None and (len(core.default_nodes) != count
                or any(type(value) is not bool for value in core.default_nodes)):
            raise ValueError("checkpoint activation sources differ from its nodes")
        if "credit_ref" in data:
            descriptor = data["credit_ref"]
            core.credit_ref = (DEFAULT_CREDIT_STORE.resolve(descriptor)
                               if descriptor is not None else None)
        else:
            core.credit_ref = cls._load_legacy_credit(data, core)
        core.last_error = bounded_float(data["last_error"], 0.0, 2.0)
        core.memory = copy.deepcopy(data.get("memory", {}))
        if "event_archive" in data:
            raise ValueError("a schema-2 core cannot carry a legacy event archive")
        core.events = [checked_event(event) for event in data.get("events", [])]
        if (len(core.events) > core.config.event_capacity
                or any(a["time"] > b["time"] for a, b in zip(core.events, core.events[1:]))):
            raise ValueError("invalid saved event order or capacity")
        segments = data.get("event_segments", EMPTY_SEGMENTS)
        # O(segment): the head and its link to the predecessor are validated the
        # first time this process reads them (§26.2); older segments on use.
        DEFAULT_HISTORY_STORE.check_head(segments)
        core.event_segments = freeze_json(segments)
        last = core.event_segments["last_time"]
        if last is not None and core.events and last > core.events[0]["time"]:
            raise ValueError("archived event order is inconsistent")
        core.program_actions = {key: bounded_float(value)
                                for key, value in data.get("program_actions", {}).items()}
        if set(core.program_actions) - set(core.action_channels):
            raise ValueError("program action addresses an unavailable organ")
        core.evidence = copy.deepcopy(data.get("evidence", core.evidence))
        if (not isinstance(core.evidence, dict)
                or set(core.evidence) != {"models", "weights", "normalizer", "status"}
                or not 0 <= number(core.evidence["normalizer"]) <= 1):
            raise ValueError("invalid saved evidence")
        if core.evidence["models"]:
            evidence = core.evidence
            core.evidence = {"models": []}
            core.set_prior(evidence["models"], evidence["weights"])
            if evidence["status"] not in ("VALID", "MODEL_CLASS_FALSIFIED",
                                           "UNRESOLVED_SUPPORT"):
                raise ValueError("invalid evidence status")
            core.evidence = evidence
        elif core.evidence != {"models": [], "weights": [], "normalizer": "1", "status": "EMPTY"}:
            raise ValueError("empty model class has invalid saved evidence")
        core.growth_state = copy.deepcopy(data.get("growth_state", {}))
        if core.growth_state:
            state = core.growth_state
            # A ledger may hold only the policy before its first disposition.
            attempts = nonnegative_int(state.get("attempts", 0))
            if (nonnegative_int(state.get("accepted", 0)) > attempts
                    or len(state.get("recent", [])) > GROWTH_RECENT):
                raise ValueError("invalid saved growth feedback")
            if set(state.get("categories", {})) - set(GROWTH_CATEGORIES):
                raise ValueError("invalid saved growth category")
            for entry in state.get("recent", []):
                if entry["category"] not in GROWTH_CATEGORIES:
                    raise ValueError("invalid saved growth result")
                for key in ("cost", "before", "after"):
                    if key in entry:
                        finite_float(entry[key])
            policy = state.get("policy")
            if policy is not None:
                if (set(policy) != {"uid", "revision", "h", "w"}
                        or len(policy["h"]) != len(GROWTH_CATEGORIES)
                        or len(policy["w"]) != len(POLICY_FEATURES)
                        or nonnegative_int(policy["uid"]) >= core._next_uid):
                    raise ValueError("invalid saved growth policy")
                nonnegative_int(policy["revision"])
                for value in (*policy["h"], *policy["w"]):
                    finite_float(value)
        core.search_cursor = nonnegative_int(data.get("search_cursor", 0))
        core.rewrite_count = nonnegative_int(data.get("rewrite_count", 0))
        core.learning_program = copy.deepcopy(data.get("learning_program"))
        core.learning_state = copy.deepcopy(data.get("learning_state"))
        core.learning_inputs = copy.deepcopy(data.get("learning_inputs", {}))
        core.learning_refs = copy.deepcopy(data.get("learning_refs"))
        if core.learning_refs is not None:
            if (not isinstance(core.learning_refs, dict)
                    or set(core.learning_refs) - {"parameters", "states"}):
                raise ValueError("invalid saved learning references")
            for content in core.learning_refs.values():
                canonical_bytes(content)
        if core.learning_program is not None:
            if (not isinstance(core.learning_program, list)
                    or len(canonical_bytes(core.learning_program)) > 262144):
                raise ValueError("invalid saved learning algorithm")
            _reject_legacy_inputs(core.learning_program, "learning program")
            if core.learning_state is not None:
                check = execute(core.learning_program, core.learning_inputs,
                                state=core.learning_state, fuel=0,
                                capacity=core.config.memory_capacity,
                                refs=core.learning_refs, context=None)
                if check.status == "MemoryLimit":
                    raise ValueError("saved learning memory exceeds capacity")
        core.parameter_layout = None
        if "parameter_layout" in data:
            layout = data["parameter_layout"]
            if not isinstance(layout, list):
                raise ValueError("invalid saved parameter layout")
            shapes = {
                "prediction_bias": (str, str),
                "input_weights": (str, str, int),
                "gate_weights": (str, str, int),
                "prediction_weights": (str, str, int),
                "observation_effects": (str, str, str),
                "action_effects": (str, str, str),
                "conditional_effects": (str, str, str, int),
                "nodes": (str, int, str),
                # Edge slots are keyed by stable UID, not dense (source, target).
                "edges": (str, int, str),
            }
            live = set(map(tuple, core._parameter_descriptors()))
            seen = set()
            for path in layout:
                if path is None:
                    continue
                if not isinstance(path, list) or not path or not isinstance(path[0], str):
                    raise ValueError("invalid saved parameter path")
                shape = shapes.get(path[0])
                if (shape is None or len(path) != len(shape)
                        or any(type(value) is not kind or (kind is int and value < 0)
                               for value, kind in zip(path, shape))):
                    raise ValueError("invalid saved parameter coordinates")
                coordinate = tuple(path)
                if coordinate not in live or coordinate in seen:
                    raise ValueError("saved parameter path is missing or duplicated")
                seen.add(coordinate)
            if seen != live:
                raise ValueError("saved parameter layout does not cover live parameters")
            core.parameter_layout = copy.deepcopy(layout)
        core._seal(core._state_view())
        return core
