"""Clean seed core: neural substrate + forward step + in-core full-RTRL traces.

Slice 1 (Phase1): Node/Edge/CoreConfig, state_step (forward), the full-RTRL
eligibility-trace recursion with the traces held **inside the core** as plain
nested lists (edge/bias/input/gate families — each cell a float or a wide
(mantissa, exponent) tuple so out-of-f64-range traces never become inf), and
capture_context (deep-copied trace arrays for delayed credit). The learning
update, prediction/selection, tick, growth/rewrite follow in later slices.

Discipline: no scaffolding imports (gate/checkpoint/credit/history/ledger/
future/cow/contract). The RTRL math is byte-for-byte the proven recursion; only
the trace *storage* moved from a content-addressed credit store to plain core
fields (per-protocol cross-epoch zero-init on a structural rewrite).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field, fields
from fractions import Fraction
from typing import Iterable, Mapping

import numpy as np

from seed import choice_evidence, experience, experience_fork, growth_policy, kernel, program_credit, wide, write_trial
from seed import neutral_survival
from seed import contact
from seed.kernel import law
from seed.machine import MachineResult, execute, execute_output, number


# ── finite validators (self-contained; no schema import) ──────────────────────
def _finite(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite float")
    return result


def _bounded(value, lo: float = -1.0, hi: float = 1.0) -> float:
    result = _finite(value)
    if not lo <= result <= hi:
        raise ValueError(f"number outside [{lo}, {hi}]")
    return result


def _nonneg_int(value) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def _clamp_unit(value) -> float:
    """Exact clamp to [-1,1] without overflowing float conversion: a VM output
    may be within bit capacity yet far beyond float range; compare as Fraction."""
    v = number(value)
    if v >= 1:
        return 1.0
    if v <= -1:
        return -1.0
    return float(v)


def _clamp_range(value, lo: float, hi: float) -> float:
    v = number(value)
    if v <= lo:
        return float(lo)
    if v >= hi:
        return float(hi)
    return float(v)


def _canon(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _u64(seed: int, *parts: object) -> int:
    digest = hashlib.blake2b(_canon([seed, *parts]), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _u01(seed: int, *parts: object) -> float:
    return _u64(seed, *parts) / float(1 << 64)


def _available_memory_bytes() -> int:
    """One raw OS measurement of available physical memory (bytes). The real
    machine is the boundary (owner ruling: growth is a black box, no fixed caps);
    this is a plain environment signal, not a controller — no thresholds, tiers,
    or quotas. Returns 0 if the platform measurement is unavailable."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStat(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            stat = _MemStat()
            stat.dwLength = ctypes.sizeof(_MemStat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullAvailPhys)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        pass
    return 0


DEFAULT_PROGRAM = [["input", 0, "activation"], ["tanh", 0, 0],
                   ["emit", "state", 0], ["halt"]]

# ── growth grammar (protocol §6/§8/§9) ────────────────────────────────────────
# One full grammar: structural edits, differentiation programs, self-modified
# learning/rules and experience organization. Consequence shapes proposal credit.
GROWTH_CATEGORIES = (
    "learning", "parameter.prediction_bias", "parameter.input_weights",
    "parameter.gate_weights", "parameter.prediction_weights",
    "parameter.action_effects", "parameter.observation_effects",
    "parameter.conditional_effects", "parameter.nodes", "parameter.edges",
    "connect", "disconnect", "add_node", "delete_node", "memory", "experience",
    "experience_program", "program", "learning_program", "prediction",
    "selection", "proposal", "memory_rule", "joint", "other",
)
READOUT_LAW = "local_cell_returns_v4"
LOCAL_GROWTH_INPUTS = ("activity", "recent_credit", "incoming_sum", "channel_count",
                       "surface_degree", "wire_degree", "lost_edges", "lost_neighbors")
PROPOSAL_SOURCES = frozenset({"fixed_grammar", "proposal_rule"})
MAX_REWRITE_OPERATIONS = 262144
GROWTH_RECENT = 16

# Coupled growth-law calibration (protocol §17.9–17.12 v2.1). These are the
# seed's own growth genes' defaults, not designed structure: consequence gates
# every birth, function-preserving neutral births are free capacity, churn is
# rolled back, hard pressure prunes the lowest lifetime contribution.
GROWTH_BUFFER = 24            # recent real experiences for the self-supervised A/B
GROWTH_INTERVAL = 8           # growth opportunity cadence (≪ learning); retention is consequence-gated
GROWTH_LOGIT_EPS = 0.05       # function-preserving threshold (Net2WiderNet logitΔ≈0.015)
GROWTH_ADV_EPS = 1e-3         # |advantage| below this is neutral
GROWTH_GRACE_STEPS = 64       # neutral (free-capacity) additions get this long to earn lifetime credit
GROWTH_NEUTRAL_CREDIT_FRACTION = 0.5  # reap a neutral node whose lifetime credit < this × node mean
CREDIT_ALIVE_EPS = 1e-4       # a node/edge is "alive" above this lifetime credit
DELAYED_CREDIT_STEPS = 512     # delayed consequence horizon for kept free-capacity pieces


@dataclass(frozen=True)
class RewriteProposal:
    """One structural proposal: a bounded op-list and its source. No certificate,
    no base-digest binding (the certificate layer was scaffolding, removed)."""
    operations: tuple
    source: str = "fixed_grammar"


@dataclass(frozen=True)
class CoreConfig:
    seed: int = 0
    initial_nodes: int = 1
    initial_edges: int = 0
    state_decay: float = 0.85
    learning_rate: float = 0.04
    trace_decay: float = 0.9
    weight_limit: float = 3.0
    # L (learned) birth genes, rewriteable by the learning op — not ceilings.
    credit_clip: float = 1.0
    growth_amplitude_ratio: float = 0.01
    proposal_pool: int = 2
    exploration: float = 0.4
    tick_cost: float = 0.25
    action_cost: float = 0.05
    machine_fuel: int = 64
    memory_capacity: int = 4096
    event_capacity: int = 4096
    # Gated plasticity (metaplasticity); default off reproduces the plain law.
    plasticity_gate: bool = False
    plasticity_min: float = 0.15
    plasticity_c0: float = 0.01
    plasticity_reopen: float = 0.5
    plasticity_ema: float = 0.05
    gated_transition: bool = True
    # Exploration floor in reaping (audit 2026-11-16): a zero-credit piece under
    # pressure gets a deterministic pseudo-random chance to be re-granted its
    # probation window instead of being reaped ("哪怕没用也偶尔试试"), so a
    # slow-maturing precursor whose situation has not arrived yet is not killed
    # by a single absent window.
    growth_reap_explore_floor: float = 0.15

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name in ("initial_nodes", "initial_edges",
                     "machine_fuel", "memory_capacity", "event_capacity"):
            _nonneg_int(getattr(self, name))
        if self.initial_nodes < 1:
            raise ValueError("invalid node capacity")
        if self.initial_edges > self.initial_nodes ** 2:
            raise ValueError("initial edges exceed unique graph capacity")
        for name in ("state_decay", "learning_rate", "trace_decay", "exploration"):
            _bounded(getattr(self, name), 0.0, 1.0)
        if _finite(self.weight_limit) <= 0.0:
            raise ValueError("weight limit must be positive")
        if _finite(self.credit_clip) < 0.0:
            raise ValueError("credit clip must be nonnegative")
        if not 0.0 <= _finite(self.growth_amplitude_ratio) <= 1.0:
            raise ValueError("growth amplitude ratio must be in [0,1]")
        if type(self.proposal_pool) is not int or self.proposal_pool < 1:
            raise ValueError("proposal pool must be a positive integer")
        if not 0.0 <= _finite(self.growth_reap_explore_floor) <= 1.0:
            raise ValueError("reap explore floor must be in [0,1]")
        for name in ("tick_cost", "action_cost"):
            _bounded(getattr(self, name), 0.0, float("inf"))
        if self.tick_cost <= 0.0:
            raise ValueError("every tick must have a positive resource cost")
        if not 1 <= self.machine_fuel <= 10000 or self.event_capacity < 1:
            raise ValueError("invalid compute quantum or event capacity")
        if type(self.plasticity_gate) is not bool or type(self.gated_transition) is not bool:
            raise ValueError("physics flags must be boolean")


@dataclass
class Node:
    node_id: int
    state: float = 0.0
    bias: float = 0.0
    program: list = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROGRAM))
    machine_state: dict | None = None
    machine_inputs: dict = field(default_factory=dict)
    uid: int = -1
    machine_refs: dict | None = None
    emission_bias: float = 0.0
    contact_path: str = ""
    parent_uid: int | None = None
    phase: float = 0.0
    last_wake: int = -1
    nerve_readout: list = field(default_factory=lambda: [0.0, 0.0])
    nerve_forecast: list | None = None
    return_models: dict = field(default_factory=dict)


@dataclass
class Edge:
    source: int
    target: int
    weight: float
    trace: float = 0.0
    uid: int = -1


class SeedCore:
    """The seed's own leg: a self-contained neural substrate + learning laws."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        *,
        prediction_channels: Iterable[str] = ("obs.signal",),
        action_channels: Iterable[str] = ("act.motor",),
    ) -> None:
        self.config = config or CoreConfig()
        self._next_uid = 0
        self.nodes = [
            Node(i, bias=(_u01(self.config.seed, "bias", i) - 0.5) * 0.02, contact_path=path)
            for i, path in enumerate(contact.initial_paths(self.config.initial_nodes))
        ]
        count = len(self.nodes)
        self.edges = [
            Edge(i % count, (i % count + 1 + i // count) % count,
                 (_u01(self.config.seed, "edge", i) - 0.5) * 0.1)
            for i in range(self.config.initial_edges)
        ]
        for node in self.nodes:
            node.uid = self._alloc_uid()
            node.phase = _u01(self.config.seed, "cell.phase", node.uid)
        for edge in self.edges:
            edge.uid = self._alloc_uid()
        self.input_weights: dict[str, list[float]] = {}
        self.gate_weights: dict[str, list[float]] = {}
        self.prediction_weights: dict[str, list[float]] = {}
        self.prediction_bias: dict[str, float] = {}
        self.action_effects: dict[str, dict[str, float]] = {}
        self.action_offsets: dict[str, dict[str, float]] = {}
        self.observation_effects: dict[str, dict[str, float]] = {}
        self.conditional_effects: dict[str, dict[str, list[float]]] = {}
        self.result_channels: tuple[str, ...] = ()
        self.rules: dict[str, list] = {}
        self.prediction_channels: tuple[str, ...] = ()
        self.action_channels: tuple[str, ...] = ()
        self.step_index = 0
        self.neural_clock = 0
        self._state_stepped = False
        self.last_predictions: dict[str, float] = {}
        self.last_logits: dict[str, float] = {}
        self.learning_paths: list | None = None
        self.learning_values: list | None = None
        self.last_parameter_credit: dict = {}
        self.last_actions: dict[str, float] = {}
        self.last_observations: dict[str, float] = {}
        self.previous_state = [0.0 for _ in self.nodes]
        self.contribution_ema = [0.0 for _ in self.nodes]
        # Full-RTRL traces live inside the seed (protocol §3). Plain-band families
        # stay as 2D float64 ndarrays on the hot path; wide (mantissa, exponent)
        # families or externally inspected properties materialize as nested lists.
        self._edge_elig: np.ndarray | list[list] | None = None
        self._bias_elig: np.ndarray | list[list] | None = None
        self._input_elig: dict[str, np.ndarray | list[list]] | None = None
        self._gate_elig: dict[str, np.ndarray | list[list]] | None = None
        self.default_nodes = None
        self.pending = False
        self.last_error = 0.0
        self.last_credit: list[float] | None = None  # Per-node error signal for seat learning
        self.memory: dict = {}
        self.search_cursor = 0
        self.rewrite_count = 0
        self.learning_program: list | None = None
        self.learning_state: dict | None = None
        self.learning_inputs: dict = {}
        self.learning_refs: dict | None = None
        self.program_actions: dict[str, float] = {}
        self._program_probe = None
        self.last_selection: dict = {}
        self.growth_state: dict = {}
        self.result_presence: dict[str, str] = {}
        self.action_returns = {}
        self.bind_channels(prediction_channels, action_channels)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def edge_eligibility(self):
        if isinstance(self._edge_elig, np.ndarray):
            self._edge_elig = self._edge_elig.tolist()
        return self._edge_elig

    @edge_eligibility.setter
    def edge_eligibility(self, value):
        self._edge_elig = value

    @property
    def bias_eligibility(self):
        if isinstance(self._bias_elig, np.ndarray):
            self._bias_elig = self._bias_elig.tolist()
        return self._bias_elig

    @bias_eligibility.setter
    def bias_eligibility(self, value):
        self._bias_elig = value

    @property
    def input_eligibility(self):
        if isinstance(self._input_elig, dict):
            for ch, rows in list(self._input_elig.items()):
                if isinstance(rows, np.ndarray):
                    self._input_elig[ch] = rows.tolist()
        return self._input_elig

    @input_eligibility.setter
    def input_eligibility(self, value):
        self._input_elig = value

    @property
    def gate_eligibility(self):
        if isinstance(self._gate_elig, dict):
            for ch, rows in list(self._gate_elig.items()):
                if isinstance(rows, np.ndarray):
                    self._gate_elig[ch] = rows.tolist()
        return self._gate_elig

    @gate_eligibility.setter
    def gate_eligibility(self, value):
        self._gate_elig = value

    def _alloc_uid(self) -> int:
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

    def bind_channels(self, prediction_channels: Iterable[str],
                      action_channels: Iterable[str]) -> None:
        observations = self._channels(prediction_channels)
        actions = self._channels(action_channels, allow_empty=True)
        if set(observations) & set(self.result_channels):
            raise ValueError("result and observation channels overlap")
        for channel in observations:
            if channel not in self.input_weights:
                self.input_weights[channel] = [
                    (_u01(self.config.seed, "input", channel, i) - 0.5) * 0.4
                    for i in range(self.node_count)]
            if channel not in self.gate_weights:
                # Zero birth: additive drive is the start, the gate is learned.
                self.gate_weights[channel] = [0.0] * self.node_count
        self.prediction_channels = observations
        self.action_channels = actions
        for channel in observations:
            self._ensure_output_channel(channel)
        for channel in self.prediction_weights:
            self._ensure_output_channel(channel)
        self.last_predictions = {}
        self.last_actions = {}
        self.last_observations = {}

    def bind_result_presence(self, presence: Mapping[str, str]) -> None:
        presence = dict(presence)
        if ((set(presence) | set(presence.values())) - set(self.prediction_channels)
                or presence.keys() & presence.values()):
            raise ValueError("result presence requires distinct observation ports")
        if presence != self.result_presence:
            if self.pending:
                raise ValueError("settle the pending action before changing result presence")
            if self.result_presence:
                # A replaced declaration cannot interpret the previous marker's history.
                for key in ("exp_buffer", "val_buffer"):
                    if key in self.growth_state:
                        self.growth_state[key] = []
            self.result_presence = presence
            # The initial declaration can recover old raw transitions from their markers.
            # Choice and write comparisons were built under a different update law.
            self.reset_choice_evidence()
            self._program_probe = None
            self._write_trials = {}
            for entry in self.growth_state.get("probation", ()):
                entry.pop("choice_grace", None)  # retain its deadline and undo
                if entry.get("write_evidence") == "observing":
                    entry["write_evidence"] = "result_presence_changed"

    def _feedback_targets(self, targets, following, *, explicit=False):
        absent = {channel for channel, marker in self.result_presence.items()
                  if (not explicit or marker in following) and following.get(marker) != 1.0}
        return {channel: value for channel, value in targets.items() if channel not in absent} if absent else targets

    @property
    def output_channels(self):
        return self.prediction_channels + self.result_channels

    def add_result_channel(self, channel):
        channel, = self._channels((channel,))
        if channel in self.output_channels:
            return
        if self.pending:
            raise ValueError("cannot add a result while a prediction is pending")
        self._ensure_output_channel(channel)
        self.result_channels += (channel,)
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
            self.action_offsets.setdefault(channel, {}).setdefault(action, 0.0)
            self.conditional_effects[channel].setdefault(action, [0.0] * self.node_count)

    def growth_inputs(self) -> dict:
        """Numeric state shared by rewriteable computations (resource counters
        plus the per-category growth record the policy features read)."""
        state = self.growth_state
        inputs = {
            "growth.attempts": state.get("attempts", 0),
            "growth.accepted": state.get("accepted", 0),
            "growth.rejected": state.get("attempts", 0) - state.get("accepted", 0),
            "resource.memory_entries": len(self.memory),
            "resource.memory_available": (self._choice_memory_available
                                          if hasattr(self, "_choice_memory_available")
                                          else _available_memory_bytes()),
            "self.nodes": self.node_count, "self.edges": self.edge_count,
            "self.step": self.step_index, "self.error": self.last_error,
            "self.rewrites": self.rewrite_count,
            "self.learning_program": int(self.learning_program is not None),
            "growth.last.delta": state.get("last_delta", 0.0),
        }
        for category in GROWTH_CATEGORIES:
            stats = state.get("categories", {}).get(category, {})
            for key in ("attempts", "accepted", "delta", "cost"):
                inputs[f"growth.{category}.{key}"] = stats.get(key, 0)
        for name in ("prediction", "selection", "proposal", "memory"):
            inputs[f"self.rule.{name}"] = int(name in self.rules)
        for i, entry in enumerate(reversed(state.get("recent", []))):
            for key in ("step", "cursor", "accepted", "cost", "before", "after"):
                value = entry.get(key, 0)
                inputs[f"growth.recent.{i}.{key}"] = int(value) if isinstance(value, bool) else value
        return inputs

    def _weight(self, value: float) -> float:
        limit = self.config.weight_limit
        return _bounded(max(-limit, min(limit, _finite(value))), -limit, limit)

    def compute(self, inputs: Mapping[str, object], *, node: int = 0, fuel: int | None = None):
        item = self.nodes[_nonneg_int(node)]
        frame = item.machine_state
        continuing = frame is not None and not frame["halted"]
        bound_inputs = item.machine_inputs if continuing else dict(inputs)
        result = execute(
            item.program, bound_inputs, state=frame if continuing else None,
            memory=frame["memory"] if frame is not None else {},
            fuel=self.config.machine_fuel if fuel is None else fuel,
            capacity=self.config.memory_capacity, context=b"",
        )
        item.machine_state = result.state
        item.machine_refs = None
        item.machine_inputs = bound_inputs
        return result

    def _contact_indices(self, channel):
        return tuple(i for i, cell in enumerate(self.nodes) if contact.touches(cell.contact_path, channel))

    def state_step(self, observations: Mapping[str, float], *, fuel=None, traces=True, adapt=True) -> MachineResult:
        """One unit of organ time. Due cells read the last arrivals and publish together."""
        self.program_actions = {}
        self.previous_state = [node.state for node in self.nodes]
        self.default_nodes = []
        sums = [0.0] * self.node_count
        probe = self._program_probe
        enabled = (adapt and traces and self.config.learning_rate > 0.0
                   and self.config.credit_clip > 0.0)
        if not enabled or (probe is not None and (
                self.step_index - probe["step"] + 1 >= program_credit.WINDOW
                or probe["revision"] != self.rewrite_count
                or len(probe["shadow"]) != self.node_count)):
            probe = self._program_probe = None
        if probe is not None:
            shadow = probe["shadow"]
            shadow_sums = [0.0] * self.node_count
            shadow_next = []
        else:
            shadow = None
        probe_index = None
        if enabled and probe is None:
            fresh = [i for i, item in enumerate(self.nodes) if item.program != DEFAULT_PROGRAM
                     and (item.machine_state is None or item.machine_state["halted"])]
            if fresh:
                probe_index = fresh[self.neural_clock % len(fresh)]
        started = None
        pulses = [0.0] * self.node_count
        incoming_counts = [0] * self.node_count
        outgoing_counts = [0] * self.node_count
        for edge in self.edges:
            sums[edge.target] += edge.weight * self.previous_state[edge.source]
            if self.neural_clock > 0 and self.nodes[edge.source].last_wake == self.neural_clock - 1:
                pulses[edge.target] += edge.weight * self.previous_state[edge.source]
            incoming_counts[edge.target] += 1
            outgoing_counts[edge.source] += 1
            if shadow is not None:
                shadow_sums[edge.target] += edge.weight * shadow[edge.source]
        node_fuel = self.config.machine_fuel if fuel is None else fuel
        local_inputs = [{k: v for k, v in observations.items() if contact.touches(cell.contact_path, k)}
                        for cell in self.nodes]
        program_inputs = [dict(local) for local in local_inputs]
        incoming_wires = [[] for _ in self.nodes]
        for edge in self.edges:
            incoming_wires[edge.target].append(edge.uid)
        # Save the *pre*-arrival context for the first step of a historical comparison.
        if adapt:
            self._arrival_context = [self.neural_clock, [
                [node.uid, node.state, node.phase, node.last_wake, node.nerve_readout[:], node.nerve_forecast,
                 (copy.deepcopy([node.program, node.machine_state, node.machine_inputs])
                  if node.machine_state and (node.machine_state.get("memory") or not node.machine_state["halted"])
                  else None)]
                for node in self.nodes]]
        local_terms = []
        for i, node in enumerate(self.nodes):
            forecast = node.nerve_forecast
            wires = sorted(incoming_wires[i])
            if forecast and forecast[0] <= self.neural_clock and forecast[1] == wires:
                program_inputs[i]["neighbor.prediction"] = forecast[3]
            sensed = local_inputs[i]
            drive = sum(self.input_weights[ch][i] * v for ch, v in sensed.items())
            gate = (sum(self.gate_weights[ch][i] * v for ch, v in sensed.items())
                    if self.config.gated_transition else 0.0)
            local_terms.append((node.phase, node.bias, node.state, sums[i], drive, gate, pulses[i]))
        membrane = kernel.membranes(np.asarray(local_terms), self.config.state_decay)
        self.membrane_workers = len(set(membrane[:, 4]))
        awake = [bool(row[1]) for row in membrane]
        adjacent = contact.neighbors([cell.contact_path for cell in self.nodes])
        primary = MachineResult("Done", {"outputs": {}}, 0)
        failed_uids = []
        for index, node in enumerate(self.nodes):
            node.phase = float(membrane[index, 0])
            if not awake[index]:
                # Identity is differentiable: later readout can credit the state
                # held through this beat, including past input or edge changes.
                self.default_nodes.append(True)
                if shadow is not None:
                    shadow_next.append(shadow[index])
                continue
            node.last_wake = self.neural_clock
            local = program_inputs[index]
            drive, gate = local_terms[index][4:6]
            activation, default_state = map(float, membrane[index, 2:4])
            uses_default = True
            failed = False
            waiting = ("neighbor.prediction" not in local and node.program != DEFAULT_PROGRAM
                       and any(ins[:1] == ["input"] and ins[2] == "neighbor.prediction" for ins in node.program))
            if waiting:
                if node.machine_state and not node.machine_state["halted"]:
                    node.machine_state = {"halted": True, "memory": node.machine_state["memory"]}
                node.machine_inputs = {}
            if waiting or (node.program == DEFAULT_PROGRAM and node.machine_state is None):
                node.state = default_state
            else:
                if not adapt:
                    frame = node.machine_state, node.machine_inputs, node.machine_refs
                continuing = node.machine_state is not None and not node.machine_state["halted"]
                if index == probe_index:
                    probe_memory = node.machine_state["memory"] if node.machine_state else {}
                result = self.compute(
                    {**local, "activation": activation, "neighbor.signal": sums[index],
                     "contact.in": incoming_counts[index], "contact.out": outgoing_counts[index],
                     "contact.near": len(adjacent[index]),
                     "previous": self.previous_state[index], "bias": node.bias},
                    node=index, fuel=node_fuel,
                )
                if index == 0:
                    primary = result
                if result.status in ("Invalid", "MemoryLimit"):
                    # Local autonomy (life, not software): a non-functional local
                    # part falls back to the birth law this step and is marked for
                    # local apoptosis / forced revert. One bad cell never halts the
                    # organism.
                    node.state = default_state
                    failed = True
                else:
                    try:
                        if result.status == "Done" and "state" in result.outputs:
                            emitted_state = _clamp_unit(result.outputs["state"])
                            node.state = (emitted_state if node.program == DEFAULT_PROGRAM else
                                          max(-1.0, min(1.0, emitted_state + node.emission_bias)))
                            uses_default = node.program == DEFAULT_PROGRAM and not continuing
                        else:
                            node.state = default_state
                        if result.status == "Done":
                            for key, value in result.outputs.items():
                                if key.startswith("action."):
                                    channel = key[len("action."):]
                                    if channel in self.action_channels and contact.touches(node.contact_path, channel):
                                        self.program_actions[channel] = _clamp_range(value, -1.0, 1.0)
                    except (ValueError, TypeError, OverflowError):
                        node.state = default_state
                        uses_default = True
                        failed = True
                if failed:
                    if adapt:
                        failed_uids.append(node.uid)
                    else:
                        node.machine_state, node.machine_inputs, node.machine_refs = frame
            if (index == probe_index and not failed and not uses_default
                    and result.status == "Done" and "state" in result.outputs):
                previous = self.previous_state[index]
                unit = _u01(self.config.seed, "program.bias", self.neural_clock, node.uid)
                trial = program_credit.probe_bias(
                    node.program, inputs=node.machine_inputs, refs=node.machine_refs,
                    activation_terms=(self.config.state_decay * previous, sums[index],
                                      drive, gate * previous), memory=probe_memory,
                    state=emitted_state, u=unit,
                    learning_rate=self.config.learning_rate, credit_clip=self.config.credit_clip,
                    weight_limit=self.config.weight_limit, fuel=node_fuel,
                    capacity=self.config.memory_capacity,
                )
                if trial is not None:
                    trial["state"] = max(-1.0, min(1.0, trial["state"] + node.emission_bias))
                if trial is None or trial["state"] == node.state:
                    # A program need not read the membrane bias. Its actual emission
                    # has a neutral-at-birth adjustable level; probe that same port.
                    trial = program_credit.probe_emission(emitted_state, node.emission_bias, unit,
                                self.config.learning_rate, self.config.credit_clip, self.config.weight_limit)
                if trial is not None and trial["state"] != node.state:
                    started = (index, trial)
            if shadow is not None:
                # Only the birth transition is replayed. Other VM emissions are held fixed.
                alternate = (law.voltage(True, law.membrane(node.bias, self.config.state_decay, shadow[index],
                                                            shadow_sums[index], drive, gate), shadow[index])
                             if node.program == DEFAULT_PROGRAM and uses_default else node.state)
                shadow_next.append(alternate)
            self.default_nodes.append(uses_default)
        for uid in failed_uids:
            self._apoptose_failed_program(uid)
        if failed_uids:
            self._program_probe = None
        elif probe is not None:
            probe["shadow"] = shadow_next
            probe["readout"] = None
        elif started is not None:
            index, trial = started
            node = self.nodes[index]
            shadow = [item.state for item in self.nodes]
            shadow[index] = trial["state"]
            self._program_probe = {**trial, "shadow": shadow, "uid": node.uid,
                                   "step": self.step_index + 1, "revision": self.rewrite_count,
                                   "readout": None}
        self._record_growth_contacts(sums, local_inputs, adjacent, awake, adapt)
        if traces:
            self._advance_edge_eligibility(local_inputs, awake)
        self.neural_clock += 1
        self._state_stepped = True
        return primary

    def _apoptose_failed_program(self, uid):
        """Local apoptosis of a non-functional self-modified program: if it is on
        probation, force its consequence revert; otherwise fall back to the birth
        law locally and record the loss. Neighbours and the rest of life continue."""
        for entry in self.growth_state.get("probation", []):
            if (any(tuple(p) == ("program", uid) for p in entry.get("positions", []))
                    or any(uid in u.get("daughter_uids", ()) for u in entry.get("undo", ()))):
                entry["force_revert"] = True
                entry["until_step"] = self.step_index
                return
        idx = next((i for i, n in enumerate(self.nodes) if n.uid == uid), None)
        if idx is None:
            return
        node = self.nodes[idx]
        node.program = copy.deepcopy(DEFAULT_PROGRAM)
        node.machine_state = None
        node.machine_inputs = {}
        node.machine_refs = None
        self._invalidate_delayed_credit([{"kind": "program", "uid": uid}])
        self.growth_state.setdefault("forgotten", []).append(
            {"step": self.step_index, "uid": uid, "reason": "program_invalid_local_apoptosis"})

    def _advance_edge_eligibility(self, local_inputs, awake=None) -> None:
        """Advance error-free full-RTRL state-sensitivity traces once per step.

        E[e][j]=dx_j/dw_e, E_u[c][i][k]=dx_k/du_ci, E_g[c][i][k]=dx_k/dg_ic,
        E_b[i][k]=dx_k/db_i, all obeying one recursion with the complete
        recurrent Jacobian J_kj = (kappa+gate_k)*delta_kj + w_{j->k}:
          E_row[k](t) = phi'_k * (direct_k(t) + sum_j J_kj * E_row[j](t-1)).
        Traces are held in-core; a cell is a float or a wide (mantissa, exponent)
        tuple, so values beyond f64 range are kept without inf (wide range).
        """
        n = self.node_count
        kappa = self.config.state_decay
        previous = self.previous_state
        gate = ([sum(self.gate_weights[channel][k] * value for channel, value in local_inputs[k].items())
                 for k in range(n)]
                if self.config.gated_transition else [0.0] * n)
        states = [node.state for node in self.nodes]
        phi = [law.voltage_slope(states[k]) if self.default_nodes[k] else 0.0
               for k in range(n)]
        awake = [True] * n if awake is None else awake
        carry = [kappa + gate[k] if awake[k] else 1.0 for k in range(n)]
        phi = [p if active else 1.0 for p, active in zip(phi, awake)]
        by_target = [{} for _ in range(n)]
        for edge in self.edges:
            if awake[edge.target]:
                by_target[edge.target][edge.source] = edge.weight
        incoming = [[(j, w) for j, w in sorted(sources.items()) if w != 0.0]
                    for sources in by_target]

        coeff_band = wide.exponent_band(
            carry
            + [w for edges in incoming for _, w in edges])
        phi_min_exp = min((math.frexp(abs(p))[1] for p in phi if p), default=0)

        def propagate_plain(row, direct_index, direct_value):
            new_row = [0.0] * n
            for k in range(n):
                m = carry[k] * row[k]
                for j, w in incoming[k]:
                    m += w * row[j]
                direct = direct_value if k == direct_index else 0.0
                new_row[k] = phi[k] * (direct + m)
            return new_row

        def propagate_wide(cells, direct_index, direct_value):
            direct_wide = wide.from_float(direct_value)
            new_row = []
            for k in range(n):
                m = wide.mul(cells[k], carry[k])
                for j, w in incoming[k]:
                    m = wide.add(m, wide.mul(cells[j], w))
                if k == direct_index:
                    m = wide.add(m, direct_wide)
                new_row.append(wide.mul(m, phi[k]))
            return new_row

        def propagate(row, direct_index, direct_value):
            values = list(row)
            band = wide.band_of([*(wide.cell(v) for v in values), wide.from_float(direct_value)])
            if wide.fast_path_ok(band, coeff_band, phi_min_exp, n):
                floats = [v if isinstance(v, float) else wide.to_float(v) for v in values]
                return propagate_plain(floats, direct_index, direct_value)
            return propagate_wide([wide.cell(v) for v in values], direct_index, direct_value)

        shared_ok = wide.fast_path_ok(None, coeff_band, phi_min_exp, n)
        coef = np.array(carry, dtype=np.float64)
        phi_arr = np.array(phi, dtype=np.float64)
        ptr = np.zeros(n + 1, dtype=np.int64)
        for k, edges in enumerate(incoming):
            ptr[k + 1] = ptr[k] + len(edges)
        src = np.array([j for edges in incoming for j, _ in edges], dtype=np.int64)
        weights = np.array([w for edges in incoming for _, w in edges], dtype=np.float64)

        def advance(stored, count, direct_index, direct_value):
            if count == 0:
                return np.zeros((0, n), dtype=np.float64)
            direct_value = [v if awake[k] else 0.0 for k, v in zip(direct_index, direct_value)]
            di_arr = np.asarray(direct_index, dtype=np.int64)
            dv_arr = np.asarray(direct_value, dtype=np.float64)
            if isinstance(stored, np.ndarray) and stored.shape == (count, n):
                if shared_ok:
                    out, ok = kernel.propagate(stored, coef, ptr, src, weights, phi_arr, di_arr, dv_arr)
                    if ok.all():
                        return out
                    rows = out.tolist()
                    for r in np.flatnonzero(~ok).tolist():
                        rows[r] = propagate(stored[r].tolist(), direct_index[r], direct_value[r])
                    return rows
                return [propagate(row, di, dv)
                        for row, di, dv in zip(stored.tolist(), direct_index, direct_value)]
            if stored is not None and len(stored) == count \
                    and all(len(row) == n for row in stored):
                all_plain = all(isinstance(v, float) for row in stored for v in row)
                if shared_ok and all_plain:
                    matrix = np.asarray(stored, dtype=np.float64)
                    out, ok = kernel.propagate(matrix, coef, ptr, src, weights, phi_arr, di_arr, dv_arr)
                    if ok.all():
                        return out
                    rows = out.tolist()
                    for r in np.flatnonzero(~ok).tolist():
                        rows[r] = propagate(matrix[r].tolist(), direct_index[r], direct_value[r])
                    return rows
                return [propagate(row, di, dv)
                        for row, di, dv in zip(stored, direct_index, direct_value)]
            if shared_ok:
                zeros_arr = np.zeros((count, n), dtype=np.float64)
                out, ok = kernel.propagate(zeros_arr, coef, ptr, src, weights, phi_arr, di_arr, dv_arr)
                if ok.all():
                    return out
                rows = out.tolist()
                for r in np.flatnonzero(~ok).tolist():
                    rows[r] = propagate([0.0] * n, direct_index[r], direct_value[r])
                return rows
            zeros = [[0.0] * n for _ in range(count)]
            return [propagate(row, di, dv)
                    for row, di, dv in zip(zeros, direct_index, direct_value)]

        input_channels = tuple(sorted(self.input_weights))
        gate_channels = tuple(sorted(self.gate_weights))
        nodes = list(range(n))
        self._edge_elig = advance(
            self._edge_elig, len(self.edges),
            [edge.target for edge in self.edges],
            [previous[edge.source] for edge in self.edges])
        self._bias_elig = advance(
            self._bias_elig, n, nodes, [1.0] * n)
        old_input = self._input_elig if isinstance(self._input_elig, dict) else {}
        self._input_elig = {
            channel: advance(old_input.get(channel), n,
                             nodes, [local.get(channel, 0.0) for local in local_inputs])
            for channel in input_channels}
        old_gate = self._gate_elig if isinstance(self._gate_elig, dict) else {}
        self._gate_elig = {
            channel: advance(old_gate.get(channel), n,
                             nodes,
                             [local_inputs[index].get(channel, 0.0) * previous[index]
                              for index in range(n)])
            for channel in gate_channels}

    def capture_context(self):
        """Actual pre-action features + deep-copied trace arrays for delayed credit."""
        return {
            "step": self.step_index,
            "local_readout": copy.deepcopy(self._action_readout()),
            "program_readout": copy.deepcopy(self._program_readout()),
            "observations": dict(self.last_observations),
            "states": [n.state for n in self.nodes],
            "previous": list(self.previous_state),
            "actions": dict(self.last_actions),
            "predictions": dict(self.last_predictions),
            "logits": dict(self.last_logits),
            "edge_eligibility": _elig_to_list(self._edge_elig),
            "bias_eligibility": _elig_to_list(self._bias_elig),
            "input_eligibility": (None if self._input_elig is None
                                  else {c: _elig_to_list(r) for c, r in self._input_elig.items()}),
            "gate_eligibility": (None if self._gate_elig is None
                                 else {c: _elig_to_list(r) for c, r in self._gate_elig.items()}),
            "default_nodes": (list(self.default_nodes) if self.default_nodes is not None
                              else [node.program == DEFAULT_PROGRAM for node in self.nodes]),
        }

    def _live_context(self):
        """Zero-copy read view for immediate in-step settlement (learn)."""
        return {
            "step": self.step_index,
            "local_readout": self._action_readout(),
            "program_readout": self._program_readout(),
            "observations": self.last_observations,
            "states": [n.state for n in self.nodes],
            "previous": self.previous_state,
            "actions": self.last_actions,
            "predictions": self.last_predictions,
            "logits": self.last_logits,
            "edge_eligibility": self._edge_elig,
            "bias_eligibility": self._bias_elig,
            "input_eligibility": self._input_elig,
            "gate_eligibility": self._gate_elig,
            "default_nodes": (self.default_nodes if self.default_nodes is not None
                              else [node.program == DEFAULT_PROGRAM for node in self.nodes]),
        }

    def _program_readout(self):
        probe = self._program_probe
        return probe["readout"] if probe is not None else None

    def _action_readout(self):
        receipt = getattr(self, "_local_readout", None)
        return receipt if receipt is not None and receipt["step"] == self.step_index else None

    def _observations(self, values: Mapping[str, float]) -> dict[str, float]:
        if set(values) != set(self.prediction_channels):
            raise ValueError("observation channels differ from the bound capability")
        return {channel: _bounded(values[channel]) for channel in self.prediction_channels}

    def validate_goals(self, goals: Mapping[str, float]) -> dict[str, float]:
        if set(goals) - set(self.output_channels):
            raise ValueError("goal refers to an unavailable observation channel")
        return {channel: _bounded(goals[channel]) for channel in sorted(goals)}

    def _action_samples(self, limits, action_values=None, *, namespace=()):
        samples = {"sample.unit": _u01(self.config.seed, "explore.choice", self.step_index, *namespace)}
        for channel, (lo, hi) in limits.items():
            samples[f"draw.{channel}"] = _u01(self.config.seed, "cell.explore", self.step_index, channel, *namespace)
            key = ("explore.action", self.step_index, channel, *namespace)
            support = choice_evidence.sampling_support(channel, action_values)
            if support:
                # Equal integer buckets keep the actual draw at 1 / len(support).
                width = (1 << 64) // len(support)
                draw = _u64(self.config.seed, *key)
                retry = 0
                while draw >= width * len(support):
                    retry += 1
                    draw = _u64(self.config.seed, *key, retry)
                value = support[draw // width]
            else:
                value = lo + (hi - lo) * _u01(self.config.seed, *key)
            samples[f"sample.{channel}"] = _bounded(value, lo, hi)
        return samples

    def _prediction_contacts(self):
        return {channel: self._contact_indices(channel)
                for channel in (*self.output_channels, *self.action_channels)}

    def _port_gain(self, base, failed_rules=None, channel=None):
        invalid = object()
        outputs = self._run_port_rule("prediction", self.rules.get("prediction"),
                                      {"prediction.local": math.tanh(base)}, invalid=invalid)
        if outputs is invalid:
            if failed_rules is not None:
                failed_rules.add(channel)
            outputs = None
        outputs = outputs or {}
        return 1.0 + 0.5 * _clamp_unit(outputs.get("prediction.gain", outputs.get(channel, 0.0)))

    def _prediction_evaluator(self, context=None, *, goal_channels=None, contacts=None,
                              action_slopes=None, failed_rules=None):
        """Sum contact-local terms; only candidate movement varies within a grid."""
        states = [n.state for n in self.nodes] if context is None else context["states"]
        receipt = context.get("local_readout") if context is not None else None
        if contacts is None:
            contacts = receipt["contacts"] if receipt is not None else self._prediction_contacts()
        motors = {a: contacts[a] for a in self.action_channels if contacts[a]}
        terms = {}
        for channel in (self.output_channels if goal_channels is None else goal_channels):
            readers = contacts[channel]
            if not readers:
                terms[channel] = None
                continue
            local_motors = {a: tuple(i for i in indices if i in readers) for a, indices in motors.items()}
            weights = self.prediction_weights[channel]
            base = sum(weights[i] * states[i] for i in readers)
            conditional = self.conditional_effects[channel]
            # The independent intercept starts at zero, preserving the old
            # conditional term while letting the total response change sign.
            offsets = self.action_offsets[channel]
            effects = {a: offsets[a] + sum(conditional[a][i] * (1.0 + states[i]) for i in indices)
                       for a, indices in local_motors.items() if indices}
            # The rule can calibrate its own port, but cannot invent a separate prediction.
            gain = self._port_gain(base, failed_rules, channel)
            terms[channel] = (readers, base, effects, gain)
            if action_slopes is not None:
                action_slopes[channel] = {a: gain * effect for a, effect in effects.items()}

        def predict(actions, *, readout=None):
            logits = {}
            for channel, term in terms.items():
                if term is None:
                    logits[channel] = 0.0
                    continue
                readers, base, effects, gain = term
                logits[channel] = gain * (base + sum(effects[a] * value
                                                     for a, value in actions.items() if a in effects))
                if readout is not None:
                    weights = self.prediction_weights[channel]
                    slopes = {i: weights[i] for i in readers}
                    used_motors = {a: motors[a] for a in actions if a in effects}
                    for a, indices in used_motors.items():
                        vector = self.conditional_effects[channel][a]
                        for i in indices:
                            slopes[i] = slopes.get(i, 0.0) + actions[a] * vector[i]
                    readout[channel] = (gain, readers, used_motors, tuple(slopes.items()))
            return {key: math.tanh(value) for key, value in logits.items()}, logits

        return predict

    def _predict_with_p9(self, actions, probe, contacts, readout):
        """Change only the shadow state; both arms use the executed action and ports."""
        failed_rules = set()
        live = self._prediction_evaluator(contacts=contacts, failed_rules=failed_rules)(actions, readout=readout)
        _, alternate = self._prediction_evaluator({"states": probe["shadow"]}, contacts=contacts,
                                                 failed_rules=failed_rules)(actions)
        # A fallback prediction still serves the live step, but cannot be compared
        # as a successful execution of the prediction rule in both arms.
        comparable = {channel: logit for channel, logit in live[1].items() if channel not in failed_rules}
        receipt = program_credit.bind_readout(
            {key: probe[key] for key in ("before", "after", "u")}, comparable, alternate)
        probe["readout"] = (None if receipt is None else
                            {**receipt, "start": probe["step"], "step": self.step_index + 1})
        return live

    def _predict(self, actions: Mapping[str, float], context=None) -> dict[str, float]:
        return self._prediction_evaluator(context)(actions)[0]

    @staticmethod
    def _valid_rows(rows, count, width):
        if rows is None:
            return None
        if isinstance(rows, np.ndarray):
            return rows if rows.ndim == 2 and rows.shape == (count, width) else None
        try:
            if len(rows) != count or any(len(row) != width for row in rows):
                return None
        except TypeError:
            return None
        return rows

    def _traces_for_learning(self, context):
        """Select the context's captured in-core trace arrays, all-or-nothing per
        family; a shape mismatch falls back to zeros (the declared init)."""
        n = self.node_count
        m_edges = len(self.edges)
        zeros_n = np.zeros((n, n), dtype=np.float64)
        bias = self._valid_rows(context.get("bias_eligibility"), n, n)
        if bias is None:
            bias = zeros_n
        edge = self._valid_rows(context.get("edge_eligibility"), m_edges, n)
        if edge is None:
            edge = np.zeros((m_edges, n), dtype=np.float64)
        ctx_input = context.get("input_eligibility") or {}
        ctx_gate = context.get("gate_eligibility") or {}
        input_ok = (set(ctx_input) == set(self.input_weights)
                    and all(self._valid_rows(ctx_input[c], n, n) is not None
                            for c in self.input_weights))
        gate_ok = (set(ctx_gate) == set(self.gate_weights)
                   and all(self._valid_rows(ctx_gate[c], n, n) is not None
                           for c in self.gate_weights))
        input_rows = {c: (ctx_input[c] if input_ok else zeros_n) for c in self.input_weights}
        gate_rows = {c: (ctx_gate[c] if gate_ok else zeros_n) for c in self.gate_weights}

        def finite(rows):
            if isinstance(rows, np.ndarray):
                return rows
            out = []
            for row in rows:
                coerced = []
                for cell in row:
                    if isinstance(cell, tuple):
                        m, e = cell
                        coerced.append(0.0 if m == 0.0
                                       else math.ldexp(m, max(-1000, min(500, e))))
                    else:
                        coerced.append(cell)
                out.append(coerced)
            return out

        return (finite(bias),
                {c: finite(r) for c, r in input_rows.items()},
                {c: finite(r) for c, r in gate_rows.items()},
                finite(edge))

    def learn(self, next_observations: Mapping[str, float], *, update: bool = True) -> float:
        if not update:
            if not self.pending:
                raise ValueError("no unsettled prediction to learn from")
            following = self._observations(next_observations)
            targets = self._feedback_targets(following, following)
            predictions = self.last_predictions
            self.last_error = sum(abs(value - predictions[ch]) for ch, value in targets.items()) / max(1, len(targets))
            self.pending = False
            return self.last_error
        return self.learn_action(next_observations, self._live_context(), update=True)

    def learn_action(self, next_observations, context, *, update: bool = True) -> float:
        """Settle the pending prediction from its action-time context (delayed credit)."""
        if not self.pending:
            raise ValueError("no unsettled prediction to learn from")
        if context.get("step") != self.step_index or context.get("actions") != self.last_actions:
            raise ValueError("feedback does not match the pending action")
        following = self._observations(next_observations)
        targets = self._feedback_targets(following, following)
        self.last_error = self._learn_values(targets, context, update=update, following=following)
        if update:
            write_trial.observe(self, context, following)
        self.pending = False
        return self.last_error

    def learn_result(self, context, targets):
        if self.pending:
            raise ValueError("settle the actual sensory result before delayed feedback")
        if set(targets) - set(self.output_channels) or not targets:
            raise ValueError("feedback addresses an unavailable result channel")
        targets = {key: _bounded(value) for key, value in targets.items()}
        return self._learn_values(targets, context, update=True)

    def _learn_values(self, targets, context, *, update, following=None):
        states, actions = context["states"], context["actions"]
        predictions = context["predictions"]
        errors = {channel: law.error(value, predictions[channel]) for channel, value in targets.items()}
        loss = sum(abs(value) for value in errors.values()) / max(1, len(errors))
        if not update:
            return loss
        receipt = context.get("local_readout")
        if (receipt is None or receipt["step"] != context["step"]
                or tuple(receipt["nodes"]) != tuple(n.uid for n in self.nodes)
                or tuple(receipt["edges"]) != tuple(e.uid for e in self.edges)
                or len(states) != self.node_count):
            raise ValueError("feedback requires the action's local readout and trace layout")
        heads = receipt["heads"]
        deltas = {channel: error for channel, error in errors.items() if channel in heads}
        credit = [0.0] * self.node_count
        carried = credit
        paths = self._parameter_descriptors()
        bindings = self._parameter_bindings()
        before = [container[key] for container, key in bindings]
        offset_credit = {}
        if deltas:
            # Treat an opaque VM's gain as fixed for this local partial derivative.
            rate = self.config.learning_rate
            w_hi = self.config.weight_limit
            for channel, delta in deltas.items():
                gain, readers, motors, slopes = heads[channel]
                norm = (1.0 + sum(states[i] ** 2 for i in readers)
                        + sum(actions[a] ** 2 * (1.0 + sum((1.0 + states[i]) ** 2 for i in indices))
                              for a, indices in motors.items()))
                # Only the current port's actual consequence reaches this program.
                # Legacy learning refs, suspended frames and set.N writes are not used.
                outputs = self._run_port_rule("learning", self.learning_program, {
                    "learning.error": delta, "learning.prediction": predictions[channel],
                    "learning.rate": rate,
                }) or {}
                boost = 1.0 + max(0.0, _clamp_unit(outputs.get("learning.gain", 0.0)))
                scaled = law.credit(delta, gain, boost, norm)
                for i, sensitivity in slopes:
                    credit[i] += scaled * sensitivity
                rd = rate * scaled
                weights = self.prediction_weights[channel]
                for i in readers:
                    weights[i] = law.adjust(weights[i], rd, states[i], w_hi)
                offsets = self.action_offsets[channel]
                for a, indices in motors.items():
                    rda = rd * actions[a]
                    before_offset = offsets[a]
                    offsets[a] = law.adjust(offsets[a], rd, actions[a], w_hi)
                    offset_credit["action_offsets", channel, a] = offsets[a] - before_offset
                    vector = self.conditional_effects[channel][a]
                    for i in indices:
                        vector[i] = law.adjust(vector[i], rda, 1.0 + states[i], w_hi)
            clip = self.config.credit_clip
            credit = [max(-clip, min(clip, value)) for value in credit]
            n = self.node_count
            if self.config.plasticity_gate:
                pressure = (sum(abs(d) for d in deltas.values()) / len(deltas)) / 2.0
                c0 = self.config.plasticity_c0
                pmin = self.config.plasticity_min
                gamma = self.config.plasticity_reopen
                gate = [law.plasticity(pmin, c0, history, gamma, pressure) for history in self.contribution_ema]
                alpha = self.config.plasticity_ema
                self.contribution_ema = [
                    law.mean_update(self.contribution_ema[i], credit[i] ** 2, alpha)
                    for i in range(n)]
            else:
                gate = [1.0] * n
            bias_rows, input_rows, gate_rows, edge_rows = self._traces_for_learning(context)
            default_nodes = context["default_nodes"]
            trace_credit = [c if default else 0.0 for c, default in zip(credit, default_nodes)]
            credit_arr = np.asarray(trace_credit, dtype=np.float64)
            bias_grads = (kernel.dot_rows(bias_rows, credit_arr)
                          if isinstance(bias_rows, np.ndarray)
                          else [sum(trace_credit[k] * row[k] for k in range(n)) for row in bias_rows])
            # The existing trace includes an upstream cell even without a readout port.
            carried = [min(clip, abs(float(g))) for g in bias_grads]
            for index, node in enumerate(self.nodes):
                node.bias = law.adjust(node.bias, gate[index] * rate, float(bias_grads[index]), w_hi)
            use_gate = self.config.gated_transition
            for channel in self.prediction_channels:
                weights = self.input_weights[channel]
                rows = input_rows.get(channel)
                if rows is not None:
                    in_grads = (kernel.dot_rows(rows, credit_arr)
                                if isinstance(rows, np.ndarray)
                                else [sum(trace_credit[k] * rows[i][k] for k in range(n)) for i in range(n)])
                    for index in range(n):
                        weights[index] = law.adjust(weights[index], gate[index] * rate, float(in_grads[index]), w_hi)
                if use_gate:
                    gates = self.gate_weights[channel]
                    rows = gate_rows.get(channel)
                    if rows is not None:
                        g_grads = (kernel.dot_rows(rows, credit_arr)
                                   if isinstance(rows, np.ndarray)
                                   else [sum(trace_credit[k] * rows[i][k] for k in range(n)) for i in range(n)])
                        for index in range(n):
                            gates[index] = law.adjust(gates[index], gate[index] * rate, float(g_grads[index]), w_hi)
            edge_grads = (kernel.dot_rows(edge_rows, credit_arr)
                          if isinstance(edge_rows, np.ndarray)
                          else [sum(trace_credit[i] * row[i] for i in range(n)) for row in edge_rows])
            for e_index, edge in enumerate(self.edges):
                edge.trace = 0.0
                edge.weight = law.adjust(edge.weight, gate[edge.target] * rate, float(edge_grads[e_index]), w_hi)
        self.last_credit = credit
        self.last_parameter_credit = {
            tuple(path): container[key] - value
            for path, (container, key), value in zip(paths, bindings, before)
        } | offset_credit
        self._settle_program_probe(context, targets)
        self._record_experience(context, targets, credit, errors, carried, following=following)
        self.observe_experience(context, targets)
        return loss

    def _settle_program_probe(self, context, targets):
        probe, readout = self._program_probe, context.get("program_readout")
        if (probe is None or readout is None or readout["step"] != context.get("step")
                or readout["start"] != probe["step"]
                or not probe["step"] <= readout["step"] <= self.step_index
                or self.step_index - probe["step"] >= program_credit.WINDOW
                or probe["revision"] != self.rewrite_count
                or self.config.learning_rate <= 0.0 or self.config.credit_clip <= 0.0):
            return
        score = program_credit.signed_credit(readout, targets)
        if not score:
            return
        self._program_probe = None
        for node in self.nodes:
            if node.uid == probe["uid"] and node.program != DEFAULT_PROGRAM:
                port = probe.get("port", "bias")
                if port == "emission_bias":
                    node.emission_bias = program_credit.settle_bias(readout, targets, bias=node.emission_bias)
                else:
                    node.bias = program_credit.settle_bias(readout, targets, bias=node.bias)
                break

    def _socket_rate(self, axis, options, contacts=None):
        support = choice_evidence.sampling_support(axis, options)
        indices = self._contact_indices(axis) if contacts is None and axis else (contacts or {}).get(axis, ())
        if not indices or not support:
            return self.config.exploration
        models = self.nodes[indices[0]].return_models.get(axis, {})
        # A port earns experience only after every possible code has had a real return.
        counts = [min((arms.get(str(float(code)), [0, 0, 0]) + [0])[2] for code in support)
                  for name, arms in models.items() if name in self.action_returns.get(axis, {})]
        return law.explore_rate(self.config.exploration, min(counts, default=0))

    def _choose_actions(self, goals, limits, action_values=None, *, samples=None, contacts=None):
        """A port transmits its touching cell's emission, exploration or local response."""
        samples = self._action_samples(limits, action_values) if samples is None else samples
        contacts = self._prediction_contacts() if contacts is None else contacts
        actions, origins = {}, {}
        for ch, bounds in limits.items():
            neutral = _clamp_range(0.0, *bounds)
            actions[ch], origins[ch] = neutral, "birth_neutral"
            if not contacts[ch]:
                continue
            # Surface intervals are disjoint. The receiver owns this socket.
            i = contacts[ch][0]
            node = self.nodes[i]
            if node.last_wake != self.neural_clock - 1:
                continue
            if samples.get(f"draw.{ch}", samples["sample.unit"]) < self._socket_rate(ch, action_values, contacts):
                actions[ch], origins[ch] = samples[f"sample.{ch}"], "birth_sample"
            elif ch in self.program_actions:
                actions[ch] = self._legal_action(ch, self.program_actions[ch], limits, action_values)
                origins[ch] = "program"
            else:
                # A contacted output carries the cell voltage on its native scale.
                # A mutable local selection rule may transform that voltage.
                local_goals = [g for g in goals if i in contacts[g] and
                               (not self.action_returns or g in self.action_returns.get(ch, {}))]
                outputs = self._run_port_rule("selection", self.rules.get("selection"), {
                    "state": node.state, "neighbor.signal": node.machine_inputs.get("neighbor.signal", 0.0),
                    **{f"goal.{g}": goals[g] for g in local_goals}}) or {}
                if f"explore.{ch}" in outputs:
                    actions[ch] = self._legal_action(ch, outputs[f"explore.{ch}"], limits, action_values)
                    origins[ch] = "selection_rule"
                    continue
                actions[ch] = self._legal_action(ch, node.state, limits, action_values)
                origins[ch] = "cell_state"
                # A gated joint output needs observations with the gate open.
                local_goals = [g for g in local_goals if not self.action_returns.get(ch, {}).get(g)]
                if not local_goals:
                    continue
                # Compare one socket's own action against its own sensed consequences.
                lo, hi = bounds
                candidates = (action_values or {}).get(ch) or [lo + (hi-lo)*k/16 for k in range(17)]
                options = np.asarray((actions[ch], neutral, *candidates))
                base = np.array([self.prediction_weights[g][i] * node.state for g in local_goals])
                slopes = np.array([law.effect(self.action_offsets[g][ch], self.conditional_effects[g][ch][i],
                                              node.state) for g in local_goals])
                gains = np.array([self._port_gain(float(b), channel=g) for g, b in zip(local_goals, base)])
                actions[ch] = float(law.choice(options, np.array([goals[g] for g in local_goals]), base, slopes, gains))
                origins[ch] = "local_goal"
        changes = {}
        for ch, routes in self.action_returns.items():
            if ch not in actions or origins[ch] in ("birth_sample", "birth_neutral"):
                continue
            cell = self.nodes[contacts[ch][0]]
            original = actions[ch]
            active = {g: goals[g] for g in routes if g in goals}
            options = choice_evidence.sampling_support(ch, action_values)
            best = self._return_choice(cell, ch, original, options, active)
            if best != original:
                changes[ch] = [cell.uid, original, best, origins[ch]]
                actions[ch], origins[ch] = best, "local_return"
        self.last_selection = {"birth_rate": self.config.exploration, "channel_origins": origins,
                               "return_changes": changes}
        return actions

    def _return_features(self, cell):
        sensed = {"port." + key: v for key, v in self.last_observations.items()
                  if contact.touches(cell.contact_path, key)}
        sensed["nerve"] = math.tanh(sum(e.weight * self.previous_state[e.source] for e in self.edges
                                        if e.target == cell.node_id))
        return sensed

    @staticmethod
    def _return_drive(arm, x, sensed):
        weights = arm[3] if len(arm) > 3 else {}
        return arm[0] + arm[1] * x + sum(weights.get(k, 0.) * v for k, v in sensed.items())

    def _return_choice(self, cell, axis, original, options, goals):
        # Compare independently tried codes on the same active results. A tie
        # retains the cell's emission. No estimate is supplied for an unseen arm.
        models = cell.return_models.get(axis, {})
        if not goals or original not in options or not goals.keys() <= models.keys():
            return original
        sensed = self._return_features(cell)
        scores = {}
        for action in options:
            key = str(float(action))
            if all(key in models[g] for g in goals):
                scores[action] = sum(abs(desired - max(-1., min(1., self._return_drive(models[g][key], cell.state, sensed))))
                                     for g, desired in goals.items())
        if original not in scores:
            return original
        return min((original, *scores), key=scores.__getitem__)

    @staticmethod
    def _legal_action(channel, value, limits, action_values):
        lo, hi = limits[channel]
        if value == 0.0 and lo <= 0.0 <= hi:
            return 0.0
        values = (action_values or {}).get(channel)
        return min(values, key=lambda x: abs(x - value)) if values else _clamp_range(value, lo, hi)

    def tick(self, observations: Mapping[str, float], *, result_channels=(),
             targets=None, action_limits=None, forced_actions=None, action_values=None,
             traces=True, adapt=True, choice_enabled=False, choice_axis=None,
             choice_result=None):
        """Advance state; named targets are desired values, not feedback.

        With targets and result_channels, compare predictions on those channels.
        Forced actions bypass the objective. adapt=False skips growth settlement
        and makes invalid node programs fall back without structural changes.
        """
        if self.pending:
            raise ValueError("settle the previous tick with learn before advancing")
        goals = {}
        if forced_actions is None and targets:
            channels = self._channels(result_channels, allow_empty=True)
            if set(channels) - targets.keys():
                raise ValueError("each goal channel needs a desired value")
            goals = self.validate_goals({ch: targets[ch] for ch in channels})
        if adapt:
            if self.growth_state.pop("pulse_boundary_pending", False):
                self._edge_elig = self._bias_elig = self._input_elig = self._gate_elig = None
                self.start_world_evidence(reason="local_pulse_law_changed")
            if self.growth_state.pop("action_readout_boundary_pending", False):
                self.start_world_evidence(reason="action_readout_changed")
            self._choice_enabled = choice_enabled
            self._settle_probation()
        observations = self._observations(observations)
        limits = dict(action_limits) if action_limits is not None else {
            channel: (-1.0, 1.0) for channel in self.action_channels}
        if set(limits) != set(self.action_channels):
            raise ValueError("action capability mismatch")
        for lo, hi in limits.values():
            if _bounded(lo) > _bounded(hi):
                raise ValueError("reversed action bounds")
        samples = self._action_samples(limits, action_values)
        choice = None
        self._choice_pending = None
        if adapt and choice_enabled and forced_actions is None:
            if not hasattr(self, "_choice_probe"):
                self._choice_probe = choice_evidence.ChoiceProbe(GROWTH_BUFFER)
            choice = self._choice_probe
            rate = self._socket_rate(choice_axis, action_values)
            sampled = 0 < rate < 1 and samples.get(f'draw.{choice_axis}', 1.0) < rate
            self._choice_pending = choice.before_tick(
                self, choice_axis, observations, limits, action_values, goals,
                sampled, result=choice_result)
            self._choice_pending = write_trial.before_choice(
                self, choice_axis, observations, limits, action_values, goals, sampled,
                self._choice_pending, result=choice_result)
        if not self._state_stepped:
            self.state_step(observations, traces=traces, adapt=adapt)
        self._state_stepped = False
        self.last_observations = observations
        contacts = self._prediction_contacts()
        if forced_actions is not None:
            if set(forced_actions) != set(limits):
                raise ValueError("forced action channels differ from the capability")
            actions = {key: _bounded(value, *limits[key])
                       for key, value in forced_actions.items()}
            self.last_selection = {"channel_origins": {key: "forced" for key in actions}}
        else:
            actions = self._choose_actions(goals, limits, action_values, samples=samples, contacts=contacts)
        if choice is not None:
            choice.after_tick(choice_axis, observations, actions)
        self.last_actions = actions
        self._return_goals = goals if adapt and traces and forced_actions is None else {}
        self._return_draws = {}
        if self._return_goals:
            for axis in self.action_returns:
                support = choice_evidence.sampling_support(axis, action_values)
                if (support and contacts[axis] and
                        self.last_selection["channel_origins"].get(axis) == "birth_sample" and
                        samples[f"draw.{axis}"] < self._socket_rate(axis, action_values, contacts) and
                        actions[axis] == samples[f"sample.{axis}"]):
                    self._return_draws[axis] = len(support)
        if not adapt or not traces:
            self._program_probe = None
        probe = self._program_probe
        heads = {}
        readout = heads if traces else None
        self.last_predictions, self.last_logits = (
            self._prediction_evaluator(contacts=contacts)(actions, readout=readout) if probe is None else
            self._predict_with_p9(actions, probe, contacts, readout))
        self._local_readout = ({"step": self.step_index + 1, "contacts": contacts, "heads": heads,
                                "nodes": tuple(n.uid for n in self.nodes),
                                "edges": tuple(e.uid for e in self.edges)} if traces else None)
        self.pending = True
        self.step_index += 1
        return dict(self.last_predictions), dict(actions)

    def observe_choice_feedback(self, actions, next_observations):
        """Close an optional pre-action record using this heartbeat's feedback."""
        if self.pending and actions == self.last_actions:
            goals = getattr(self, "_return_goals", {})
            self._return_goals = {}
            if goals and self.action_returns and self.config.learning_rate > 0:
                present = self._feedback_targets(next_observations, next_observations)
                self._learn_action_returns(actions, goals, present)
        prepared = getattr(self, "_choice_pending", None)
        self._choice_pending = None
        if (prepared is None or not self.pending or prepared["step"] + 1 != self.step_index
                or actions != self.last_actions):
            return
        targets = self._feedback_targets(next_observations, next_observations)
        row = choice_evidence.settled_row(prepared, self.last_selection, actions, targets)
        if row is not None:
            log = self.growth_state.setdefault("choice_log", [])
            log.append({**row, "readout_law": READOUT_LAW})
            oldest = self.step_index - max(GROWTH_GRACE_STEPS, DELAYED_CREDIT_STEPS)
            while log and log[0]["step"] < oldest:
                del log[0]

    def _learn_action_returns(self, actions, goals, present):
        # Conditional on this socket's independent uniform draw and an open
        # physical path, the other sockets still act under their own policies.
        # Thus each arm estimates a joint outcome averaged over those policies.
        rows = self.last_selection.setdefault("return_samples", [])
        for axis, denominator in self._return_draws.items():
            cell = self.nodes[self._local_readout["contacts"][axis][0]]
            sensed = self._return_features(cell)
            norm = 1 + cell.state**2 + sum(v*v for v in sensed.values())
            key = str(float(actions[axis]))
            for result, enable in self.action_returns[axis].items():
                if result not in goals or result not in present or (enable and actions[enable] <= 0):
                    continue
                arms = cell.return_models.setdefault(axis, {}).setdefault(result, {})
                y = present[result]
                arm = arms.get(key, (y, 0.0))
                bias, slope = arm[:2]
                step = law.return_correction(y, self._return_drive(arm, cell.state, sensed), norm, self.config.learning_rate)
                weights = dict(arm[3]) if len(arm) > 3 else {}
                for k,v in sensed.items():
                    weights[k] = law.adjust(weights.get(k, 0.), step, v, self.config.weight_limit)
                arms[key] = [law.adjust(bias, step, 1, self.config.weight_limit),
                             law.adjust(slope, step, cell.state, self.config.weight_limit),
                             1 + (arm[2] if len(arm) > 2 else 0), weights]
                rows.append([cell.uid, axis, actions[axis], result, y, denominator])

    def reset_choice_evidence(self):
        self.growth_state.pop("choice_log", None)
        self._choice_pending = None
        self._choice_probe = choice_evidence.ChoiceProbe(GROWTH_BUFFER)

    def _choice_snapshot(self):
        clone = self._clone_for_eval()
        clone._choice_memory_available = (self._choice_memory_available
                                          if hasattr(self, "_choice_memory_available")
                                          else _available_memory_bytes())
        for key in ("attempts", "accepted", "last_delta", "categories", "recent"):
            if key in self.growth_state:
                clone.growth_state[key] = copy.deepcopy(self.growth_state[key])
        return clone

    def _choice_free_action(self, observations, limits, values, goals):
        # Separate random namespace: node programs can otherwise read the
        # logged action's sample at the decision they are meant to predict.
        samples = self._action_samples(limits, values, namespace=("choice.shadow",))
        rate = self.config.exploration
        samples["sample.unit"] = rate + (1 - rate) * samples["sample.unit"]
        for ch in limits:
            samples[f"draw.{ch}"] = 1.0
        self.state_step(observations, traces=False, adapt=False)
        self._state_stepped = False
        self.last_observations = observations
        return self._choose_actions(goals, limits, values, samples=samples)

    def _choice_return(self, entry, start, trial_id):
        if not getattr(self, "_choice_enabled", False):
            return None
        if trial_id is None:
            return {"status": "UNKNOWN", "reason": "missing_identity", "advantage": None}
        rows = [row for row in self.growth_state.get("choice_log", ())
                if row.get("readout_law") == READOUT_LAW]
        return choice_evidence.compare(rows, trial_id,
                                       start, entry["until_step"])

    # ── growth grammar: fixed structural families (protocol §6) ───────────────
    def propose_rewrite(self, operations, *, source="fixed_grammar") -> RewriteProposal:
        if isinstance(operations, dict):
            operations = [operations]
        if not isinstance(operations, list) or not operations:
            raise ValueError("a proposal needs a nonempty operation list")
        if len(operations) > MAX_REWRITE_OPERATIONS:
            raise ValueError("proposal exceeds the bounded operation count")
        if source not in PROPOSAL_SOURCES:
            raise ValueError("unknown proposal source")
        return RewriteProposal(tuple(copy.deepcopy(operations)), source)

    def _parameter_descriptors(self):
        """Stable UID coordinates in the live numeric parameter order (protocol
        §3). Node/edge identities are UIDs, not dense indices, so a slot keeps
        meaning when a graph edit shifts dense positions."""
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

    # ── self-reprogramming execution glue (blueprint C4, clean adaptation) ──────
    # Ported from the proven law with the history-cold-store / proof scaffolding
    # stripped: the clean VM uses a bytes context, no ContextRope / history store.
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

    def _parameter_bindings(self):
        return self._parameters()

    def _parameters_snapshot(self):
        return [[binding[0][binding[1]]] if binding is not None else []
                for binding in self._parameter_bindings()]

    def _program_refs(self, code, states):
        roles, dynamic = set(), False
        for instruction in code:
            if (isinstance(instruction, list) and len(instruction) == 4
                    and instruction[0] in ("ref_size", "ref_load")):
                if isinstance(instruction[2], str):
                    roles.add(instruction[2])
                else:
                    dynamic = True
        if dynamic:
            roles = {"parameters", "states", "memory"}
        refs = {}
        if "parameters" in roles:
            refs["parameters"] = self._parameters_snapshot()
        if "states" in roles:
            refs["states"] = list(states)
        if "memory" in roles:
            refs["memory"] = copy.deepcopy(self.memory)
        return refs or None

    def _frame_context(self, frame, code):
        return b""  # clean VM bytes context; no history-cold-store scaffolding

    @staticmethod
    def _pin_context(state, context):
        return None  # no history store in the clean seed

    def _rule_fuel(self, name):
        return self.config.machine_fuel

    def _run_port_rule(self, name, code, inputs, *, invalid=None):
        """Fresh, reference-free computation; legacy ref programs are dormant."""
        if not code or any(ins and ins[0] in ("ref_load", "ref_size", "recall") for ins in code):
            return None
        status, outputs = execute_output(code, inputs, fuel=self._rule_fuel(name),
                                         capacity=self.config.memory_capacity)
        return outputs if status == "Done" else invalid

    def _prepare_rule(self, name, inputs, *, states=None, with_refs=False):
        code = self.rules.get(name)
        if code is None:
            return None
        if name in ("prediction", "selection"):
            if name == "prediction":
                ports = {key: inputs[key] for key in ("prediction.local",) if key in inputs}
            else:
                keys = ("explore.rate", *(f"goal.{ch}" for ch in self.output_channels))
                ports = {key: inputs[key] for key in keys if key in inputs}

            def run_port(_extra):
                return self._run_port_rule(name, code, ports)

            return (run_port, None) if with_refs else run_port
        inputs = {**self.growth_inputs(), **inputs}
        if states is None:
            states = [node.state for node in self.nodes]
        refs = self._program_refs(code, states)
        fuel, capacity = self._rule_fuel(name), self.config.memory_capacity

        def run(extra, *, references=refs):
            result = execute(code, {**inputs, **extra}, fuel=fuel,
                             capacity=capacity, context=b"", refs=references)
            if result.status != "Done":
                raise ValueError(f"{name} rule did not complete in its authorized quantum")
            return dict(result.outputs)

        return (run, refs) if with_refs else run

    def _rule(self, name, inputs, *, states=None):
        run = self._prepare_rule(name, inputs, states=states)
        return None if run is None else run({})

    def ensure_experience(self):
        if "experience_model" not in self.memory:
            self.memory["experience_model"] = experience.new_state()
        return self.memory["experience_model"]

    def memory_policy(self):
        outputs = self._rule("memory", {})
        if outputs is None:
            return None
        policy = {name: float(number(outputs[f"w.{name}"]))
                  for name in experience.DEFAULT_POLICY if f"w.{name}" in outputs}

        def decide(items):
            inputs = {f"mem.{i}.{name}": value for i, item in enumerate(items)
                      for name, value in zip(("count", "deviation", "value"), item)}
            result = self._rule("memory", inputs) or {}
            return [float(number(result.get(f"mem.{i}.keep", 1))) >= 0
                    for i in range(len(items))]

        policy["_memory"] = decide
        return policy

    def observe_experience(self, context, targets):
        model = self.ensure_experience()
        policy = self.memory_policy()
        base = {f"observation.{k}": v for k, v in context["observations"].items()}
        base.update({f"action.{k}": v for k, v in context["actions"].items()})
        for channel, target in targets.items():
            features = {**base, f"channel.{channel}": 1}
            receipt = experience.observe(model, "action.channel", target, features, policy=policy)
            if receipt["status"] != "OBSERVED":
                raise ValueError(f"experience observation failed: {receipt['status']}")

    @staticmethod
    def rewrite_category(proposal):
        operations = proposal.operations if isinstance(proposal, RewriteProposal) else proposal
        if len(operations) != 1:
            return "joint"
        operation = operations[0]
        if not isinstance(operation, Mapping):
            return "other"
        op = operation.get("op", "other")
        if op == "parameter":
            return f"parameter.{operation.get('field', '')}"
        if op == "rule":
            name = operation.get("name")
            return "memory_rule" if name == "memory" else name if name in GROWTH_CATEGORIES else "other"
        return op if op in GROWTH_CATEGORIES else "other"

    def _grow_program(self, rank, node_uid, *, mutate=False):
        """Propose a fresh local program or a single operand edit of the current one."""
        node = next(n for n in self.nodes if n.uid == node_uid)
        path = node.contact_path
        pool = ["previous", "activation", "bias", "neighbor.signal", "contact.in", "contact.out", "contact.near",
                *(ch for ch in self.prediction_channels if contact.touches(path, ch))]
        if any(edge.target == node.node_id for edge in self.edges):
            pool.append("neighbor.prediction")
        binops = ["add", "sub", "mul", "lt", "eq", "and", "or", "xor"]

        original = node.program
        if mutate and 0 < len(original) <= self.config.machine_fuel and original != DEFAULT_PROGRAM:
            # Reuse earlier register writes in straight-line code with fixed
            # memory/output keys, so editing a value cannot redirect an endpoint.
            writers = {*binops, "div", "mod", "const", "input", "load", "tanh", "recall",
                       "context_size", "ref_load", "ref_size"}
            key_args = {"load": 2, "store": 1, "erase": 1, "emit": 1}
            sites, written = [], []
            for pc, instruction in enumerate(original):
                if not isinstance(instruction, list) or not instruction:
                    break
                op = instruction[0]
                if op in ("jump", "jz"):
                    break
                key_arg = key_args.get(op)
                if key_arg is not None and (len(instruction) <= key_arg
                                            or not isinstance(instruction[key_arg], str)):
                    break
                if op == "input" and len(instruction) == 3 and isinstance(instruction[2], str):
                    sites.append((pc, 2, None))
                elif op in binops and len(instruction) == 4:
                    for arg in (2, 3):
                        if written and (len(written) > 1 or written[0] != instruction[arg]):
                            sites.append((pc, arg, len(written)))
                if op in writers and len(instruction) > 1 and type(instruction[1]) is int:
                    if instruction[1] not in written:
                        written.append(instruction[1])
            else:
                if sites:
                    site_pick = _u64(self.config.seed, "prog.mutate.site", rank)
                    pc, arg, prefix_size = sites[site_pick % len(sites)]
                    options = pool if prefix_size is None else written[:prefix_size]
                    alternatives = [value for value in options if value != original[pc][arg]]
                    value_pick = _u64(self.config.seed, "prog.mutate.value", rank)
                    code = copy.deepcopy(original)
                    code[pc][arg] = alternatives[value_pick % len(alternatives)]
                    if len(_canon(code)) <= MAX_REWRITE_OPERATIONS:
                        return code

        def pick(salt, n):
            return int(_u01(self.config.seed, "prog", rank, str(node_uid), salt) * n) % n

        a, b = pool[pick("a", len(pool))], pool[pick("b", len(pool))]
        op1 = binops[pick("op1", len(binops))]
        use_mem = pick("mem", 2) == 1
        code = [["input", 0, a], ["input", 1, b]]
        if use_mem:
            # Bounded feedback: the stored recurrent value passes tanh so the
            # multiplicative/additive memory loop cannot grow past the VM's bit
            # capacity (a self-modified program must stay total over reachable
            # inputs; soil law, not a hand-picked structure).
            code += [["load", 2, "hold"], [op1, 0, 0, 2], ["input", 1, b], ["mul", 0, 0, 1],
                     ["tanh", 0, 0]]
        else:
            code.append([op1, 0, 0, 1])
        if pick("tanh", 2) == 1:
            code.append(["tanh", 0, 0])
        op2 = binops[pick("op2", len(binops))]
        code += [["input", 1, pool[pick("c", len(pool))]], [op2, 0, 0, 1]]
        if use_mem:
            code += [["tanh", 0, 0], ["store", "hold", 0]]
        code.append(["emit", "state", 0])
        motors = [a for a in self.action_channels if contact.touches(path, a)]
        if motors and pick("express.motor", 2):
            code.append(["emit", "action." + motors[pick("motor", len(motors))], 0])
        code.append(["halt"])
        return code

    def _local_connection_sites(self, actor):
        # Either end may sample a contact. Direction and strength are independent.
        peers = contact.neighbors([node.contact_path for node in self.nodes])[actor]
        sites = {(actor, actor)}
        for peer in peers:
            sites.update(((actor, peer), (peer, actor)))
        sites.difference_update((e.source, e.target) for e in self.edges)
        return sorted(sites, key=lambda pair: tuple(self.nodes[i].uid for i in pair))

    def _connect_pair(self, rank, ordinal, grid_size):
        """Actorless grammar for offline inspection."""
        n = self.node_count
        connected = [set() for _ in self.nodes]
        for edge in self.edges:
            connected[edge.source].add(edge.target)
        nearby = [{i, (i - 1) % n, (i + 1) % n} for i in range(n)]
        for edge in self.edges:
            nearby[edge.target].add(edge.source)
        cycle, lane = divmod(rank, 3)
        sources = range(n)
        loops = [(i, i) for i in sources if i not in connected[i]]
        local = [(i, j) for i in sources for j in sorted(nearby[i] - connected[i] - {i})]
        if lane == 2 or not (loops or local):
            blocked = [(i, connected[i] | nearby[i]) for i in sources]
            count = sum(n - len(row) for _, row in blocked)
            if count:
                unit = _u01(self.config.seed, "connect.nonlocal", ordinal)
                pick = min(int(unit * count), count - 1)
                for i, row in blocked:
                    available = n - len(row)
                    if pick < available:
                        for missing in sorted(row):
                            if missing > pick:
                                break
                            pick += 1
                        return i, pick
                    pick -= available
        pairs = (local or loops) if lane == 1 else (loops or local)
        if not pairs:
            return None
        registry = self.growth_state.get("seat_registry")
        if registry is None:
            return pairs[(cycle % grid_size + cycle // grid_size) % len(pairs)]
        positions = {("connect", self.nodes[i].uid, self.nodes[j].uid): (i, j) for i, j in pairs}
        position = registry.sample_position_by_weight(
            list(positions), unit=_u01(self.config.seed, "position", self.step_index, ordinal),
            exploration=self.config.exploration)
        return positions[position]

    def _structured_rewrite(self, ordinal, actor=None):
        """A live initiator can edit its own parameters, program and contacts."""
        family_names = (
            "learning", "prediction_bias", "input_weights", "prediction_weights",
            "action_effects", "observation_effects", "conditional_effects",
            "disconnect", "connect", "add_node", "delete_node", "memory", "program",
            "learning_program", "prediction_rule", "selection_rule", "proposal_rule",
            "memory_rule", "experience_program", "experience_capacity", "experience_law",
            "predictor_and_learning", "world_models_memory",
            "gate_weights", "nodes", "edges",
        )
        if actor is not None:
            family_names = (
                "input_weights", "prediction_weights", "conditional_effects",
                "disconnect", "connect", "add_node", "delete_node", "program",
                "gate_weights", "nodes", "edges",
            )
        name, rank = family_names[ordinal % len(family_names)], ordinal // len(family_names)
        def within_quantum(items, *, fixed, per_item):
            # Synchronous rules must reach halt in one real quantum. Rotate the
            # covered channels; uncovered ones retain the ordinary readout.
            count = max(0, (self.config.machine_fuel - fixed) // per_item)
            if len(items) <= count:
                return items
            start = (rank // 2) % len(items)
            return (items[start:] + items[:start])[:count]

        weights = [float(Fraction(n, 8)) for n in range(-24, 25)]
        if name in ("prediction_bias", "input_weights", "gate_weights", "prediction_weights",
                    "action_effects", "observation_effects", "conditional_effects", "nodes", "edges"):
            if actor is None:
                paths = sorted(path for path in self._parameter_descriptors()
                               if path[0] == name and self._parameter_path_active(path))
            else:
                cell = self.nodes[actor]
                if name == "nodes":
                    paths = [[name, cell.uid, "bias"]]
                elif name == "edges":
                    paths = sorted([name, e.uid, "weight"] for e in self.edges if actor in (e.source, e.target))
                elif name == "conditional_effects":
                    motors = sorted(a for a in self.action_channels if contact.touches(cell.contact_path, a))
                    paths = [[name, o, a, cell.uid] for o in sorted(self.output_channels) for a in motors]
                else:
                    channels = self.output_channels if name == "prediction_weights" else self.prediction_channels
                    paths = [[name, ch, cell.uid] for ch in sorted(channels) if contact.touches(cell.contact_path, ch)]
            if not paths:
                return None
            slot = rank % (len(paths) * len(weights))
            registry = self.growth_state.get("seat_registry") if actor is None else None
            if registry is not None:
                positions = [("parameter", *path) for path in paths]
                position = registry.sample_position_by_weight(
                    positions, unit=_u01(self.config.seed, "position", self.step_index, ordinal),
                    exploration=self.config.exploration,
                )
                path = list(position[1:])
            elif actor is None:
                path = paths[slot // len(weights)]
            else:
                # Visit every local parameter before repeating a seat. Each
                # column still spans the entire weight grid on a fixed tissue.
                sweep, site = divmod(rank, len(paths))
                path = paths[site]
                slot = (sweep + site) % len(weights)
            value = weights[slot % len(weights)]
            operation = {"op": "parameter", "field": name, "key": path[1], "value": value}
            # Descriptors carry stable node UIDs; the parameter op's "index" is a
            # dense slot (apply/undo index weight vectors by position). Map UID ->
            # current dense index so graph edits (reap/grow) never yield a stale
            # out-of-range index (crash fix: uid != dense index after node churn).
            uid_to_idx = {n.uid: i for i, n in enumerate(self.nodes)}
            if name in ("input_weights", "prediction_weights", "gate_weights"):
                operation["index"] = uid_to_idx[path[2]]
            elif name in ("action_effects", "observation_effects", "conditional_effects"):
                operation["source"] = path[2]
                if name == "conditional_effects":
                    operation["index"] = uid_to_idx[path[3]]
        elif name == "disconnect":
            edges = sorted((e for e in self.edges if actor is None or actor in (e.source, e.target)),
                           key=lambda edge: (edge.source, edge.target))
            if not edges:
                return None
            edge = edges[rank % len(edges)]
            operation = {"op": "disconnect", "source": edge.source, "target": edge.target}
        elif name == "connect":
            if actor is None:
                pair = self._connect_pair(rank, ordinal, len(weights))
                if pair is None:
                    return None
                value = (rank // 3) % len(weights)
            else:
                sites = self._local_connection_sites(actor)
                if not sites:
                    return None
                sweep, site = divmod(rank, len(sites))
                pair = sites[site]
                value = (sweep + site) % len(weights)
            source, target = pair
            offset = (value + 1) // 2 * (1 if value % 2 else -1)
            operation = {"op": "connect", "source": source, "target": target,
                         "weight": weights[len(weights) // 2 + offset]}
        elif name == "add_node":
            parent = rank % self.node_count if actor is None else actor
            registry = self.growth_state.get("seat_registry")
            if actor is None and registry is not None:
                position = registry.sample_position_by_weight(
                    [("add_node", node.uid) for node in self.nodes],
                    unit=_u01(self.config.seed, "position", self.step_index, ordinal),
                    exploration=self.config.exploration,
                )
                parent = next(i for i, node in enumerate(self.nodes) if node.uid == position[1])
            operation = {"op": "add_node", "parent": parent}
        elif name == "delete_node":
            if self.node_count <= 1:
                return None
            nodes = sorted(self.nodes, key=lambda node: node.node_id)
            operation = {"op": "delete_node", "node": nodes[rank % len(nodes)].node_id if actor is None else actor}
        elif name == "memory":
            memories = sorted(key for key in self.memory if key != "experience_model")
            slot = rank % (len(memories) + 2)
            operation = ({"op": "memory", "key": memories[slot], "delete": True} if slot < len(memories)
                         else {"op": "memory", "key": "scratch", "value": slot - len(memories)})
        elif name == "program":
            node, variant = divmod(rank, 8)
            if actor is None:
                nodes = sorted(self.nodes, key=lambda node: node.node_id)
                target = nodes[node % len(nodes)]
            else:
                target = self.nodes[actor]
            if variant == 0:
                code = DEFAULT_PROGRAM
            elif variant == 1:
                code = [["input", 0, "previous"], ["emit", "state", 0], ["halt"]]
            else:
                code = self._grow_program(rank, target.uid, mutate=variant >= 5)
            operation = {"op": "program", "node": target.node_id, "code": copy.deepcopy(code)}
        elif name == "learning_program":
            code = [["const", 0, 1], ["emit", "learn.default", 0], ["halt"]] if rank % 2 == 0 else []
            operation = {"op": "learning_program", "code": code}
        elif name.endswith("_rule"):
            role = name.removesuffix("_rule")
            if rank % 2:
                code = []
            elif role == "selection":
                code = ([["input", 0, "explore.rate"]]
                        + [["emit", f"explore.{key}", 0] for key in
                           within_quantum(self.action_channels, fixed=2, per_item=1)] + [["halt"]])
            elif role == "prediction":
                layout = self._parameter_descriptors()
                indices = {path[1]: slot for slot, path in enumerate(layout)
                           if path[0] == "prediction_bias"}
                code = []
                for key in within_quantum(self.output_channels, fixed=1, per_item=3):
                    if key not in indices:
                        continue
                    code += [["ref_load", 0, "parameters", [indices[key], 0]], ["tanh", 0, 0], ["emit", key, 0]]
                code += [["halt"]]
            elif role == "memory":
                code = [["input", 0, "growth.last.delta"], ["emit", "w.seed", 0], ["halt"]]
            else:
                code = [["input", 0, "growth.attempts"], ["emit", "rewrite.ordinal", 0], ["halt"]]
            operation = {"op": "rule", "name": role, "code": code}
        elif name == "experience_program":
            code = ([["input", 0, "phase"], ["jz", 0, 5],
                     ["input", 1, "target.value"], ["store", "last", 1], ["halt"],
                     ["const", 1, 1], ["emit", "p.0", 1], ["halt"]]
                    if rank % 2 == 0 else None)
            operation = {"op": "experience", "field": "program", "value": code}
        elif name == "experience_capacity":
            fields_ = [key for key in experience.BOUND_NAMES if key != "refresh"]
            operation = {"op": "experience", "field": fields_[rank % len(fields_)], "value": None}
        elif name == "experience_law":
            key = ("alpha", "epsilon")[rank % 2]
            operation = {"op": "experience", "field": key, "value": 1.0 / (2 + rank // 2)}
        elif name == "learning":
            operation = {"op": "learning", "field": "learning_rate", "value": 1.0 / (2 + rank)}
        elif name == "predictor_and_learning":
            layout = self._parameter_descriptors()
            indices = [(path[1], slot) for slot, path in enumerate(layout)
                       if path[0] == "prediction_bias" and path[1] in self.output_channels]
            code = [["const", 0, 0], ["emit", "predict.default", 0]]
            update = [["const", 0, 0], ["emit", "learn.default", 0]]
            for key, slot in within_quantum(indices, fixed=3, per_item=3):
                code += [["ref_load", 0, "parameters", [slot, 0]], ["tanh", 0, 0], ["emit", key, 0]]
                update += [["input", 0, f"prediction.{key}"], ["mul", 0, 0, 0],
                           ["const", 1, 1], ["sub", 0, 1, 0], ["input", 1, f"error.{key}"],
                           ["mul", 0, 0, 1], ["input", 1, "learning.rate"], ["mul", 0, 0, 1],
                           ["ref_load", 1, "parameters", [slot, 0]], ["add", 0, 0, 1], ["emit", f"set.{slot}", 0]]
            operation = [{"op": "rule", "name": "prediction", "code": code + [["halt"]]},
                         {"op": "learning_program", "code": update + [["halt"]]}]
        elif name == "world_models_memory":
            operation = {"op": "memory", "key": "world_models", "value": []}
        else:
            # 'learning' hyperparameter leg stays cut (algorithm change is covered
            # by learning_program); experience_* guarded above pending glue port.
            return None
        return self.propose_rewrite(operation if isinstance(operation, list) else [operation],
                                    source="fixed_grammar")

    def next_rewrite(self, contract=None, *, actor=None) -> RewriteProposal | None:
        """Enumerate a cell's own candidates; actorless grammar is for inspection."""
        index = self.search_cursor
        self.search_cursor += 1
        if actor is not None:
            uid = self.nodes[actor].uid
            site = self.growth_state.setdefault("lifetime", {}).setdefault(str(uid), {"credit": 0.0})
            index = site.get("ordinal", int(_u01(self.config.seed, "grammar", uid) * 65536))
            site["ordinal"] = index + 1
        try:
            return self._structured_rewrite(index, actor)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
            return None

    def rewrite_candidate(self, proposal: RewriteProposal, *, in_place=False, undo=None) -> "SeedCore":
        """Apply a proposal's operations. Default: on an isolated clone (the
        living self is never mutated) — used for parity/tests. ``in_place=True``:
        apply directly on self (C9 local autonomy: a local growth edit touches
        only the body, no whole-body clone). The operation grammar is the proven
        law verbatim; structural edits MIGRATE traces in place (rows/columns
        kept, new entries zero) so learned credit memory survives the edit."""
        if len(proposal.operations) > 1 and any(op["op"] == "add_node" for op in proposal.operations):
            raise ValueError("a split needs its own trial")
        if in_place and self.pending and any(op["op"] in ("add_node", "delete_node", "connect", "disconnect")
                                             for op in proposal.operations):
            raise ValueError("settle the pending action before a structural rewrite")
        if in_place:
            candidate = copy.copy(self)
            candidate.nodes = [copy.copy(node) for node in self.nodes]
            candidate.edges = [copy.copy(edge) for edge in self.edges]
            candidate.rules = dict(self.rules)
            candidate.memory = dict(self.memory)
            candidate.previous_state = list(self.previous_state)
            candidate.contribution_ema = list(self.contribution_ema)
            candidate.default_nodes = None if self.default_nodes is None else list(self.default_nodes)
            candidate._edge_elig = _elig_copy(self._edge_elig)
            candidate._bias_elig = _elig_copy(self._bias_elig)
            candidate._input_elig = (None if self._input_elig is None
                                     else {c: _elig_copy(r) for c, r in self._input_elig.items()})
            candidate._gate_elig = (None if self._gate_elig is None
                                    else {c: _elig_copy(r) for c, r in self._gate_elig.items()})
            for name in ("input_weights", "gate_weights", "prediction_weights"):
                setattr(candidate, name, {key: list(value) for key, value in getattr(self, name).items()})
            candidate.prediction_bias = dict(self.prediction_bias)
            candidate.action_effects = {key: dict(value) for key, value in self.action_effects.items()}
            candidate.observation_effects = {key: dict(value) for key, value in self.observation_effects.items()}
            candidate.conditional_effects = {
                key: {action: list(vector) for action, vector in effects.items()}
                for key, effects in self.conditional_effects.items()
            }
        else:
            candidate = SeedCore.from_state_dict(self.state_dict())
        structural = False
        captured = []
        for operation in proposal.operations:
            op = operation["op"]
            if in_place and candidate._trial_overlap(growth_policy.operation_positions(operation, candidate)):
                raise ValueError("overlapping_trial")
            local_undo = candidate._capture_undo(operation)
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
                        target[_nonneg_int(operation["index"])] = candidate._weight(operation["value"])
                    elif "source" in operation:
                        container[key][operation["source"]] = candidate._weight(operation["value"])
                    else:
                        if not isinstance(container[key], (float, int)):
                            raise ValueError("indexed parameter update required")
                        container[key] = candidate._weight(operation["value"])
            elif op == "learning_program":
                code = copy.deepcopy(operation["code"])
                if not isinstance(code, list) or len(_canon(code)) > MAX_REWRITE_OPERATIONS:
                    raise ValueError("invalid learning program")
                if candidate.learning_state and not candidate.learning_state.get("halted", True):
                    raise ValueError("cannot discard unfinished learning computation")
                candidate.learning_program, candidate.learning_state = code, None
                candidate.learning_inputs = {}
                candidate.learning_refs = None
                candidate.learning_paths = None
                candidate.learning_values = None
            elif op == "rule":
                name, code = operation["name"], copy.deepcopy(operation["code"])
                if name not in ("prediction", "selection", "proposal", "memory"):
                    raise ValueError("unknown replaceable computation")
                if not isinstance(code, list) or len(_canon(code)) > MAX_REWRITE_OPERATIONS:
                    raise ValueError("invalid rule program")
                if len(code) > candidate._rule_fuel(name) and not any(
                        ins and ins[0] in ("halt", "jump", "jz") for ins in code[:candidate._rule_fuel(name)]):
                    raise ValueError("straight-line rule cannot finish in its quantum")
                if code:
                    candidate.rules[name] = code
                else:
                    candidate.rules.pop(name, None)
            elif op == "program":
                item = candidate.nodes[_nonneg_int(operation["node"])]
                code = copy.deepcopy(operation["code"])
                if not isinstance(code, list) or len(_canon(code)) > MAX_REWRITE_OPERATIONS:
                    raise ValueError("invalid program encoding")
                if item.machine_state is not None and not item.machine_state["halted"]:
                    if operation.get("suspend") is not True:
                        raise ValueError("preserve the running computation before replacement")
                    candidate.memory[f"suspended.{item.node_id}.{candidate.rewrite_count}"] = {
                        "program": item.program, "state": item.machine_state, "inputs": item.machine_inputs}
                memory = item.machine_state["memory"] if item.machine_state else {}
                item.program, item.machine_inputs, item.machine_refs = code, {}, None
                item.machine_state = None
                if memory:
                    initial = execute(code, {}, memory=memory, fuel=0,
                                      capacity=candidate.config.memory_capacity)
                    item.machine_state = {**initial.state, "halted": True}
            elif op == "learning":
                field_ = operation["field"]
                if field_ not in ("learning_rate", "credit_clip", "growth_amplitude_ratio", "proposal_pool"):
                    raise ValueError("unknown learning parameter")
                config = asdict(candidate.config)
                config[field_] = operation["value"]
                candidate.config = CoreConfig(**config)
            elif op == "experience":
                field_, value = operation["field"], copy.deepcopy(operation["value"])
                model = dict(candidate.memory.get("experience_model") or experience.new_state())
                if field_ == "program":
                    if value is not None and not isinstance(value, list):
                        raise ValueError("invalid experience program")
                    model.update(program=value, program_memory={},
                                 program_fuel=candidate.config.machine_fuel,
                                 program_capacity=candidate.config.memory_capacity)
                elif field_ in experience.BOUND_NAMES:
                    if value is not None and (type(value) is not int or value < 1):
                        raise ValueError("invalid experience bound")
                    if field_ == "refresh" and value is None:
                        raise ValueError("refresh needs a positive quantum")
                    model[field_] = value
                elif field_ in ("alpha", "epsilon"):
                    model[field_] = _bounded(value, 0.0, 1.0)
                    if value <= 0:
                        raise ValueError("experience probability scale must be positive")
                else:
                    raise ValueError("unknown experience field")
                candidate.memory["experience_model"] = model
            elif op == "memory":
                key = operation["key"]
                if not isinstance(key, str) or not key or len(key) > 256:
                    raise ValueError("invalid memory address")
                if key == "experience_model":
                    raise ValueError("the belief model changes only through the experience operation")
                if operation.get("delete", False):
                    candidate.memory.pop(key, None)
                else:
                    candidate.memory[key] = copy.deepcopy(operation["value"])
            elif op == "connect":
                source, target = _nonneg_int(operation["source"]), _nonneg_int(operation["target"])
                if max(source, target) >= candidate.node_count:
                    raise ValueError("edge refers to missing node")
                if any((e.source, e.target) == (source, target) for e in candidate.edges):
                    raise ValueError("duplicate connection")
                candidate.edges.append(Edge(source, target, candidate._weight(operation["weight"]),
                                            uid=candidate._alloc_uid()))
                if candidate._edge_elig is not None:
                    candidate._edge_elig = _elig_append_zero_rows(candidate._edge_elig, candidate.node_count, 1)
                structural = True
            elif op == "disconnect":
                source, target = operation["source"], operation["target"]
                keep = [(e.source, e.target) != (source, target) for e in candidate.edges]
                candidate.edges = [e for e, k in zip(candidate.edges, keep) if k]
                if candidate._edge_elig is not None:
                    candidate._edge_elig = _elig_keep_rows(candidate._edge_elig, keep)
                structural = True
            elif op == "add_node":
                candidate._split_node(local_undo)
                structural = True
            elif op == "delete_node":
                index = _nonneg_int(operation["node"])
                if candidate.node_count <= 1 or index >= candidate.node_count:
                    raise ValueError("cannot delete last or absent node")
                item = candidate.nodes[index]
                if item.machine_state and not item.machine_state["halted"]:
                    raise ValueError("cannot discard an unfinished computation")
                candidate._drop_rewrite_node(index)
                structural = True
            else:
                raise ValueError("unknown rewrite operation")
            if op == "connect":
                local_undo["new_uid"] = candidate.edges[-1].uid
            captured.append(local_undo)
        if structural:
            # Traces are migrated in place above so learning memory survives a
            # structural edit (measured: a blanket wipe killed sequence learning).
            # Only the program-default layout is recomputed lazily.
            candidate.default_nodes = None
            candidate.last_credit = None
            candidate.last_parameter_credit = {}
        if candidate.node_count < 1:
            raise ValueError("rewrite empties the graph")
        candidate.rewrite_count += 1
        if undo is not None:
            undo.extend(captured)
        if in_place:
            self.__dict__.update(candidate.__dict__)
            for record in captured:
                if "daughter_uids" in record:
                    self._record_split_lineage(record, "birth")
            if structural or any(u["kind"] == "program" or u.get("field") == "edges"
                                 for u in captured):
                self._invalidate_delayed_credit(captured)
            return self
        return candidate

    # ── selection law (§8) + retention law (§9 cohort) ────────────────────────
    def record_growth_result(self, proposal, *, accepted, reason,
                             before_score=None, after_score=None, cost=0):
        """Retain real same-subject trial feedback (the growth record the policy
        features read). Not a separate optimizer: it is the seed's own memory of
        what its structural decisions did on its authorized objective."""
        category = self.rewrite_category(proposal)
        cost = max(0.0, _finite(cost))
        entry = {"step": self.step_index, "cursor": self.search_cursor,
                 "category": category, "accepted": bool(accepted),
                 "reason": str(reason)[:256], "cost": cost}
        if before_score is not None:
            entry["before"] = _finite(before_score)
        if after_score is not None:
            entry["after"] = _finite(after_score)
        delta = (entry["after"] - entry["before"]
                 if "before" in entry and "after" in entry else 0.0)
        state = self.growth_state
        state["last_delta"] = delta
        counts = state.setdefault("reason_counts", {})
        counts[entry["reason"]] = counts.get(entry["reason"], 0) + 1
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

    def _record_growth_contacts(self, incoming, inputs, touching, awake, adapt):
        """Compare yesterday's local nerve forecast with the signal actually delivered."""
        incident = [set() for _ in self.nodes]
        inbound = [[] for _ in self.nodes]
        for edge in self.edges:
            incident[edge.source].add(edge.uid)
            incident[edge.target].add(edge.uid)
            inbound[edge.target].append(edge.uid)
        lifetime = self.growth_state.setdefault("lifetime", {}) if adapt else None
        for i, node in enumerate(self.nodes):
            wires = sorted(inbound[i])
            pending = node.nerve_forecast
            miss = None
            if not wires or (pending and pending[1] != wires):
                pending = node.nerve_forecast = None
            if awake[i] and wires:
                bias, gain = node.nerve_readout
                if pending and pending[0] <= self.neural_clock:
                    _, _, prior_state, expected = pending
                    miss = law.error(math.tanh(incoming[i]), expected)
                    if adapt:
                        delta = law.nerve_step(miss, self.config.learning_rate, self.config.credit_clip, prior_state)
                        bound = self.config.weight_limit
                        bias, gain = law.adjust(bias, delta, 1., bound), law.adjust(gain, delta, prior_state, bound)
                        node.nerve_readout = [bias, gain]
                node.nerve_forecast = [self.neural_clock + 1, wires, node.state, law.forecast(bias, gain, node.state)]
            if not adapt:
                continue
            site = lifetime.setdefault(str(node.uid), {"credit": 0.0})
            seen = site.get("growth_contact", {})
            site["nerve_readout"] = node.nerve_readout[:]
            edges = sorted(incident[i])
            neighbors = sorted(self.nodes[j].uid for j in touching[i])
            site["growth_contact"] = {
                "incoming_sum": incoming[i], "channel_count": len(inputs[i]),
                "nerve_forecast": node.nerve_forecast, "nerve_miss": miss,
                "edges": edges, "neighbors": neighbors,
                "lost_edges": sorted(set(seen.get("lost_edges", ())) |
                                     (set(seen.get("edges", ())) - incident[i])),
                "lost_neighbors": sorted(set(seen.get("lost_neighbors", ())) |
                                         (set(seen.get("neighbors", ())) - set(neighbors))),
            }

    def _growth_policy(self, owner_uid):
        """A cell owns its policy; the historical shared policy is never read."""
        store = self.growth_state.setdefault("lifetime", {}).setdefault(str(owner_uid), {"credit": 0.0})
        policy = store.get("policy")
        if policy is None:
            feature_dim = 1 + len(LOCAL_GROWTH_INPUTS) * len(GROWTH_CATEGORIES)
            policy = {"uid": self._alloc_uid(), "revision": 0,
                      "h": [0.0] * len(GROWTH_CATEGORIES), "w": [0.0] * feature_dim}
            store["policy"] = policy
        return policy

    def _inherit_growth_policy(self, parent_uid, child_uid):
        """Copy the rule, not its owner, experience, or in-flight draws."""
        lifetime = self.growth_state.get("lifetime", {})
        parent = lifetime.get(str(parent_uid), {})
        child = self._growth_policy(child_uid)
        if "policy" in parent:
            for key in ("h", "w"):
                child[key] = parent["policy"][key].copy()
        if "ordinal" in parent:
            lifetime[str(child_uid)]["ordinal"] = parent["ordinal"]
        if "nerve_readout" in parent:
            lifetime[str(child_uid)]["nerve_readout"] = parent["nerve_readout"].copy()
        return child["uid"]

    def _policy_features(self, proposal, context):
        """A live family is ranked from the candidate and its owner's senses."""
        category = self.rewrite_category(proposal)
        family = GROWTH_CATEGORIES.index(category)
        value = 0.0
        if len(proposal.operations) == 1:
            operation = proposal.operations[0]
            try:
                value = math.tanh(float(number(operation.get("value", operation.get("weight", 0)))))
            except (ValueError, TypeError, OverflowError):
                value = 0.0
        # A shared additive context would cancel out of the family softmax.
        width = len(LOCAL_GROWTH_INPUTS)
        raw = [value] + [0.0] * (width * len(GROWTH_CATEGORIES))
        start = 1 + width * family
        raw[start:start + width] = [math.tanh(context[key]) for key in LOCAL_GROWTH_INPUTS]
        return family, growth_policy.bounded(raw)

    # Optional per-core sink for detached growth events. Keep the callback
    # passive and short: it runs synchronously, and its return is ignored.
    growth_observer = None

    def _emit_growth_event(self, event, draw_id, **details):
        observer = self.growth_observer
        if observer is not None:
            try:
                observer(copy.deepcopy({"event": event, "step": self.step_index,
                                        "draw_id": None if draw_id is None else list(draw_id), **details}))
            except Exception:
                import logging
                logging.getLogger(__name__).exception("Growth observer failed for %s", event)

    def draw_rewrite(self, pool_size, *, actor):
        """Draw one candidate from the scheduled cell's own pool and policy."""
        pool_size = _nonneg_int(pool_size)
        owner_uid = self.nodes[actor].uid
        policy = self._growth_policy(owner_uid)
        site = self.growth_state["lifetime"][str(owner_uid)]
        observed = site.get("growth_contact", {})
        context = {
            "activity": abs(self.nodes[actor].state - self.previous_state[actor]),
            "recent_credit": site.get("recent_credit", 0.0),
            "incoming_sum": observed.get("incoming_sum", 0.0),
            "channel_count": observed.get("channel_count", 0),
            "surface_degree": len(observed.get("neighbors", ())),
            "wire_degree": len(observed.get("edges", ())),
            "lost_edges": len(observed.get("lost_edges", ())),
            "lost_neighbors": len(observed.get("lost_neighbors", ())),
        }
        start = site.get("ordinal", int(_u01(self.config.seed, "grammar", owner_uid) * 65536))
        pool = []
        observing = self.growth_observer is not None
        if observing:
            candidates, excluded = [], []
        for offset in range(pool_size):
            proposal = self.next_rewrite(actor=actor)
            if proposal is None:
                if observing:
                    excluded.append({"ordinal": start + offset, "reason": "no_proposal"})
                continue
            positions = growth_policy.operation_positions(proposal, self)
            overlapping = self._trial_overlap(positions)
            if not overlapping:
                pool.append(proposal)
            if observing:
                row = {"ordinal": start + offset, "source": proposal.source,
                       "operations": proposal.operations, "positions": positions}
                if overlapping:
                    excluded.append({**row, "reason": "overlapping_trial"})
                else:
                    candidates.append(row)
        if not pool:
            if observing:
                self._emit_growth_event("draw", None, owner_uid=owner_uid,
                                        cursor=[start, start + pool_size], chosen=None,
                                        candidates=candidates, excluded=excluded)
            return None, None
        families, features = [], []
        for proposal in pool:
            family, phi = self._policy_features(proposal, context)
            families.append(family)
            features.append(phi)
        eps = self.config.exploration
        unit = _u01(self.config.seed, "growth.draw.local", owner_uid, self.step_index, start)
        q, p = growth_policy.probabilities(policy["h"], policy["w"], families, features, eps)
        chosen = growth_policy.draw(p, unit)
        draw = {"draw_id": (policy["uid"], policy["revision"], self.step_index, start, chosen),
                "source_uid": policy["uid"], "source_revision": policy["revision"],
                "owner_uid": owner_uid,
                "cursor": [start, site["ordinal"]],
                "pool_size": pool_size,
                "families": families, "features": features, "exploration": eps,
                "step": self.config.learning_rate, "cap": self.config.credit_clip,
                "random_key": unit, "chosen": chosen, "p_selected": p[chosen],
                "status": "drawn",
                "gradient": growth_policy.draw_gradient(q, p, chosen, features, families,
                                                          len(GROWTH_CATEGORIES), eps)}
        if observing:
            for row, family, probability in zip(candidates, families, p):
                row.update(category=GROWTH_CATEGORIES[family], probability=probability)
            self._emit_growth_event("draw", draw["draw_id"], owner_uid=owner_uid, cursor=draw["cursor"],
                                    chosen=chosen, candidates=candidates, excluded=excluded)
        return pool[chosen], draw

    def settle_growth_policy(self, draws, advantage, *, birth=None):
        """Credit the drawing policy, or the recorded direct heirs of a split."""
        receipt = {"draw_count": len(draws),
                   "return": None if advantage is None else float(advantage),
                   "status": "UNKNOWN" if advantage is None else "APPLIED",
                   "changed": False, "clipped": False}
        if not draws:
            return receipt
        if (len({tuple(d["draw_id"]) for d in draws}) != len(draws)
                or any(d.get("status") in ("settled", "UNKNOWN") for d in draws)):
            raise ValueError("a growth draw is credited at most once")
        owner_uid = draws[0].get("owner_uid")
        if any(draw.get("owner_uid") != owner_uid for draw in draws):
            raise ValueError("a growth cohort has one policy owner")
        live = {node.uid: node for node in self.nodes}
        lifetime = self.growth_state.get("lifetime", {})
        recipients = []
        share = 1.0
        if birth is not None or draws[0].get("daughter_policies"):
            pinned = draws[0].get("daughter_policies", ())
            if (len(draws) == 1 and owner_uid is not None and owner_uid not in live
                    and birth and birth.get("kind") == "add_node" and birth.get("parent_uid") == owner_uid
                    and len(pinned) == 2 and [uid for uid, _ in pinned] == birth.get("daughter_uids")):
                share = 0.5
                for uid, policy_uid in pinned:
                    policy = lifetime.get(str(uid), {}).get("policy")
                    if uid in live and live[uid].parent_uid == owner_uid and policy and policy["uid"] == policy_uid:
                        recipients.append((uid, policy))
        elif owner_uid in live:
            policy = lifetime.get(str(owner_uid), {}).get("policy")
            if policy is not None and all(draw["source_uid"] == policy["uid"] for draw in draws):
                recipients.append((owner_uid, policy))
        if not recipients or advantage is None:
            for draw in draws:
                draw["status"] = "UNKNOWN"
            return {**receipt, "status": "UNKNOWN", "return": None}
        _, _, update, clipped = growth_policy.cohort_update(
            [draw["gradient"] for draw in draws], advantage, num_families=len(GROWTH_CATEGORIES),
            feature_dim=len(recipients[0][1]["w"]), step=draws[0]["step"], cap=draws[0]["cap"])
        receipt["clipped"] = clipped
        if update is not None and (any(update[0]) or any(update[1])):
            # Clip once at the mother's budget. A missing half is never reassigned.
            for _, policy in recipients:
                policy["h"] = [h + share * g for h, g in zip(policy["h"], update[0])]
                policy["w"] = [w + share * g for w, g in zip(policy["w"], update[1])]
                policy["revision"] += 1
            receipt["changed"] = True
        for draw in draws:
            draw["status"] = "settled"
        receipt["targets"] = [[uid, policy["uid"], policy["revision"], share] for uid, policy in recipients]
        return receipt

    # ── coupled growth law: autonomous develop() + four mechanisms (§17.9–17.12) ─
    def _record_experience(self, context, targets, credit, errors, carried, *, following):
        """The seed's own self-supervised growth memory: a short ring of real
        experiences (for the consequence A/B) and per-node lifetime credit +
        error EMA (mechanism 4: lifetime, not one-step, consequence). This adds
        no learning math — it only records what the learning law already did."""
        state = self.growth_state
        buf = state.setdefault("exp_buffer", [])
        row = {"step": context.get("step"), "inputs": dict(context["observations"]),
               "actions": dict(context["actions"]), "targets": dict(targets)}
        if self.pending and getattr(self, "_arrival_context", None) is not None:
            row["arrival"] = self._arrival_context
        if following is not None and targets.keys() != following.keys():
            row["next_observations"] = dict(following)
        elif following is None and targets.keys() & self.result_presence.keys():
            row["score_only"] = True  # a separately settled, explicitly delivered result
        buf.append(row)
        if len(buf) > GROWTH_BUFFER:
            del buf[:len(buf) - GROWTH_BUFFER]
        lifetime = state.setdefault("lifetime", {})
        # An organ error belongs to the cell(s) touching that port at prediction time.
        # Only settle these senses on the actual next observation, not a later grade.
        port_misses = [[] for _ in self.nodes]
        if self.pending:
            readers = context["local_readout"]["contacts"]
            for channel, error in errors.items():
                for i in readers[channel]:
                    port_misses[i].append(abs(error))
        for i, node in enumerate(self.nodes):
            rec = lifetime.setdefault(str(node.uid), {"credit": 0.0})
            rec["credit"] += abs(credit[i])
            rec["recent_credit"] = .95 * rec.get("recent_credit", 0.0) + .05 * max(abs(credit[i]), carried[i])
            if self.pending:
                miss = rec.get("growth_contact", {}).get("nerve_miss")
                if miss is not None:
                    port_misses[i].append(abs(miss))
                local = port_misses[i]
                observed = sum(local) / len(local) if local else 0.0
                rec["contact_error"] = .95 * rec.get("contact_error", 0.0) + .05 * observed
        if errors:
            err = sum(abs(v) for v in errors.values()) / len(errors)
            alpha = 0.05
            state["error_ema"] = (1.0 - alpha) * state.get("error_ema", err) + alpha * err

        # On-the-job credit (probation): pieces admitted locally accrue signed
        # credit from REAL ongoing learning while on probation. A piece that is
        # actually used accumulates credit; a dead piece stays at zero and is
        # reaped under resource pressure. This is the asynchronous, local form
        # of consequence accounting (owner ruling 2026-11-16).
        probation = state.get("probation")
        if probation:
            seat = state.get("seat_registry")
            for entry in probation:
                if (not entry.get("invalidated") and entry.get("evidence_after_step", -1) < self.step_index
                        <= entry.get("until_step", 0)):
                    if any("daughter_uids" in u for u in entry["undo"]):
                        uid = set(entry["undo"][0]["daughter_uids"])
                        entry["credit"] += sum(abs(credit[i]) for i, node in enumerate(self.nodes) if node.uid in uid)
                        continue  # the mother's old seat is not either daughter's credit account
                    for position in entry.get("positions", [entry["position"]]):
                        key = _tuple_key(position)
                        value = extract_credit_for_position(self, key)
                        entry["credit"] = entry.get("credit", 0.0) + abs(value)
                        if seat is not None:
                            seat.add_lifetime_credit(key, value)
            # lifecycle (settlement/removal) is owned by _settle_probation, not here.

    @staticmethod
    def _op_family(proposal):
        """Per-op true family (mechanism 4 / §17.12): add_node and delete_node are
        distinct (no category 连坐), parameter is split by field. The coarse
        rewrite_category still indexes the policy; this names the real leg."""
        ops = proposal.operations
        if len(ops) != 1:
            return "joint"
        op = ops[0]
        name = op.get("op", "other")
        if name == "parameter":
            return f"parameter.{op.get('field', '?')}"
        return name

    def _node_r_eff(self, index):
        """Effective recurrent radius r_eff = kappa + w_ii + gate_i (protocol
        §2.4). r_eff > 1 marks a bistable memory carrier (protected from pruning)."""
        kappa = self.config.state_decay
        self_loop = sum(e.weight for e in self.edges if e.source == index and e.target == index)
        gate = (sum(values[index] * self.last_observations.get(channel, 0.0)
                    for channel, values in self.gate_weights.items()
                    if contact.touches(self.nodes[index].contact_path, channel))
                if self.config.gated_transition else 0.0)
        return kappa + self_loop + gate

    def _lifetime_contribution(self, index):
        """Mechanism 4: lifetime consequence = cumulative |credit| + carrier
        radius, not one-step credit. Used to rank pruning under hard pressure."""
        uid = str(self.nodes[index].uid)
        credit = self.growth_state.get("lifetime", {}).get(uid, {}).get("credit", 0.0)
        r_eff = self._node_r_eff(index)
        return credit + max(0.0, r_eff - 1.0)

    def _position_node_uids(self, position):
        pos = _tuple_key(position)
        if not pos:
            return set()
        kind = pos[0]
        if kind == "joint":
            return set().union(*(self._position_node_uids(p) for p in pos[1]))
        if kind == "parameter":
            field = pos[1]
            if field == "nodes":
                return {pos[2]}
            if field == "edges":
                edge = next((e for e in self.edges if e.uid == pos[2]), None)
                return {self.nodes[edge.source].uid, self.nodes[edge.target].uid} if edge else set()
            if field in ("input_weights", "gate_weights", "prediction_weights"):
                return {pos[3]}
            if field == "conditional_effects":
                return {pos[4]}
            return set()
        if kind in ("connect", "disconnect"):
            return {pos[1], pos[2]}
        if kind in ("add_node", "delete_node", "program"):
            return {pos[1]}
        return set()

    def _trial_wire(self, position):
        if position[0] in ("connect", "disconnect"):
            return position[1:3]
        if position[:2] == ("parameter", "edges"):
            edge = next((e for e in self.edges if e.uid == position[2]), None)
            if edge is not None:
                return self.nodes[edge.source].uid, self.nodes[edge.target].uid
        return None

    def _trial_overlap(self, positions):
        proposed = {_tuple_key(p) for p in positions if p is not None}
        touched = set().union(*(self._position_node_uids(p) for p in proposed))
        for entry in self.growth_state.get("probation", ()):
            active = {_tuple_key(p) for p in entry.get("positions", [entry.get("position")]) if p}
            if proposed & active:
                return True
            locked = set().union(*(self._position_node_uids(p) for p in active))
            for u in entry.get("undo", ()):
                if u["kind"] == "add_node":
                    locked.update(u.get("daughter_uids", [u.get("new_uid")]))
                    locked.add(u["parent_uid"])
                elif u["kind"] in ("connect", "delete_node", "disconnect"):
                    locked.update(uid for e in u.get("edges", ()) for uid in (e["s_uid"], e["t_uid"]))
            if touched & locked:
                # A split/deletion owns the physical tissue needed to undo it.
                # Other trials only own their particular program, weight or wire.
                if any(p[0] in ("add_node", "delete_node") for p in proposed | active):
                    return True
                wires = {pair for p in active if (pair := self._trial_wire(p)) is not None}
                if any(self._trial_wire(p) in wires for p in proposed):
                    return True
            # Removing or splitting a neighbour also replaces edges of a trial site.
            remodelled = {p[1] for p in proposed if p[0] in ("add_node", "delete_node")}
            if any((s in remodelled and t in locked) or (t in remodelled and s in locked)
                   for e in self.edges for s, t in [(self.nodes[e.source].uid, self.nodes[e.target].uid)]):
                return True
        return False

    def _reap_neutral(self, *, settled_id=None):
        """Mechanism 3/4, measurable form: a free-capacity addition that never
        earns lifetime credit within its grace window is honestly reaped. This
        is consequence-gated forgetting driven by the seed's own lifetime record
        (not a node-count wall); r_eff>1 carriers are always protected.

        Owner ruling (growth is a black box, no fixed caps): starvation is driven
        by the seed's own lifetime credit + grace window, not a node budget. A
        neutral piece gets its grace window (and the exploration floor) to earn
        credit; if it never differentiates it is reaped. Never reaped just for
        being young. At most one actual reap per step across both callers."""
        grace = self.growth_state.get("neutral_grace", [])
        if not grace:
            return None
        # A delayed settlement and a growth opportunity can share a clock value.
        for record in reversed(self.growth_state.get("forgotten", ())):
            if record["step"] != self.step_index:
                break
            if record["reason"] == "neutral_reap":
                return None
        due = [g for g in grace if self.step_index - g.get("step", self.step_index) >= GROWTH_GRACE_STEPS]
        if not due:
            return None
        for entry in due:
            if settled_id is not None and entry.get('survival', {}).get('trial_id') != settled_id:
                continue
            birth = entry.get("split") or {}
            uids = birth.get("daughter_uids", [entry.get("uid")])
            tracked = [("delete_node", uid) for uid in uids] if entry["kind"] == "node" else [
                ("parameter", "edges", entry.get("uid"), "weight")]
            if birth.get("parent_uid") is not None:
                tracked.append(("delete_node", birth["parent_uid"]))
            if self._trial_overlap(tracked):
                continue
            decision = neutral_survival.neutral_reap_decision(self, entry, advantage_epsilon=GROWTH_ADV_EPS)
            if entry.get("contact_evidence_expired"):
                decision = "keep"
            if decision != 'hold':
                break
        else:
            return None
        if decision == 'keep':
            grace.remove(entry)
            return None
        proposal = None
        if entry.get("kind") == "node":
            uids = [str(node.uid) for node in self.nodes]
            if str(entry.get("uid")) not in uids:
                grace.remove(entry)
                return None
            index = uids.index(str(entry.get("uid")))
            indices = [i for i, n in enumerate(self.nodes)
                       if n.uid in (entry.get("split") or {}).get("daughter_uids", [entry.get("uid")])]
            if any(self._node_r_eff(i) > 1.0 for i in indices):
                grace.remove(entry)  # bistable carrier: protected forever
                return None
            lifetime = self.growth_state.get("lifetime", {})
            credits = [lifetime.get(uid, {}).get("credit", 0.0) for uid in uids]
            mean_credit = sum(credits) / max(1, len(credits))
            mine = max(credits[i] for i in indices)
            record = entry.get("survival") or {}
            if "pair_work" in record and record["pair_work"] != self._split_work(entry["split"]):
                grace.remove(entry)
                return None
            if decision != 'reap' and mine > CREDIT_ALIVE_EPS and mine > GROWTH_NEUTRAL_CREDIT_FRACTION * mean_credit:
                grace.remove(entry)  # it differentiated: keep
                return None
            if _u01(self.config.seed, "reap.floor", "node", str(entry.get("uid")),
                    self.step_index) < self.config.growth_reap_explore_floor:
                entry["step"] = self.step_index  # exploration floor: renewed window
                return None
            proposal = self.propose_rewrite(
                [{"op": "delete_node", "node": self.nodes[index].node_id}])
        elif entry.get("kind") == "edge":
            edge = next((e for e in self.edges if e.uid == entry.get("uid")), None)
            if edge is None:
                grace.remove(entry)
                return None
            if decision != 'reap' and abs(edge.weight) > 1e-6:
                grace.remove(entry)  # ongoing learning made it real: keep
                return None
            if _u01(self.config.seed, "reap.floor", "edge", entry.get("source"),
                    entry.get("target"), self.step_index) < self.config.growth_reap_explore_floor:
                entry["step"] = self.step_index  # exploration floor: renewed window
                return None
            proposal = self.propose_rewrite(
                [{"op": "disconnect", "source": edge.source, "target": edge.target}])
        else:
            grace.remove(entry)
            return None
        try:
            birth = entry.get("split")
            if birth and decision in ("ordinary", "reap") and self.node_count > 1:
                # Match the operation whose consequence was scored: retire the
                # child AND return the parent's borrowed share, exactly once.
                if self._apply_undo(birth) is False:
                    grace.remove(entry)
                    return None
                if "daughter_uids" in birth:
                    self._record_split_lineage(birth, "reaped")
                self.rewrite_count += 1
                self._invalidate_delayed_credit([{"kind": "delete_node", "uid": birth["new_uid"]}])
            else:
                self.rewrite_candidate(proposal, in_place=True)
        except ValueError:
            grace.remove(entry)
            return None
        self.growth_state.setdefault("forgotten", []).append(
            {"step": self.step_index, **{k: v for k, v in entry.items() if k != "step"},
             "reason": "neutral_reap"})
        current = self.growth_state.get("neutral_grace", [])
        if entry in current:
            current.remove(entry)
        return proposal

    def _reject_growth_draw(self, proposal, draw, reason):
        self.settle_growth_policy([draw], None)
        self.record_growth_result(proposal, accepted=False, reason=reason)
        self._emit_growth_event("trial_rejected", draw["draw_id"], owner_uid=draw["owner_uid"], reason=reason)

    def develop(self):
        """Give one cell a growth opportunity and check for due neutral births."""
        if self.pending or self.step_index % GROWTH_INTERVAL != 0:
            return
        self._develop_trial()
        # A trial started this step already reserves its sites against reaping.
        self._reap_neutral()

    def _develop_trial(self):
        """Only the scheduled cell's own situation can initiate a proposal."""
        buffer = self.growth_state.get("exp_buffer", [])
        if not buffer:
            return  # no real experience yet
        actor = (self.step_index // GROWTH_INTERVAL - 1) % self.node_count
        node = self.nodes[actor]
        site = self.growth_state.setdefault("lifetime", {}).setdefault(str(node.uid), {"credit": 0.0})
        observed = site.get("growth_contact", {})
        # An unexpected contact can prompt an attempt, never pay for keeping it.
        signal = site.get("contact_error", 0.0) + site.get("recent_credit", 0.0)
        floor = self.config.exploration
        chance = law.initiative(signal, floor)
        site["opportunities"] = site.get("opportunities", 0) + 1
        initiate = _u01(self.config.seed, "initiate", self.step_index, node.uid) < chance
        proposal, draw = self.draw_rewrite(self.config.proposal_pool, actor=actor) if initiate else (None, None)
        # Retain losses until a policy actually sees them.
        if proposal is not None:
            observed.pop("lost_edges", None)
            observed.pop("lost_neighbors", None)
        if not initiate:
            return
        site["initiations"] = site.get("initiations", 0) + 1
        if proposal is None:
            return

        # Get or create seat registry (lazy init on first develop)
        if "seat_registry" not in self.growth_state:
            from seed.seat import SeatRegistry
            self.growth_state["seat_registry"] = SeatRegistry(seed=self.config.seed)
        seat_registry = self.growth_state["seat_registry"]

        # Extract position for credit tracking (core resolves uid-addressed ops)
        position = growth_policy.extract_position_from_proposal(proposal, self)
        if position is None:
            self._reject_growth_draw(proposal, draw, "invalid")
            return

        positions = growth_policy.operation_positions(proposal, self)
        if self._trial_overlap(positions):
            self._reject_growth_draw(proposal, draw, "overlapping_trial")
            return
        undo = []
        before_parameters = {tuple(path) for path in self._parameter_descriptors()}
        try:
            self.rewrite_candidate(proposal, in_place=True, undo=undo)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError, StopIteration):
            self._reject_growth_draw(proposal, draw, "invalid")
            return
        until = self.step_index + GROWTH_GRACE_STEPS
        probation = self.growth_state.setdefault("probation", [])
        probation.append({"initiator_uid": node.uid, "position": list(position), "positions": positions,
                          "kind": proposal.operations[0]["op"] if len(proposal.operations) == 1 else "joint",
                          "ops": proposal.operations, "birth_step": self.step_index,
                          "until_step": until, "undo": undo,
                          "credit": 0.0, "draw": draw,
                          "new_parameters": [path for path in self._parameter_descriptors()
                                             if tuple(path) not in before_parameters]})
        if len(undo) == 1 and "daughter_uids" in undo[0]:
            draw["daughter_policies"] = [[uid, self._inherit_growth_policy(node.uid, uid)]
                                         for uid in undo[0]["daughter_uids"]]
            probation[-1]["identity"] = self._delayed_piece_identity(undo)
        write_trial.begin(self, probation[-1])
        for pos, op in zip(positions, proposal.operations):
            seat_registry.get_or_create_seat(_tuple_key(pos), op["op"])

        family = self._op_family(proposal)
        self.record_growth_result(proposal, accepted=True, reason="local")
        self.growth_state["recent"][-1]["initiator_uid"] = node.uid
        self.growth_state.setdefault("families", {}).setdefault(
            family, {"delta": 0.0, "attempts": 0})
        self.growth_state["families"][family]["attempts"] += 1
        if self.growth_observer is not None:
            new_uids = [uid for item in undo for uid in
                        (item.get("daughter_uids") or [item.get("new_uid")]) if uid is not None]
            self._emit_growth_event("trial_started", draw["draw_id"], owner_uid=node.uid,
                                    positions=positions, until_step=until, new_uids=new_uids)

    def _capture_undo(self, op):
        """C10 精确局部 undo 数据（轻量，变更前捕获；非全身快照，避免嵌套递归）。"""
        kind = op.get("op")
        if kind == "parameter":
            field, key = op["field"], op["key"]
            if field in ("nodes", "edges"):
                items = self.nodes if field == "nodes" else self.edges
                attr = "bias" if field == "nodes" else "weight"
                item = next(x for x in items if x.uid == key)
                old = getattr(item, attr)
                new = self._weight(op["value"])
                return {"kind": kind, "field": field, "key": key, "attr": attr,
                        "old": old, "new": new, "delta": new - old}
            container = getattr(self, field)
            if "index" in op:
                target = container[key]
                if "source" in op:
                    target = target[op["source"]]
                old = target[op["index"]]
                new = self._weight(op["value"])
                return {"kind": kind, "field": field, "key": key, "index": op["index"],
                        "source": op.get("source"), "node_uid": self.nodes[op["index"]].uid,
                        "old": old, "new": new, "delta": new - old}
            if "source" in op:
                old = container[key][op["source"]]
                new = self._weight(op["value"])
                return {"kind": kind, "field": field, "key": key, "source": op["source"],
                        "old": old, "new": new, "delta": new - old}
            old = container[key]
            new = self._weight(op["value"])
            return {"kind": kind, "field": field, "key": key, "old": old,
                    "new": new, "delta": new - old}
        if kind == "program":
            item = self.nodes[op["node"]]
            return {"kind": kind, "uid": item.uid, "program": copy.deepcopy(item.program),
                    "machine_state": copy.deepcopy(item.machine_state),
                    "machine_inputs": copy.deepcopy(item.machine_inputs),
                    "machine_refs": copy.deepcopy(item.machine_refs)}
        if kind == "rule":
            return {"kind": kind, "name": op["name"], "old": copy.deepcopy(self.rules.get(op["name"]))}
        if kind == "learning_program":
            return {"kind": kind, "program": copy.deepcopy(self.learning_program),
                    "state": copy.deepcopy(self.learning_state), "inputs": copy.deepcopy(self.learning_inputs),
                    "refs": copy.deepcopy(self.learning_refs), "paths": copy.deepcopy(self.learning_paths),
                    "values": copy.deepcopy(self.learning_values)}
        if kind == "learning":
            return {"kind": kind, "field": op["field"], "old": getattr(self.config, op["field"])}
        if kind == "experience":
            model = self.memory.get("experience_model", {})
            fields_ = (("program", "program_memory", "program_fuel", "program_capacity")
                       if op["field"] == "program" else (op["field"],))
            return {"kind": kind, "fields": {key: copy.deepcopy(model[key])
                                              for key in fields_ if key in model},
                    "keys": list(fields_)}
        if kind == "memory":
            return {"kind": kind, "key": op["key"], "existed": op["key"] in self.memory,
                    "old": copy.deepcopy(self.memory.get(op["key"]))}
        if kind == "connect":
            return {"kind": kind}  # new_uid 在生效后补记（按 uid 撤回，索引漂移不失效）
        if kind == "disconnect":
            removed = [{"s_uid": self.nodes[e.source].uid, "t_uid": self.nodes[e.target].uid,
                        "weight": e.weight, "trace": e.trace, "uid": e.uid}
                       for e in self.edges if (e.source, e.target) == (op["source"], op["target"])]
            return {"kind": kind, "edges": removed}
        if kind == "add_node":
            idx = op.get("parent", self.rewrite_count % self.node_count)
            if not 0 <= idx < self.node_count:
                raise ValueError("missing split parent")
            return {"kind": kind, "parent_uid": self.nodes[idx].uid}
        if kind == "delete_node":
            idx = op["node"]
            node = self.nodes[idx]
            incident = [{"s_uid": self.nodes[e.source].uid, "t_uid": self.nodes[e.target].uid,
                         "weight": e.weight, "trace": e.trace, "uid": e.uid}
                        for e in self.edges if idx in (e.source, e.target)]
            return {"kind": kind, "node": asdict(node), "uid": node.uid, "edges": incident,
                    "pred_w": {c: v[idx] for c, v in self.prediction_weights.items()},
                    "input_w": {c: v[idx] for c, v in self.input_weights.items()},
                    "gate_w": {c: v[idx] for c, v in self.gate_weights.items()},
                    "cond_w": {c: {a: vec[idx] for a, vec in eff.items()}
                               for c, eff in self.conditional_effects.items()}}
        return {"kind": kind}

    def _split_node(self, birth):
        idx = next(i for i, node in enumerate(self.nodes) if node.uid == birth["parent_uid"])
        mother = self.nodes[idx]
        if mother.machine_state and not mother.machine_state["halted"]:
            raise ValueError("cannot fork an unfinished computation")
        path = mother.contact_path
        occupied = [n.contact_path for n in self.nodes]
        occupied.extend(u["node"].get("contact_path", "")
                        for entry in self.growth_state.get("probation", ())
                        for u in entry.get("undo", ()) if u["kind"] == "delete_node")
        paths = contact.daughter_paths(path, occupied)

        right = self.node_count
        daughters = []
        for i, part in zip((idx, right), paths):
            child = copy.deepcopy(mother)
            child.node_id, child.uid = i, self._alloc_uid()
            child.parent_uid, child.contact_path = mother.uid, part
            child.machine_inputs, child.machine_refs = {}, None
            child.nerve_forecast = None
            child.phase = law.daughter_phase(mother.phase, _u01(self.config.seed, "cell.phase", child.uid))
            daughters.append(child)
        self.nodes[idx] = daughters[0]
        self.nodes.append(daughters[1])
        for child in daughters:
            self._inherit_growth_policy(mother.uid, child.uid)
        self.previous_state.append(self.previous_state[idx])
        self.contribution_ema[idx] = 0.0
        self.contribution_ema.append(0.0)
        for rows in (self.input_weights, self.gate_weights):
            for values in rows.values():
                values.append(values[idx])
        readout_shares = []
        for output, action, values in self._split_readouts():
            port = output if action is None else action
            owners = [i for i, part in enumerate(paths) if contact.touches(part, port)]
            if contact.touches(path, port):
                readout_shares.append([output, action, owners])
                if len(owners) == 2:
                    values[idx] = law.share(values[idx], len(owners))
            # A non-contacting slot carries the inherited weight as latent work.
            values.append(values[idx])

        keep = [idx not in (e.source, e.target) for e in self.edges]
        edges = [e for e, untouched in zip(self.edges, keep) if untouched]
        families = []
        for e, untouched in zip(self.edges, keep):
            if untouched:
                continue
            family = []
            for s in (idx, right) if e.source == idx else (e.source,):
                for t in (idx, right) if e.target == idx else (e.target,):
                    uid = self._alloc_uid()
                    edges.append(Edge(s, t, law.share(e.weight, 2 if e.source == idx else 1), uid=uid))
                    family.append(uid)
            families.append(family)
        self.edges = edges
        birth.update(new_uid=daughters[1].uid, daughter_uids=[n.uid for n in daughters],
                     parent_contact_path=path, daughter_contact_paths=paths, edge_families=families,
                     readout_shares=readout_shares)

        # Dense slot idx is reused, but its old row/column belongs to the retired UID.
        def extend(rows, added, *, node_row=False):
            grown = _elig_add_node(rows, self.node_count, added)
            if isinstance(grown, np.ndarray):
                grown[:, idx] = 0.0
                if node_row:
                    grown[idx, :] = 0.0
            else:
                for row in grown:
                    row[idx] = 0.0
                if node_row:
                    grown[idx] = [0.0] * self.node_count
            return grown

        if self._edge_elig is not None:
            self._edge_elig = extend(_elig_keep_rows(self._edge_elig, keep), sum(map(len, families)))
        if self._bias_elig is not None:
            self._bias_elig = extend(self._bias_elig, 1, node_row=True)
        for name in ("_input_elig", "_gate_elig"):
            rows = getattr(self, name)
            if rows is not None:
                setattr(self, name, {c: extend(r, 1, node_row=True) for c, r in rows.items()})

    def _split_readouts(self):
        for output, values in self.prediction_weights.items():
            yield output, None, values
        for output, effects in self.conditional_effects.items():
            for action, values in effects.items():
                yield output, action, values

    def _split_children(self, birth):
        by_uid = {n.uid: n for n in self.nodes}
        children = [by_uid.get(uid) for uid in birth["daughter_uids"]]
        if (not all(children) or birth["parent_uid"] in by_uid
                or any(n.parent_uid != birth["parent_uid"] or n.contact_path != path
                       for n, path in zip(children, birth["daughter_contact_paths"]))):
            return None
        return children

    def _split_work(self, birth):
        return [neutral_survival._work_fingerprint(self, ["add_node", n.uid])
                for n in self._split_children(birth) or ()]

    def _record_split_lineage(self, birth, event):
        keys = ("parent_uid", "daughter_uids", "parent_contact_path", "daughter_contact_paths")
        record = {k: copy.deepcopy(birth[k]) for k in keys}
        if event != "birth":
            record["survivor_uid"], record["retired_uid"] = birth["daughter_uids"]
        self.growth_state.setdefault("split_lineage", []).append({"step": self.step_index, "event": event, **record})

    def _reunite_split(self, birth):
        children = self._split_children(birth)
        if not children:
            return False
        left, right = children
        if right.machine_state and not right.machine_state["halted"]:
            return False
        l, r = left.node_id, right.node_id
        incident = {e.uid: e for e in self.edges if {l, r} & {e.source, e.target}}
        if set(incident) != {uid for family in birth["edge_families"] for uid in family}:
            return False  # not the same family: never fold foreign work into the undo
        path = birth["parent_contact_path"]
        if any(n.uid not in birth["daughter_uids"] and
               (n.contact_path.startswith(path) or path.startswith(n.contact_path)) for n in self.nodes):
            return False

        shares = {(output, action): owners for output, action, owners in birth["readout_shares"]}
        for output, action, values in self._split_readouts():
            owners = shares.get((output, action))
            if owners is None:
                port = output if action is None else action
                owners = [i for i, n in enumerate(children) if contact.touches(path, port)
                          and contact.touches(n.contact_path, port)]
            if owners:
                values[l] = self._weight(sum(values[(l, r)[i]] for i in owners))
        for table in (self.input_weights, self.gate_weights):
            for values in table.values():
                values[l] = (values[l] + values[r]) / 2.0
        left.bias = (left.bias + right.bias) / 2.0
        left.emission_bias = (left.emission_bias + right.emission_bias) / 2.0
        for axis, models in right.return_models.items():
            if contact.touches(right.contact_path, axis) and contact.touches(path, axis):
                left.return_models[axis] = copy.deepcopy(models)
        left.contact_path = path
        reunited = []
        for family in birth["edge_families"]:
            first = incident[family[0]]  # every family starts on the retained side
            # Undo source partition by summing; undo duplication over targets by averaging.
            scale = 2.0 if first.target == l else 1.0
            reunited.append(Edge(first.source - (first.source > r), first.target - (first.target > r),
                                 self._weight(sum(incident[uid].weight for uid in family) / scale),
                                 uid=self._alloc_uid()))
        self._drop_rewrite_node(r, edge_uids=incident)
        self.edges.extend(reunited)
        if self._edge_elig is not None:
            self._edge_elig = _elig_append_zero_rows(self._edge_elig, self.node_count, len(reunited))
        return True

    def _drop_rewrite_node(self, idx, *, edge_uids=()):
        keep = [idx not in (e.source, e.target) and e.uid not in edge_uids for e in self.edges]
        self.edges = [Edge(e.source - (e.source > idx), e.target - (e.target > idx),
                           e.weight, e.trace, uid=e.uid) for e, k in zip(self.edges, keep) if k]
        self.nodes.pop(idx)
        self.previous_state.pop(idx)
        self.contribution_ema.pop(idx)
        self.default_nodes = None
        self.last_credit = None
        self.last_parameter_credit = {}
        for table in (self.input_weights, self.gate_weights):
            for values in table.values():
                values.pop(idx)
        for _, _, values in self._split_readouts():
            values.pop(idx)
        for i, node in enumerate(self.nodes):
            node.node_id = i
        if self._bias_elig is not None:
            self._bias_elig = _elig_drop_node(self._bias_elig, idx)
        for name in ("_input_elig", "_gate_elig"):
            rows = getattr(self, name)
            if rows is not None:
                setattr(self, name, {c: _elig_drop_node(r, idx) for c, r in rows.items()})
        if self._edge_elig is not None:
            self._edge_elig = _elig_drop_node(_elig_keep_rows(self._edge_elig, keep), idx, drop_row=False)

    def _apply_undo(self, u):
        """C10 精确局部撤回（恢复变更前局部结构/值，保留其余学习）。"""
        u = experience_fork.detach_undo(u)
        self._program_probe = None
        kind = u["kind"]
        if kind == "parameter":
            field, key = u["field"], u["key"]
            if field in ("nodes", "edges"):
                items = self.nodes if field == "nodes" else self.edges
                item = next((x for x in items if x.uid == key), None)
                if item is not None:
                    current = getattr(item, u["attr"])
                    value = u["old"] if current == u.get("new") else (
                        current - u["delta"] if "delta" in u else u["old"])
                    setattr(item, u["attr"], self._weight(value))
            elif "index" in u:
                # 节点索引槽：按 uid 定位当前位置（并发生长移动索引也不失效）。
                idx = next((i for i, n in enumerate(self.nodes) if n.uid == u.get("node_uid")), None)
                if idx is None:
                    return  # 该节点试用期内已被淘汰：槽不复存在
                target = getattr(self, field)[key]
                if u.get("source") is not None:
                    target = target[u["source"]]
                current = target[idx]
                target[idx] = self._weight(u["old"] if current == u.get("new") else (
                    current - u["delta"] if "delta" in u else u["old"]))
            elif "source" in u:
                target = getattr(self, field)[key]
                current = target[u["source"]]
                target[u["source"]] = self._weight(u["old"] if current == u.get("new") else (
                    current - u["delta"] if "delta" in u else u["old"]))
            else:
                target = getattr(self, field)
                current = target[key]
                target[key] = self._weight(u["old"] if current == u.get("new") else (
                    current - u["delta"] if "delta" in u else u["old"]))
        elif kind == "program":
            item = next((n for n in self.nodes if n.uid == u["uid"]), None)
            if item is not None:
                item.program, item.machine_state, item.machine_inputs = u["program"], u["machine_state"], u["machine_inputs"]
                item.machine_refs = u.get("machine_refs")
        elif kind == "rule":
            if u["old"] is None:
                self.rules.pop(u["name"], None)
            else:
                self.rules[u["name"]] = u["old"]
        elif kind == "learning_program":
            self.learning_program, self.learning_state, self.learning_inputs = u["program"], u["state"], u["inputs"]
            self.learning_refs = u.get("refs")
            self.learning_paths, self.learning_values = u.get("paths"), u.get("values")
        elif kind == "learning":
            config = asdict(self.config)
            config[u["field"]] = u["old"]
            self.config = CoreConfig(**config)
        elif kind == "experience":
            model = dict(self.ensure_experience())
            self.memory['experience_model'] = model
            for key in u["keys"]:
                if key in u["fields"]:
                    model[key] = copy.deepcopy(u["fields"][key])
                else:
                    model.pop(key, None)
        elif kind == "memory":
            if u["existed"]:
                self.memory[u["key"]] = u["old"]
            else:
                self.memory.pop(u["key"], None)
        elif kind == "connect":
            uid = u.get("new_uid")
            pos = next((i for i, e in enumerate(self.edges) if e.uid == uid), None)
            if pos is not None:
                self.edges.pop(pos)
                if self._edge_elig is not None and pos < len(self._edge_elig):
                    keep = [i != pos for i in range(len(self._edge_elig))]
                    self._edge_elig = _elig_keep_rows(self._edge_elig, keep)
        elif kind == "disconnect":
            uid_to_idx = {n.uid: i for i, n in enumerate(self.nodes)}
            for ed in u["edges"]:
                s, t = uid_to_idx.get(ed["s_uid"]), uid_to_idx.get(ed["t_uid"])
                if s is None or t is None or any(e.uid == ed["uid"] for e in self.edges):
                    continue  # 端点已被淘汰或边已存在：不重建
                self.edges.append(Edge(s, t, ed["weight"], ed.get("trace", 0.0), uid=ed["uid"]))
                if self._edge_elig is not None:
                    self._edge_elig = _elig_append_zero_rows(self._edge_elig, self.node_count, 1)
        elif kind == "add_node":
            if "daughter_uids" in u:
                return self._reunite_split(u)
            idx = next((i for i, n in enumerate(self.nodes) if n.uid == u.get("new_uid")), None)
            if idx is None:
                return False
            parent = next((i for i, n in enumerate(self.nodes) if n.uid == u.get("parent_uid")), None)
            if self.node_count <= 1:
                return False
            if self.nodes[idx].machine_state and not self.nodes[idx].machine_state["halted"]:
                return False
            if parent is not None:
                p, c = self.nodes[parent].contact_path, self.nodes[idx].contact_path
                siblings = bool(p and c and p[:-1] == c[:-1] and p[-1] != c[-1])

                def reunite(now, original):
                    half = original / 2.0
                    return original if now == half else self._weight(now + (original - half))

                for ch, old in u["prediction"].items():
                    if ch in self.prediction_weights:
                        v = self.prediction_weights[ch]
                        owner = idx if siblings and contact.touches(c, ch) else parent
                        v[parent] = reunite(v[owner], old)
                for ch, acts in u["conditional"].items():
                    for a, old in acts.items():
                        v = self.conditional_effects.get(ch, {}).get(a)
                        if v is not None:
                            owner = idx if siblings and contact.touches(c, a) else parent
                            v[parent] = reunite(v[owner], old)
                out = dict(u["outgoing"])
                for edge in self.edges:
                    if edge.uid in out and edge.source == parent:
                        edge.weight = reunite(edge.weight, out[edge.uid])
                if siblings:
                    self.nodes[parent].contact_path = p[:-1]
            self._drop_rewrite_node(idx)
            return True
        elif kind == "delete_node":
            # 局部再生：把被删节点按 uid 追加回来（身份不变），只恢复它自己的权重列与
            # 关联边；邻域在试用期学到的权重原样保留。
            if any(n.uid == u["uid"] for n in self.nodes):
                return  # 已恢复
            node = Node(**u["node"])
            if ("contact_path" not in u["node"] or
                    any(n.contact_path.startswith(node.contact_path) or node.contact_path.startswith(n.contact_path)
                        for n in self.nodes)):
                return False
            idx = self.node_count
            node.node_id = idx
            self.nodes.append(node)
            self.last_credit = None
            self.last_parameter_credit = {}
            self.previous_state.append(node.state)
            self.contribution_ema.append(0.0)
            if self.default_nodes is not None:
                self.default_nodes.append(node.program == DEFAULT_PROGRAM)
            for c, v in self.prediction_weights.items():
                v.append(u["pred_w"][c])
            for c, v in self.input_weights.items():
                v.append(u["input_w"][c])
            for c, v in self.gate_weights.items():
                v.append(u["gate_w"][c])
            for c, eff in self.conditional_effects.items():
                for a, vec in eff.items():
                    vec.append(u["cond_w"][c][a])
            uid_to_idx = {n.uid: i for i, n in enumerate(self.nodes)}
            for ed in u["edges"]:
                s, t = uid_to_idx.get(ed["s_uid"]), uid_to_idx.get(ed["t_uid"])
                if s is None or t is None:
                    continue
                self.edges.append(Edge(s, t, ed["weight"], ed.get("trace", 0.0), uid=ed["uid"]))
            n = self.node_count
            if self._bias_elig is not None:
                self._bias_elig = _elig_add_node(self._bias_elig, n, 1)
            if self._input_elig is not None:
                self._input_elig = {c: _elig_add_node(rows, n, 1)
                                    for c, rows in self._input_elig.items()}
            if self._gate_elig is not None:
                self._gate_elig = {c: _elig_add_node(rows, n, 1)
                                   for c, rows in self._gate_elig.items()}
            if self._edge_elig is not None:
                added = max(0, len(self.edges) - len(self._edge_elig))
                self._edge_elig = _elig_add_node(self._edge_elig, n, added)

    def _clone_for_eval(self, *, copy_memory: bool = False) -> "SeedCore":
        """Lightweight isolated clone for counterfactual trial evaluation.
        Avoids copying O(n^2) traces, growth ledgers, and lifetime experience buffers."""
        clone = SeedCore.__new__(SeedCore)
        clone.config = self.config
        clone._next_uid = self._next_uid
        clone.nodes = [
            Node(node.node_id, state=node.state, bias=node.bias,
                 program=node.program, phase=node.phase, last_wake=node.last_wake,
                 nerve_readout=node.nerve_readout[:], nerve_forecast=copy.deepcopy(node.nerve_forecast),
                 return_models=copy.deepcopy(node.return_models),
                 machine_state=copy.deepcopy(node.machine_state) if node.machine_state is not None else None,
                 machine_inputs=dict(node.machine_inputs) if node.machine_inputs else {},
                 uid=node.uid, emission_bias=node.emission_bias,
                 contact_path=node.contact_path, parent_uid=node.parent_uid,
                 machine_refs=copy.deepcopy(node.machine_refs) if node.machine_refs is not None else None)
            for node in self.nodes
        ]
        clone.edges = [Edge(e.source, e.target, e.weight, e.trace, e.uid) for e in self.edges]
        clone.input_weights = {k: list(v) for k, v in self.input_weights.items()}
        clone.gate_weights = {k: list(v) for k, v in self.gate_weights.items()}
        clone.prediction_weights = {k: list(v) for k, v in self.prediction_weights.items()}
        clone.prediction_bias = dict(self.prediction_bias)
        clone.action_effects = {k: dict(v) for k, v in self.action_effects.items()}
        clone.action_offsets = {k: dict(v) for k, v in self.action_offsets.items()}
        clone.observation_effects = {k: dict(v) for k, v in self.observation_effects.items()}
        clone.conditional_effects = {
            k: {a: list(vec) for a, vec in eff.items()}
            for k, eff in self.conditional_effects.items()
        }
        clone.result_channels = self.result_channels
        clone.rules = {k: list(v) for k, v in self.rules.items()}
        clone.prediction_channels = self.prediction_channels
        clone.result_presence = dict(self.result_presence)
        clone.action_returns = self.action_returns
        clone.action_channels = self.action_channels
        clone.step_index = self.step_index
        clone.neural_clock = self.neural_clock
        clone._state_stepped = self._state_stepped
        clone.last_predictions = dict(self.last_predictions)
        clone.last_logits = dict(self.last_logits)
        clone.last_parameter_credit = {}
        clone.learning_paths = list(self.learning_paths) if self.learning_paths is not None else None
        clone.learning_values = list(self.learning_values) if self.learning_values is not None else None
        clone.last_actions = dict(self.last_actions)
        clone.last_observations = dict(self.last_observations)
        clone.previous_state = list(self.previous_state)
        clone.contribution_ema = list(self.contribution_ema)
        clone._edge_elig = None
        clone._bias_elig = None
        clone._input_elig = None
        clone._gate_elig = None
        clone.default_nodes = list(self.default_nodes) if self.default_nodes is not None else None
        clone.pending = self.pending
        clone.last_error = self.last_error
        clone.last_credit = list(self.last_credit) if self.last_credit is not None else None
        clone.memory = experience_fork.fork_memory(self.memory, copy_memory=copy_memory)
        clone.search_cursor = self.search_cursor
        clone.rewrite_count = self.rewrite_count
        clone.learning_program = copy.deepcopy(self.learning_program) if self.learning_program is not None else None
        clone.learning_state = copy.deepcopy(self.learning_state) if self.learning_state is not None else None
        clone.learning_inputs = dict(self.learning_inputs) if self.learning_inputs else {}
        clone.learning_refs = copy.deepcopy(self.learning_refs) if self.learning_refs is not None else None
        clone.program_actions = dict(self.program_actions)
        clone._program_probe = None
        clone.last_selection = dict(self.last_selection)
        clone.growth_state = {"probation": []}
        return clone

    def _counterfactual_clones(self, undo, *, copy_memory: bool = False):
        """C10 局部反事实克隆对：cur＝当前活体，base＝当前活体施 undo（缺该改动）。
        免拷 O(n^2) 资格迹与历史经验缓冲；克隆不带试用账本防递归。"""
        cur = self._clone_for_eval(copy_memory=copy_memory)
        base = self._clone_for_eval(copy_memory=copy_memory)
        for u in reversed(undo):
            if base._apply_undo(u) is False:
                raise ValueError("birth no longer isolatable")
        return cur, base

    @staticmethod
    def _exp_error(core, exp):
        error, _, _ = core._exp_eval(core, exp)
        return error

    @staticmethod
    def _exp_eval(core, exp, *, learn=False, allow_unscored=False):
        """Evaluate before any optional clone-only learning on this observation.

        An experience may carry a ``sequence`` of {inputs, targets} steps: the
        clone lives through the whole context (sentence/item) and the consequence
        is the mean error over the measured answer steps — a context-carrying,
        whole-item judge, not a context-free adjacent-byte pair.
        """
        seq = exp.get('sequence') or [exp]
        arrival = seq[0].get("arrival")
        if arrival and getattr(core, "_replay_next", None) != arrival[0]:
            core.neural_clock, rows = arrival
            local = {row[0]: row[1:] for row in rows}
            for node in core.nodes:
                if node.uid in local:
                    node.state, node.phase, node.last_wake, model, pending, frame = local[node.uid]
                    if frame and frame[0] == node.program:
                        node.machine_state, node.machine_inputs = copy.deepcopy(frame[1:])
                    else:
                        node.machine_state, node.machine_inputs = None, {}
                    node.machine_refs = None
                    node.nerve_readout, node.nerve_forecast = model[:], copy.deepcopy(pending)
            core._state_stepped = False
        errs = []
        result_logits = {}
        for index, sample in enumerate(seq):
            measured = sample['targets']
            step_learns = learn and not sample.get('score_only', False)
            following = sample.get('next_observations')
            if following is None and not sample.get('score_only') and set(measured) == set(core.prediction_channels):
                following = measured  # complete legacy single-step sensory record
            if following is None and not sample.get('score_only') and index + 1 < len(seq):
                following = seq[index + 1]['inputs']
            if following is None and step_learns:
                raise ValueError('learning comparison requires actual next observations')
            # A raw transition supplies the same presence marker as live I/O.
            # A score-only row may also carry an explicitly delivered objective.
            evidence = following if following is not None else measured
            measured = core._feedback_targets(measured, evidence,
                                              explicit=following is None and sample.get('score_only', False))
            actions = sample.get('actions', exp.get('actions') if len(seq) == 1 else None)
            if actions is None:
                raise ValueError('fixed-action comparison requires the recorded action')
            core.tick(sample['inputs'], forced_actions=actions,
                      traces=step_learns, adapt=False)
            pred = dict(core.last_predictions)
            for channel, marker in core.result_presence.items():
                if channel in measured or (following is not None and following.get(marker) == 1.0):
                    result_logits[channel] = core.last_logits[channel]
            if measured:
                errs.append(sum(abs(measured[k] - pred[k]) for k in measured) / len(measured))
            if following is not None:
                core.learn(following, update=step_learns)
            else:
                core.pending = False  # frozen, unobserved: no invented sensory error
        if not errs and not allow_unscored:
            raise ValueError('comparison has no observed outcome')
        # A later absent result cannot overwrite the last real result's mapping.
        logits = {channel: value for channel, value in core.last_logits.items()
                  if channel not in core.result_presence} | result_logits
        core._replay_next = core.neural_clock
        return (sum(errs) / len(errs) if errs else None), pred, logits

    def _consequence(self, undo, exp):
        """C10 单经历后果反事实：A = error(缺该改动) - error(当前)。A>0 = 有益。"""
        cur, base = self._counterfactual_clones(undo)
        return self._exp_error(base, exp) - self._exp_error(cur, exp)

    def _consequence_multi(self, undo, buf, k=16):
        """C10 多经历后果：返回 (A, mdiff)。恢复既有解（理论 §17.9 joint-4 / 统一保留律），
        非新门控：
        - A = mean error(缺该改动) - error(当前)：误差改善，有益>0。
        - mdiff = mean |pred(缺) - pred(当前)| 跨通道：函数/输出差，改函数漂移>阈值。
        保留律用二者区分中性：|A|<=eps 时，mdiff>GROWTH_LOGIT_EPS=改函数漂移(无意义乱动、
        冲刷旧映射)→回滚；mdiff<=eps=保函数(免费容量)→留。k=16 降噪（硬内容 k=8 噪声太大）。"""
        # Fixed actions compare prediction errors, never policy/action returns.
        exps = buf if buf is self.growth_state.get('val_buffer') else buf[-k:]
        if not exps:
            raise ValueError('comparison has no recorded experience')
        learning_changed = any(item["kind"] in ("learning_program", "learning") for item in undo)
        cur, base = self._counterfactual_clones(undo, copy_memory=learning_changed)
        return self._compare_arms(cur, base, exps, learn=learning_changed)

    def _compare_arms(self, cur, base, exps, *, learn):
        total_a = total_d = 0.0
        n = 0
        for exp in exps:
            b_err, _, b_log = self._exp_eval(base, exp, learn=learn, allow_unscored=True)
            c_err, _, c_log = self._exp_eval(cur, exp, learn=learn, allow_unscored=True)
            if b_err is None:
                continue
            n += 1
            total_a += b_err - c_err
            # mdiff 用 logit 差（pre-tanh）：pred 经 tanh 饱和会掩盖函数变化（理论
            # §17.12"logit 主信号防 tanh 饱和掩盖"），logit 不饱和才测得出改函数漂移。
            keys = set(b_log) | set(c_log)
            if keys:
                total_d += sum(abs(b_log.get(k, 0.0) - c_log.get(k, 0.0)) for k in keys) / len(keys)
        if not n:
            raise ValueError('comparison has no observed outcome')
        return total_a / n, total_d / n

    def _settle_probation(self):
        """C10 后果选择闭环（统一契约法）：每个局部生效的改动按授权目标（预测误差）
        的真实后果裁决——有益留+强化、有害精确撤回、中性留作自由容量；后果回灌提案
        （settle±A＋座位信用），闭合 生长→后果→选择→塑造提案 环。每步调用，期满裁决。"""
        state = self.growth_state
        probation = state.get("probation")
        if getattr(self, "_settling", False):
            return
        # 后果量泛化：优先用验证流（未见内容）；无验证流时退回经历缓冲。
        buf = state.get("val_buffer") or state.get("exp_buffer", [])
        self._settling = True
        try:
            if probation and (buf or self.growth_state.get("contact_evidence_after_step") is not None
                              or any(entry.get("force_revert") or entry.get("choice_grace") for entry in probation)):
                self._settle_probation_inner(state, probation, buf)
            self._settle_delayed_credit(state)
        finally:
            self._settling = False

    def _delayed_piece_identity(self, undo):
        """Identify a still-isolatable birth without freezing its learned weights."""
        if len(undo) != 1:
            return None
        kind, uid = undo[0]["kind"], undo[0].get("new_uid")
        if kind == "connect":
            edge = next((edge for edge in self.edges if edge.uid == uid), None)
            if edge is not None:
                return [kind, uid, self.nodes[edge.source].uid, self.nodes[edge.target].uid]
        elif kind == "add_node":
            node = next((node for node in self.nodes if node.uid == uid), None)
            if node is not None and self.node_count > 1:
                birth = undo[0]
                if "daughter_uids" in birth or ("parent_uid" not in birth and node.parent_uid is not None):
                    children = (self._split_children(birth) if "daughter_uids" in birth else
                                sorted((n for n in self.nodes if n.parent_uid == node.parent_uid),
                                       key=lambda n: n.uid))
                    if not children or len(children) != 2 or children[-1].uid != uid:
                        return None
                    indices = {n.node_id for n in children}
                    edges = sorted(e.uid for e in self.edges if indices & {e.source, e.target})
                    if "edge_families" in birth and set(edges) != {
                            e for family in birth["edge_families"] for e in family}:
                        return None
                    return [kind, uid, [[n.uid, n.parent_uid, n.contact_path,
                                         hashlib.sha256(_canon(n.program)).hexdigest()] for n in children], edges]
                if "parent_uid" in birth and not any(n.uid == birth["parent_uid"] for n in self.nodes):
                    return None
                if not {uid for uid, _ in birth.get("outgoing", ())} <= {e.uid for e in self.edges}:
                    return None
                incident = sorted(e.uid for e in self.edges if node.node_id in (e.source, e.target))
                return [kind, uid, hashlib.sha256(_canon(node.program)).hexdigest(), incident]
        return None

    def _invalidate_delayed_credit(self, edits):
        # Check at edit time too: restoration of an old UID/code does not
        # retroactively make an interrupted trial comparable.
        replaced = {("add_node", u["uid"]) for u in edits if u["kind"] == "program"}
        split_or_removed = {u["parent_uid"] for u in edits if u["kind"] == "add_node"}
        split_or_removed.update(u["uid"] for u in edits if u["kind"] == "delete_node")
        removed_edges = {e["uid"] for u in edits if u["kind"] == "disconnect" for e in u["edges"]}
        replaced.update(("connect", u["key"]) for u in edits
                        if u.get("field") == "edges" and u.get("delta"))
        def changed(entry):
            identity = entry.get("identity")
            return identity and (tuple(identity[:2]) in replaced or any(
                    u.get("parent_uid") in split_or_removed or
                    any(uid in removed_edges for uid, _ in u.get("outgoing", ()))
                    for u in entry["undo"]) or
                                 self._delayed_piece_identity(entry["undo"]) != identity)

        for entry in (*self.growth_state.get("probation", ()), *self.growth_state.get("delayed_credit", ())):
            if changed(entry):
                entry["invalidated"] = True
        for grace in self.growth_state.get("neutral_grace", ()):
            if (birth := grace.get("split")) and (record := grace.get("survival")) and changed({
                    "identity": record.get("identity"), "undo": [birth]}):
                record.update(status="UNKNOWN", unknown_reason="piece_changed")

    def _delayed_prediction_return(self, entry, buf):
        """Signed prediction-loss difference on shared, fixed-action experiences."""
        identity = entry.get("identity")
        if entry.get("unknown_reason") in ("contact_physics_changed", "world_physics_changed"):
            return None, entry["unknown_reason"]
        if not identity or "undo" not in entry:
            return None, "missing_identity"
        if entry.get("invalidated") or self._delayed_piece_identity(entry["undo"]) != identity:
            return None, "piece_changed"
        if entry.get("wires") != self._delayed_credit_wires():
            return None, "channels_changed"
        if not buf:
            return None, "no_comparable_experience"
        try:
            scored = []
            for exp in (buf if buf is self.growth_state.get('val_buffer') else buf[-16:]):
                has_target = False
                for sample in exp.get("sequence") or (exp,):
                    if sample["targets"]:
                        self.validate_goals(sample["targets"])
                        has_target = True
                if has_target:
                    scored.append(exp)
            if not scored:
                return None, "no_comparable_experience"
            result, _ = self._consequence_multi(entry["undo"], scored, k=len(scored))
            return _finite(result), None
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            return None, "no_comparable_experience"

    def _delayed_credit_wires(self):
        return [sorted(channels) for channels in (self.prediction_channels,
                                                 self.action_channels, self.result_channels)]

    def _settle_delayed_credit(self, state):
        ledger = state.get("delayed_credit")
        if not ledger:
            return
        due = [entry for entry in ledger if entry["until_step"] <= self.step_index]
        if not due:
            return
        state["delayed_credit"] = [entry for entry in ledger if self.step_index < entry["until_step"]]
        held = state.get("val_buffer")
        reap_after_settlement = []
        for entry in due:
            buf = held or [exp for exp in state.get("exp_buffer", ())
                           if exp.get("step") is not None
                           and exp["step"] > entry.get("step", self.step_index)]
            result, unknown = self._delayed_prediction_return(entry, buf)
            prediction = result
            choice = self._choice_return(entry, entry.get("step", self.step_index),
                                         entry.get("trial_id"))
            if choice is not None and unknown in ("piece_changed", "missing_identity", "channels_changed",
                                                   "contact_physics_changed", "world_physics_changed"):
                choice = {"status": "UNKNOWN", "reason": unknown, "advantage": None}
            use_choice = choice is not None and choice["status"] == "APPLIED"
            if use_choice:
                result, unknown = choice["advantage"], None
            neutral_survival.settle_neutral_return(self, entry, result, unknown)
            if unknown is None:
                for grace in state.get("neutral_grace", ()):
                    record = grace.get("survival") or {}
                    birth = grace.get("split") or {}
                    if (record.get("trial_id") == entry.get("trial_id") and record.get("status") == "APPLIED"
                            and "daughter_uids" in birth):
                        record["pair_work"] = self._split_work(birth)
            identity = entry.get("identity")
            name = identity[0] if identity else "other"
            receipt = {"step": self.step_index, "category": name, "cost": 0.0,
                       "reason": "delayed_credit" if unknown is None else "delayed_credit_unknown",
                       "score_kind": "choice_ips" if use_choice else "prediction_fixed_actions",
                       "prediction_advantage": prediction,
                       "trial_id": entry.get("trial_id"), "identity": identity,
                       "status": "UNKNOWN" if unknown else "APPLIED"}
            if choice is not None:
                receipt["choice"] = choice
            if unknown:
                receipt["unknown_reason"] = unknown
            else:
                receipt.update(accepted=True, before=0.0, after=result)
            draw = entry.get("policy_draw")
            if draw is not None and list(draw["draw_id"]) == entry.get("trial_id"):
                birth = entry["undo"][0] if draw.get("daughter_policies") else None
                policy_receipt = self.settle_growth_policy([draw], result if unknown is None else None, birth=birth)
                receipt["local_policy_return"] = policy_receipt["return"]
                receipt["local_policy_targets"] = policy_receipt.get("targets", [])
            state["recent"] = [*state.get("recent", []), receipt][-GROWTH_RECENT:]
            self._emit_growth_event("delayed_settled", entry.get("trial_id"), receipt=receipt)
            if unknown is not None or result is None or abs(result) <= GROWTH_ADV_EPS:
                continue
            family = state.setdefault("families", {}).setdefault(name, {"delta": 0.0, "attempts": 0})
            family["delta"] += result
            if entry.get("trial_id"):
                reap_after_settlement.append(entry["trial_id"])
        # All due comparisons and draw credits finish against the body that
        # earned them before any birth is reaped.
        for trial_id in reap_after_settlement:
            if self._reap_neutral(settled_id=trial_id) is not None:
                break

    def _settle_probation_inner(self, state, probation, buf):
        seat = state.get("seat_registry")
        remaining = []
        retryable_choice = {"no_realized_overlap", "inconclusive_sign"}
        for entry in probation:
            grace = entry.get("choice_grace")
            boundary = entry.get("evidence_after_step")
            before_deadline = self.step_index < entry.get("until_step", 0)
            if before_deadline:
                rows = state.get("choice_log", ())
                new_feedback = rows and rows[-1]["step"] == self.step_index - 1
                if grace is None or (boundary is None and not new_feedback
                                     and not (entry.get("force_revert") or entry.get("invalidated"))):
                    remaining.append(entry)
                    continue
            births = [u for u in entry["undo"] if u["kind"] == "add_node"]
            removing = {u["new_uid"] for u in births}
            if any(n.uid in removing and n.machine_state and not n.machine_state["halted"] for n in self.nodes):
                remaining.append(entry)  # local undo must not discard a running continuation
                continue
            ops = entry.get("ops", [])
            choice = None
            missing = None
            score_kind = "prediction_fixed_actions"
            experiences = buf if boundary is None else [e for e in buf if e.get("step", -1) > boundary]
            if entry.get("force_revert"):
                advantage, mapping_diff = -1.0, 1.0
                score_kind = "invalid_program"
                getattr(self, '_write_trials', {}).pop(tuple(entry['draw']['draw_id']), None)
            elif entry.get("invalidated") or ("identity" in entry and
                    (not entry["identity"] or self._delayed_piece_identity(entry["undo"]) != entry["identity"])):
                advantage, mapping_diff = 0.0, 0.0
                score_kind, missing = "invalid_comparison", "piece_changed"
            elif grace is not None:
                advantage, mapping_diff = 0.0, grace["mapping_diff"]
                score_kind = "choice_ips"
                if boundary is None:
                    choice = self._choice_return(entry, entry["birth_step"], entry["draw"]["draw_id"])
                if choice is None or choice["status"] == "UNCHANGED":
                    missing = "choice_evidence_interrupted"
                elif before_deadline and choice.get("reason") in retryable_choice:
                    remaining.append(entry)
                    continue
            elif not experiences:
                advantage, mapping_diff = 0.0, 0.0
                score_kind, missing = "invalid_comparison", "no_comparable_experience"
            else:
                if write_trial.edits_writes(entry['undo']):
                    comparison, missing = write_trial.finish(self, entry)
                    advantage, mapping_diff = comparison or (0.0, 0.0)
                    score_kind = 'future_writes_then_selection'
                else:
                    try:
                        advantage, mapping_diff = self._consequence_multi(entry["undo"], experiences)
                    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
                        advantage, mapping_diff = 0.0, 0.0
                        score_kind, missing = 'invalid_comparison', 'incomparable_selection'
                start = entry.get("birth_step", self.step_index)
                choice = self._choice_return(entry, max(start, boundary + 1) if boundary is not None else start,
                                             entry["draw"]["draw_id"])
            prediction = (advantage if not missing and score_kind in (
                'prediction_fixed_actions', 'future_writes_then_selection') else None)
            if grace is not None and score_kind == "choice_ips":
                prediction = grace["prediction_advantage"]
            if score_kind == 'future_writes_then_selection':
                trial_id = entry['draw']['draw_id']
                rows = [r for r in state.get('choice_log', ()) if r.get('readout_law') == READOUT_LAW
                        and list(trial_id) in r.get('from_birth_write_trials', ())]
                choice = (choice_evidence.compare(rows, trial_id, entry['birth_step'], entry['until_step'])
                          if getattr(self, '_choice_enabled', False) else None)
            if choice is not None and choice["status"] == "APPLIED":
                advantage = choice["advantage"]
                score_kind = "choice_ips"
                missing = None
            sign = law.verdict(advantage, GROWTH_ADV_EPS)
            beneficial, harmful = sign > 0, sign < 0
            no_evidence = (missing is not None or (choice is not None and choice["status"] == "UNKNOWN"
                           and not (beneficial or harmful)))
            live_paths = {tuple(path) for path in self._parameter_descriptors()}
            new_dof = any(tuple(path) in live_paths for path in entry.get("new_parameters", []))
            drift = mapping_diff > GROWTH_LOGIT_EPS
            revert = law.retire(sign, new_dof, drift, missing is not None, grace is not None and no_evidence)
            # An observed choice difference belongs to the effect, not the edit kind.
            # Write-rule trials have a separate attributable-feedback window.
            if (grace is None and boundary is None and revert and score_kind == "prediction_fixed_actions"
                    and missing is None
                    and choice is not None and choice["status"] == "UNKNOWN"
                    and choice.get("reason") in retryable_choice and choice["disagreements"]):
                deadline = entry["birth_step"] + DELAYED_CREDIT_STEPS
                if self.step_index < deadline:
                    # Keep the original local undo reservation and draw. Only
                    # new real action feedback can earn credit in this window.
                    entry["choice_grace"] = {"prediction_advantage": prediction, "mapping_diff": mapping_diff}
                    entry["until_step"] = deadline
                    remaining.append(entry)
                    self._emit_growth_event("trial_extended", entry["draw"]["draw_id"],
                                            until_step=deadline, reason=choice["reason"])
                    continue
            draw = entry["draw"]
            owner = draw.get("owner_uid")
            owned_draw = owner is not None and owner == entry.get("initiator_uid")
            defer_draw = False
            if revert:
                for undo in reversed(entry["undo"]):
                    if self._apply_undo(undo) is False:
                        revert, no_evidence, missing = False, True, "undo_not_isolatable"
                    elif "daughter_uids" in undo:
                        self._record_split_lineage(undo, "withdrawn")
                self._invalidate_delayed_credit(entry["undo"])
            elif not beneficial and new_dof:
                delayed = {
                    "step": self.step_index,
                    "until_step": self.step_index + DELAYED_CREDIT_STEPS,
                    "trial_id": list(draw["draw_id"]),
                    "undo": copy.deepcopy(entry["undo"]),
                    "wires": self._delayed_credit_wires(),
                    "identity": self._delayed_piece_identity(entry["undo"])}
                defer_draw = owned_draw and boundary is None and delayed["identity"] is not None
                if defer_draw:
                    delayed["policy_draw"] = draw
                state.setdefault("delayed_credit", []).append(delayed)
                neutral_survival.register_neutral_grace(self, delayed)
            # Retiring a neutral edit is not a measured loss. Invalid programs
            # still revert immediately but have no measured task return.
            if score_kind == "invalid_program":
                no_evidence = True
            result = advantage if (beneficial or harmful) and not no_evidence else 0.0
            positions = entry.get("positions", [entry["position"]])
            if seat is not None and not no_evidence and not any("daughter_uids" in u for u in births):
                for position in positions:
                    seat.update_seat_after_trial(position=_tuple_key(position), accepted=not revert,
                                                 delta=result / len(positions), credit=0.0,
                                                 r_eff=0.0, error=state.get("error_ema", 0.0))
            policy_receipt = {}
            if owned_draw and not defer_draw:
                # Participation is a feature, not a reward. Use the signed
                # return from this exact trial, never a change in |credit|.
                birth = entry["undo"][0] if draw.get("daughter_policies") else None
                policy_receipt = self.settle_growth_policy(
                    [draw], advantage if not no_evidence and boundary is None else None, birth=birth)
            elif not owned_draw:
                # The old shared policy's UID is not any cell's identity.
                draw["status"] = "UNKNOWN"
            reason = ("harmful_revert" if harmful else "neutral_revert") if revert else (
                "beneficial" if beneficial else "neutral")
            if score_kind == "invalid_program":
                reason = "invalid_program_revert"
            elif no_evidence:
                reason = "choice_unknown_expired" if revert else "choice_unknown"
                if missing:
                    reason = 'comparison_unknown_expired' if revert else 'comparison_unknown'
            self.record_growth_result(ops, accepted=not revert, reason=reason,
                                      before_score=None if no_evidence else 0.0,
                                      after_score=None if no_evidence else result)
            receipt = state['recent'][-1]
            if "initiator_uid" in entry:
                receipt["initiator_uid"] = entry["initiator_uid"]
            if entry.get("kind") == "add_node":
                birth = entry["undo"][0]
                receipt["comparison"] = ("current_body_with_daughter_shares_reunited" if "daughter_uids" in birth
                                         else "current_body_with_parent_share_restored")
            if boundary is not None:
                receipt["evidence_after_step"] = boundary
            receipt.update(score_kind=score_kind, prediction_advantage=prediction,
                           trial_id=list(draw['draw_id']), positions=copy.deepcopy(positions),
                           mapping_diff=None if missing else mapping_diff,
                           local_policy_return=policy_receipt.get("return"),
                           local_policy_targets=policy_receipt.get("targets", []),
                           local_policy_deferred=defer_draw)
            if choice is not None:
                receipt['choice'] = choice
            if write_trial.edits_writes(entry['undo']):
                receipt['observed_transitions'] = entry.get('observed_transitions', 0)
            if missing:
                receipt.update(status='UNKNOWN', unknown_reason=missing)
            elif grace is not None and no_evidence and choice is not None:
                receipt.update(status='UNKNOWN', unknown_reason=choice['reason'])
            for op in ops:
                name = (f"parameter.{op.get('field', '?')}" if op.get("op") == "parameter"
                        else op.get("op", "other"))
                family = state.setdefault("families", {}).setdefault(name, {"delta": 0.0, "attempts": 0})
                family["delta"] += result / len(ops)
            self._emit_growth_event("trial_settled", draw["draw_id"], receipt=receipt)
        state["probation"] = remaining

    # ── clean serialization (continuity; plain dict, JSON-safe) ───────────────
    def _serialize_growth_state(self) -> dict:
        """Serialize growth_state with SeatRegistry converted to dict.

        Returns:
            JSON-safe dict with seat_registry serialized
        """
        state = copy.deepcopy(self.growth_state)
        if "seat_registry" in state:
            from seed.seat import SeatRegistry
            registry = state["seat_registry"]
            if isinstance(registry, SeatRegistry):
                state["seat_registry"] = registry.to_dict()

        def plain(value):
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            return value

        return plain(state)

    def state_dict(self, *, include_traces: bool = True, include_growth: bool = True) -> dict:
        """Snapshot the whole living seed as one plain, JSON-safe dict.

        Trace cells are tagged for JSON (a wide (mantissa, exponent) cell becomes
        a 2-list); no frozen view / digest scaffolding. RNG is not stored: the
        seed's randomness is a pure function of config.seed, step_index and the
        serialized counters, so restoring them restores it exactly.

        include_traces=False omits the O(n^2) eligibility traces — used by the
        consequence counterfactual, whose forward error is trace-independent.
        """
        state = {
            "config": asdict(self.config),
            "next_uid": self._next_uid,
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
            "input_weights": self.input_weights,
            "gate_weights": self.gate_weights,
            "prediction_weights": self.prediction_weights,
            "prediction_bias": self.prediction_bias,
            "action_effects": self.action_effects,
            "action_offsets": self.action_offsets,
            "choice_law": READOUT_LAW,
            "result_presence": dict(self.result_presence),
            "action_returns": copy.deepcopy(self.action_returns),
            "observation_effects": self.observation_effects,
            "conditional_effects": self.conditional_effects,
            "result_channels": list(self.result_channels),
            "rules": self.rules,
            "prediction_channels": list(self.prediction_channels),
            "action_channels": list(self.action_channels),
            "step_index": self.step_index,
            "neural_clock": self.neural_clock,
            "state_stepped": self._state_stepped,
            "last_predictions": self.last_predictions,
            "last_logits": self.last_logits,
            "last_parameter_credit": [[list(path), value] for path, value in self.last_parameter_credit.items()],
            "learning_paths": self.learning_paths,
            "learning_values": self.learning_values,
            "last_actions": self.last_actions,
            "last_observations": self.last_observations,
            "previous_state": self.previous_state,
            "contribution_ema": self.contribution_ema,
            "edge_eligibility": _encode_rows(self._edge_elig) if include_traces else None,
            "bias_eligibility": _encode_rows(self._bias_elig) if include_traces else None,
            "input_eligibility": (None if not include_traces or self._input_elig is None
                                  else {c: _encode_rows(rows)
                                        for c, rows in self._input_elig.items()}),
            "gate_eligibility": (None if not include_traces or self._gate_elig is None
                                 else {c: _encode_rows(rows)
                                       for c, rows in self._gate_elig.items()}),
            "default_nodes": self.default_nodes,
            "pending": self.pending,
            "last_error": self.last_error,
            "last_credit": self.last_credit,
            "memory": self.memory,
            "search_cursor": self.search_cursor,
            "rewrite_count": self.rewrite_count,
            "learning_program": self.learning_program,
            "learning_state": self.learning_state,
            "learning_inputs": self.learning_inputs,
            "learning_refs": self.learning_refs,
            "program_actions": self.program_actions,
            "program_probe": copy.deepcopy(self._program_probe),
            "last_selection": self.last_selection,
            "growth_state": self._serialize_growth_state() if include_growth else {},
        }
        if self.pending:
            state["local_readout"] = self._action_readout()
        return copy.deepcopy(state)

    @classmethod
    def from_state_dict(cls, state: dict) -> "SeedCore":
        core = cls.__new__(cls)
        core.load_state_dict(state)
        return core

    @staticmethod
    def _fill_legacy_contact_paths(nodes):
        missing = sorted((n for n in nodes if "contact_path" not in n), key=lambda n: n["uid"])
        if not missing:
            return False
        for node in nodes:
            frame = node.get("machine_state")
            if frame and not frame["halted"]:
                raise ValueError("unfinished cell VM frame is incompatible with contact migration")
            node["machine_inputs"], node["machine_refs"] = {}, None
        if len(missing) == len(nodes):
            paths = contact.initial_paths(len(nodes))
        else:
            occupied = [n["contact_path"] for n in nodes if "contact_path" in n]
            free = []
            stack = [""]
            while stack:
                p = stack.pop()
                if any(p.startswith(q) for q in occupied):
                    continue
                if any(q.startswith(p) for q in occupied):
                    stack.extend((p + "1", p + "0"))
                else:
                    free.append(p)
            if not free:
                raise ValueError("missing contact path but the existing paths cover the surface")
            paths = (free if len(free) >= len(missing) else
                     free[:-1] + [free[-1] + p for p in contact.initial_paths(len(missing) - len(free) + 1)])
        for node, path in zip(missing, paths):
            node["contact_path"] = path
        return True

    def load_state_dict(self, state: dict) -> None:
        state = copy.deepcopy(state)
        legacy_contact = self._fill_legacy_contact_paths(state["nodes"])
        if legacy_contact:
            for entry in state["growth_state"].get("probation", ()):
                for u in entry["undo"]:
                    vm = u if u["kind"] == "program" else u.get("node") if u["kind"] == "delete_node" else None
                    if vm is not None:
                        frame = vm.get("machine_state")
                        if frame and not frame["halted"]:
                            raise ValueError("unfinished cell VM undo frame is incompatible with contact migration")
                        vm["machine_inputs"], vm["machine_refs"] = {}, None
        # Drop obsolete config keys (removed growth caps) so older checkpoints
        # still load — schema evolution, not a behaviour shim.
        known = {f.name for f in fields(CoreConfig)}
        self.config = CoreConfig(**{k: v for k, v in state["config"].items() if k in known})
        self._next_uid = state["next_uid"]
        self.nodes = [Node(**node) for node in state["nodes"]]
        self.edges = [Edge(**edge) for edge in state["edges"]]
        self.input_weights = state["input_weights"]
        self.gate_weights = state["gate_weights"]
        self.prediction_weights = state["prediction_weights"]
        self.prediction_bias = state["prediction_bias"]
        self.action_effects = state["action_effects"]
        # Legacy action_effects are still addressable by old VM programs but
        # were dormant in the contact-local readout. Do not activate them here.
        self.action_offsets = (state["action_offsets"] if "action_offsets" in state else
                               {ch: dict.fromkeys(effects, 0.0) for ch, effects in self.action_effects.items()})
        self.observation_effects = state["observation_effects"]
        self.conditional_effects = state["conditional_effects"]
        self.result_channels = tuple(state["result_channels"])
        self.rules = state["rules"]
        self.prediction_channels = tuple(state["prediction_channels"])
        self.action_channels = tuple(state["action_channels"])
        self.step_index = state["step_index"]
        self.neural_clock = state["neural_clock"]
        self._state_stepped = state["state_stepped"]
        self.last_predictions = state["last_predictions"]
        self.last_logits = state.get("last_logits", {})
        self.last_parameter_credit = {tuple(path): value for path, value in state.get("last_parameter_credit", [])}
        self.learning_paths = state.get("learning_paths")
        self.learning_values = state.get("learning_values")
        self.last_actions = state["last_actions"]
        self.last_observations = state["last_observations"]
        self.previous_state = state["previous_state"]
        self.contribution_ema = state["contribution_ema"]
        n_nodes = len(self.nodes)
        self._edge_elig = _decode_rows(state["edge_eligibility"], n_nodes)
        self._bias_elig = _decode_rows(state["bias_eligibility"], n_nodes)
        self._input_elig = (None if state["input_eligibility"] is None
                            else {c: _decode_rows(rows, n_nodes)
                                  for c, rows in state["input_eligibility"].items()})
        self._gate_elig = (None if state["gate_eligibility"] is None
                           else {c: _decode_rows(rows, n_nodes)
                                 for c, rows in state["gate_eligibility"].items()})
        self.default_nodes = state["default_nodes"]
        self.pending = state["pending"]
        self._local_readout = state.get("local_readout") if self.pending else None
        self.last_error = state["last_error"]
        self.last_credit = state.get("last_credit")  # Backward compat: old checkpoints lack this
        self.memory = state["memory"]
        self.search_cursor = state["search_cursor"]
        self.rewrite_count = state["rewrite_count"]
        self.learning_program = state["learning_program"]
        self.learning_state = state["learning_state"]
        self.learning_inputs = state["learning_inputs"]
        self.learning_refs = state["learning_refs"]
        self.program_actions = state["program_actions"]
        self._program_probe = state.get("program_probe")
        self.last_selection = state["last_selection"]
        self.growth_state = self._deserialize_growth_state(state["growth_state"])
        self.result_presence = dict(state.get("result_presence", {}))
        self.action_returns = copy.deepcopy(state.get("action_returns", {}))
        if any("phase" not in row for row in state["nodes"]):
            for node in self.nodes:
                node.phase = _u01(self.config.seed, "cell.phase", node.uid)
                old = self.growth_state.get("lifetime", {}).get(str(node.uid), {})
                node.nerve_readout = list(old.get("nerve_readout", (0.0, 0.0)))
            self.growth_state["pulse_boundary_pending"] = True
        if state.get("choice_law") != READOUT_LAW:
            # Fixed-action predictions still describe the same physics. Start
            # a new choice comparison without interrupting live trial deadlines.
            self.reset_choice_evidence()
            self._write_trials = {}
        if state.get("choice_law") == "local_pulse_choice_v1" or ("action_offsets" not in state and not legacy_contact):
            self.growth_state["action_readout_boundary_pending"] = True
        if legacy_contact:
            self._migrate_contact_evidence()

    def _migrate_contact_evidence(self):
        self._edge_elig = self._bias_elig = self._input_elig = self._gate_elig = None
        self.last_credit = None
        self.last_parameter_credit = {}
        self.start_world_evidence(reason="contact_physics_changed")

    def start_world_evidence(self, *, reason="world_physics_changed"):
        """Isolate short comparisons across different physics; keep the living tissue."""
        if self.pending:
            raise ValueError("cannot switch worlds with an unsettled action")
        state = self.growth_state
        for key in ("choice_log", "exp_buffer", "val_buffer"):
            state.pop(key, None)
        state["contact_evidence_after_step"] = self.step_index
        self._program_probe = None
        self._local_readout = None
        self._choice_probe = choice_evidence.ChoiceProbe(GROWTH_BUFFER)
        self._choice_pending = None
        self._write_trials = {}
        for entry in state.get("probation", ()):
            entry["evidence_after_step"] = self.step_index
            entry["credit"] = 0.0
            if write_trial.edits_writes(entry["undo"]):
                entry["write_evidence"] = reason
                entry["observed_transitions"] = 0
        for entry in state.get("delayed_credit", ()):
            entry["invalidated"] = True
            entry["unknown_reason"] = reason
        for grace in state.get("neutral_grace", ()):
            grace["contact_evidence_expired"] = True

    def _deserialize_growth_state(self, state: dict) -> dict:
        """Deserialize growth_state with SeatRegistry restored from dict.

        Args:
            state: Serialized growth_state dict

        Returns:
            Restored growth_state with live SeatRegistry
        """
        state = copy.deepcopy(state)

        # Restore SeatRegistry from dict if present
        if "seat_registry" in state and isinstance(state["seat_registry"], dict):
            from seed.seat import SeatRegistry
            state["seat_registry"] = SeatRegistry.from_dict(state["seat_registry"])

        return state


def _tuple_key(value):
    return tuple(_tuple_key(item) for item in value) if isinstance(value, (tuple, list)) else value


def _elig_copy(rows):
    if rows is None:
        return None
    if isinstance(rows, np.ndarray):
        return rows.copy()
    return [list(r) for r in rows]


def _elig_to_list(rows):
    if rows is None:
        return None
    if isinstance(rows, np.ndarray):
        return rows.tolist()
    return [list(r) for r in rows]


def _elig_append_zero_rows(rows, n_cols: int, count: int = 1):
    if count <= 0:
        return rows
    if isinstance(rows, np.ndarray):
        zeros = np.zeros((count, n_cols), dtype=np.float64)
        return np.vstack([rows, zeros]) if rows.shape[0] else zeros
    return list(rows) + [[0.0] * n_cols for _ in range(count)]


def _elig_keep_rows(rows, keep_mask):
    if isinstance(rows, np.ndarray):
        if len(keep_mask) == 0:
            return rows.copy()
        return rows[np.asarray(keep_mask, dtype=np.bool_)]
    return [list(r) for r, k in zip(rows, keep_mask) if k]


def _elig_add_node(rows, n_new: int, extra_rows: int = 1):
    if isinstance(rows, np.ndarray):
        padded = np.pad(rows, ((0, 0), (0, 1))) if rows.shape[0] else np.zeros((0, n_new), dtype=np.float64)
        if extra_rows <= 0:
            return padded
        zeros = np.zeros((extra_rows, n_new), dtype=np.float64)
        return np.vstack([padded, zeros]) if padded.shape[0] else zeros
    return [r + [0.0] for r in rows] + [[0.0] * n_new for _ in range(max(0, extra_rows))]


def _elig_drop_node(rows, idx: int, *, drop_row: bool = True):
    if isinstance(rows, np.ndarray):
        trimmed = np.delete(rows, idx, axis=0) if drop_row else rows
        return np.delete(trimmed, idx, axis=1)
    return [r[:idx] + r[idx + 1:] for j, r in enumerate(rows) if not drop_row or j != idx]


def _encode_rows(rows):
    """Tag wide (mantissa, exponent) cells as 2-lists so the snapshot is JSON-safe."""
    if rows is None:
        return None
    if isinstance(rows, np.ndarray):
        return rows.tolist()
    return [[cell if not isinstance(cell, tuple) else [cell[0], cell[1]]
             for cell in row] for row in rows]


def _decode_rows(rows, n_cols: int = 0):
    if rows is None:
        return None
    if not rows:
        return np.zeros((0, n_cols), dtype=np.float64)
    if all(not isinstance(cell, (list, tuple)) for row in rows for cell in row):
        return np.asarray(rows, dtype=np.float64)
    return [[tuple(cell) if isinstance(cell, list) else cell for cell in row]
            for row in rows]


# ── RTRL credit extraction (Phase 3: parameter-level proposal learning) ────────
def extract_credit_for_position(core: SeedCore, position: tuple) -> float:
    """Extract RTRL credit (signed contribution) for a specific parameter position.

    Credit = Σ_i credit[i] × trace[i], where:
    - credit[i] is the per-node error signal from _learn_values (saved in core.last_credit)
    - trace[i] is the eligibility trace ∂state_i/∂param from RTRL

    This is the SAME gradient used for weight updates, ensuring seat weights reflect
    the parameter's true contribution to learning.

    Args:
        core: SeedCore instance with RTRL traces and last_credit (after learn steps)
        position: Parameter position identifier:
            - Edge: (from_node, to_node, "edge")
            - Bias: (node_id, "bias")
            - Input weight: (channel, node_id, "input")
            - Gate weight: (channel, node_id, "gate")

    Returns:
        float: Signed credit (positive = reduces error, negative = increases error)
               Returns 0.0 if traces/credit not initialized or position invalid

    Design:
        - Reuses core.last_credit (per-node error signal from last learn step)
        - Computes gradient = Σ_i credit[i] × trace[i] (same as weight update)
        - Signed: positive = helpful, negative = harmful, zero = neutral

    Theory: THEORY §17.11 gate 6 (parameter-level credit assignment)
    Biological contrast: cells have no credit (only population death/survival ~33hr),
    computer advantage: RTRL explicit credit in 3.5ms (3.4e7x faster)
    """
    if position and position[0] == "parameter":
        return core.last_parameter_credit.get(tuple(position[1:]), 0.0)
    if position and position[0] == "connect":
        edge = next((e for e in core.edges if (core.nodes[e.source].uid, core.nodes[e.target].uid)
                     == tuple(position[1:])), None)
        return core.last_parameter_credit.get(("edges", edge.uid, "weight"), 0.0) if edge else 0.0
    if len(position) < 2 or core.last_credit is None:
        return 0.0

    pos_type = position[-1] if len(position) >= 2 else ""
    credit = core.last_credit
    n = len(credit)

    # ── Edge credit ──
    if pos_type == "edge" and len(position) == 3:
        from_node, to_node = position[0], position[1]
        if core._edge_elig is None:
            return 0.0

        # Find edge index
        edge_idx = None
        for i, edge in enumerate(core.edges):
            if edge.source == from_node and edge.target == to_node:
                edge_idx = i
                break

        if edge_idx is None or edge_idx >= len(core._edge_elig):
            return 0.0

        trace_row = core._edge_elig[edge_idx]
        # gradient = Σ_i credit[i] × trace[i]
        gradient = sum(credit[i] * _trace_to_float(trace_row[i])
                      for i in range(min(n, len(trace_row))))
        return float(gradient)

    # ── Bias credit ──
    elif pos_type == "bias" and len(position) == 2:
        node_id = position[0]
        if core._bias_elig is None or node_id >= len(core._bias_elig):
            return 0.0

        trace_row = core._bias_elig[node_id]
        gradient = sum(credit[i] * _trace_to_float(trace_row[i])
                      for i in range(min(n, len(trace_row))))
        return float(gradient)

    # ── Input weight credit ──
    elif pos_type == "input" and len(position) == 3:
        channel, node_id = position[0], position[1]
        if core._input_elig is None or channel not in core._input_elig:
            return 0.0

        channel_traces = core._input_elig[channel]
        if node_id >= len(channel_traces):
            return 0.0

        trace_row = channel_traces[node_id]
        gradient = sum(credit[i] * _trace_to_float(trace_row[i])
                      for i in range(min(n, len(trace_row))))
        return float(gradient)

    # ── Gate weight credit ──
    elif pos_type == "gate" and len(position) == 3:
        channel, node_id = position[0], position[1]
        if core._gate_elig is None or channel not in core._gate_elig:
            return 0.0

        channel_traces = core._gate_elig[channel]
        if node_id >= len(channel_traces):
            return 0.0

        trace_row = channel_traces[node_id]
        gradient = sum(credit[i] * _trace_to_float(trace_row[i])
                      for i in range(min(n, len(trace_row))))
        return float(gradient)

    # Unknown position type
    return 0.0


def _trace_to_float(trace_val) -> float:
    """Convert trace value to float, handling wide (mantissa, exp) cells.

    Args:
        trace_val: Float or (mantissa, exponent) tuple

    Returns:
        Float value
    """
    if isinstance(trace_val, tuple):
        m, e = trace_val
        if m == 0.0:
            return 0.0
        return math.ldexp(m, max(-1000, min(500, e)))
    return float(trace_val)


