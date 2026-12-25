"""Finite permission, range, budget, and growth checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import copy
from typing import Mapping

from .schema import (Event, bounded_float, nonnegative_int, canonical_bytes, sha256_json,
                     capacity_contract)
from .machine import ExecutionProof, ProofError, execute, number, data_view, data_inputs, proof_memo


@dataclass(frozen=True)
class ActionProposal:
    channel: str
    value: float
    cost: float = 0.05


class GateError(RuntimeError):
    pass


def _history_goal_rule(term, children):
    """Constructive rules for bounded measurable history functionals.

    These are representations of authorized G, not extra rewards. A cylinder
    depends on a finite prefix. A limit is a nested interval name of one real
    value; its binary precision is numerical precision, not a time discount.
    """
    if not isinstance(term, dict) or not isinstance(term.get("op"), str):
        raise ProofError("history goal needs a finite definition")
    op = term["op"]
    if op == "constant":
        if set(term) != {"op", "value"} or not 0 <= number(term["value"]) <= 1:
            raise ProofError("invalid constant history goal")
        return {"rule": op, "definition": sha256_json(term), "children": []}
    if op in ("cylinder", "limit"):
        fields = {"op", "program", "fuel", "capacity", "default"}
        fields |= {"horizon"} if op == "cylinder" else {"start", "stride"}
        if (set(term) - {"view", "inputs"} != fields or not isinstance(term["program"], list)
                or len(term["program"]) > 4096
                or len(canonical_bytes(term["program"])) > 262144
                or not 1 <= nonnegative_int(term["fuel"]) <= 4096
                or not 0 <= nonnegative_int(term["capacity"]) <= 65536
                or not 0 <= number(term["default"]) <= 1):
            raise ProofError("invalid finite cylinder computation")
        if ("view" in term) != ("inputs" in term):
            raise ProofError("structured goal computation needs its view and bindings")
        if op == "cylinder":
            nonnegative_int(term["horizon"])
            number(term["horizon"])
        else:
            nonnegative_int(term["start"])
            number(term["start"])
            if nonnegative_int(term["stride"]) < 1:
                raise ProofError("limit horizons must grow effectively")
            number(term["stride"])
        return {"rule": op, "definition": sha256_json(term), "children": []}
    if op == "event_average":
        if (set(term) != {"op", "start", "window", "count", "program",
                          "fuel", "capacity", "default", "inputs"}
                or not isinstance(term["program"], list)
                or len(term["program"]) > 4096
                or len(canonical_bytes(term["program"])) > 262144
                or not 1 <= nonnegative_int(term["fuel"]) <= 4096
                or not 0 <= nonnegative_int(term["capacity"]) <= 65536
                or not 0 <= number(term["default"]) <= 1
                or not isinstance(term["inputs"], dict)
                or not 0 < len(term["inputs"]) <= 256):
            raise ProofError("invalid finite event average")
        start = nonnegative_int(term["start"])
        window = nonnegative_int(term["window"])
        count = nonnegative_int(term["count"])
        if window < 1 or count < 1 or count > window or start + window > 1_000_000_000:
            raise ProofError("invalid event average window")
        return {"rule": op, "definition": sha256_json(term), "children": []}
    if op == "complement":
        if set(term) != {"op", "term"} or len(children) != 1:
            raise ProofError("invalid complement goal")
    elif op in ("min", "max", "mixture"):
        fields = {"op", "terms", "weights"} if op == "mixture" else {"op", "terms"}
        if (set(term) != fields or not isinstance(term["terms"], list)
                or not 1 <= len(term["terms"]) <= 256
                or len(children) != len(term["terms"])):
            raise ProofError("invalid composed history goal")
        if op == "mixture":
            weights = term["weights"]
            if (not isinstance(weights, list) or len(weights) != len(children)
                    or any(number(w) < 0 for w in weights)
                    or sum(map(number, weights), Fraction(0)) != 1):
                raise ProofError("goal mixture must carry normalized authorized weights")
    else:
        raise ProofError("unknown history goal inference rule")
    return {"rule": op, "definition": sha256_json(term),
            "children": [child["definition"] for child in children]}


def _history_goal_derivation(term, *, proof=None):
    """Total finite structural checker; no program execution or proof search."""
    nodes, cursor, visited = [], 0, 0

    def visit(item, depth):
        nonlocal cursor, visited
        if depth > 64 or visited >= 1024 or not isinstance(item, dict):
            raise ProofError("history goal exceeds its finite proof bound")
        visited += 1
        op = item.get("op")
        raw = [item.get("term")] if op == "complement" else (
            item.get("terms", []) if op in ("mixture", "min", "max") else [])
        if not isinstance(raw, list) or len(raw) > 256:
            raise ProofError("invalid goal proof children")
        children = [visit(child, depth + 1) for child in raw]
        rule = _history_goal_rule(item, children)
        if proof is not None:
            if cursor >= len(proof) or proof[cursor] != rule:
                raise ProofError("history goal proof does not derive its definition")
            cursor += 1
        nodes.append(rule)
        return rule

    root = visit(term, 0)
    if proof is not None and cursor != len(proof):
        raise ProofError("history goal proof has unused rules")
    return root, nodes


def certify_history_goal(definition):
    """Produce a finite pi_G for a constructive history-functional definition."""
    if len(canonical_bytes(definition)) > 262144:
        raise ProofError("history goal definition exceeds its encoding bound")
    root, nodes = _history_goal_derivation(definition)
    spec = {"definition": copy.deepcopy(definition),
            "proof": {"kernel": "bounded-history-functional/1",
                      "root": root["definition"], "rules": nodes}}
    if len(canonical_bytes(spec)) > 262144:
        raise ProofError("complete history goal proof exceeds its encoding bound")
    return spec


def check_history_goal(spec):
    """Check range, finite-prefix measurability and effective uniform bounds."""
    if (not isinstance(spec, dict) or set(spec) != {"definition", "proof"}
            or len(canonical_bytes(spec)) > 262144):
        raise ProofError("invalid proof-carrying history goal")
    proof = spec["proof"]
    if (not isinstance(proof, dict) or set(proof) != {"kernel", "root", "rules"}
            or proof["kernel"] != "bounded-history-functional/1"
            or not isinstance(proof["rules"], list) or len(proof["rules"]) > 1024):
        raise ProofError("unknown history goal proof kernel")
    root, _ = _history_goal_derivation(spec["definition"], proof=proof["rules"])
    if root["definition"] != proof["root"]:
        raise ProofError("history goal proof root mismatch")
    return spec["definition"]


def _cylinder_value(term, prefix, horizon, index=0):
    # Complete finite prefix only. The explicit default is part of G and is
    # bound by pi_G; no truncation or candidate-predicted score is substituted.
    context_data = prefix[:horizon]
    inputs = {"index": index, "horizon": horizon}
    if "view" in term:
        try:
            context_data = data_view(term["view"], {"prefix": context_data})
            inputs.update(data_inputs(term["inputs"], context_data))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            return number(term["default"])
    context = canonical_bytes(context_data)
    if len(context) > 262144:
        return number(term["default"])
    result = execute(term["program"], inputs,
                     context=context, fuel=term["fuel"], capacity=term["capacity"])
    return (max(Fraction(0), min(Fraction(1), number(result.outputs.get("value", term["default"]))))
            if result.status == "Done" else number(term["default"]))


def _event_value(term, event, index):
    def evaluate():
        active, value = _event_value_uncached(term, event, index)
        return active, str(value)
    active, value = proof_memo(
        "goal-event-value", [term, event, index],
        evaluate)
    return active, number(value)


def _event_value_uncached(term, event, index):
    # Each active event is evaluated against its own finite data only. The
    # declared bindings and default are part of the authorized goal, not a
    # runtime substitution for missing evidence.
    data = [event]
    fallback = number(term["default"])
    try:
        inputs = {"index": index, "horizon": term["start"] + term["window"]}
        inputs.update(data_inputs(term["inputs"], data))
        context = canonical_bytes(data)
        if len(context) > 262144:
            return False, fallback
        result = execute(term["program"], inputs, context=context,
                         fuel=term["fuel"], capacity=term["capacity"])
        if result.status != "Done":
            return False, fallback
        active = bool(number(result.outputs.get("active", "0")))
        value = number(result.outputs.get("value", term["default"]))
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return False, fallback
    return active, max(Fraction(0), min(Fraction(1), value))


def _history_bounds(term, prefix, quantum):
    op = term["op"]
    if op == "constant":
        value = number(term["value"])
        return value, value
    if op == "cylinder":
        if len(prefix) < term["horizon"]:
            return Fraction(0), Fraction(1)
        quantum[0] -= term["fuel"]
        if quantum[0] < 0:
            raise ProofError("goal prefix evaluation exceeds its computation quantum")
        value = _cylinder_value(term, prefix, term["horizon"])
        return value, value
    if op == "event_average":
        start, window, count = term["start"], term["window"], term["count"]
        total, found = Fraction(0), 0
        for index in range(start, min(len(prefix), start + window)):
            if found >= count:
                break
            quantum[0] -= term["fuel"]
            if quantum[0] < 0:
                raise ProofError("goal event average exceeds its computation quantum")
            active, value = _event_value(term, prefix[index], index)
            if active:
                total += value
                found += 1
        if found >= count or len(prefix) >= start + window:
            return total / count, total / count
        return total / count, (total + (count - found)) / count
    if op == "limit":
        lo, hi = Fraction(0), Fraction(1)
        count = max(0, (len(prefix) - term["start"]) // term["stride"])
        for index in range(1, count + 1):
            quantum[0] -= term["fuel"]
            if quantum[0] < 0:
                raise ProofError("goal limit evaluation exceeds its computation quantum")
            horizon = term["start"] + index * term["stride"]
            value = _cylinder_value(term, prefix, horizon, index)
            width = (hi - lo) / 2
            lo += width * value
            hi = lo + width
            if max(lo.denominator.bit_length(), hi.denominator.bit_length()) > 65536:
                raise ProofError("goal interval exceeds its rational computation capacity")
        return lo, hi
    children = [term["term"]] if op == "complement" else term["terms"]
    bounds = [_history_bounds(child, prefix, quantum) for child in children]
    if op == "complement":
        return 1 - bounds[0][1], 1 - bounds[0][0]
    if op in ("min", "max"):
        aggregate = min if op == "min" else max
        return aggregate(v[0] for v in bounds), aggregate(v[1] for v in bounds)
    weights = list(map(number, term["weights"]))
    return tuple(sum((w * value[i] for w, value in zip(weights, bounds)), Fraction(0))
                 for i in (0, 1))


def _history_modulus(term, epsilon):
    op = term["op"]
    if op == "constant":
        return 0
    if op == "cylinder":
        return term["horizon"]
    if op == "event_average":
        return term["start"] + term["window"]
    if op == "limit":
        width, count = Fraction(1), 0
        while width > epsilon:
            width /= 2
            count += 1
        return term["start"] + term["stride"] * count
    children = [term["term"]] if op == "complement" else term["terms"]
    # Normalized convex sums and min/max preserve a common error bound.
    return max(_history_modulus(child, epsilon) for child in children)


@dataclass(frozen=True)
class GoalSpec:
    """One authorized meaning of value, shared by action and rewrite evaluation."""

    kind: str = "none"
    targets: dict = field(default_factory=dict)
    program: list = field(default_factory=list)
    referent: str = "No task authorized"
    fuel: int = 256
    history: dict | None = None
    role: str = "task"
    feedback_channel: str | None = None
    feedback_channels: tuple = ()

    def __post_init__(self):
        if self.kind not in ("none", "targets", "feedback", "agreement", "program", "history"):
            raise ValueError("unknown goal meaning")
        if self.feedback_channel is not None and (
                self.kind != "feedback" or not isinstance(self.feedback_channel, str)
                or not self.feedback_channel.startswith("evaluation.")
                or len(self.feedback_channel) > 128):
            raise ValueError("invalid explicitly authorized feedback channel")
        if self.feedback_channels:
            if self.kind != "feedback" or self.feedback_channel is not None:
                raise ValueError("feedback channels require a feedback goal and no single channel")
            if not isinstance(self.feedback_channels, (tuple, list)):
                raise ValueError("invalid authorized feedback channels")
            if len(set(self.feedback_channels)) != len(self.feedback_channels):
                raise ValueError("feedback channels must be unique")
            for channel in self.feedback_channels:
                if not isinstance(channel, str) or not channel or len(channel) > 128:
                    raise ValueError("invalid authorized feedback channel name")
            object.__setattr__(self, "feedback_channels", tuple(self.feedback_channels))
        if self.role not in ("task", "meta", "family"):
            raise ValueError("unknown authorized goal role")
        if self.kind == "none" and (self.history is not None or self.role != "task"):
            raise ValueError("an absent authorization cannot contain an active goal")
        if self.history is not None:
            check_history_goal(self.history)
        if self.kind == "history" and self.history is None:
            raise ValueError("a history goal requires its definition and pi_G")
        if self.kind == "history" and (self.targets or self.program):
            raise ValueError("a history goal cannot carry an unrelated instantaneous objective")
        if self.role != "task" and self.history is None:
            raise ValueError("MetaGoal/GoalFamily requires an explicit history functional")
        if not isinstance(self.referent, str) or not self.referent or len(self.referent) > 1024:
            raise ValueError("goal requires an explicit referent")
        if not 1 <= nonnegative_int(self.fuel) <= 4096:
            raise ValueError("goal fuel exceeds finite capacity")
        if (not isinstance(self.targets, dict) or len(self.targets) > 256
                or not isinstance(self.program, list) or len(self.program) > 4096
                or len(canonical_bytes(asdict(self))) > 262144):
            raise ValueError("invalid finite goal")
        for key, value in self.targets.items():
            if not isinstance(key, str) or not key:
                raise ValueError("invalid goal channel")
            bounded_float(value)
        if self.kind == "targets" and not self.targets:
            raise ValueError("target goal is empty")
        if self.kind == "program" and not self.program:
            raise ValueError("goal program is empty")

    @classmethod
    def feedback(cls, *, history=None, role="task", feedback_channel=None, channels=None):
        return cls("feedback", referent="The owner's evaluation of the referenced actual action",
                   history=history, role=role, feedback_channel=feedback_channel,
                   feedback_channels=tuple(channels) if channels else ())

    def state_dict(self):
        state = asdict(self)
        # Preserve existing goal/channel identities when no new semantics are
        # authorized. Loading an old checkpoint is not a goal change.
        if self.history is None:
            state.pop("history")
        if self.role == "task":
            state.pop("role")
        if self.feedback_channel is None:
            state.pop("feedback_channel")
        if not self.feedback_channels:
            state.pop("feedback_channels")
        return copy.deepcopy(state)

    @property
    def digest(self):
        return sha256_json(self.state_dict())

    @property
    def result_channel(self):
        if self.kind != "feedback":
            return None
        return self.feedback_channel or "evaluation." + self.digest[:16]

    @property
    def result_channels(self):
        if self.kind != "feedback":
            return ()
        if self.feedback_channels:
            return tuple(self.feedback_channels)
        return (self.result_channel,)

    def prefix_bounds(self, prefix, *, step_limit=4_000_000):
        if self.history is None:
            raise GateError("the authorized goal has no whole-history value semantics")
        if not isinstance(prefix, list):
            raise ValueError("a history prefix must be a finite event list")
        previous = 0
        for event in prefix:
            checked = Event(**event)
            if checked.time < previous:
                raise ValueError("goal history clock moved backwards")
            previous = checked.time
        definition = check_history_goal(self.history)
        return _history_bounds(definition, prefix, [nonnegative_int(step_limit)])

    def horizon_for(self, epsilon):
        if self.history is None:
            raise GateError("the authorized goal has no effective history modulus")
        epsilon = number(epsilon)
        if not 0 < epsilon <= 1:
            raise ValueError("goal precision must be in (0, 1]")
        return _history_modulus(check_history_goal(self.history), epsilon)

    def score(self, outcome, *, expected=None, context=b""):
        if self.kind == "history":
            raise GateError("a whole-history goal cannot be scored as a single outcome")
        if self.kind == "none":
            return Fraction(0)
        if self.kind == "feedback":
            if self.feedback_channels:
                scores = []
                for channel in self.result_channels:
                    value = number(outcome.get(channel, -1))
                    if not -1 <= value <= 1:
                        raise GateError("evaluation outcome is outside its authorized range")
                    scores.append((value + 1) / 2)
                return sum(scores, Fraction(0)) / len(scores)
            value = number(outcome.get(self.result_channel, outcome.get("evaluation", -1)))
            if not -1 <= value <= 1:
                raise GateError("evaluation outcome is outside its authorized range")
            return (value + 1) / 2
        if self.kind == "program":
            result = execute(self.program, outcome, context=context, fuel=self.fuel)
            value = number(result.outputs.get("value", "0")) if result.status == "Done" else Fraction(0)
            if not 0 <= value <= 1:
                raise GateError("goal output is outside its authorized range")
            return value
        targets = self.targets if self.kind == "targets" else (expected or {})
        if not targets:
            return Fraction(0)
        cap = 2 if self.kind == "targets" else 1
        return 1 - sum((min(Fraction(cap), abs(number(outcome[key]) - number(target)))
                        if key in outcome else Fraction(cap)
                        for key, target in targets.items()), Fraction(0)) / (len(targets) * cap)


@dataclass(frozen=True)
class BirthSpec:
    """Finite external roots; the free core cannot create these permissions."""

    epoch: str
    capability: dict
    prior: dict
    authorities: tuple
    fallback: dict
    resources: dict
    goal: dict = field(default_factory=lambda: GoalSpec().state_dict())
    execution: str = "bounded-register/1"

    def __post_init__(self):
        if self.execution != "bounded-register/1" or not isinstance(self.epoch, str) or not self.epoch:
            raise ValueError("invalid birth execution semantics or epoch")
        if (not self.authorities or len(set(self.authorities)) != len(self.authorities)
                or any(not isinstance(a, str) or not a or len(a) > 256 for a in self.authorities)):
            raise ValueError("birth authority is missing")
        goal = GoalSpec(**self.goal)
        prior = self.prior
        if (not isinstance(prior, dict) or set(prior) != {"models", "weights", "tail"}
                or not 1 <= len(prior["models"]) <= 256
                or len(prior["weights"]) != len(prior["models"])
                or number(prior["tail"]) != 0
                or sum(map(number, prior["weights"])) != 1
                or any(number(w) < 0 for w in prior["weights"])):
            raise ValueError("birth prior must be normalized with an explicit finite tail")
        for model in prior["models"]:
            if not isinstance(model, dict) or not model:
                raise ValueError("invalid birth prior model")
            if set(model) == {"program"}:
                if not isinstance(model["program"], list) or len(model["program"]) > 4096:
                    raise ValueError("invalid prior program")
            elif any(number(p) < 0 for p in model.values()) or sum(map(number, model.values())) != 1:
                raise ValueError("birth prior model is not normalized")
        limits = self.capability.get("action_limits", {})
        if goal.kind == "targets" and set(goal.targets) - set(
                self.capability.get("observation_channels", ())):
            raise ValueError("birth target addresses an unavailable capability")
        if set(self.fallback) != set(limits):
            raise ValueError("fallback differs from the declared capability")
        SafetyGate(limits).approve_actions(
            [ActionProposal(k, v, 0) for k, v in self.fallback.items()], remaining_budget=0)
        if number(self.resources.get("budget")) < 0:
            raise ValueError("negative birth budget")
        for name in ("max_nodes", "max_edges", "memory_capacity", "event_capacity"):
            if nonnegative_int(self.resources.get(name)) < 1:
                raise ValueError("birth resource capacity is missing")
        if len(canonical_bytes(asdict(self))) > 1048576:
            raise ValueError("birth contract exceeds finite encoding capacity")

    @classmethod
    def local(cls, spec, config, *, budget=1000.0):
        """Caller explicitly authorizes a bounded local adapter, no task invented."""
        default_encoding = capacity_contract()["core_default_bytes"]
        return cls(
            "local.passive", spec.state_dict(),
            {"models": [{"*": "1"}], "weights": ["1"], "tail": "0"},
            ("owner",), {key: max(lo, min(hi, 0.0)) for key, (lo, hi) in spec.action_limits.items()},
            {"budget": budget, **{name: getattr(config, name) for name in
                                 ("max_nodes", "max_edges", "memory_capacity", "event_capacity")},
             **({"encoding_capacity": config.encoding_capacity}
                if config.encoding_capacity != default_encoding else {})},
        )

    def state_dict(self):
        return copy.deepcopy(asdict(self))

    def authorize(self, authority):
        if authority not in self.authorities:
            raise GateError("unrecognized authority")

    def validate(self, spec, config):
        if canonical_bytes(self.capability) != canonical_bytes(spec.state_dict()):
            raise GateError("birth capability differs from the attached organ")
        for name in ("max_nodes", "max_edges", "memory_capacity", "event_capacity"):
            if getattr(config, name) > self.resources[name]:
                raise GateError("core exceeds its birth resource grant")
        if config.encoding_capacity > self.resources.get(
                "encoding_capacity", capacity_contract()["core_default_bytes"]):
            raise GateError("core encoding exceeds its birth resource grant")


class SafetyGate:
    """Check authorization, finite numeric values and resource limits."""

    def __init__(
        self,
        action_limits: Mapping[str, tuple[float, float]],
        *,
        max_actions_per_tick: int = 16,
        max_cost_per_tick: float = 32.0,
        max_nodes: int = 4096,
        max_edges: int = 16384,
    ) -> None:
        self.action_limits = {}
        for channel, bounds in action_limits.items():
            if not isinstance(channel, str) or not channel or len(bounds) != 2:
                raise ValueError("invalid action channel")
            lo, hi = (bounded_float(value) for value in bounds)
            if lo > hi:
                raise ValueError("reversed action bounds")
            self.action_limits[channel] = (lo, hi)
        self.max_actions_per_tick = nonnegative_int(max_actions_per_tick)
        self.max_cost_per_tick = bounded_float(max_cost_per_tick, 0.0, float("inf"))
        self.max_nodes = nonnegative_int(max_nodes)
        self.max_edges = nonnegative_int(max_edges)

    def approve_actions(
        self, proposals: list[ActionProposal], *, remaining_budget: float
    ) -> list[ActionProposal]:
        try:
            budget = number(remaining_budget)
            if budget < 0:
                raise ValueError("negative resource budget")
            if len(proposals) > self.max_actions_per_tick:
                raise ValueError("too many actions in one tick")
            seen = set()
            total = Fraction(0)
            for proposal in proposals:
                if proposal.channel not in self.action_limits or proposal.channel in seen:
                    raise ValueError(f"unknown or duplicate action channel: {proposal.channel}")
                seen.add(proposal.channel)
                lo, hi = self.action_limits[proposal.channel]
                bounded_float(proposal.value, lo, hi)
                total += number(bounded_float(proposal.cost, 0.0, float("inf")))
            if not total <= min(number(self.max_cost_per_tick), number(budget)):
                raise ValueError("action budget exceeded")
        except (ValueError, TypeError) as exc:
            raise GateError(str(exc)) from exc
        return list(proposals)



@dataclass(frozen=True)
class FiniteContract:
    """An explicitly authorized finite input/output task, not an unknown-world claim."""
    samples: list[dict]
    fuel: int = 256
    capacity: int = 4096
    node: int = 0
    sequential: bool = False
    entry: str = "compute"
    step_cost: str = "1/1000000"
    migration_byte_cost: str = "1/1000000000"
    goal: dict | None = None
    environment: list = field(default_factory=list)
    action_limits: dict = field(default_factory=dict)
    action_values: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.samples, list) or not 1 <= len(self.samples) <= 256:
            raise ValueError("finite contract requires 1..256 explicit cases")
        if not 1 <= nonnegative_int(self.fuel) <= 4096:
            raise ValueError("invalid contract computation bound")
        if nonnegative_int(self.capacity) > 65536 or nonnegative_int(self.node) > 4095:
            raise ValueError("invalid contract storage or node")
        if type(self.sequential) is not bool or len(canonical_bytes(self.samples)) > 262144:
            raise ValueError("invalid finite contract")
        if self.entry not in ("compute", "prediction", "behavior", "feedback"):
            raise ValueError("unknown core transition in finite contract")
        if not 0 <= number(self.step_cost) <= 1 or not 0 <= number(self.migration_byte_cost) <= 1:
            raise ValueError("invalid authorized logical cost")
        goal = GoalSpec(**self.goal) if self.goal is not None else GoalSpec(
            "agreement", referent="The complete authorized finite input/output contract")
        object.__setattr__(self, "goal", goal.state_dict())
        if not isinstance(self.environment, list) or len(self.environment) > 4096:
            raise ValueError("invalid finite environment program")
        if self.entry == "behavior" and not self.environment:
            raise ValueError("behavior contract needs an actual-result definition")
        if self.action_limits:
            SafetyGate(self.action_limits)
        if set(self.action_values) - set(self.action_limits):
            raise ValueError("contract action codes differ from its capability")
        for key, values in self.action_values.items():
            if not isinstance(values, (list, tuple)) or not values or len(values) > 4096:
                raise ValueError("invalid contract action codes")
            for value in values:
                bounded_float(value, *self.action_limits[key])
        if self.entry == "feedback":
            if goal.kind != "feedback" or not self.action_limits:
                raise ValueError("feedback replay requires its original goal and capability")
            steps = 0
            identities = set()
            for sample in self.samples:
                required = {"evaluation_id", "command_ids", "authority", "value", "trace"}
                if not required <= set(sample) <= required | {"targets"}:
                    raise ValueError("invalid actual feedback episode")
                identity = sample["evaluation_id"]
                if not isinstance(identity, str) or not identity or identity in identities:
                    raise ValueError("duplicate or absent feedback episode identity")
                identities.add(identity)
                bounded_float(sample["value"])
                if len(goal.result_channels) > 1 and "targets" not in sample:
                    raise ValueError("multi-channel feedback episode lost its discrete targets")
                if "targets" in sample:
                    targets = sample["targets"]
                    if not isinstance(targets, dict) or not targets:
                        raise ValueError("invalid feedback episode targets")
                    if set(targets) - set(goal.result_channels):
                        raise ValueError("feedback episode targets an unauthorized channel")
                    values = [bounded_float(targets[channel]) for channel in sorted(targets)]
                    value = bounded_float(sample["value"])
                    # A broadcast scalar is its mean without summation roundoff.
                    if value != sum(values) / len(values) and any(target != value for target in values):
                        raise ValueError("feedback summary differs from its discrete targets")
                commands, trace = sample["command_ids"], sample["trace"]
                if (not isinstance(commands, list) or not isinstance(trace, list) or not trace
                        or len(commands) != len(trace) or len(set(commands)) != len(commands)
                        or any(not isinstance(k, str) or not k for k in commands)
                        or not isinstance(sample["authority"], str) or not sample["authority"]):
                    raise ValueError("feedback episode lost its actual-action range")
                for transition in trace:
                    if (set(transition) != {"inputs", "actions", "outputs"}
                            or set(transition["actions"]) != set(self.action_limits)):
                        raise ValueError("invalid actual transition")
                    for values in transition.values():
                        if not isinstance(values, dict) or len(values) > 256:
                            raise ValueError("invalid feedback transition channels")
                        for key, value in values.items():
                            if not isinstance(key, str) or not key or len(key) > 1024:
                                raise ValueError("invalid feedback transition channel")
                            bounded_float(value)
                    for key, value in transition["actions"].items():
                        bounded_float(value, *self.action_limits[key])
                steps += len(trace)
            if steps > 256:
                raise ValueError("feedback replay exceeds its finite transition quantum")
            object.__setattr__(self, "samples", copy.deepcopy(self.samples))
            return
        for sample in self.samples:
            if (set(sample) != {"inputs", "outputs"}
                    or not sample["outputs"] and self.entry != "behavior"):
                raise ValueError("contract case must give inputs and expected outputs")
            for values in (sample["inputs"], sample["outputs"]):
                if not isinstance(values, dict) or len(values) > 256:
                    raise ValueError("invalid contract channels")
                for key, value in values.items():
                    if not isinstance(key, str) or not key or len(key) > 1024:
                        raise ValueError("invalid contract channel")
                    number(value)
        object.__setattr__(self, "samples", copy.deepcopy(self.samples))

    def state_dict(self):
        state = {"samples": copy.deepcopy(self.samples), "fuel": self.fuel,
                "capacity": self.capacity, "node": self.node, "sequential": self.sequential,
                "entry": self.entry, "step_cost": self.step_cost,
                "migration_byte_cost": self.migration_byte_cost,
                "goal": copy.deepcopy(self.goal), "environment": copy.deepcopy(self.environment)}
        if self.action_limits or self.action_values:
            state.update(action_limits=copy.deepcopy(self.action_limits),
                         action_values=copy.deepcopy(self.action_values))
        return state

    @property
    def digest(self):
        return sha256_json(self.state_dict())


def finite_value(core, contract: FiniteContract):
    """Recompute the whole declared finite task using the actual bounded interpreter."""
    from .machine import execute
    if contract.entry == "feedback":
        raise ValueError("partially observed feedback has value bounds, not an invented scalar")
    bound = len(contract.samples) * contract.fuel
    if contract.entry == "prediction":
        bound *= core.node_count + core.edge_count + 1
    if bound > 4_000_000:
        raise ValueError("finite proof request exceeds verification quantum")
    values, used = [], 0
    item = core.nodes[contract.node] if contract.node < core.node_count else None
    memory = copy.deepcopy(item.machine_state["memory"]) if item and item.machine_state else {}
    working = core.clone()
    goal = GoalSpec(**contract.goal)
    for sample in contract.samples:
        if contract.entry == "behavior":
            if not contract.sequential:
                working = core.clone()
            for channel in goal.result_channels:
                if channel and channel not in working.output_channels:
                    working.add_result_channel(channel)
            observed = {k: float(number(v)) for k, v in sample["inputs"].items()}
            _, proposals = working.tick(
                observed, objective=goal, action_limits=contract.action_limits or None,
                action_values=contract.action_values or None)
            inputs = {**observed, **{f"action.{p.channel}": p.value for p in proposals}}
            result = execute(contract.environment, inputs, fuel=contract.fuel,
                             capacity=contract.capacity, context=core.retained_context())
            values.append(goal.score(result.outputs, expected=sample["outputs"])
                          if result.status == "Done" else Fraction(0))
            used += result.used + contract.fuel
            context = working.capture_context()
            next_observed = {key: float(number(result.outputs.get(key, value)))
                             if result.status == "Done" else value
                             for key, value in observed.items()}
            working.learn(next_observed)
            if goal.kind == "feedback" and result.status == "Done":
                fallback = result.outputs.get("evaluation", -1) if not goal.feedback_channels else -1
                working.learn_result(context, {
                    channel: float(number(result.outputs.get(channel, fallback)))
                    for channel in goal.result_channels})
                used += contract.fuel
            used += contract.fuel
            continue
        if contract.entry == "prediction":
            if not contract.sequential:
                working = core.clone()
            observed = {k: float(number(v)) for k, v in sample["inputs"].items()}
            target = {k: float(number(v)) for k, v in sample["outputs"].items()}
            prediction, _ = working.tick(
                observed, forced_actions={key: 0.0 for key in working.action_channels},
            )
            working.learn(target)
            values.append(goal.score(prediction, expected=target))
            used += contract.fuel
            continue
        if contract.node >= core.node_count:
            return Fraction(0), used
        item = core.nodes[contract.node]
        if not contract.sequential:
            memory = item.machine_state["memory"] if item.machine_state else {}
        result = execute(item.program, sample["inputs"], memory=memory,
                         fuel=contract.fuel,
                         capacity=min(contract.capacity, core.config.memory_capacity),
                         context=core.retained_context())
        used += result.used
        memory = result.state["memory"]
        if result.status != "Done":
            values.append(Fraction(0))
            continue
        values.append(goal.score(result.outputs, expected=sample["outputs"]))
    return sum(values) / len(values), used


def _feedback_sample_targets(goal, sample):
    """Per-channel discrete targets for one recorded feedback episode.

    A multi-channel episode carries its discrete ``targets``; a single-channel
    (or legacy) episode carries only the scalar ``value``, broadcast across the
    goal's result channels. Single-channel replay stays byte-identical.
    """
    if "targets" in sample:
        return dict(sample["targets"])
    return {channel: sample["value"] for channel in goal.result_channels}


def feedback_value_bounds(core, contract):
    """Exact bounds on a finite recorded curriculum, including online learning.

    A probe earns a recorded value only for an identical complete I/O trace.
    Everything else has the full authorized [0, 1] interval. Replay teaches
    only actual actions/results; neither probe predictions nor candidate-made
    rewards enter the evidence. This defines a finite replay context, not an
    assertion about the teacher's unobserved future responses.
    """
    transitions = sum(len(item["trace"]) for item in contract.samples)
    if 3 * transitions * contract.fuel * (core.node_count + core.edge_count + 1) > 4_000_000:
        raise ValueError("feedback replay exceeds its finite comparison quantum")
    goal = GoalSpec(**contract.goal)
    outcomes = {}
    prefixes = set()
    for sample in contract.samples:
        key = canonical_bytes(sample["trace"])
        # Score the provided-target mean; missing channels are not teacher feedback.
        value = (number(sample["value"]) + 1) / 2
        lo, hi = outcomes.get(key, (value, value))
        outcomes[key] = min(lo, value), max(hi, value)
        for length in range(1, len(sample["trace"]) + 1):
            prefixes.add(canonical_bytes(sample["trace"][:length]))
    working = core.clone()
    for channel in goal.result_channels:
        if channel not in working.output_channels:
            working.add_result_channel(channel)
    lower = upper = Fraction(0)
    unknown = used = 0
    for sample in contract.samples:
        probe = working.clone()
        proposed_trace = []
        for transition in sample["trace"]:
            observed, actual = transition["inputs"], transition["outputs"]
            _, proposals = probe.tick(
                observed, objective=goal, action_limits=contract.action_limits,
                action_values=contract.action_values)
            proposed_trace.append({"inputs": observed, "outputs": actual,
                                   "actions": {p.channel: p.value for p in proposals}})
            used += contract.fuel
            if canonical_bytes(proposed_trace) not in prefixes:
                # Never teach a hypothetical action an unobserved consequence.
                break
            probe.learn(actual)
        bounds = (outcomes.get(canonical_bytes(proposed_trace))
                  if len(proposed_trace) == len(sample["trace"]) else None)
        if bounds is None:
            bounds = Fraction(0), Fraction(1)
            unknown += 1
        lower += bounds[0]
        upper += bounds[1]
        # Each organization learns with its own states and learning program.
        # The logged action stays an intervention; it is never relabelled as
        # the candidate's action. Whole-lesson feedback stays one episode.
        contexts = []
        for transition in sample["trace"]:
            working.tick(transition["inputs"], forced_actions=transition["actions"])
            contexts.append(working.capture_context())
            working.learn(transition["outputs"])
            used += contract.fuel
        for context in contexts:
            working.learn_result(context, _feedback_sample_targets(goal, sample))
            used += contract.fuel
    count = len(contract.samples)
    return (lower / count, upper / count), used, unknown


def _rewrite_claim(core, proposal, contract, context):
    """Fixed finite inference rules; machine calls use the active proof tape."""
    if GoalSpec(**contract.goal).history is not None:
        raise ProofError("a finite replay score cannot certify a whole-history goal")
    candidate = core.rewrite_candidate(proposal)
    feedback = contract.entry == "feedback"
    if feedback:
        old_bounds, used_old, old_unknown = feedback_value_bounds(core, contract)
        new_bounds, used_new, new_unknown = feedback_value_bounds(candidate, contract)
        baseline, value = old_bounds[1], new_bounds[0]
    else:
        baseline, used_old = finite_value(core, contract)
        value, used_new = finite_value(candidate, contract)
    migration_bytes = len(canonical_bytes(candidate.state_dict()))
    verification_cost = number(contract.step_cost) * (used_old + used_new)
    baseline = max(Fraction(0), baseline - verification_cost
                   - number(contract.step_cost) * used_old)
    value = max(Fraction(0), value - verification_cost
                - number(contract.step_cost) * used_new
                - number(contract.migration_byte_cost) * migration_bytes)
    certificate = {
        "schema": 2, "proof_kind": ("finite-recorded-feedback-intervals" if feedback else
                                    "exhaustive-declared-finite-domain"),
        "scope": "bounded-computation-only",
        "base_digest": core.state_digest(), "candidate_digest": candidate.state_digest(),
        "proposal_digest": sha256_json(proposal.operations), "proposal_source": proposal.source,
        "contract_digest": contract.digest,
        "goal_digest": GoalSpec(**contract.goal).digest,
        "context_digest": sha256_json(context),
        "baseline_value": str(baseline), "candidate_value": str(value),
        "verification_steps": used_old + used_new,
        "migration_bytes": migration_bytes,
        "cost_semantics": "authorized-logical-instructions-and-encoded-migration-bytes",
        "strict_improvement": value > baseline,
        "equivalent": candidate.semantic_digest() == core.semantic_digest(),
        "keep_bounds": [str(baseline), str(baseline)],
        "rewrite_bounds": [str(value), str(value)],
    }
    if feedback:
        certificate.update(
            value_context="recorded-curriculum-with-actual-action-learning",
            deployment_admissible=certificate["equivalent"],
            baseline_bounds=[str(v) for v in old_bounds],
            candidate_bounds=[str(v) for v in new_bounds],
            keep_bounds=[str(max(Fraction(0), v - verification_cost
                                 - number(contract.step_cost) * used_old)) for v in old_bounds],
            rewrite_bounds=[str(max(Fraction(0), v - verification_cost
                                    - number(contract.step_cost) * used_new
                                    - number(contract.migration_byte_cost) * migration_bytes))
                            for v in new_bounds],
            unknown_episodes={"keep": old_unknown, "rewrite": new_unknown},
            comparison="candidate-lower-after-costs > keep-upper-after-costs")
    return certificate


def certify_rewrite(core, proposal, contract: FiniteContract, *, context=None,
                    byte_limit=16_777_216, step_limit=4_000_000):
    """Untrusted proof production, outside the certificate checker/selector."""
    with ExecutionProof(byte_limit=byte_limit, step_limit=step_limit) as proof:
        certificate = _rewrite_claim(core, proposal, contract, context)
    certificate["proof"] = {"kernel": "bounded-register-derivation/1",
                            "machine": proof.witnesses}
    certificate["proof_steps"] = proof.steps
    if len(canonical_bytes(certificate)) > byte_limit:
        raise ProofError("complete certificate exceeds its encoding bound")
    return certificate


def check_rewrite(core, proposal, contract, certificate, *, context=None,
                  byte_limit=16_777_216, step_limit=4_000_000, meter=None):
    """Derive the finite claim from proof data, without calling its producer.

    The fixed host rules reconstruct state migration, finite arithmetic and
    learning. Replaceable programs are justified only by supplied bounded
    instruction derivations. A missing/extra/invalid derivation is fatal even
    when the free computation would normally catch a program failure.
    """
    if (not isinstance(certificate, dict) or certificate.get("schema") != 2
            or len(canonical_bytes(certificate)) > byte_limit):
        raise ProofError("certificate encoding exceeds its finite bound")
    proof = certificate.get("proof")
    if (not isinstance(proof, dict) or set(proof) != {"kernel", "machine"}
            or proof["kernel"] != "bounded-register-derivation/1"
            or not isinstance(proof["machine"], list)):
        raise ProofError("unknown finite proof kernel")
    checked = ExecutionProof(proof["machine"], byte_limit=byte_limit, step_limit=step_limit)
    try:
        with checked:
            expected = _rewrite_claim(core, proposal, contract, context)
    finally:
        if meter is not None:
            meter["steps"] = checked.steps
    expected["proof"] = proof
    expected["proof_steps"] = checked.steps
    if canonical_bytes(expected) != canonical_bytes(certificate):
        raise ProofError("certificate claim does not follow from its derivation")
    return expected


def verify_rewrite(core, proposal, contract: FiniteContract, certificate: dict,
                   *, context=None, byte_limit=16_777_216, step_limit=4_000_000) -> bool:
    try:
        expected = check_rewrite(core, proposal, contract, certificate, context=context,
                                 byte_limit=byte_limit, step_limit=step_limit)
        return ((expected["strict_improvement"] or expected["equivalent"]
                 and number(expected["candidate_value"]) >= number(expected["baseline_value"]))
                and expected.get("deployment_admissible", True))
    except (ProofError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        return False


def reference_select(core, contract, entries, *, context=None, epsilon="1",
                     encoding_bound=16_777_216, step_limit=4_000_000):
    """Check a finite supplied class of (rewrite, proof) pairs; never produce one.

    The reported maximum/epsilon gap is only over this checked class, not over
    all programs or the unvisited part of the persistent byte enumeration.
    """
    epsilon = number(epsilon)
    encoding_bound, step_limit = nonnegative_int(encoding_bound), nonnegative_int(step_limit)
    if not 0 <= epsilon <= 1 or not isinstance(entries, list) or len(entries) > 256:
        raise ValueError("invalid finite reference request")
    if len(canonical_bytes(entries)) > encoding_bound:
        raise ValueError("joint code/proof encoding exceeds its bound")
    admissible, claims, consumed = [], [], 0
    for entry in entries:
        meter = {"steps": 0}
        try:
            if not isinstance(entry, dict):
                continue
            entry_keys = set(entry)
            if "operations" not in entry_keys or "certificate" not in entry_keys:
                continue
            if not entry_keys <= {"operations", "certificate", "source"}:
                continue
            if not isinstance(entry["operations"], list):
                continue
            source = entry.get("source", "external")
            proposal = core.propose_rewrite(entry["operations"], source=source)
            certificate = check_rewrite(
                core, proposal, contract, entry["certificate"], context=context,
                byte_limit=encoding_bound, step_limit=max(0, step_limit - consumed), meter=meter)
            claims.append(certificate)
            if certificate["proof_kind"] == "finite-recorded-feedback-intervals":
                # These intervals concern past courses, not a future policy.
                if not certificate["deployment_admissible"]:
                    continue
            if not (certificate["strict_improvement"] or certificate["equivalent"]
                    and number(certificate["candidate_value"]) >= number(certificate["baseline_value"])):
                continue
            lower, upper = map(number, certificate["rewrite_bounds"])
            if upper - lower <= epsilon:
                admissible.append((lower, upper, canonical_bytes(entry), proposal, certificate))
        except (ProofError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            continue
        finally:
            consumed += meter["steps"]
    if not admissible:
        return {"status": "NO_CERT", "checked_class": "supplied-finite-contract",
                "proof_steps": consumed, "claims": claims}
    lower, upper, _, proposal, certificate = min(
        admissible, key=lambda item: (-item[0], item[2]))
    return {"status": "CERTIFIED", "checked_class": "supplied-finite-contract",
            "proposal": proposal, "certificate": certificate,
            "lower": str(lower), "upper": str(upper), "epsilon": str(epsilon),
            "encoding_digest": sha256_json({"operations": proposal.operations,
                                            "certificate": certificate}),
            "proof_steps": consumed, "claims": claims}


@dataclass
class RiskLedger:
    """Protected exact allocation; its numbers are not a proof of a world's physics."""
    limit: str = "0"
    allocations: list[str] = None
    current_bound: str = "0"

    def __post_init__(self):
        self.allocations = list(self.allocations or ["0"])
        values = [number(self.limit), number(self.current_bound),
                  *[number(v) for v in self.allocations]]
        if (not all(0 <= value <= 1 for value in values)
                or sum(map(number, self.allocations)) > number(self.limit)
                or number(self.current_bound) > number(self.allocations[-1])):
            raise ValueError("invalid lifetime risk allocation")

    def allocate(self, amount: str):
        amount = number(amount)
        if amount < 0 or sum(map(number, self.allocations)) + amount > number(self.limit):
            raise GateError("new epoch would refresh or exceed lifetime risk")
        self.allocations.append(str(amount))
        self.current_bound = str(amount)

    def replace_bound(self, bound: str):
        value = number(bound)
        if not 0 <= value <= number(self.current_bound):
            raise GateError("replacement raises risk at the same state")
        self.current_bound = str(value)

    def state_dict(self):
        return {"limit": self.limit, "allocations": list(self.allocations),
                "current_bound": self.current_bound}
