"""Causal measures, finite continuation derivations and reference enumeration.

This is arithmetic/proof infrastructure for the existing Runtime, not a second
agent. World programs have only the existing data VM. Continuations call the
actual Runtime methods through a data-only organ. Unexpanded computation keeps
G's full prefix interval; it is never silently replaced by a successful run.
"""

from __future__ import annotations

import copy
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from functools import wraps
import json

from .gate import GateError, GoalSpec
from .history import HistoryValidationError
from .machine import (ExecutionProof, ExecutionFrontier, ProofError, execute, number,
                      data_view, data_inputs, proof_memo)
from .schema import (Event, canonical_bytes, nonnegative_int, sha256_json, sha256_bytes,
                     freeze_json, thaw_json, bounded_float)


_simulation = ContextVar("future_continuation", default=None)
_decision_work = ContextVar("decision_work", default=None)


def future_value_contract():
    """Finite inference semantics bound into every rewrite certificate context."""
    return {"version": 4, "branches": "shared-stochastic-expansions",
            "continuations": "keep-then-rewrite-schedule-prefix-reuse",
            "instructions": "shared-proof-tape-precall-fuel-frontier",
            "pure_reuse": ["experience-program-prediction", "goal-event-value",
                           "causal-data-program"],
            "memo": "proof-local-sha256-result-min-1MiB-or-bytes/8",
            "unexpanded": "authorized-goal-prefix-interval",
            "growth": "bounded-live-trial-same-experience-comparison"}


class _WorkFrontier(BaseException):
    """The authorized certification work is exhausted; no proof is claimed."""


class DecisionWork:
    """One finite work ledger shared by a certification and its nested calls."""

    __slots__ = ("limit", "spent")

    def __init__(self, limit):
        self.limit = nonnegative_int(limit)
        self.spent = 0

    def spend(self, amount=1):
        amount = nonnegative_int(amount)
        if self.spent + amount > self.limit:
            raise _WorkFrontier()
        self.spent += amount


def _spend(amount=1):
    ledger = _decision_work.get()
    if ledger is not None:
        ledger.spend(amount)



class _Cut(BaseException):
    """A proof frontier, never a simulated timeout or an organism exception."""


class _Choice(BaseException):
    def __init__(self, request, history, distribution=None):
        self.request, self.history = copy.deepcopy(request), copy.deepcopy(history)
        self.distribution = copy.deepcopy(distribution)


def _bounded_code(code):
    if (not isinstance(code, dict) or set(code) - {"view", "inputs", "result", "adapter"} != {"program", "fuel", "capacity"}
            or not isinstance(code["program"], list) or len(code["program"]) > 4096
            or not 1 <= nonnegative_int(code["fuel"]) <= 4096
            or not 0 <= nonnegative_int(code["capacity"]) <= 65536
            or len(canonical_bytes(code)) > 262144):
        raise ProofError("invalid total data program")
    if "adapter" in code:
        from .organ import passive_port_type
        try:
            passive_port_type(code["adapter"])
        except (ValueError, TypeError):
            raise ProofError("model adapter has no pure state transition law")


def _data(code, inputs, context):
    """One finite JSON result, encoded by byte.<i> memory cells and length.

    Invalid/timeout/oversize is the *specified default*, with all its mass
    retained. No conditioning on successful programs is performed.
    """
    try:
        if "view" in code:
            context = data_view(code["view"], context)
        inputs = {**inputs, **data_inputs(code.get("inputs", {}), context)}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        return None
    raw = canonical_bytes(freeze_json(context))
    if len(raw) > 262144:
        # A declared finite observation of the *same* evidence, matching the
        # Core's bounded read-only context convention. This is part of model
        # semantics, not an unannounced truncation during certification.
        raw = canonical_bytes({"truncated": True, "full_digest": sha256_bytes(raw),
                               "tail": raw[-65536:].decode("utf-8", errors="replace")})
    def compute():
        result = execute(code["program"], inputs, context=raw, fuel=code["fuel"],
                         capacity=code["capacity"])
        return {"status": result.status, "outputs": result.outputs,
                "memory": result.state["memory"]}
    # Project the context first, then bind every input actually seen by the
    # numeric VM. Result wiring still runs against this call's full context.
    result = proof_memo("causal-data-program",
                        [code["program"], inputs, raw.decode("utf-8"),
                         code["fuel"], code["capacity"]], compute)
    if result["status"] != "Done":
        return None
    try:
        if "result" in code:
            return data_view(code["result"], context, result["outputs"])
        length = number(result["outputs"].get("length", "-1"))
        if length.denominator != 1 or not 0 <= length <= 65536:
            return None
        values = [number(result["memory"][f"byte.{i}"]) for i in range(int(length))]
        if any(v.denominator != 1 or not 0 <= v <= 255 for v in values):
            return None
        return json.loads(bytes(map(int, values)).decode("utf-8"))
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        return None


def _distribution(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 64:
        raise ProofError("causal kernel must return a finite probability distribution")
    answer = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"mass", "answer"}:
            raise ProofError("invalid causal outcome")
        mass = number(item["mass"])
        if mass < 0 or len(canonical_bytes(item["answer"])) > 65536:
            raise ProofError("invalid causal probability or outcome bound")
        answer.append((mass, copy.deepcopy(item["answer"])))
    if sum((m for m, _ in answer), Fraction(0)) != 1:
        raise ProofError("causal kernel is not normalized")
    return answer


def _check_model(model, capability):
    # A prior member is a world model. The learner's own predictive
    # distribution is not one: substituting it for every member's feedback
    # erases what distinguishes the members, so it is not accepted here.
    allowed = {"code", "default", "member"}
    if (not isinstance(model, dict) or not allowed <= set(model)
            or set(model) - allowed
            or model["member"] != {"kernel": "data-only-causal-port/1", "capability": capability}):
        raise ProofError("world code lacks membership in this bounded port universe")
    _bounded_code(model["code"])
    phases = {"schedule", "observe", "execute", "check", "settle", "query"}
    if not isinstance(model["default"], dict) or set(model["default"]) - {"receive"} != phases:
        raise ProofError("world code needs a total default for every port query")
    for distribution in model["default"].values():
        _distribution(distribution)
    if len(canonical_bytes(model)) > 262144:
        raise ProofError("world code exceeds the finite membership bound")


@dataclass(frozen=True)
class PriorSpec:
    """A normalized finite measure or a total geometric model enumeration.

    Geometric index i>=1 carries 2^-i. Invalid enumerated code maps to the
    certified base model; duplicate models retain/merge their probability.
    These are constructive pi_prior/pi_mem rules, not empirical confidence.
    """

    capability: str
    base: dict
    models: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    enumerator: dict | None = None
    proof: str = "normalized-causal-enumeration/1"

    def __post_init__(self):
        if self.proof != "normalized-causal-enumeration/1":
            raise ProofError("unknown prior normalization proof")
        if (not isinstance(self.capability, str) or len(self.capability) != 64
                or any(c not in "0123456789abcdef" for c in self.capability)):
            raise ProofError("prior needs the current capability digest")
        _check_model(self.base, self.capability)
        if self.enumerator is None:
            if (not isinstance(self.models, list) or not 1 <= len(self.models) <= 256
                    or not isinstance(self.weights, list) or len(self.weights) != len(self.models)
                    or any(number(w) < 0 for w in self.weights)
                    or sum(map(number, self.weights), Fraction(0)) != 1):
                raise ProofError("finite causal prior must have unit mass")
            for model in self.models:
                _check_model(model, self.capability)
        else:
            if self.models or self.weights:
                raise ProofError("enumerated prior cannot discard or append probability")
            _bounded_code(self.enumerator)
        if len(canonical_bytes(self.state_dict())) > 1048576:
            raise ProofError("prior encoding exceeds its authorized input bound")

    def state_dict(self):
        return copy.deepcopy({"capability": self.capability, "base": self.base,
                              "models": self.models, "weights": self.weights,
                              "enumerator": self.enumerator, "proof": self.proof})

    @property
    def digest(self):
        return sha256_json(self.state_dict())

    def prefix(self, count):
        count = nonnegative_int(count)
        if count > 256:
            raise ProofError("model enumeration exceeds this computation quantum")
        if self.enumerator is None:
            size = min(count, len(self.models))
            items = [(copy.deepcopy(m), number(w)) for m, w in zip(self.models[:size], self.weights[:size])]
            return items, 1 - sum((w for _, w in items), Fraction(0))
        items = []
        for index in range(1, count + 1):
            model = _data(self.enumerator, {"index": index}, {"capability": self.capability})
            try:
                _check_model(model, self.capability)
            except (ProofError, ValueError, TypeError, KeyError, RecursionError):
                model = self.base
            items.append((copy.deepcopy(model), Fraction(1, 2 ** index)))
        return items, Fraction(1, 2 ** count)


@dataclass(frozen=True)
class FutureQuantum:
    """Finite proof work limits, never a reward or a lifetime time horizon."""

    models: int = 4
    opportunities: int = 8
    branches: int = 64
    instructions: int = 200000
    bytes: int = 16777216

    def __post_init__(self):
        for name, limit in (("models", 256), ("opportunities", 256), ("branches", 4096),
                            ("instructions", 4000000), ("bytes", 67108864)):
            if not 1 <= nonnegative_int(getattr(self, name)) <= limit:
                raise ProofError("future proof exceeds its finite resource quantum")

    def state_dict(self):
        return dict(vars(self))


@dataclass(frozen=True)
class DecisionSpec:
    """A persisted owner authorization for per-step certified action choice.

    It is bound to the current GoalEpoch, the organ capability, the authorized
    causal prior and the finite compute quantum. `work` is the remaining
    certification work; the Runtime debits actual work to the resource budget
    and persists the remainder. Candidates `None` means the Core's finite
    generator; a listed finite set is used only when explicitly authorized.
    """

    goal_digest: str
    goal_epoch: int
    capability: str
    prior_digest: str
    quantum: FutureQuantum
    epsilon: str = "0"
    limit: int = 16
    candidates: list | None = None
    work: int = 4096

    def __post_init__(self):
        for name in ("goal_digest", "capability", "prior_digest"):
            value = getattr(self, name)
            if (not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)):
                raise ProofError("decision authorization needs a digest")
        nonnegative_int(self.goal_epoch)
        if not isinstance(self.quantum, FutureQuantum):
            raise ProofError("decision authorization needs a finite future quantum")
        epsilon = number(self.epsilon)
        if not 0 <= epsilon <= 1:
            raise ProofError("decision epsilon must be in [0,1]")
        if not 1 <= nonnegative_int(self.limit) <= 256:
            raise ProofError("decision candidate limit must be in [1,256]")
        if self.candidates is not None:
            if (not isinstance(self.candidates, list) or not 1 <= len(self.candidates) <= 256
                    or any(not isinstance(action, dict) or not action for action in self.candidates)):
                raise ProofError("decision candidates must be a finite nonempty action set")
            for action in self.candidates:
                if any(not isinstance(key, str) or not key for key in action):
                    raise ProofError("decision candidate has an invalid channel")
                for value in action.values():
                    bounded_float(value)
        if not 0 <= nonnegative_int(self.work) <= 1_000_000:
            raise ProofError("decision work must be finite")

    def state_dict(self):
        return {"goal_digest": self.goal_digest, "goal_epoch": self.goal_epoch,
                "capability": self.capability, "prior_digest": self.prior_digest,
                "quantum": self.quantum.state_dict(), "epsilon": str(number(self.epsilon)),
                "limit": int(self.limit), "candidates": copy.deepcopy(self.candidates),
                "work": int(self.work)}

    @property
    def digest(self):
        return sha256_json(self.state_dict())


def _kernel(model, request, history):
    phase = request["kind"]
    if phase not in model["default"]:
        raise ProofError("unknown causal query phase")
    if "adapter" in model["code"] and phase != "schedule":
        from .organ import passive_port_outcome, passive_port_type
        try:
            port = passive_port_type(model["code"]["adapter"])(**thaw_json(request["port"]))
            if sha256_json(port.describe().state_dict()) != model["member"]["capability"]:
                raise ValueError("passive adapter capability differs from its authorized model")
            return [(Fraction(1), passive_port_outcome(model["code"]["adapter"], thaw_json(request)))]
        except (ValueError, RuntimeError, KeyError, TypeError, IndexError, OverflowError):
            return _distribution(model["default"][phase])
    inputs = {"history_length": len(history["events"]), "phase": ("schedule", "observe", "execute", "check", "settle", "query", "receive").index(phase)}
    inputs.update({f"action.{k}": v for k, v in request.get("actions", {}).items()})
    for key in ("sequence", "budget"):
        if key in request:
            inputs[key] = request[key]
    try:
        data = _data(model["code"], inputs, {"history": history, "request": request})
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        data = None
    try:
        distribution = _distribution(data)
    except (ProofError, ValueError, TypeError, KeyError, RecursionError):
        distribution = _distribution(model["default"][phase])
    return distribution


def check_future_state(state, core, spec, birth, *, likelihood_basis=None):
    if state is None:
        return
    allowed = {"prior", "quantum", "authority", "anchor", "anchor_digest", "journal", "likelihood"}
    required = {"prior", "quantum", "authority", "anchor", "anchor_digest", "journal"}
    if not isinstance(state, dict) or not required <= set(state) <= allowed:
        raise ProofError("invalid protected causal evidence")
    prior = PriorSpec(**state["prior"])
    FutureQuantum(**state["quantum"])
    birth.authorize(state["authority"])
    anchor = nonnegative_int(state["anchor"])
    if not isinstance(state["journal"], list):
        raise ProofError("causal prior lost its evidence or capability anchor")
    # §26.2 scheme A: only the evidence window history[:needed] is read, where
    # needed = max(anchor, journal prefixes). The total length is checked
    # separately so the anchor/prefix bounds validation is not lost.
    total_length = core.history_length()
    needed = anchor
    for item in state["journal"]:
        if isinstance(item, dict) and type(item.get("prefix")) is int:
            needed = max(needed, item["prefix"])
    history = core.history_slice(0, needed)
    if (prior.capability != sha256_json(spec.state_dict()) or anchor > total_length
            or sha256_json(history[:anchor]) != state["anchor_digest"]):
        raise ProofError("causal prior lost its evidence or capability anchor")
    previous = anchor
    for item in state["journal"]:
        if (not isinstance(item, dict) or set(item) != {"prefix", "request", "answer"}
                or not previous <= nonnegative_int(item["prefix"]) <= total_length
                or not isinstance(item["request"], dict)
                or item["request"].get("kind") not in ("schedule", "observe", "execute", "check", "settle", "query", "receive")):
            raise ProofError("invalid causal intervention/evidence order")
        previous = item["prefix"]
    cache = state.get("likelihood")
    if cache is not None:
        # Structural validation.
        if not isinstance(cache, dict) or not {"count", "upto", "values"} <= set(cache):
            raise ProofError("invalid likelihood cache structure")
        cache_count = nonnegative_int(cache["count"])
        cache_upto = nonnegative_int(cache["upto"])
        cache_values = cache["values"]
        if cache_upto > len(state["journal"]):
            raise ProofError("likelihood cache upto exceeds journal length")
        if FutureQuantum(**state["quantum"]).models != cache_count:
            raise ProofError("likelihood cache count does not match quantum")
        entries, _ = prior.prefix(cache_count)
        if not isinstance(cache_values, list) or len(cache_values) != len(entries):
            raise ProofError("likelihood cache values length mismatch")
        # Recompute the first cache_upto entries from scratch and compare.
        # If the kernel hits an instruction frontier (e.g. inside a bounded
        # proof-tape context with a tight budget), skip the numeric validation —
        # the cache was produced by _commit outside any proof tape and can be
        # trusted; tampering is caught on unconstrained restore paths.
        try:
            if _likelihood_prefix_matches(state, history, likelihood_basis):
                return
            computed = _fold_likelihood(entries, history, state["journal"][:cache_upto],
                                        [Fraction(1)] * len(entries), 0)
        except ExecutionFrontier:
            computed = None
        if computed is not None:
            for j, v in enumerate(computed):
                stored = number(cache_values[j])
                if stored != v:
                    # The cache is a performance optimisation, not durable
                    # evidence.  If it no longer matches the journal (e.g. the
                    # organ law changed between save and restore), discard it
                    # rather than rejecting the restore.  The next live _commit
                    # rebuilds it from scratch.
                    state.pop("likelihood", None)
                    break


def check_decision_state(state, core, spec, birth, goal, goal_epoch, future):
    """Validate a restored decision authorization against the live subject.

    A persisted rule is inherited only for the same GoalEpoch, organ
    capability and causal prior. A stale rule is an invalid checkpoint, never
    a silent fallback to an older action policy.
    """
    if state is None:
        return None
    try:
        raw = dict(state)
        raw["quantum"] = FutureQuantum(**raw["quantum"])
        decision = DecisionSpec(**raw)
    except (TypeError, KeyError, ProofError) as exc:
        raise ProofError("invalid decision authorization") from exc
    if (not isinstance(goal_epoch, dict) or "number" not in goal_epoch
            or future is None or not isinstance(future.get("prior"), dict)):
        raise ProofError("decision authorization has no matching goal or prior")
    if (decision.capability != sha256_json(spec.state_dict())
            or decision.goal_digest != goal.digest
            or decision.goal_epoch != goal_epoch["number"]
            or decision.prior_digest != PriorSpec(**future["prior"]).digest):
        raise ProofError("decision authorization is stale for this goal/prior/capability")
    if decision.candidates is not None:
        for action in decision.candidates:
            if set(action) != set(spec.action_limits):
                raise ProofError("decision candidates differ from the port channels")
            for key, value in action.items():
                bounded_float(value, *spec.action_limits[key])
    return decision.state_dict()


def action_candidates(runtime, *, limit=16):
    """Finite candidates from declared values, the current action and actual experience.

    This is a general finite proposal rule of the Core/Runtime interface, not
    a task answer. The certificate never claims these candidates are the whole
    continuous action space; the returned class says so explicitly.
    """
    limit = max(1, min(256, int(limit)))
    spec = runtime.spec
    channels = tuple(spec.action_limits)
    if not channels:
        raise ProofError("the port has no action channel")
    candidates, seen = [], set()

    def add(action):
        if not isinstance(action, dict) or set(action) != set(channels):
            return False
        try:
            clean = {key: bounded_float(value, *spec.action_limits[key])
                     for key, value in action.items()}
        except (TypeError, ValueError):
            return False
        key = tuple((name, float(clean[name])) for name in channels)
        if key not in seen:
            seen.add(key)
            candidates.append(clean)
        return len(candidates) >= limit

    def current_value(channel):
        value = runtime.core.last_actions.get(channel)
        if value is None:
            value = runtime.birth.fallback.get(channel)
        if value is None:
            lo, hi = spec.action_limits[channel]
            value = max(lo, min(hi, 0.0))
        return bounded_float(value, *spec.action_limits[channel])

    current = {channel: current_value(channel) for channel in channels}
    if add(current) or len(candidates) >= limit:
        return candidates[:limit]
    for channel in channels:
        values = spec.action_values.get(channel)
        if not values:
            continue
        ordered = sorted(values, key=lambda value: (abs(float(value) - current[channel]), float(value)))
        for value in ordered:
            action = dict(current)
            action[channel] = value
            if add(action):
                return candidates[:limit]
    for channel in channels:
        lo, hi = spec.action_limits[channel]
        centre = current[channel]
        grid = sorted({bounded_float(max(lo, min(hi, value)), lo, hi) for value in
                       (lo, hi, centre, centre + (hi - lo) / 2, centre - (hi - lo) / 2)})
        for value in grid:
            action = dict(current)
            action[channel] = value
            if add(action):
                return candidates[:limit]
    for record in reversed(list(runtime.records.values())):
        context = record.get("context")
        if isinstance(context, dict) and isinstance(context.get("actions"), dict):
            if add(context["actions"]):
                return candidates[:limit]
    return candidates[:limit]


def _request(runtime, kind, **details):
    return {"kind": kind, "sequence": runtime.sequence,
            "budget": str(runtime.remaining_budget), "step": runtime.core.step_index,
            "lesson_id": runtime.lesson_id, "port": runtime.organ.state_dict(),
            "pending": runtime.pending_effect is not None,
            "ungraded": [{"command_id": key, **copy.deepcopy(record)}
                         for key, record in runtime.records.items() if runtime._is_open(record)],
            **copy.deepcopy(details)}


def _note(runtime, request, answer):
    if runtime.future is not None:
        runtime._causal_pending.append({"prefix": len(runtime.core._history_view()),
                                        "request": copy.deepcopy(request), "answer": copy.deepcopy(answer)})


def causal_entry(method):
    """Record external scheduling as evidence, including rejected requests.

    Nested Runtime calls are the same continuation, not fresh external input.
    The simulator uses this very boundary and never acquires live handles.
    """
    @wraps(method)
    def call(runtime, *args, **kwargs):
        outer = getattr(runtime, "_causal_depth", 0) == 0
        if outer and runtime.future is not None:
            # Canonical external requests use keyword arguments. Legacy direct
            # positional calls are retained with their exact positional data.
            answer = {"method": method.__name__, "args": list(args), "kwargs": kwargs}
            if method.__name__ == "set_goal" and args:
                answer["args"][0] = args[0].state_dict()
            if method.__name__ == "set_goal" and "goal" in kwargs:
                answer["kwargs"] = {**kwargs, "goal": kwargs["goal"].state_dict()}
            _note(runtime, _request(runtime, "schedule"), answer)
            try:
                runtime._commit(pending=runtime.pending_effect, halted=runtime.halted, advance=False)
            except BaseException:
                runtime._causal_pending = []
                raise
        runtime._causal_depth = getattr(runtime, "_causal_depth", 0) + 1
        try:
            return method(runtime, *args, **kwargs)
        except HistoryValidationError:
            # §26.2: a cold segment/index failed validation before use. Refuse
            # the read (fail-closed) and safely pause; the content never enters
            # a receipt, recall, learning or teaching decision. The pause must
            # persist even without future authorization (no causal pending).
            runtime._history_pause = True
            raise
        finally:
            runtime._causal_depth -= 1
            pause = getattr(runtime, "_history_pause", False)
            if outer and (runtime._causal_pending or pause):
                # Ordinary failure still yielded a real external input. A
                # persistence failure must not mutate the protected live view.
                pending = runtime._causal_pending
                runtime._history_pause = False
                # Pass the pause through _commit (not by mutating live halted
                # first, which would diverge the live view from the durable head).
                halted = ("history segment failed validation; restore from a trusted checkpoint"
                          if pause else runtime.halted)
                try:
                    runtime._commit(pending=runtime.pending_effect, halted=halted, advance=False)
                except BaseException:
                    if pause:
                        runtime.halted = halted  # fail-closed in memory if persistence failed
                    raise
                finally:
                    if runtime._causal_pending is pending:
                        runtime._causal_pending = []
    return call


def exchange(runtime, kind, operation, **details):
    """Actual unified-port outcome and causal intervention binding."""
    if runtime.future is None:
        return operation()
    request = _request(runtime, kind, **details)
    try:
        result = operation()
    except (ValueError, RuntimeError) as exc:
        _note(runtime, request, {"error": type(exc).__name__, "state": runtime.organ.state_dict()})
        raise
    def wire(value):
        if isinstance(value, Event):
            return value.state_dict()
        if isinstance(value, dict):
            return {key: wire(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [wire(item) for item in value]
        return value
    encoded = wire(result)
    answer = {"result": encoded, "event": isinstance(result, Event), "state": runtime.organ.state_dict()}
    _note(runtime, request, answer)
    return result


def proof_frontier():
    # A recursively attempted proof search is *unexpanded computation*. Stop
    # the derivation here, retaining the actual continuation's prefix interval.
    # Never execute R from V, never pretend this call returned NO_CERT.
    if _simulation.get() is not None:
        raise _Cut()


class _Port:
    def __init__(self, spec, state, oracle, supported, state_type):
        self.spec, self.state, self.oracle = spec, thaw_json(state), oracle
        self.supported = supported
        self.state_type = state_type

    def __getattribute__(self, name):
        if name in ("check_command", "execute_command", "settled_state", "query_command", "input_state"):
            if name not in object.__getattribute__(self, "supported"):
                raise AttributeError(name)
        return object.__getattribute__(self, name)

    def describe(self):
        return self.spec

    def state_dict(self):
        return copy.deepcopy(self.state)

    def load_state_dict(self, state):
        # The built-in passive adapters restore by constructing their data
        # class. Use that same pure rule; do not assume arbitrary body state
        # was accepted merely because a performance model supplied it.
        self.state = self.state_type(**thaw_json(state)).state_dict()

    def _call(self, kind, **details):
        answer = self.oracle.ask(kind, **details)
        if not isinstance(answer, dict) or not isinstance(answer.get("state"), dict):
            raise ValueError("invalid modeled port envelope")
        restored = self.state_type(**thaw_json(answer["state"])).state_dict()
        if canonical_bytes(restored) != canonical_bytes(answer["state"]):
            raise ValueError("modeled state is not a complete adapter state")
        self.state = restored
        if "error" in answer:
            errors = {"ValueError": ValueError, "RuntimeError": RuntimeError, "GateError": GateError}
            raise errors.get(answer["error"], RuntimeError)("modeled port failure")
        return Event(**answer["result"]) if answer.get("event") is True else copy.deepcopy(answer["result"])

    def observe(self):
        return self._call("observe")

    def check_command(self, command_id):
        return self._call("check", command_id=command_id)

    def execute_command(self, command_id, actions):
        return self._call("execute", command_id=command_id, actions=actions)

    def execute(self, actions):
        return self._call("execute", command_id=self.oracle.runtime.pending_effect["id"], actions=actions)

    def query_command(self, command_id):
        result = self._call("query", command_id=command_id)
        if (isinstance(result, dict) and result.get("status") == "done"
                and isinstance(result.get("result"), dict)
                and set(result["result"]) == {"time", "source", "type", "payload", "provenance"}):
            result["result"] = Event(**result["result"])
        return result

    def settled_state(self, command_ids):
        return self._call("settle", command_ids=list(command_ids))

    def input_state(self, payload):
        return self._call("receive", payload=payload)


class _Oracle:
    def __init__(self, path, model=None, budget=None):
        self.path, self.cursor, self.runtime = path, 0, None
        self.model, self.budget = model, budget

    def ask(self, kind, **details):
        request = _request(self.runtime, kind, **details)
        history = {"events": self.runtime.core._history_view(),
                   "causal": self.runtime.future["journal"] + self.runtime._causal_pending}
        distribution = None
        if self.model is not None:
            distribution = _kernel(self.model, request, history)
            possible = [(mass, answer) for mass, answer in distribution if mass]
            if len(possible) == 1 and possible[0][0] == 1:
                # Exact deterministic device/teacher steps need no replay of
                # an ever longer path. This changes work, not probabilities.
                # branches counts stochastic expansion, not deterministic I/O.
                # Opportunities and the enclosing proof/work ledger still bound
                # this continuation; no extra branch or instruction credit exists.
                return copy.deepcopy(possible[0][1])
        if self.cursor == len(self.path):
            raise _Choice(request, history, distribution)
        answer = copy.deepcopy(self.path[self.cursor])
        self.cursor += 1
        return answer


def _clone(runtime, oracle):
    # Never copy the live organ, checkpoint writer, file descriptors or drivers.
    from .runtime import SeedRuntime
    from .core import SeedCore
    from .gate import BirthSpec, FiniteContract, RiskLedger
    from .organ import ToySignalOrgan, EventOrgan, CharacterOrgan, ChoiceOrgan
    if isinstance(runtime.organ, _Port):
        # A modeled continuation may itself evaluate a per-step certificate at
        # a later external opportunity. It keeps the same pure adapter type and
        # the supplied model, never a live handle.
        state_type, supported = runtime.organ.state_type, runtime.organ.supported
    else:
        if type(runtime.organ) not in (ToySignalOrgan, EventOrgan, CharacterOrgan, ChoiceOrgan):
            raise ProofError("this port needs its own certified pure state-restore semantics")
        state_type = type(runtime.organ)
        supported = {name for name in ("check_command", "execute_command", "settled_state", "query_command", "input_state")
                     if callable(getattr(runtime.organ, name, None))}
    clone = object.__new__(SeedRuntime)
    state = runtime._state_view()
    clone.core = runtime.core.clone()
    clone.spec = runtime.spec
    clone.organ = _Port(clone.spec, state["organ"], oracle, supported, state_type)
    clone.checkpoints = None
    clone.birth = BirthSpec(**state["birth"])
    clone.goal = GoalSpec(**state["goal"])
    clone.contract = FiniteContract(**state["contract"]) if state["contract"] else None
    clone.risk = RiskLedger(**state["risk"])
    clone.gate = clone._gate(clone.core, clone.spec)
    for key in ("initial_budget", "remaining_budget", "resource_origin_budget"):
        setattr(clone, key, number(state[key]))
    for key in ("goals", "checkpoint_every", "halted", "pending_effect", "sequence", "lesson_id",
                "grants", "rewrite_episodes", "rewrite_due", "rewrite_status", "goal_epoch"):
        setattr(clone, key, copy.deepcopy(state[key]))
    clone._records = copy.deepcopy(state["records"])
    clone._evaluations = copy.deepcopy(state["evaluations"])
    clone._settled = copy.deepcopy(state["settled"])
    clone._rebuild_tail_index(clone._settled["tail"])
    clone.future = copy.deepcopy(runtime.future)
    clone.decision = copy.deepcopy(getattr(runtime, "decision", None))
    clone.think_segment = copy.deepcopy(state.get("think_segment"))
    clone.clock_loss = copy.deepcopy(state.get("clock_loss"))
    clone.failure_interval = runtime.failure_interval
    clone.rewrite_audit = copy.deepcopy(state.get("rewrite_audit", []))
    clone.growth_trial = copy.deepcopy(state.get("growth_trial"))
    clone.cohort_baseline = (clone.growth_trial["baseline"] if clone.growth_trial is not None
                             else copy.deepcopy(state.get("cohort_baseline")))
    clone.cohort_contexts = copy.deepcopy(state.get("cohort_contexts", {}))
    clone._growth_baseline_cache = None
    clone._likelihood_basis = getattr(runtime, "_likelihood_basis", None)
    clone._causal_pending, clone._causal_depth = [], 0
    # Safe external-opportunity snapshots may retain an unused intervention.
    for name in ("_forced_action", "_pending_forced"):
        if hasattr(runtime, name):
            setattr(clone, name, copy.deepcopy(getattr(runtime, name)))
    oracle.runtime = clone
    return clone


def _dispatch(runtime, answer):
    if (not isinstance(answer, dict) or set(answer) != {"method", "args", "kwargs"}
            or not isinstance(answer["args"], list) or not isinstance(answer["kwargs"], dict)):
        raise ValueError("invalid modeled external schedule")
    allowed = {"tick", "feedback", "think", "set_goal", "begin_lesson", "receive", "grant_resources", "reconcile_pending", "wait"}
    name, args, kwargs = answer["method"], copy.deepcopy(answer["args"]), copy.deepcopy(answer["kwargs"])
    if name not in allowed:
        raise ValueError("modeled schedule has no authority to call a host method")
    _spend(1 + (len(runtime.core.action_channels) if name == "tick" else 0))
    if name == "set_goal":
        if args:
            args[0] = GoalSpec(**args[0])
        elif "goal" in kwargs:
            kwargs["goal"] = GoalSpec(**kwargs["goal"])
    if name == "tick" and getattr(runtime, "_forced_action", None) is not None:
        # The forced action is an internal intervention of this certificate,
        # not an extra external call: the modeled teacher still asked `tick`.
        runtime._pending_forced = runtime._forced_action
        runtime._forced_action = None
        return runtime.tick()
    return getattr(runtime, name)(*args, **kwargs)


def migration_records(runtime, operations):
    records = thaw_json(runtime._records)
    for operation in operations:
        for record in records.values():
            if record.get("context") is None:
                continue
            record.setdefault("original_context", copy.deepcopy(record["context"]))
            if operation["op"] == "add_node":
                record["context"]["states"].append(0.0)
                record["context"]["previous"].append(0.0)
                if "default_nodes" in record["context"]:
                    record["context"]["default_nodes"].append(False)
            elif operation["op"] == "delete_node":
                record["context"]["states"].pop(operation["node"])
                record["context"]["previous"].pop(operation["node"])
                if "default_nodes" in record["context"]:
                    record["context"]["default_nodes"].pop(operation["node"])
    return records


def deployment_cost(runtime, candidate):
    quantum = FutureQuantum(**runtime.future["quantum"])
    unit = number(runtime.core.config.tick_cost) / runtime.core.config.machine_fuel
    return (2 * quantum.instructions * unit + number(runtime.core.config.tick_cost)
            * (1 + Fraction(len(canonical_bytes(candidate.state_dict())), 65536)))


def _start(runtime, proposal, rewrite, oracle, forced_action=None):
    clone = _clone(runtime, oracle)
    clone.rewrite_due = None
    clone.rewrite_status = None
    clone._forced_action = copy.deepcopy(forced_action)
    if rewrite:
        candidate = clone.core.rewrite_candidate(proposal)
        records = migration_records(runtime, proposal.operations)
        spent = deployment_cost(runtime, candidate)
        if spent > clone.remaining_budget:
            raise ProofError("rewrite continuation exceeds the authorized resources")
        clone._event(candidate, "rewrite", {"operations_digest": sha256_json(proposal.operations),
                     "cost": str(spent), "migration_bytes": len(canonical_bytes(candidate.state_dict()))}, "gate")
        protected = {"records": records, "rewrite_due": None,
                     "rewrite_status": None, "growth_trial": None}
        if clone.growth_trial is not None:
            protected["cohort_contexts"] = {
                identity: copy.deepcopy(context)
                for identity, context in clone.growth_trial["contexts"].items()
                if identity in records and records[identity]["evaluation"] is None}
        clone._commit(core=candidate, budget=clone.remaining_budget - spent,
                      protected=protected)
    return clone


def _tree(runtime, proposal, rewrite, model, quantum, budget, forced_action=None):
    goal = runtime.goal
    cuts = {}

    def prefix(clone):
        try:
            _spend(1)
            return goal.prefix_bounds(clone.core._history_view(), step_limit=quantum.instructions)
        except _WorkFrontier:
            cuts["work-frontier"] = cuts.get("work-frontier", 0) + 1
            return Fraction(0), Fraction(1)

    def visit(path, base=None, start=0, depth=0, scheduled=None):
        oracle = _Oracle(path, model, budget)
        clone = None
        last_bounds = (Fraction(0), Fraction(1))
        at_schedule = False
        token = _simulation.set(True)
        try:
            _spend(1)
            clone = (_start(runtime, proposal, rewrite, oracle, forced_action)
                     if base is None else _clone(base, oracle))
            for opportunity in range(start, quantum.opportunities):
                # Once G is exact, its future extensions cannot change it.
                lo, hi = prefix(clone)
                last_bounds = lo, hi
                if lo == hi:
                    return lo, hi
                if opportunity == start and scheduled is not None:
                    # The parent already derived this distribution on this
                    # exact completed state. Do not evaluate it again per child.
                    answer = scheduled
                else:
                    at_schedule = True
                    answer = oracle.ask("schedule")
                    at_schedule = False
                try:
                    _dispatch(clone, answer)
                except (ValueError, RuntimeError, KeyError, TypeError, IndexError, OverflowError) as exc:
                    if isinstance(exc, ProofError):
                        raise
                    # This is the real API's failure. It was not turned into
                    # success or removed from the modeled history.
                    continue
            reason = "opportunity-frontier"
        except _Choice as choice:
            if budget[0] > 0 and depth + oracle.cursor < 128:
                budget[0] -= 1
                distribution = (choice.distribution if choice.distribution is not None else
                                _kernel(model, choice.request, choice.history))
                if at_schedule:
                    # ask(schedule) has not mutated the completed Runtime.
                    # Resume each child here, not by executing its ancestors.
                    bounds = [(mass, visit([], clone, opportunity,
                                          depth + oracle.cursor + 1, answer))
                              for mass, answer in distribution if mass]
                else:
                    # A choice inside an API call may have partial effects.
                    # Replay from the last safe boundary, never that partial state.
                    bounds = [(mass, visit(path + [answer], base, start, depth, scheduled))
                              for mass, answer in distribution if mass]
                return tuple(sum((mass * bound[i] for mass, bound in bounds), Fraction(0)) for i in (0, 1))
            reason = "branch-frontier"
        except ExecutionFrontier:
            # last_bounds belongs to a completed, checked prefix. Partial
            # learning/API mutations are neither scored nor retained.
            reason = "instruction-frontier"
            cuts[reason] = cuts.get(reason, 0) + 1
            return last_bounds
        except _WorkFrontier:
            reason = "work-frontier"
        except _Cut:
            reason = "proof-search-frontier"
        finally:
            _simulation.reset(token)
        cuts[reason] = cuts.get(reason, 0) + 1
        try:
            return prefix(clone) if clone is not None else last_bounds
        except ExecutionFrontier:
            cuts["instruction-frontier"] = cuts.get("instruction-frontier", 0) + 1
            return last_bounds
    return visit([]), cuts


def _fold_likelihood(prior_entries, history, journal, start_values, start_idx):
    """Fold journal[start_idx:] into cumulative per-model likelihood values.

    Returns a new list of Fraction values; does not mutate start_values.
    prior_entries: [(model, mass), ...] from prior.prefix(count)
    start_values: [Fraction, ...] existing cumulative values per entry
    The result is identical to running from scratch on the whole journal
    up to start_idx + (len(journal) - start_idx) when start_values already
    encode journal[:start_idx].
    """
    values = list(start_values)
    for idx in range(start_idx, len(journal)):
        item = journal[idx]
        context = {"events": history[:item["prefix"]], "causal": journal[:idx]}
        answer = canonical_bytes(item["answer"])
        for j, (model, _mass) in enumerate(prior_entries):
            if values[j] == 0:
                continue
            distribution = _kernel(model, item["request"], context)
            factor = sum(
                (p for p, value in distribution if canonical_bytes(value) == answer),
                Fraction(0),
            )
            values[j] *= factor
    return values


def _bind_likelihood(future, core):
    """Remember the actual immutable inputs of a checked/computed cache.

    This is process-local acceleration, never checkpoint evidence. Restoring
    first checks the saved numbers and then rebuilds this binding. A journal
    item only reads events[:prefix] and causal[:index], so later events cannot
    invalidate an earlier factor. §26.2 scheme A: only history[:prefix] is read.
    """
    cache = future.get("likelihood") if future else None
    if cache is None:
        return None
    upto = cache["upto"]
    journal = future["journal"][:upto]
    prefix = max((item["prefix"] for item in journal), default=0)
    return freeze_json({"prior": future["prior"], "cache": cache,
                        "journal": journal, "history": core.history_slice(0, prefix)})


def _likelihood_prefix_matches(future, history, basis):
    cache = future.get("likelihood") if future else None
    if cache is None or basis is None or basis["cache"] != cache:
        return False
    upto = cache.get("upto", -1)
    if (upto < 0 or upto > len(future["journal"])
            or basis["prior"] != future["prior"]
            or basis["journal"] != future["journal"][:upto]):
        return False
    prefix = len(basis["history"])
    return prefix <= len(history) and basis["history"] == history[:prefix]


def _likelihood_values(future, history, entries, count, basis):
    cache = future.get("likelihood")
    if (cache is not None and cache.get("count") == count
            and len(cache.get("values", [])) == len(entries)
            and _likelihood_prefix_matches(future, history, basis)):
        start, values = cache["upto"], [number(v) for v in cache["values"]]
    else:
        start, values = 0, [Fraction(1)] * len(entries)
    return _fold_likelihood(entries, history, future["journal"], values, start)


def _posterior(runtime, prior, count):
    history = runtime.core._history_view()
    entries, residual = prior.prefix(count)
    values = _likelihood_values(runtime.future, history, entries, count,
                                getattr(runtime, "_likelihood_basis", None))

    weighted = [(model, mass * v) for (model, mass), v in zip(entries, values)]
    lower = sum((mass for _, mass in weighted), Fraction(0))
    return weighted, lower, lower + residual, residual


def posterior_bounds(runtime, count=None):
    if runtime.future is None:
        raise ProofError("no authorized causal prior")
    prior = PriorSpec(**runtime.future["prior"])
    count = FutureQuantum(**runtime.future["quantum"]).models if count is None else count
    _, lo, hi, residual = _posterior(runtime, prior, count)
    return {"lower": str(lo), "upper": str(hi), "model_tail": str(residual),
            "status": "VALID" if lo > 0 else "MODEL_CLASS_FALSIFIED" if hi == 0 else "UNRESOLVED_SUPPORT"}


def approximation_state(model):
    """How far one model is from the learner's own model.

    Returns (truncated_mass, merged_contexts). Neither is turned into an
    interval widening: a multi-step value bound would also have to cover the
    evidence likelihoods, which are computed with the same approximate
    kernel. Until that coupling is proven, a model with either property does
    not certify; exact models (both zero) do.
    """
    snapshot = model.get("experience") if isinstance(model, dict) else None
    if not isinstance(snapshot, dict):
        return Fraction(0), 0
    try:
        mass = number(snapshot.get("truncated_mass", 0))
    except (ValueError, TypeError, ProofError):
        mass = Fraction(0)
    return max(Fraction(0), min(Fraction(1), mass)), int(snapshot.get("merge_count", 0) or 0)


def action_bounds(runtime, action, quantum):
    """Finite value interval for one forced first action under the belief.

    The action is a normal per-step intervention, not a structural rewrite.
    The first modeled tick uses it; the continuation is the same Runtime.
    """
    if runtime.future is None or runtime.goal.history is None:
        raise ProofError("action CertArgMax requires the authorized prior and history G")
    check_future_state(runtime.future, runtime.core, runtime.spec, runtime.birth,
                       likelihood_basis=getattr(runtime, "_likelihood_basis", None))
    prior = PriorSpec(**runtime.future["prior"])

    def interval():
        _spend(1)
        weighted, zlo, zhi, residual = _posterior(runtime, prior, quantum.models)
        status = "VALID" if zlo > 0 else "MODEL_CLASS_FALSIFIED" if zhi == 0 else "UNRESOLVED_SUPPORT"
        lo, hi, cuts = Fraction(0), residual, {}
        budget = [quantum.branches]
        truncated_models, merged_models = 0, 0
        if zlo > 0:
            for model, mass in weighted:
                if not mass:
                    continue
                bounds, reasons = _tree(runtime, None, False, model, quantum, budget,
                                        forced_action=action)
                truncated, merged = approximation_state(model)
                truncated_models += int(truncated > 0)
                merged_models += int(merged > 0)
                lo += mass * bounds[0]
                hi += mass * bounds[1]
                for reason, count in reasons.items():
                    cuts[reason] = cuts.get(reason, 0) + count
            lo, hi = lo / zhi, min(Fraction(1), hi / zlo)
        else:
            lo, hi = Fraction(0), Fraction(1)
        return {"status": status, "lower": str(lo), "upper": str(hi),
                "support": {"status": status, "lower": str(zlo), "upper": str(zhi),
                            "model_tail": str(residual)},
                "approximation": {"truncated_models": truncated_models,
                                  "merged_models": merged_models},
                "frontiers": cuts, "action": copy.deepcopy(action)}

    try:
        return interval()
    except (_WorkFrontier, ExecutionFrontier) as exc:
        return {"status": "UNRESOLVED_SUPPORT", "lower": "0", "upper": "1",
                "support": {"status": "UNRESOLVED_SUPPORT", "lower": "0", "upper": "1",
                            "model_tail": "1"},
                "approximation": {"truncated_models": 0, "merged_models": 0},
                "frontiers": {"instruction-frontier" if isinstance(exc, ExecutionFrontier)
                              else "work-frontier": 1}, "action": copy.deepcopy(action)}


def certified_action(runtime, actions, quantum, *, epsilon="1", limit=16, work=None):
    """CertArgMax over a finite action set or the Core's finite candidates.

    Returns CERTIFIED only when the best lower bound is within epsilon of the
    largest upper bound among the other candidates. `actions=None` uses the
    general Core candidate rule; the returned `checked_class` says exactly
    which finite class was compared. `work` bounds the shared certification
    ledger; nested calls inherit the same ledger.
    """
    if actions is None:
        actions = action_candidates(runtime, limit=limit)
        checked_class = "core-generated-finite-candidates"
    else:
        checked_class = "supplied-finite-actions"
    if not isinstance(actions, list) or not 1 <= len(actions) <= 256:
        raise ProofError("CertArgMax requires a finite nonempty action set")
    epsilon = number(epsilon)
    if not 0 <= epsilon <= 1:
        raise ProofError("CertArgMax epsilon must be in [0,1]")
    outer = _decision_work.get()
    token = None
    if outer is None:
        ledger = DecisionWork(work if work is not None else
                              max(1, quantum.branches * (quantum.opportunities + 1) * len(actions)))
        token = _decision_work.set(ledger)
    else:
        ledger = outer
    try:
        bounds = [action_bounds(runtime, action, quantum) for action in actions]
    finally:
        if token is not None:
            _decision_work.reset(token)
    lowers = [number(bound["lower"]) for bound in bounds]
    uppers = [number(bound["upper"]) for bound in bounds]
    best = max(range(len(bounds)), key=lambda index: lowers[index])
    rival_upper = max((uppers[index] for index in range(len(bounds)) if index != best),
                      default=Fraction(0))
    certified = lowers[best] >= rival_upper - epsilon
    # Theta certifies an action against the current belief beta_t. A model
    # merged during learning *is* beta_t, so it certifies. A truncated
    # snapshot is a different, smaller model: certifying against it would
    # answer a question about a belief the subject does not hold, and the
    # multi-step coupling that would relate the two is not proven.
    approximate = any(bound.get("approximation", {}).get("truncated_models")
                      for bound in bounds)
    if approximate:
        certified = False
    return {"status": "CERTIFIED" if certified else "INCOMPLETE",
            "reason": "APPROXIMATE_MODEL" if approximate and not certified else None,
            "action": copy.deepcopy(actions[best]) if certified else None,
            "best": bounds[best], "lower": str(lowers[best]),
            "rival_upper": str(rival_upper), "epsilon": str(epsilon),
            "approximate": approximate,
            "checked_class": checked_class, "candidates": copy.deepcopy(actions),
            "bounds": bounds, "work_spent": ledger.spent, "work_limit": ledger.limit}


def _claim(runtime, proposal, quantum):
    if runtime.future is None or runtime.goal.history is None:
        raise ProofError("future value requires the authorized prior and existing history G")
    check_future_state(runtime.future, runtime.core, runtime.spec, runtime.birth,
                       likelihood_basis=getattr(runtime, "_likelihood_basis", None))
    candidate = runtime.core.rewrite_candidate(proposal)
    if candidate.node_count > runtime.gate.max_nodes or candidate.edge_count > runtime.gate.max_edges:
        raise ProofError("candidate exceeds the protected graph authorization")
    if (candidate.all_events() != runtime.core._history_view() or candidate.evidence != runtime.core.evidence
            or candidate.search_cursor != runtime.core.search_cursor):
        raise ProofError("candidate changed protected evidence")
    prior = PriorSpec(**runtime.future["prior"])
    posterior_cut = False
    try:
        weighted, zlo, zhi, residual = _posterior(runtime, prior, quantum.models)
    except ExecutionFrontier:
        weighted, zlo, zhi, residual = [], Fraction(0), Fraction(1), Fraction(1)
        posterior_cut = True
    status = "VALID" if zlo > 0 else "MODEL_CLASS_FALSIFIED" if zhi == 0 else "UNRESOLVED_SUPPORT"
    values, all_cuts = [], []
    budget = [quantum.branches]
    for rewrite in (False, True):
        lo, hi = Fraction(0), residual
        cuts = {"posterior-instruction-frontier": 1} if posterior_cut else {}
        if zlo > 0:
            for model, mass in weighted:
                if not mass:
                    continue
                bounds, reasons = _tree(runtime, proposal, rewrite, model, quantum, budget)
                lo += mass * bounds[0]
                hi += mass * bounds[1]
                for reason, count in reasons.items():
                    cuts[reason] = cuts.get(reason, 0) + count
            values.append([str(lo / zhi), str(min(Fraction(1), hi / zlo))])
        else:
            values.append(["0", "1"])
        all_cuts.append(cuts)
    return {"schema": 3, "proof_kind": "causal-future-prefix-intervals/1",
            "scope": "bounded-computation-only", "context_digest": sha256_json(runtime.rewrite_certificate_context()),
            "base_digest": runtime.core.state_digest(), "candidate_digest": candidate.state_digest(),
            "proposal_digest": sha256_json(proposal.operations), "proposal_source": proposal.source,
            "goal_digest": runtime.goal.digest,
            "goal_epoch": copy.deepcopy(runtime.goal_epoch), "prior_digest": prior.digest,
            "quantum": quantum.state_dict(), "support": {"status": status, "lower": str(zlo),
                "upper": str(zhi), "model_tail": str(residual)},
            "keep_bounds": values[0], "rewrite_bounds": values[1], "frontiers": all_cuts,
            "strict_improvement": status == "VALID" and number(values[1][0]) > number(values[0][1]),
            "migration_bytes": len(canonical_bytes(candidate.state_dict())),
            "deployment_cost": str(deployment_cost(runtime, candidate)),
            "cost_semantics": "actual-runtime-resource-debits-in-authorized-G-history"}


def certify_future(runtime, proposal):
    """Untrusted finite proof producer, never called by the value checker."""
    quantum = FutureQuantum(**runtime.future["quantum"])
    with ExecutionProof(byte_limit=quantum.bytes, step_limit=quantum.instructions,
                        bounded_frontiers=True) as proof:
        claim = _claim(runtime, proposal, quantum)
    claim["proof"] = {"kernel": "runtime-prefix-derivation/1", "machine": proof.witnesses}
    claim["proof_steps"] = proof.steps
    if len(canonical_bytes(claim)) > quantum.bytes:
        raise ProofError("future certificate exceeds its encoding quantum")
    return thaw_json(claim)


def check_future(runtime, proposal, certificate):
    """Fixed inference rules plus supplied VM steps; no solver/producer calls."""
    if runtime.future is None:
        raise ProofError("future prior is not authorized")
    quantum = FutureQuantum(**runtime.future["quantum"])
    if (not isinstance(certificate, dict) or len(canonical_bytes(certificate)) > quantum.bytes
            or not isinstance(certificate.get("proof"), dict)
            or set(certificate["proof"]) != {"kernel", "machine"}
            or certificate["proof"]["kernel"] != "runtime-prefix-derivation/1"):
        raise ProofError("invalid future proof envelope")
    if (certificate.get("context_digest") != sha256_json(runtime.rewrite_certificate_context())
            or certificate.get("base_digest") != runtime.core.state_digest()
            or proposal.base_digest != runtime.core.state_digest()):
        raise ProofError("future certificate belongs to another life context")
    proof = certificate["proof"]
    with ExecutionProof(proof["machine"], byte_limit=quantum.bytes, step_limit=quantum.instructions,
                        bounded_frontiers=True) as tape:
        claim = _claim(runtime, proposal, quantum)
    claim["proof"], claim["proof_steps"] = proof, tape.steps
    if canonical_bytes(claim) != canonical_bytes(certificate):
        raise ProofError("future value statement does not follow from its derivation")
    return claim


def select_future(runtime, entries, *, epsilon="1"):
    epsilon = number(epsilon)
    if not 0 <= epsilon <= 1 or not isinstance(entries, list) or len(entries) > 256:
        raise ProofError("invalid future reference request")
    admissible, claims = [], []
    for entry in entries:
        try:
            if not isinstance(entry, dict):
                continue
            entry_keys = set(entry)
            if "operations" not in entry_keys or "certificate" not in entry_keys:
                continue
            if not entry_keys <= {"operations", "certificate", "source"}:
                continue
            source = entry.get("source", "external")
            proposal = runtime.core.propose_rewrite(entry["operations"], source=source)
            claim = check_future(runtime, proposal, entry["certificate"])
            claims.append(claim)
            lo, hi = map(number, claim["rewrite_bounds"])
            if claim["strict_improvement"] and hi - lo <= epsilon:
                admissible.append((lo, canonical_bytes(entry), proposal, claim))
        except (ProofError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            continue
    if not admissible:
        return {"status": "NO_CERT", "claims": claims, "checked_class": "supplied-causal-future"}
    lo, encoding, proposal, claim = min(admissible, key=lambda item: (-item[0], item[1]))
    return {"status": "CERTIFIED", "claims": claims, "checked_class": "supplied-causal-future",
            "proposal": proposal, "certificate": claim, "entry": json.loads(encoding),
            "lower": str(lo), "upper": claim["rewrite_bounds"][1]}


def reference_solver(runtime, encoding_bits, *, epsilon="1", work=None):
    """Total Parse/Type/V_K/V_V/Compare over every bit string of length <= B.

    JSON encodings require whole bytes; other strings fail parsing. With no
    work prefix it checks the entire finite domain, however expensive. An
    explicit finite work prefix returns INCOMPLETE, with no near-optimality
    claim. An untrusted skip counter cannot manufacture coverage.
    """
    bound = nonnegative_int(encoding_bits)
    epsilon = number(epsilon)
    if bound > 8 * runtime.core.config.encoding_capacity or not 0 <= epsilon <= 1:
        raise ProofError("reference request exceeds its clock/encoding authorization")
    context = sha256_json(runtime.rewrite_certificate_context())
    best = None
    total = (1 << (bound + 1)) - 1
    work = total if work is None else nonnegative_int(work)
    for index in range(min(work, total)):
        length = (index + 1).bit_length() - 1
        rank = index - ((1 << length) - 1)
        if length % 8:
            continue
        try:
            raw = rank.to_bytes(length // 8, "big")
            entry = json.loads(raw.decode("utf-8"))
            if canonical_bytes(entry) != raw:
                continue
            selected = select_future(runtime, [entry], epsilon=str(epsilon))
            if selected["status"] == "CERTIFIED":
                if best is not None:
                    selected = select_future(runtime, [best, entry], epsilon=str(epsilon))
                best = copy.deepcopy(selected["entry"])
        except (ProofError, ValueError, TypeError, KeyError, UnicodeError, OverflowError, RecursionError):
            continue
    visited = min(work, total)
    complete = visited == total
    if sha256_json(runtime.rewrite_certificate_context()) != context:
        raise ProofError("reference life context changed while enumerating")
    return {"status": ("CERTIFIED" if best else "NO_CERT") if complete else "INCOMPLETE",
            "checked_class": "all-bit-encodings" if complete else "bit-encoding-prefix",
            "encoding_bits": bound, "domain_size": str(total), "visited": visited,
            "best": best, "epsilon": str(epsilon), "context": context,
            "coverage": {"start": 0, "stop": visited}, "complete": complete}
