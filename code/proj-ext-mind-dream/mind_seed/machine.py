"""Fuel-bounded data-only computation; programs have no host or organ handles."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from contextvars import ContextVar
from fractions import Fraction
from functools import lru_cache
import math
import re
import base64
from collections import OrderedDict
from typing import Mapping

from .schema import (canonical_bytes, nonnegative_int, sha256_json, sha256_bytes,
                     freeze_json, thaw_json, _text_bytes)
from .history import ContextRope, HistoryValidationError


# Shared finite path-depth bound for structured data wiring and raw-reference reads.
_DATA_PATH_DEPTH = 32


@dataclass(frozen=True)
class MachineResult:
    status: str
    state: dict
    used: int

    @property
    def outputs(self) -> dict[str, str]:
        return dict(self.state["outputs"])


def number(value, *, bits=4096) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError("expected a finite machine number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite machine number")
    if isinstance(value, str) and len(value) > bits * 2:
        raise ValueError("machine number encoding exceeds capacity")
    if isinstance(value, str):
        if not re.fullmatch(r"[+-]?\d+(?:(?:/\d+)|(?:\.\d+))?(?:[eE][+-]?\d+)?", value):
            raise ValueError("invalid machine number encoding")
        exponent = re.search(r"[eE]([+-]?\d+)$", value)
        if exponent and (len(exponent[1].lstrip("+-")) > 6 or abs(int(exponent[1])) > bits):
            raise ValueError("machine exponent exceeds capacity")
    parsed = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    if max(parsed.numerator.bit_length(), parsed.denominator.bit_length()) > bits:
        raise ValueError("machine number exceeds bit capacity")
    return parsed


class _RefMissing(Exception):
    """A read-only reference path does not resolve; distinct from an invalid spec."""


def _ref_binding(refs):
    """Freeze provider snapshots and self-compute content ids; never trust a caller cid.

    Returns ``(cids, store)``. Empty/absent refs yield ``(None, None)`` so the
    no-reference invocation stays byte-identical to the pre-reference machine.
    """
    if refs is None:
        return None, None
    if not isinstance(refs, Mapping):
        raise ValueError("machine refs must be a mapping of role to snapshot")
    if not refs:
        return None, None
    cids, store = {}, {}
    for role, content in refs.items():
        if not isinstance(role, str) or not role or len(role) > 1024:
            raise ValueError("invalid machine ref role")
        frozen = freeze_json(content)
        cids[role] = sha256_json(frozen)
        store[role] = frozen
    return cids, store


def _ref_resolve(refs, role_spec, path_spec, key, read):
    """Navigate a frozen snapshot by an explicit path; no host handle is reachable.

    ``key``/``read`` are the invoking instruction's register/key resolvers. A
    missing path raises ``_RefMissing``; an invalid role/path spec raises
    ``ValueError`` (the instruction relation turns that into ``Invalid``).
    """
    if refs is None:
        raise ValueError("machine invocation provides no references")
    role = key(role_spec)
    if role not in refs:
        raise _RefMissing()
    if not isinstance(path_spec, list) or len(path_spec) > _DATA_PATH_DEPTH:
        raise ValueError("invalid reference path")
    node = refs[role]
    for element in path_spec:
        if isinstance(element, list) and len(element) == 1:
            index = read(element[0])
            if index.denominator != 1:
                raise ValueError("reference index must be an integer")
            element = int(index)
        if isinstance(node, dict):
            if isinstance(element, str):
                if element not in node:
                    raise _RefMissing()
                node = node[element]
            elif isinstance(element, int) and not isinstance(element, bool):
                keys = sorted(node)
                if not -len(keys) <= element < len(keys):
                    raise _RefMissing()
                node = node[keys[element]]
            else:
                raise _RefMissing()
        elif isinstance(node, list):
            if isinstance(element, int) and not isinstance(element, bool):
                if not -len(node) <= element < len(node):
                    raise _RefMissing()
                node = node[element]
            else:
                raise _RefMissing()
        elif isinstance(node, str):
            if isinstance(element, int) and not isinstance(element, bool):
                data = node.encode("utf-8")
                if not -len(data) <= element < len(data):
                    raise _RefMissing()
                node = data[element]
            else:
                raise _RefMissing()
        else:
            raise _RefMissing()
    return node


def _prepare(
    program: list, inputs: Mapping[str, object], *, state: dict | None = None,
    memory: Mapping[str, object] | None = None, fuel: int = 256,
    capacity: int = 4096, bits: int = 4096, context: bytes = b"",
    ref_cids: dict | None = None,
) -> tuple[dict, bytes, int, int]:
    fuel, capacity = nonnegative_int(fuel), nonnegative_int(capacity)
    if fuel > 1_000_000 or capacity > 1_000_000 or not 16 <= bits <= 65536:
        raise ValueError("machine invocation exceeds trusted quantum")
    if not isinstance(program, list) or len(program) > 4096:
        raise ValueError("invalid machine program")
    if len(canonical_bytes(program)) > 262144 or len(canonical_bytes(inputs)) > 262144:
        raise ValueError("machine input encoding exceeds capacity")
    if context is not None and not isinstance(context, (bytes, ContextRope)):
        raise ValueError("machine read-only context must be bytes")
    binding_payload = {"program": program, "inputs": dict(inputs)}
    if ref_cids is not None:
        binding_payload["refs"] = dict(sorted(ref_cids.items()))
    binding = sha256_json(binding_payload)
    if state is None:
        if context is None:
            context = b""
        frame = {
            "binding": binding, "pc": 0, "registers": {},
            "memory": {str(k): str(number(v, bits=bits)) for k, v in (memory or {}).items()},
            "outputs": {}, "steps": 0, "halted": False,
            # §26.3: a rope context is committed, not copied; resume rebuilds it.
            "context": (dict(context.commitment()) if isinstance(context, ContextRope)
                        else base64.b64encode(context).decode("ascii")),
        }
        if ref_cids is not None:
            frame["refs"] = dict(sorted(ref_cids.items()))
    else:
        frame = deepcopy(state)
        if frame.get("binding") != binding:
            raise ValueError("resumed machine program or input changed")
        nonnegative_int(frame["steps"])
        nonnegative_int(frame["pc"])
        if type(frame["halted"]) is not bool:
            raise ValueError("invalid machine phase")
        for name in ("registers", "memory", "outputs"):
            if not isinstance(frame[name], dict):
                raise ValueError("invalid machine storage")
            for key, value in frame[name].items():
                if not isinstance(key, str) or len(key) > 1024:
                    raise ValueError("invalid machine storage key")
                number(value, bits=bits)
        expected_refs = dict(sorted(ref_cids.items())) if ref_cids is not None else None
        if frame.get("refs") != expected_refs:
            raise ValueError("resumed machine program or input changed")
    saved = frame.get("context", "")
    if state is None:
        context_bytes = context
    elif isinstance(saved, dict):
        # A suspended frame resumes only on the exact opening-time context.
        if context is None and fuel == 0:
            context_bytes = b""
        elif not isinstance(context, ContextRope) or context.commitment() != saved:
            raise ValueError("resumed machine context changed")
        else:
            context_bytes = context
    else:
        context_bytes = base64.b64decode(saved, validate=True)
    return frame, context_bytes, fuel, capacity


def _frame_storage_bytes(frame):
    # The immutable input is pinned separately and is not writable VM storage.
    # Its actual persisted size remains part of the owning Core's byte budget.
    return freeze_json({key: value for key, value in frame.items() if key != "context"}).byte_length


def _entry_bytes(key, value):
    return len(_text_bytes(key)) + len(b":") + len(canonical_bytes(value))


def _scalar_change(frame, previous, name):
    return len(canonical_bytes(frame[name])) - len(canonical_bytes(previous[name]))


def _own(frame, previous, name):
    # Copy-on-write: a rejected instruction must hand back ``previous`` untouched.
    if frame[name] is previous[name]:
        frame[name] = dict(previous[name])
    return frame[name]


def _put(frame, previous, name, key, value):
    """Write one storage entry; return its exact canonical-encoding byte change."""
    target = _own(frame, previous, name)
    if key in target:
        change = len(canonical_bytes(value)) - len(canonical_bytes(target[key]))
    else:
        change = _entry_bytes(key, value) + (len(b",") if target else 0)
    target[key] = value
    return change


def _drop(frame, previous, name, key):
    if key not in frame[name]:
        return 0
    target = _own(frame, previous, name)
    change = -_entry_bytes(key, target[key]) - (len(b",") if len(target) > 1 else 0)
    del target[key]
    return change


def _step(program, inputs, frame, context_bytes, *, capacity, bits, size, refs=None):
    """The single trusted instruction relation, shared by execution and proofs.

    ``size`` is ``_frame_storage_bytes(frame)``; the returned size is exactly
    that of the returned frame, maintained per written entry.
    """
    if frame["halted"]:
        return "Done", frame, 0, size
    pc = frame["pc"]
    if pc == len(program):
        previous, frame = frame, dict(frame)
        frame["halted"] = True
        frame["context"] = ""
        return "Done", frame, 0, size + _scalar_change(frame, previous, "halted")
    if not 0 <= pc < len(program):
        return "Invalid", frame, 0, size
    previous = frame
    frame = dict(previous)

    def register(index):
        index = nonnegative_int(index)
        if index >= 64:
            raise ValueError("register index outside capacity")
        return str(index)

    def read(index):
        return number(frame["registers"].get(register(index), "0"), bits=bits)

    def key(value):
        if isinstance(value, list) and len(value) == 1:
            return str(read(value[0]))
        if not isinstance(value, str) or not value or len(value) > 1024:
            raise ValueError("invalid memory or output key")
        return value

    def set_register(index, value):
        return _put(frame, previous, "registers", register(index), value)

    instruction = program[pc]
    try:
        if not isinstance(instruction, list) or not instruction:
            raise ValueError("invalid instruction")
        op, *args = instruction
        frame["pc"] += 1
        cells = frame["memory"]
        change = 0
        if op == "halt" and not args:
            frame["halted"] = True
            frame["context"] = ""
        elif op == "const" and len(args) == 2:
            change = set_register(args[0], str(number(args[1], bits=bits)))
        elif op == "input" and len(args) == 2:
            change = set_register(args[0], str(number(inputs.get(key(args[1]), 0), bits=bits)))
        elif op == "load" and len(args) == 2:
            change = set_register(args[0], str(number(cells.get(key(args[1]), 0), bits=bits)))
        elif op == "recall" and len(args) == 2:
            address = read(args[1])
            if address.denominator != 1 or not 0 <= address < len(context_bytes):
                raise ValueError("recall address outside retained context")
            change = set_register(args[0], str(context_bytes[int(address)]))
        elif op == "context_size" and len(args) == 1:
            change = set_register(args[0], str(len(context_bytes)))
        elif op == "store" and len(args) == 2:
            change = _put(frame, previous, "memory", key(args[0]), str(read(args[1])))
        elif op == "erase" and len(args) == 1:
            change = _drop(frame, previous, "memory", key(args[0]))
        elif op in ("add", "sub", "mul", "div", "mod", "lt", "eq", "xor", "and", "or") and len(args) == 3:
            target, a, b = register(args[0]), read(args[1]), read(args[2])
            if op == "add":
                value = a + b
            elif op == "sub":
                value = a - b
            elif op == "mul":
                value = a * b
            elif op == "div":
                value = a / b
            elif op == "mod":
                value = a % b
            elif op == "lt":
                value = int(a < b)
            elif op == "xor":
                value = int(a) ^ int(b)
            elif op == "and":
                value = int(a) & int(b)
            elif op == "or":
                value = int(a) | int(b)
            else:
                value = int(a == b)
            change = _put(frame, previous, "registers", target, str(number(value, bits=bits)))
        elif op == "tanh" and len(args) == 2:
            change = set_register(args[0], str(number(math.tanh(float(read(args[1]))), bits=bits)))
        elif op == "jump" and len(args) == 1:
            frame["pc"] = nonnegative_int(args[0])
        elif op == "jz" and len(args) == 2:
            if read(args[0]) == 0:
                frame["pc"] = nonnegative_int(args[1])
        elif op == "emit" and len(args) == 2:
            change = _put(frame, previous, "outputs", key(args[0]), str(read(args[1])))
        elif op in ("ref_size", "ref_load") and len(args) == 3:
            dst, role_spec, path_spec = args
            try:
                node = _ref_resolve(refs, role_spec, path_spec, key, read)
            except _RefMissing:
                if op == "ref_load":
                    raise ValueError("reference load path is absent")
                change = set_register(dst, "-1")
            else:
                if op == "ref_size":
                    if isinstance(node, (dict, list)):
                        measure = len(node)
                    elif isinstance(node, str):
                        measure = len(node.encode("utf-8"))
                    else:
                        measure = 1
                    change = set_register(dst, str(number(measure, bits=bits)))
                elif isinstance(node, bool):
                    change = set_register(dst, str(int(node)))
                elif node is None:
                    change = set_register(dst, "0")
                elif isinstance(node, (dict, list, str)):
                    raise ValueError("reference load needs a scalar leaf")
                else:
                    change = set_register(dst, str(number(node, bits=bits)))
        else:
            raise ValueError("unknown instruction or arity")
        size_now = (size + change + _scalar_change(frame, previous, "pc")
                    + _scalar_change(frame, previous, "halted"))
        if (len(frame["memory"]) > capacity or len(frame["outputs"]) > 256
                or size_now > 1_048_576):
            return "MemoryLimit", previous, 0, size
    except HistoryValidationError:
        # §26.2: a cold history segment failed validation on first read. This
        # must propagate (not become an Invalid program) so the Runtime safely
        # pauses; the tampered content never enters a computation result.
        raise
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        return "Invalid", previous, 0, size
    frame["steps"] += 1
    return (("Done" if frame["halted"] else "Running"), frame, 1,
            size_now + _scalar_change(frame, previous, "steps"))


_proof_tape = ContextVar("machine_proof_tape", default=None)
_record_proof = object()


class ProofError(RuntimeError):
    """Invalid proof data; must not become a candidate-program failure."""


class ExecutionFrontier(BaseException):
    """A call cannot fit its declared clock in the remaining proof quantum."""

    def __init__(self, steps, limit, fuel):
        self.steps, self.limit, self.fuel = steps, limit, fuel
        super().__init__(
            f"proof instruction frontier: {steps} + fuel {fuel} > {limit}")


def proof_memo(namespace, key, compute):
    """Reuse an exact pure inference only within this producer/checker run.

    The checker starts empty and independently derives the first occurrence.
    No producer result, live state, or cross-proof cache authorizes a hit.
    Callers must include every semantic input and perform no side effects.
    """
    tape = _proof_tape.get()
    if tape is None or not tape.bounded_frontiers:
        return compute()
    encoded = canonical_bytes([namespace, key])
    token = sha256_bytes(encoded)
    if token in tape._memo:
        return deepcopy(tape._memo[token])
    value = compute()
    # Only the digest and result are retained. Charging the full transient
    # input here lets large read-only contexts starve unrelated tiny entries.
    size = len(canonical_bytes([token, value]))
    if tape._memo_bytes + size <= min(1_048_576, tape.byte_limit // 8):
        tape._memo[token] = deepcopy(value)
        tape._memo_bytes += size
    return value


@lru_cache(maxsize=32)
def _text_commitment(context):
    return sha256_bytes(canonical_bytes(context))


def _context_commitment(context):
    # A rope frame already stores an O(1) commitment dict; hash it directly.
    return _text_commitment(context) if isinstance(context, str) else sha256_json(context)


def _proof_frame_digest(frame):
    # Context is immutable under _step and is bound by the invocation. Commit
    # it once, instead of re-encoding its base64 text at every instruction.
    return sha256_json({"state": {k: v for k, v in frame.items() if k != "context"},
                        "context_present": "context" in frame,
                        "context_digest": _context_commitment(frame.get("context", ""))})


class _DerivationCache:
    """Bounded pure-computation cache; checked facts never come from a producer."""

    def __init__(self):
        self.items, self.bytes = OrderedDict(), 0

    def get(self, key):
        entry = self.items.get(key)
        if entry is not None:
            self.items.move_to_end(key)
            return entry[0]

    def put(self, key, witness, result, steps):
        data = freeze_json({"witness": witness, "result": result, "steps": steps})
        size = data.byte_length
        if size > 8_388_608:
            return
        old = self.items.pop(key, None)
        self.bytes -= old[1] if old else 0
        self.items[key] = (data, size)
        self.bytes += size
        while self.bytes > 8_388_608 or len(self.items) > 2048:
            _, (_, retired) = self.items.popitem(last=False)
            self.bytes -= retired


_produced_derivations = _DerivationCache()
_checked_derivations = _DerivationCache()


def data_view(term, context, outputs=None):
    """Bounded JSON wiring around the numeric VM, without host capabilities.

    References, slices and constructors are explicit parts of the supplied
    program. They never silently replace a large history with its tail.
    """
    work = [4096]

    def reference(args):
        value = context
        path = args[0]
        if not isinstance(path, list) or len(path) > _DATA_PATH_DEPTH:
            raise ValueError("invalid data reference")
        try:
            for key in path:
                if not isinstance(key, (str, int)) or isinstance(key, bool):
                    raise ValueError("invalid data path")
                value = value[key]
        except (KeyError, IndexError, TypeError):
            if len(args) != 2:
                raise ValueError("missing data reference")
            value = args[1]
        return value

    def visit(item, depth=0):
        work[0] -= 1
        if depth > _DATA_PATH_DEPTH or work[0] < 0:
            raise ValueError("data wiring exceeds its finite bound")
        if isinstance(item, list) and item and isinstance(item[0], str) and item[0].startswith("$"):
            op, *args = item
            if op == "$ref" and len(args) in (1, 2):
                return deepcopy(reference(args))
            if op == "$slice" and len(args) == 3:
                source = args[0]
                value = (reference(source[1:]) if isinstance(source, list) and len(source) in (2, 3)
                         and source[0] == "$ref" else visit(source, depth + 1))
                if not isinstance(value, list):
                    raise ValueError("data slice needs an array")
                start, stop = map(nonnegative_int, args[1:])
                return deepcopy(value[start:stop])
            if op == "$out" and len(args) == 2:
                value = number((outputs or {})[args[0]])
                if args[1] == "number":
                    return float(value)
                if args[1] == "text":
                    return str(value)
                if args[1] == "integer" and value.denominator == 1:
                    return int(value)
                raise ValueError("invalid data output conversion")
            if op == "$case" and len(args) == 2 and isinstance(args[1], dict):
                key = str(number((outputs or {})[args[0]]))
                return visit(args[1][key], depth + 1)
            if op == "$concat" and len(args) == 1 and isinstance(args[0], list):
                values = [visit(v, depth + 1) for v in args[0]]
                if any(not isinstance(v, (str, int)) or isinstance(v, bool) for v in values):
                    raise ValueError("data concatenation needs text or integers")
                return "".join(map(str, values))
            raise ValueError("unknown data wiring instruction")
        if isinstance(item, list):
            return [visit(v, depth + 1) for v in item]
        if isinstance(item, dict):
            return {k: visit(v, depth + 1) for k, v in item.items()}
        return deepcopy(item)

    result = visit(term)
    if len(canonical_bytes(result)) > 262144:
        raise ValueError("projected data exceeds the VM input bound")
    return result


def data_inputs(bindings, context):
    """Declared numeric observations of structured data; no semantic inference."""
    if not isinstance(bindings, dict) or len(bindings) > 1024:
        raise ValueError("invalid data input bindings")
    values = {}
    for key, binding in bindings.items():
        if (not isinstance(binding, dict) or set(binding) - {"path", "default", "equals", "length"}
                or "path" not in binding):
            raise ValueError("invalid numeric data binding")
        value = data_view(["$ref", binding["path"], binding.get("default", 0)], context)
        if "equals" in binding:
            value = int(value == binding["equals"])
        if binding.get("length") is True:
            if not isinstance(value, (dict, list, str)):
                raise ValueError("length binding needs finite data")
            value = len(value)
        values[key] = str(number(value))
    return values


class ExecutionProof:
    """Finite instruction derivations; no searcher or organ is reachable here.

    Production is untrusted. Checking consumes the supplied derivation once,
    applies only the fixed one-instruction relation, and checks every binding.
    It never calls the producer or the whole-program execution loop.
    """

    def __init__(self, witnesses=_record_proof, *, byte_limit=16_777_216, step_limit=4_000_000,
                 bounded_frontiers=False):
        self.checking = witnesses is not _record_proof
        self.witnesses = deepcopy(witnesses) if self.checking else []
        self.byte_limit = nonnegative_int(byte_limit)
        self.step_limit = nonnegative_int(step_limit)
        if (not isinstance(self.witnesses, list)
                or len(canonical_bytes(self.witnesses)) > self.byte_limit):
            raise ProofError("execution proof exceeds its encoding bound")
        self.cursor = self.steps = self.bytes = 0
        self._calls, self._results = {}, []
        self.bounded_frontiers = bounded_frontiers
        self._memo, self._memo_bytes = {}, 0

    def __enter__(self):
        if _proof_tape.get() is not None:
            raise ProofError("proof checking cannot invoke a nested proof producer")
        self.token = _proof_tape.set(self)
        return self

    def __exit__(self, exc_type, exc, traceback):
        _proof_tape.reset(self.token)
        if exc_type is None and self.checking and self.cursor != len(self.witnesses):
            raise ProofError("execution proof has unused invocations")

    def invoke(self, program, inputs, **options):
        ref_cids = options.pop("ref_cids", None)
        ref_store = options.pop("ref_store", None)
        frame, context_bytes, fuel, capacity = _prepare(program, inputs, ref_cids=ref_cids, **options)
        # This fixed pre-call rule is identical for producer and checker.
        # It consumes no partial VM witness and never masquerades as Timeout.
        if self.bounded_frontiers and self.steps + fuel > self.step_limit:
            raise ExecutionFrontier(self.steps, self.step_limit, fuel)
        bits = options.get("bits", 4096)
        binding = sha256_json({"program": program, "inputs": dict(inputs),
                               "options": {key: value for key, value in options.items()
                                           if key != "context"},
                               "initial": frame})
        if not self.checking and binding not in self._calls:
            cached = _produced_derivations.get(binding)
            if cached is not None:
                if self.steps + cached["steps"] > self.step_limit:
                    raise ProofError("execution proof exceeds its instruction bound")
                self._calls[binding] = len(self._results)
                self._results.append((binding, cached["witness"], cached["steps"]))
                self.steps += cached["steps"]
                self._append(thaw_json(cached["witness"]))
                result = cached["result"]
                return MachineResult(result["status"], thaw_json(result["state"]), result["used"])
        if not self.checking and binding in self._calls:
            reference = self._calls[binding]
            witness = {"ref": reference, "binding": binding}
        elif not self.checking:
            witness = None
        if self.checking:
            if self.cursor >= len(self.witnesses):
                raise ProofError("execution proof is missing an invocation")
            witness = self.witnesses[self.cursor]
            self.cursor += 1
        if isinstance(witness, dict) and set(witness) == {"ref", "binding"}:
            reference = witness["ref"]
            if (type(reference) is not int or not 0 <= reference < len(self._results)
                    or witness["binding"] != binding):
                raise ProofError("invalid execution derivation reference")
            old_binding, ancestor, steps = self._results[reference]
            if old_binding != binding:
                raise ProofError("execution derivation reference binding mismatch")
            if self.steps + steps > self.step_limit:
                raise ProofError("execution proof exceeds its instruction bound")
            cache = _checked_derivations if self.checking else _produced_derivations
            cached = cache.get(sha256_json(ancestor) if self.checking else binding)
            if cached is not None:
                self.steps += steps
                self._results.append((binding, ancestor, steps))
                if not self.checking:
                    self._append(witness)
                result = cached["result"]
                return MachineResult(result["status"], thaw_json(result["state"]), result["used"])
            # Only bounded caches retain VM frames. An evicted result is
            # re-derived from its earlier witness using these identical inputs;
            # the DAG itself retains no unbounded collection of context frames.
            witness = ancestor
        if self.checking:
            expected_kernel = "bound-ref-step/2" if ref_cids is not None else "bound-context-step/1"
            expected_keys = {"kernel", "binding", "transitions", "status", "used", "final"}
            if ref_cids is not None:
                expected_keys = expected_keys | {"refs"}
            if (not isinstance(witness, dict)
                    or set(witness) != expected_keys
                    or witness["kernel"] != expected_kernel
                    or witness["binding"] != binding
                    or not isinstance(witness["transitions"], list)
                    or len(witness["transitions"]) > fuel + 1):
                raise ProofError("execution proof binding or clock mismatch")
            if ref_cids is not None and witness["refs"] != dict(sorted(ref_cids.items())):
                raise ProofError("execution proof reference commitment mismatch")
            hashes = witness["transitions"]
            checked_key = sha256_json(witness)
            cached = _checked_derivations.get(checked_key)
            if cached is not None:
                if self.steps + cached["steps"] > self.step_limit:
                    raise ProofError("execution proof exceeds its instruction bound")
                self.steps += cached["steps"]
                self._results.append((binding, cached["witness"], cached["steps"]))
                result = cached["result"]
                return MachineResult(result["status"], thaw_json(result["state"]), result["used"])
        else:
            kernel = "bound-ref-step/2" if ref_cids is not None else "bound-context-step/1"
            witness = {"kernel": kernel, "binding": binding, "transitions": []}
            if ref_cids is not None:
                witness["refs"] = dict(sorted(ref_cids.items()))
            hashes = None
        used, status, size = 0, "Running", None
        if len(frame["memory"]) > capacity:
            status = "MemoryLimit"
        else:
            size = _frame_storage_bytes(frame)
            if size > 1_048_576:
                status = "MemoryLimit"
        if self.checking:
            # The proof, not a free candidate loop, supplies the finite steps.
            for digest in hashes:
                if status != "Running" or used >= fuel or frame["halted"]:
                    raise ProofError("proof advances a stopped computation")
                if self.steps >= self.step_limit:
                    raise ProofError("execution proof exceeds its instruction bound")
                status, frame, delta, size = _step(program, inputs, frame, context_bytes,
                                                    capacity=capacity, bits=bits, size=size,
                                                    refs=ref_store)
                used += delta
                self.steps += 1
                if digest != _proof_frame_digest(frame):
                    raise ProofError("invalid instruction derivation")
            if status == "Running" and used < fuel and not frame["halted"]:
                raise ProofError("proof stops before its declared clock")
        else:
            while status == "Running" and used < fuel and not frame["halted"]:
                if self.steps >= self.step_limit:
                    raise ProofError("execution proof exceeds its instruction bound")
                status, frame, delta, size = _step(program, inputs, frame, context_bytes,
                                                    capacity=capacity, bits=bits, size=size,
                                                    refs=ref_store)
                used += delta
                witness["transitions"].append(_proof_frame_digest(frame))
                self.steps += 1
        if status == "Running":
            status = "Done" if frame["halted"] else "Timeout"
        conclusion = {"status": status, "used": used, "final": _proof_frame_digest(frame)}
        if self.checking:
            if canonical_bytes({key: witness[key] for key in conclusion}) != canonical_bytes(conclusion):
                raise ProofError("execution proof conclusion mismatch")
        else:
            witness.update(conclusion)
            self._calls[binding] = len(self._results)
            self._append(witness)
        result = freeze_json({"status": status, "state": frame, "used": used})
        self._results.append((binding, freeze_json(witness), len(witness["transitions"])))
        cache = _checked_derivations if self.checking else _produced_derivations
        cache.put(checked_key if self.checking else binding, witness, result, len(witness["transitions"]))
        return MachineResult(status, frame, used)

    def _append(self, witness):
        self.bytes += len(canonical_bytes(witness))
        if self.bytes > self.byte_limit:
            raise ProofError("execution proof exceeds its encoding bound")
        self.witnesses.append(witness)


def in_proof_context() -> bool:
    """Whether this invocation must retain the proof tape's full VM witness."""
    return _proof_tape.get() is not None


def execute(
    program: list, inputs: Mapping[str, object], *, state: dict | None = None,
    memory: Mapping[str, object] | None = None, fuel: int = 256,
    capacity: int = 4096, bits: int = 4096, context: bytes = b"",
    refs: Mapping[str, object] | None = None,
) -> MachineResult:
    ref_cids, ref_store = _ref_binding(refs)
    options = dict(state=state, memory=memory, fuel=fuel, capacity=capacity,
                   bits=bits, context=context)
    tape = _proof_tape.get()
    if tape is not None:
        return tape.invoke(program, inputs, ref_cids=ref_cids, ref_store=ref_store, **options)
    frame, context_bytes, fuel, capacity = _prepare(program, inputs, ref_cids=ref_cids, **options)
    if len(frame["memory"]) > capacity:
        return MachineResult("MemoryLimit", frame, 0)
    size = _frame_storage_bytes(frame)
    if size > 1_048_576:
        return MachineResult("MemoryLimit", frame, 0)
    used, status = 0, "Running"
    while status == "Running" and used < fuel and not frame["halted"]:
        status, frame, delta, size = _step(program, inputs, frame, context_bytes,
                                            capacity=capacity, bits=bits, size=size,
                                            refs=ref_store)
        used += delta
    if status == "Running":
        status = "Done" if frame["halted"] else "Timeout"
    return MachineResult(status, frame, used)
