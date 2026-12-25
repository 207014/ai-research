"""Bounded data-only VM for the clean seed.

The VM is the seed's own finite computation substrate: programs see only
numbers, strings, bounded memory and read-only references. It has no host
handles, no proof tape, no history rope and no persistence protocol. Fuel and
capacity are life-protection limits (a task cannot run away), not correctness
scaffolding.

``execute`` keeps the historical signature shape so the seed core and the
experience programs can share one execution law.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

_DATA_PATH_DEPTH = 32
FRAME_TEXT_LIMIT = 1_048_576
OUTPUT_LIMIT = 256
REGISTER_LIMIT = 64
_NUMBER_RE = re.compile(r"[+-]?\d+(?:(?:/\d+)|(?:\.\d+))?(?:[eE][+-]?\d+)?")
_EXPONENT_RE = re.compile(r"[eE]([+-]?\d+)$")


@dataclass(frozen=True)
class MachineResult:
    status: str
    state: dict
    used: int

    @property
    def outputs(self) -> dict[str, str]:
        return dict(self.state["outputs"])


def number(value, *, bits=4096) -> Fraction:
    if isinstance(value, Fraction):
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > bits:
            raise ValueError("machine number exceeds bit capacity")
        return value
    if type(value) is int:
        if value.bit_length() > bits:
            raise ValueError("machine number exceeds bit capacity")
        return Fraction(value)
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError("expected a finite machine number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite machine number")
        parsed = Fraction(str(value))
    else:
        if len(value) > bits * 2:
            raise ValueError("machine number encoding exceeds capacity")
        if not _NUMBER_RE.fullmatch(value):
            raise ValueError("invalid machine number encoding")
        exponent = _EXPONENT_RE.search(value)
        if exponent and (len(exponent.group(1).lstrip("+-")) > 6 or abs(int(exponent.group(1))) > bits):
            raise ValueError("machine exponent exceeds capacity")
        parsed = Fraction(value)
    if max(parsed.numerator.bit_length(), parsed.denominator.bit_length()) > bits:
        raise ValueError("machine number exceeds bit capacity")
    return parsed


def _nonnegative_int(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


class _RefMissing(Exception):
    """A read-only reference path does not resolve; distinct from an invalid spec."""


def _ref_binding(refs):
    """Return (content ids, read-only store); absent refs stay absent."""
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
        cids[role] = _digest(content)
        store[role] = content
    return cids, store


def _ref_resolve(refs, role_spec, path_spec, key, read):
    """Navigate a read-only snapshot by an explicit path; no host handle is reachable."""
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
    capacity: int = 4096, bits: int = 4096, context=b"",
    ref_cids: dict | None = None,
) -> tuple[dict, bytes, int, int]:
    fuel, capacity = _nonnegative_int(fuel), _nonnegative_int(capacity)
    if fuel > 1_000_000 or capacity > 1_000_000 or not 16 <= bits <= 65536:
        raise ValueError("machine invocation exceeds trusted quantum")
    if not isinstance(program, list) or len(program) > 4096:
        raise ValueError("invalid machine program")
    if len(_canonical(program)) > 262144 or len(_canonical(inputs)) > 262144:
        raise ValueError("machine input encoding exceeds capacity")
    if context is not None and not isinstance(context, (bytes, bytearray, dict)):
        raise ValueError("machine context must be bytes or a current-value dict")
    if isinstance(context, dict):
        context = _canonical(context)
    binding_payload = {"program": program, "inputs": dict(inputs)}
    if ref_cids is not None:
        binding_payload["refs"] = dict(sorted(ref_cids.items()))
    binding = _digest(binding_payload)
    if state is None:
        frame = {
            "binding": binding, "pc": 0, "registers": {},
            "memory": {str(k): str(number(v, bits=bits)) for k, v in (memory or {}).items()},
            "outputs": {}, "steps": 0, "halted": False,
            "context": bytes(context or b""),
        }
        if ref_cids is not None:
            frame["refs"] = dict(sorted(ref_cids.items()))
    else:
        frame = deepcopy(state)
        if frame.get("binding") != binding:
            raise ValueError("resumed machine program or input changed")
        if not isinstance(frame.get("registers"), dict) or not isinstance(frame.get("memory"), dict) \
                or not isinstance(frame.get("outputs"), dict):
            raise ValueError("invalid machine storage")
        _nonnegative_int(frame.get("steps"))
        _nonnegative_int(frame.get("pc"))
        if type(frame.get("halted")) is not bool:
            raise ValueError("invalid machine phase")
        for name in ("registers", "memory", "outputs"):
            for key, value in frame[name].items():
                if not isinstance(key, str) or len(key) > 1024:
                    raise ValueError("invalid machine storage key")
                number(value, bits=bits)
        expected_refs = dict(sorted(ref_cids.items())) if ref_cids is not None else None
        if frame.get("refs") != expected_refs:
            raise ValueError("resumed machine program or input changed")
        saved = frame.get("context", b"")
        if isinstance(saved, dict):
            saved = _canonical(saved)
        if not isinstance(saved, (bytes, bytearray)):
            raise ValueError("machine context must be bytes")
        saved = bytes(saved)
        if context is None or context == b"":
            context = saved
        elif bytes(context) != saved:
            raise ValueError("resumed machine context changed")
        frame["context"] = saved
    return frame, bytes(context or b""), fuel, capacity


def _entry_units(key, value) -> int:
    return len(key) + len(str(value))


def _frame_units(frame) -> int:
    return (sum(_entry_units(k, v) for k, v in frame["registers"].items())
            + sum(_entry_units(k, v) for k, v in frame["memory"].items())
            + sum(_entry_units(k, v) for k, v in frame["outputs"].items()))


def _own(frame, previous, name):
    if frame[name] is previous[name]:
        frame[name] = dict(previous[name])
    return frame[name]


def _put(frame, previous, name, key, value) -> int:
    target = _own(frame, previous, name)
    old = target.get(key)
    target[key] = value
    return _entry_units(key, value) - (_entry_units(key, old) if old is not None else 0)


def _drop(frame, previous, name, key) -> int:
    if key not in previous[name]:
        return 0
    target = _own(frame, previous, name)
    old = target.pop(key)
    return -_entry_units(key, old)


def _step(program, inputs, frame, context_bytes, *, capacity, bits, size, refs=None):
    """The single trusted instruction relation. A rejected instruction returns
    ``previous`` untouched; ``size`` is the bounded text-size estimate of the
    writable storage (memory, outputs, registers)."""
    if frame["halted"]:
        return "Done", frame, 0, size
    pc = frame["pc"]
    if pc == len(program):
        previous, frame = frame, dict(frame)
        frame["halted"] = True
        frame["context"] = b""
        return "Done", frame, 0, size
    if not 0 <= pc < len(program):
        return "Invalid", frame, 0, size
    previous = frame
    frame = dict(previous)

    def register(index):
        index = _nonnegative_int(index)
        if index >= REGISTER_LIMIT:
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
            frame["context"] = b""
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
            frame["pc"] = _nonnegative_int(args[0])
        elif op == "jz" and len(args) == 2:
            if read(args[0]) == 0:
                frame["pc"] = _nonnegative_int(args[1])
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
                elif isinstance(node, (dict, list)):
                    raise ValueError("reference load needs a scalar leaf")
                else:
                    change = set_register(dst, str(number(node, bits=bits)))
        else:
            raise ValueError("unknown instruction or arity")
        size_now = size + change
        if (len(frame["memory"]) > capacity or len(frame["outputs"]) > OUTPUT_LIMIT
                or size_now > FRAME_TEXT_LIMIT):
            return "MemoryLimit", previous, 0, size
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        return "Invalid", previous, 0, size
    frame["steps"] += 1
    return "Done" if frame["halted"] else "Running", frame, 1, size_now


def execute(
    program: list, inputs: Mapping[str, object], *, state: dict | None = None,
    memory: Mapping[str, object] | None = None, fuel: int = 256,
    capacity: int = 4096, bits: int = 4096, context=b"",
    refs: Mapping[str, object] | None = None,
) -> MachineResult:
    """Run one finite program invocation and return its bounded frame.

    ``state`` resumes an interrupted frame; the caller must pass the same
    program, inputs, references and current context. A Timeout frame can be
    saved and resumed; no proof or history commitment is involved.
    """
    ref_cids, ref_store = _ref_binding(refs)
    frame, context_bytes, fuel, capacity = _prepare(
        program, inputs, state=state, memory=memory, fuel=fuel,
        capacity=capacity, bits=bits, context=context, ref_cids=ref_cids)
    if len(frame["memory"]) > capacity:
        return MachineResult("MemoryLimit", frame, 0)
    size = _frame_units(frame)
    if size > FRAME_TEXT_LIMIT:
        return MachineResult("MemoryLimit", frame, 0)
    used, status = 0, "Running"
    while status == "Running" and used < fuel and not frame["halted"]:
        status, frame, delta, size = _step(
            program, inputs, frame, context_bytes, capacity=capacity,
            bits=bits, size=size, refs=ref_store)
        used += delta
    if status == "Running":
        status = "Done" if frame["halted"] else "Timeout"
    return MachineResult(status, frame, used)


def execute_output(
    program: list, inputs: Mapping[str, object], *,
    fuel: int = 128, capacity: int = 64, bits: int = 4096,
) -> tuple[str, dict[str, Fraction]]:
    """Stateless read-only execution returning (status, outputs_as_Fractions).

    Exact instruction-level equivalent of ``execute`` when ``state=None``,
    ``memory=None``, ``context=b""``, ``refs=None`` and the frame is discarded,
    without JSON/SHA-256 frame-binding overhead or Fraction<->str round-trips.
    """
    fuel, capacity = _nonnegative_int(fuel), _nonnegative_int(capacity)
    if fuel > 1_000_000 or capacity > 1_000_000 or not 16 <= bits <= 65536:
        raise ValueError("machine invocation exceeds trusted quantum")
    if not isinstance(program, list) or len(program) > 4096:
        raise ValueError("invalid machine program")
    regs: dict[int, Fraction] = {}
    reg_sizes: dict[int, int] = {}
    cells: dict[str, Fraction] = {}
    cell_sizes: dict[str, int] = {}
    outputs: dict[str, Fraction] = {}
    out_sizes: dict[str, int] = {}
    size = 0
    pc = 0
    used = 0
    n_prog = len(program)
    zero = Fraction(0)

    def chk_reg(idx):
        if type(idx) is not int or idx < 0 or idx >= REGISTER_LIMIT:
            raise ValueError("register index outside capacity")
        return idx

    def rd(idx):
        return regs.get(chk_reg(idx), zero)

    def rd_key(spec):
        if isinstance(spec, list) and len(spec) == 1:
            return str(rd(spec[0]))
        if not isinstance(spec, str) or not spec or len(spec) > 1024:
            raise ValueError("invalid memory or output key")
        return spec

    while used < fuel:
        if pc == n_prog:
            return "Done", outputs
        if not 0 <= pc < n_prog:
            return "Invalid", outputs
        instruction = program[pc]
        try:
            if not isinstance(instruction, list) or not instruction:
                raise ValueError("invalid instruction")
            op, *args = instruction
            next_pc = pc + 1
            if op == "halt" and not args:
                return "Done", outputs
            if op == "const" and len(args) == 2:
                r = chk_reg(args[0])
                val = number(args[1], bits=bits)
                new_u = len(str(r)) + len(str(val))
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = val, new_u, size + delta
            elif op == "input" and len(args) == 2:
                r = chk_reg(args[0])
                val = number(inputs.get(rd_key(args[1]), zero), bits=bits)
                new_u = len(str(r)) + len(str(val))
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = val, new_u, size + delta
            elif op == "load" and len(args) == 2:
                r = chk_reg(args[0])
                val = cells.get(rd_key(args[1]), zero)
                new_u = len(str(r)) + len(str(val))
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = val, new_u, size + delta
            elif op == "recall" and len(args) == 2:
                return "Invalid", outputs
            elif op == "context_size" and len(args) == 1:
                r = chk_reg(args[0])
                new_u = len(str(r)) + 1
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = zero, new_u, size + delta
            elif op == "store" and len(args) == 2:
                k, val = rd_key(args[0]), rd(args[1])
                if k not in cells and len(cells) + 1 > capacity:
                    return "MemoryLimit", outputs
                new_u = len(k) + len(str(val))
                delta = new_u - cell_sizes.get(k, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                cells[k], cell_sizes[k], size = val, new_u, size + delta
            elif op == "erase" and len(args) == 1:
                k = rd_key(args[0])
                if k in cells:
                    cells.pop(k)
                    size -= cell_sizes.pop(k)
            elif op in ("add", "sub", "mul", "div", "mod", "lt", "eq", "xor", "and", "or") and len(args) == 3:
                r, a, b = chk_reg(args[0]), rd(args[1]), rd(args[2])
                if op == "add":
                    raw = a + b
                elif op == "sub":
                    raw = a - b
                elif op == "mul":
                    raw = a * b
                elif op == "div":
                    raw = a / b
                elif op == "mod":
                    raw = a % b
                elif op == "lt":
                    raw = int(a < b)
                elif op == "xor":
                    raw = int(a) ^ int(b)
                elif op == "and":
                    raw = int(a) & int(b)
                elif op == "or":
                    raw = int(a) | int(b)
                else:
                    raw = int(a == b)
                val = number(raw, bits=bits)
                new_u = len(str(r)) + len(str(val))
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = val, new_u, size + delta
            elif op == "tanh" and len(args) == 2:
                r = chk_reg(args[0])
                val = number(math.tanh(float(rd(args[1]))), bits=bits)
                new_u = len(str(r)) + len(str(val))
                delta = new_u - reg_sizes.get(r, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                regs[r], reg_sizes[r], size = val, new_u, size + delta
            elif op == "jump" and len(args) == 1:
                next_pc = _nonnegative_int(args[0])
            elif op == "jz" and len(args) == 2:
                if rd(args[0]) == 0:
                    next_pc = _nonnegative_int(args[1])
            elif op == "emit" and len(args) == 2:
                k, val = rd_key(args[0]), rd(args[1])
                if k not in outputs and len(outputs) + 1 > OUTPUT_LIMIT:
                    return "MemoryLimit", outputs
                new_u = len(k) + len(str(val))
                delta = new_u - out_sizes.get(k, 0)
                if size + delta > FRAME_TEXT_LIMIT:
                    return "MemoryLimit", outputs
                outputs[k], out_sizes[k], size = val, new_u, size + delta
            elif op in ("ref_size", "ref_load") and len(args) == 3:
                return "Invalid", outputs
            else:
                raise ValueError("unknown instruction or arity")
        except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
            return "Invalid", outputs
        pc = next_pc
        used += 1
    return ("Done" if pc == n_prog else "Timeout"), outputs
