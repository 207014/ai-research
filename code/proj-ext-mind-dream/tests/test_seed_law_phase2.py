"""Seed-law gates for the Phase-2 clean package (wide, machine, experience).

These tests exercise only the extracted laws. They do not import the old
mind_seed scaffolding or any contract/proof layer.
"""
import copy
import json
import math
from pathlib import Path

import pytest

from seed import experience, machine, wide

PROJECT = Path(__file__).resolve().parents[1]


def test_wide_keeps_trace_finite_beyond_binary64():
    trace = wide.ZERO
    for _ in range(1100):
        trace = wide.add(wide.from_float(1.0), wide.mul(trace, 2.0))
    assert trace[0] != 0.0
    assert trace[1] > 1000
    with pytest.raises(OverflowError):
        wide.to_float(trace)
    with pytest.raises(OverflowError):
        math.ldexp(0.5, 1100)


def test_wide_fast_path_bands():
    assert wide.fast_path_ok((0, 10), (0, 10), 0, 16)
    assert not wide.fast_path_ok((wide.E_EXP_MIN - 1, 0), (0, 10), 0, 16)
    assert not wide.fast_path_ok((0, 10), (wide.C_EXP_MIN - 1, 0), 0, 16)


def test_machine_basic_and_discrete_identity():
    program = [["const", 0, "9007199254740993"], ["emit", "v", 0], ["halt"]]
    result = machine.execute(program, {})
    assert result.status == "Done"
    assert result.outputs["v"] == "9007199254740993"
    assert machine.number("9007199254740993") == 9007199254740993
    assert machine.number("9007199254740993") != machine.number(float("9007199254740993"))
    with pytest.raises(ValueError):
        machine.number(2 ** 5000)


def test_machine_invalid_leaves_previous_frame():
    result = machine.execute([["bogus"]], {})
    assert result.status == "Invalid"
    assert result.state["pc"] == 0


def test_machine_fuel_timeout_and_resume():
    program = [["const", 0, 1], ["const", 1, 2], ["add", 2, 0, 1],
               ["emit", "y", 2], ["halt"]]
    first = machine.execute(program, {}, fuel=2)
    assert first.status == "Timeout"
    assert first.state["pc"] == 2
    second = machine.execute(program, {}, state=first.state, fuel=10)
    assert second.status == "Done"
    assert second.outputs["y"] == "3"


def test_machine_capacity_and_output_limits():
    stores = [["const", 0, 1]] + [["store", key, 0] for key in ("a", "b", "c")] + [["halt"]]
    limited = machine.execute(stores, {}, capacity=2, fuel=20)
    assert limited.status == "MemoryLimit"
    assert set(limited.state["memory"]) == {"a", "b"}

    emits = [["const", 0, 1]] + [["emit", f"k{i}", 0] for i in range(257)] + [["halt"]]
    too_many = machine.execute(emits, {}, fuel=400)
    assert too_many.status == "MemoryLimit"
    assert len(too_many.state["outputs"]) == 256


def test_machine_context_and_refs():
    program = [["context_size", 0], ["emit", "n", 0],
               ["const", 2, 0], ["recall", 1, 2], ["emit", "b", 1], ["halt"]]
    result = machine.execute(program, {}, context=b"AB")
    assert result.status == "Done"
    assert result.outputs["n"] == "2"
    assert result.outputs["b"] == "65"

    ref_program = [["const", 0, 0],
                   ["ref_load", 1, "parameters", [0, 0]],
                   ["emit", "v", 1],
                   ["ref_size", 2, "parameters", [0]],
                   ["emit", "n", 2], ["halt"]]
    ref_result = machine.execute(ref_program, {}, refs={"parameters": [[1.5], [2.5]]})
    assert ref_result.status == "Done"
    assert ref_result.outputs["v"] == "3/2"
    assert ref_result.outputs["n"] == "1"


def test_experience_learns_a_deterministic_mapping():
    state = experience.new_state()
    fresh = experience.predict(state, "byte", {"x": 1})
    for _ in range(40):
        experience.observe(state, "byte", 0, {"x": 1})
        experience.observe(state, "byte", 1, {"x": 0})
    learned = experience.predict(state, "byte", {"x": 1})
    assert learned[0] > fresh[0]
    assert learned[0] > 0.8
    assert learned[1] < 0.2


def test_experience_self_supervised_bits_decrease():
    state = experience.new_state()
    bits = [experience.observe(state, "byte", 0, {"x": 1})["bits"] for _ in range(12)]
    assert all(isinstance(value, float) for value in bits)
    assert bits[-1] < bits[0]


def test_experience_structural_forgetting_is_bounded():
    state = experience.new_state(max_keys=4, max_views=4, max_programs=4,
                                 buffer_size=4, max_submodels=4, max_modes=4,
                                 max_alphabet=8)
    for value in range(20):
        entry = experience.observe(state, "byte", 0, {"x": value})
        assert entry["status"] == "OBSERVED"
    for mode in state["modes"].values():
        for sub in mode["submodels"].values():
            assert len(sub["buffer"]) <= 4
            for view in sub["views"].values():
                assert len(view["keys"]) <= 4
    summary = experience.compact_state(state)
    assert summary["met"] is True
    assert state["forgetting"] > 0
    json.dumps(state)


def test_experience_default_bounds_are_optional_not_fixed():
    state = experience.new_state()
    for name in ("max_views", "max_programs", "max_keys", "buffer_size",
                 "max_submodels", "max_modes", "max_alphabet"):
        assert state[name] is None
    for value in range(80):
        assert experience.observe(state, "byte", 0, {"x": value})["status"] == "OBSERVED"
    for index in range(40):
        assert experience.observe(state, f"m{index}", 0, {"x": 0})["status"] == "OBSERVED"
    summary = experience.compact_state(state)
    assert summary["met"] is True
    assert summary["view_keys"] == 0 and summary["views"] == 0
    assert state["forgetting"] == 0
    json.dumps(state)


def test_experience_mode_bound():
    state = experience.new_state(max_modes=2)
    experience.observe(state, "a", 0, {"x": 1})
    experience.observe(state, "b", 0, {"x": 1})
    with pytest.raises(ValueError):
        experience.observe(state, "c", 0, {"x": 1})


def test_seed_modules_have_no_scaffolding_imports():
    banned = ("mind_seed", "gate", "checkpoint", "credit", "history",
              "ledger", "future", "cow")
    for name in ("wide", "machine", "experience"):
        source = (PROJECT / "seed" / f"{name}.py").read_text(encoding="utf-8")
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("from __future__"):
                continue
            if stripped.startswith("from ") or stripped.startswith("import "):
                assert not any(word in stripped for word in banned), (name, stripped)
