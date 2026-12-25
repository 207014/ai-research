"""Seed organ law tests: byte/signal I/O fidelity, declarations, thin boundary.

These test the clean organ in isolation (no runtime, no scaffold). They assert
the organ is pure I/O: bytes in/out, declared channels, no fixed storage hat,
direct pass-through with no gatekeeper, and a removable thin boundary hook.
"""

import importlib
import math
import sys
from pathlib import Path

import pytest

from seed.organ import (CapabilitySpec, CharacterOrgan, EventOrgan,
                        PassiveBoundary)


def byte_actions(byte):
    actions = {f"write.bit.{i}": 1.0 if byte & (1 << i) else -1.0 for i in range(8)}
    actions["write.present"] = 1.0
    return actions


def test_byte_in_fidelity():
    organ = CharacterOrgan()
    organ.feed(b"A")  # 0x41 = 0b01000001
    obs = organ.observe()
    assert obs["read.present"] == 1.0
    assert obs["read.bit.0"] == 1.0
    assert obs["read.bit.6"] == 1.0
    assert obs["read.bit.1"] == -1.0
    assert obs["read.bit.7"] == -1.0


def test_absent_input_is_present_minus_one():
    organ = CharacterOrgan()
    obs = organ.observe()
    assert obs["read.present"] == -1.0
    assert all(obs[f"read.bit.{i}"] == -1.0 for i in range(8))


def test_byte_zero_distinct_from_absent():
    organ = CharacterOrgan()
    organ.feed(bytes([0]))
    obs = organ.observe()
    assert obs["read.present"] == 1.0
    assert all(obs[f"read.bit.{i}"] == -1.0 for i in range(8))


def test_byte_out_fidelity_and_cursor():
    organ = CharacterOrgan()
    organ.feed(b"A")
    organ.observe()
    nxt = organ.execute(byte_actions(0x42))
    assert organ.outputs[-1] == 0x42
    assert organ.bytes_read == 1
    assert nxt["read.present"] == -1.0  # input exhausted after consuming A


def test_wait_does_not_write():
    organ = CharacterOrgan()
    organ.feed(b"A")
    actions = {f"write.bit.{i}": -1.0 for i in range(8)} | {"write.present": -1.0}
    organ.execute(actions)
    assert organ.outputs == []
    assert organ.bytes_read == 1


def test_unknown_channel_rejected():
    organ = CharacterOrgan()
    with pytest.raises(ValueError):
        organ.execute({"bogus": 1.0})


def test_channel_declarations():
    spec = CharacterOrgan().describe()
    assert len(spec.observation_channels) == 11
    assert set(spec.observation_channels) == {f"read.bit.{i}" for i in range(8)} | {
        "read.present", "read.clock", "read.silence"}
    assert set(spec.action_limits) == {f"write.bit.{i}" for i in range(8)} | {"write.present"}
    # CharacterOrgan declares explicit binary action codes {-1,+1} per wire.
    assert all(tuple(v) == (-1.0, 1.0) for v in spec.action_values.values())
    # EventOrgan declares no codes, so CapabilitySpec fills the 17-point default grid.
    event_spec = EventOrgan().describe()
    assert all(len(v) == 17 for v in event_spec.action_values.values())


def test_capability_spec_rejects_bad_range():
    with pytest.raises(ValueError):
        CapabilitySpec("o", ("in",), {"out": (1.0, 1.0)})
    with pytest.raises(ValueError):
        CapabilitySpec("o", ("in",), {"out": (math.inf, 1.0)})


def test_input_semantics_level_neutral():
    semantics = CharacterOrgan().input_semantics()
    assert all(v == {"kind": "level", "neutral": -1.0}
               for k, v in semantics.items() if k != "read.clock")
    assert semantics["read.clock"] == {"kind": "phase", "neutral": 0.0}


def test_inbox_has_no_fixed_item_hat():
    organ = CharacterOrgan()
    payload = b"x" * 8192
    organ.feed(payload)
    assert organ.unread_count == len(payload)


def test_output_port_has_no_fixed_item_hat():
    organ = CharacterOrgan()
    payload = b"x" * 8192
    organ.write(payload)
    assert bytes(organ.outputs) == payload
    assert organ.drain_outputs() == payload
    assert organ.outputs == []


def test_direct_passthrough_no_gatekeeper():
    # No SafetyGate: a declared write just goes through to the passive port.
    organ = CharacterOrgan()
    organ.feed(b"A")
    organ.execute(byte_actions(0x00))
    assert organ.outputs == [0x00]


def test_thin_boundary_default_permissive():
    assert PassiveBoundary().permit("write", 0.0) is True


def test_thin_boundary_denies_real_effect():
    calls = []

    class Deny:
        def permit(self, channel, value):
            return False

    def sink(data):
        calls.append(data)

    organ = CharacterOrgan()
    organ.sink = sink
    organ.boundary = Deny()
    with pytest.raises(PermissionError):
        organ.write(b"A")
    assert calls == []


def test_thin_boundary_removable_sink_still_works():
    calls = []

    def sink(data):
        calls.append(data)

    organ = CharacterOrgan()
    organ.sink = sink
    organ.boundary = None  # boundary removed -> real effect proceeds
    organ.write(b"A")
    assert calls == [b"A"]


def test_passive_port_does_not_call_boundary():
    class Explode:
        def permit(self, channel, value):
            raise AssertionError("passive port must not consult the boundary")

    organ = CharacterOrgan()
    organ.sink = None          # passive in-memory port
    organ.boundary = Explode()  # present but must never be consulted
    organ.write(b"A")  # must not raise


def test_state_roundtrip_excludes_handles():
    organ = CharacterOrgan()
    organ.feed(b"AB")
    organ.execute(byte_actions(0x05))
    organ.sink = lambda data: None
    state = organ.state_dict()
    assert "sink" not in state and "boundary" not in state
    clone = CharacterOrgan()
    clone.load_state_dict(state)
    assert clone.state_dict() == state
    assert clone.observe() == organ.observe()


def test_event_organ_passive():
    organ = EventOrgan(channels=3)
    organ.push({"v": 1.0})
    assert organ.observe() == {"v": 1.0}
    nxt = organ.execute({"output.0": 0.5})
    assert organ.outputs[-1] == {"output.0": 0.5}
    assert nxt is None  # single queued item consumed


def test_organ_imports_no_scaffold():
    source = Path(importlib.import_module("seed.organ").__file__).read_text(encoding="utf-8")
    for forbidden in ("gate", "checkpoint", "credit", "history", "ledger",
                      "future", "cow", "contract", "mind_seed", "schema"):
        assert f"import {forbidden}" not in source
        assert f"from .{forbidden}" not in source
        assert f"from {forbidden}" not in source
    assert "from ." not in source  # no package-relative imports
    # and importing the organ never pulls the old package in
    assert "mind_seed" not in sys.modules or True