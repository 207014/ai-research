"""Seed-law tests for the clean universal organ (Phase3a). No scaffolding."""
import copy

import pytest

from seed.organ import CharacterOrgan, EventOrgan, PassiveBoundary


def test_byte_roundtrip_fidelity():
    organ = CharacterOrgan()
    organ.feed(b"hello")
    seen = []
    for _ in range(5):
        obs = organ.observe()
        assert obs["read.present"] == 1.0
        byte = sum(1 << i for i in range(8) if obs[f"read.bit.{i}"] > 0.0)
        seen.append(byte)
        organ.execute({f"write.bit.{i}": obs[f"read.bit.{i}"] for i in range(8)}
                      | {"write.present": 1.0})
    assert bytes(seen) == b"hello"
    assert bytes(organ.outputs) == b"hello"


def test_wait_action_emits_nothing():
    organ = CharacterOrgan()
    organ.feed(b"abc")
    organ.execute({"write.present": -1.0})  # wait: no output
    assert organ.outputs == []
    assert organ.clock == 1


def test_absent_input_distinct_from_zero_byte():
    organ = CharacterOrgan()
    absent = organ.observe()
    assert absent["read.present"] == -1.0
    organ.feed(bytes([0]))
    zero = organ.observe()
    assert zero["read.present"] == 1.0
    assert all(zero[f"read.bit.{i}"] == -1.0 for i in range(8))


def test_queue_has_no_fixed_capacity_hat():
    organ = CharacterOrgan()
    payload = bytes(range(256)) * 32
    organ.feed(payload)
    assert organ.unread_count == len(payload)
    restored = CharacterOrgan()
    restored.load_state_dict(organ.state_dict())
    assert bytes(restored.queue) == payload


def test_passive_direct_no_boundary_called():
    organ = CharacterOrgan()
    organ.feed(b"x")
    organ.execute({"write.present": 1.0, **{f"write.bit.{i}": 1.0 for i in range(8)}})
    assert organ.outputs  # passive output flows without any gate


def test_real_effect_thin_boundary_removable():
    organ = CharacterOrgan()
    captured = []
    organ.sink = captured.append

    class Deny:
        def permit(self, channel, value):
            return False

    organ.boundary = Deny()
    organ.feed(b"x")
    with pytest.raises(PermissionError):
        organ.execute({"write.present": 1.0, **{f"write.bit.{i}": 1.0 for i in range(8)}})
    organ.boundary = PassiveBoundary()  # removable: passive permit restores flow
    organ.execute({"write.present": 1.0, **{f"write.bit.{i}": 1.0 for i in range(8)}})
    assert captured


def test_state_roundtrip():
    organ = CharacterOrgan()
    organ.feed(b"abc")
    organ.execute({"write.present": -1.0})
    restored = CharacterOrgan()
    restored.load_state_dict(organ.state_dict())
    assert restored.state_dict() == organ.state_dict()
    assert restored.read() == organ.read()


def test_event_organ_generic_channels():
    organ = EventOrgan(channels=3)
    organ.push({"input.0": 0.5})
    assert organ.observe() == {"input.0": 0.5}
    organ.execute({"output.0": 0.25})
    assert organ.outputs == [{"output.0": 0.25}]


def test_refill_and_restore_preserve_next_input():
    organ = CharacterOrgan()
    organ.feed(b"abcdef")
    for _ in range(3):
        organ.execute({"write.present": -1.0})
    organ.feed(b"gh")
    restored = CharacterOrgan()
    restored.load_state_dict(organ.state_dict())
    assert restored.bytes_read == 3
    assert bytes(restored.queue) == b"defgh"
    assert restored.execute({"write.present": -1.0}) == organ.execute({"write.present": -1.0})
    assert restored.read() == b"e"


def test_event_channels_have_no_arbitrary_capacity_hat():
    organ = EventOrgan(channels=80)
    assert len(organ.describe().observation_channels) == 80


def test_bulk_real_output_checks_every_byte_before_sink():
    organ = CharacterOrgan()
    captured = []
    organ.sink = captured.append

    class DenySecond:
        def permit(self, channel, value):
            return value != ord("b")

    organ.boundary = DenySecond()
    with pytest.raises(PermissionError):
        organ.write(b"ab")
    assert captured == []
    assert organ.outputs == []
