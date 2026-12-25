"""§11:82: loading a Core reuses its validated immutable history instead of
thawing, re-validating and re-freezing the whole past on every in-process load."""

import json

import pytest

from mind_seed import CoreConfig, SeedCore
from mind_seed.schema import Event, canonical_bytes, freeze_json


def lived(steps=6):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    for index in range(steps):
        core.integrate_event(Event(index, "test", "obs", {"i": index}, "test"))
    core.ensure_experience()
    return core


def test_frozen_load_shares_validated_history_and_memory_byte_identically():
    core = lived()
    view = core._state_view()
    loaded = SeedCore.from_state_dict(view)
    out = loaded._state_view()
    assert out.digest() == view.digest()
    assert len(out["events"]) == 6
    assert all(a is b for a, b in zip(out["events"], view["events"]))
    assert out["memory"] is view["memory"]
    # A disk-shaped (plain) load builds independent envelopes with the same bytes.
    plain = SeedCore.from_state_dict(json.loads(canonical_bytes(view)))
    assert plain.state_digest() == core.state_digest()
    assert all(a is not b for a, b in zip(plain._state_view()["events"], view["events"]))


@pytest.mark.parametrize("frozen", [False, True], ids=["plain", "frozen_unmarked"])
def test_unvalidated_event_envelopes_are_still_checked(frozen):
    state = lived().state_dict()
    state["events"][2]["source"] = ""
    with pytest.raises(ValueError, match="invalid event origin or type"):
        SeedCore.from_state_dict(freeze_json(state) if frozen else state)


def test_packed_history_is_reused_and_order_is_still_enforced():
    from mind_seed.history import DEFAULT_HISTORY_STORE, EMPTY_SEGMENTS
    core = lived()
    state = core.state_dict()
    archived, state["events"] = state["events"][:4], state["events"][4:]
    state["event_segments"] = DEFAULT_HISTORY_STORE.append(archived, EMPTY_SEGMENTS)
    first = SeedCore.from_state_dict(state)
    assert first.all_events() == core.all_events()
    decodes = DEFAULT_HISTORY_STORE.decodes
    second = SeedCore.from_state_dict(first._state_view())
    assert second._history_view() == first._history_view()
    assert DEFAULT_HISTORY_STORE.decodes == decodes
    with pytest.raises(ValueError, match="archived event order is inconsistent"):
        DEFAULT_HISTORY_STORE.append(list(reversed(archived)), EMPTY_SEGMENTS)
    boundary = dict(state, event_segments=DEFAULT_HISTORY_STORE.append(
        archived[:3] + [dict(archived[3], time=99)], EMPTY_SEGMENTS))
    with pytest.raises(ValueError, match="archived event order is inconsistent"):
        SeedCore.from_state_dict(boundary)
    with pytest.raises(ValueError, match="invalid event origin or type"):
        DEFAULT_HISTORY_STORE.append(archived[:3] + [dict(archived[3], type="")], EMPTY_SEGMENTS)
