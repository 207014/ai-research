"""Continuity (能续) hard gate: save -> load -> continue N steps must be
bit-identical to running uninterrupted (this is the 113-failure recovery class).

The seed's randomness is a pure function of config.seed + step_index + counters,
so restoring the snapshot restores the trajectory exactly. Also checks the
snapshot is plain JSON (round-trips through json.dumps/loads).
"""

import json

from seed.core import CoreConfig, SeedCore


CHANNELS = ("bit.0", "bit.1", "bit.2", "bit.3")
ACTIONS = ("write.bit.0", "write.bit.1")

STREAM = [
    ({"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": -1.0},
     {"write.bit.0": 0.3, "write.bit.1": -0.2},
     {"bit.0": -1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0}),
    ({"bit.0": -1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0},
     {"write.bit.0": -0.5, "write.bit.1": 0.4},
     {"bit.0": 1.0, "bit.1": 1.0, "bit.2": 1.0, "bit.3": -1.0}),
    ({"bit.0": 1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0},
     {"write.bit.0": 0.1, "write.bit.1": 0.1},
     {"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0}),
    ({"bit.0": -1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": -1.0},
     {"write.bit.0": 0.6, "write.bit.1": -0.6},
     {"bit.0": -1.0, "bit.1": -1.0, "bit.2": -1.0, "bit.3": 1.0}),
    ({"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0},
     {"write.bit.0": -0.2, "write.bit.1": 0.3},
     {"bit.0": 1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": -1.0}),
    ({"bit.0": -1.0, "bit.1": 1.0, "bit.2": 1.0, "bit.3": 1.0},
     {"write.bit.0": 0.0, "write.bit.1": 0.0},
     {"bit.0": -1.0, "bit.1": 1.0, "bit.2": 1.0, "bit.3": -1.0}),
]


def _step(core, obs, acts, nxt):
    core.tick(obs, forced_actions=acts)
    core.learn(nxt)


def _birth():
    return SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)


def test_continuation_parity():
    M, N = 3, 3
    a = _birth()
    for i in range(M):
        _step(a, *STREAM[i])
    snapshot = a.state_dict()  # plain snapshot at step M
    b = SeedCore.from_state_dict(snapshot)
    # Continue BOTH the original and the restored seed through the same tail.
    for i in range(M, M + N):
        _step(a, *STREAM[i])
    for i in range(M, M + N):
        _step(b, *STREAM[i])
    assert a.state_dict() == b.state_dict()
    assert a.step_index == b.step_index == M + N


def test_continuation_parity_via_json():
    M, N = 3, 3
    a = _birth()
    for i in range(M):
        _step(a, *STREAM[i])
    # Snapshot must be plain JSON-safe; round-trip it, then restore.
    snapshot = json.loads(json.dumps(a.state_dict(), ensure_ascii=False))
    b = SeedCore.from_state_dict(snapshot)
    for i in range(M, M + N):
        _step(a, *STREAM[i])
    for i in range(M, M + N):
        _step(b, *STREAM[i])
    assert a.state_dict() == b.state_dict()


def test_snapshot_is_read_only():
    a = _birth()
    _step(a, *STREAM[0])
    snapshot = a.state_dict()
    frozen = json.dumps(snapshot, sort_keys=True)
    _step(a, *STREAM[1])  # advance live seed
    # The earlier snapshot is an independent copy, unchanged by later steps.
    assert json.dumps(snapshot, sort_keys=True) == frozen


def test_traces_roundtrip_through_json():
    import math
    a = _birth()
    _step(a, *STREAM[0])
    # Seed a wide cell (beyond f64) then snapshot/restore: it must survive JSON.
    a.edge_eligibility[0][0] = (1.0, 1100)
    snapshot = json.loads(json.dumps(a.state_dict()))
    b = SeedCore.from_state_dict(snapshot)
    assert b.edge_eligibility[0][0] == (1.0, 1100)
    assert a.state_dict() == b.state_dict()