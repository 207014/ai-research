"""Phase1 slice1 parity: seed.core vs old mind_seed.core must be identical.

Same seed ⇒ same birth graph; identical inputs/parameters/steps ⇒ node states
and the four RTRL trace families must match element-by-element (B1/B2 of
STRIP_REVIEW_CRITERIA). Trace cells are normalised so a wide (mantissa,exp)
tuple and a plain float compare by value; small magnitudes stay plain f64 so the
comparison is exact bit-for-bit equality.
"""

import math

import pytest

from mind_seed.core import CoreConfig as OldConfig
from mind_seed.core import SeedCore as OldCore
from seed.core import CoreConfig, SeedCore


CHANNELS = ("bit.0", "bit.1", "bit.2", "bit.3")
ACTIONS = ("write.bit.0", "write.bit.1")


def _norm(cell):
    # Compare by VALUE, not representation: the old core's credit_ref.rows reads a
    # wide cell back as a float when it fits f64, while the new core keeps the wide
    # (mantissa, exp) tuple. Normalise an in-range wide cell to its float so the two
    # representations of the same number compare equal; out-of-range stays wide.
    if isinstance(cell, tuple):
        from seed import wide
        m, e = cell
        try:
            f = wide.to_float((m, e))
        except OverflowError:
            return ("w", m, e)
        if math.isfinite(f):
            return ("f", f)
        return ("w", m, e)
    return ("f", cell)


def _pair():
    old = OldCore(OldConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    new = SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    # Identical non-zero input/gate weights so forward dynamics + traces exercise.
    for c_index, c in enumerate(CHANNELS):
        for i in range(old.node_count):
            w = 0.05 * ((i + 1) * (c_index + 1) % 7 - 3)
            old.input_weights[c][i] = w
            new.input_weights[c][i] = w
    for c_index, c in enumerate(CHANNELS):
        for i in range(old.node_count):
            g = 0.03 * ((i + 2) * (c_index + 1) % 5 - 2)
            old.gate_weights[c][i] = g
            new.gate_weights[c][i] = g
    return old, new


def test_birth_graph_identical():
    old, new = _pair()
    assert old.node_count == new.node_count
    assert old.edge_count == new.edge_count
    for o, n in zip(old.nodes, new.nodes):
        assert (o.node_id, o.state, o.bias, o.uid) == (n.node_id, n.state, n.bias, n.uid)
        assert o.program == n.program
    for o, n in zip(old.edges, new.edges):
        assert (o.source, o.target, o.weight, o.uid) == (n.source, n.target, n.weight, n.uid)


def _assert_rows(old_rows, new_rows):
    old_rows = list(old_rows)
    new_rows = list(new_rows)
    assert len(old_rows) == len(new_rows)
    for orow, nrow in zip(old_rows, new_rows):
        orow, nrow = list(orow), list(nrow)
        assert len(orow) == len(nrow)
        for a, b in zip(orow, nrow):
            assert _norm(a) == _norm(b), (_norm(a), _norm(b))


def test_state_step_and_traces_parity():
    old, new = _pair()
    stream = [
        {"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": -1.0},
        {"bit.0": -1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0},
        {"bit.0": 1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0},
        {"bit.0": -1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": -1.0},
    ]
    for obs in stream:
        old.state_step(obs)
        new.state_step(obs)
        # B2: node states bit-identical.
        for o, n in zip(old.nodes, new.nodes):
            assert o.state == n.state
        # B1: four trace families element-wise identical.
        _assert_rows(old.credit_ref.rows("edge"), new.edge_eligibility)
        _assert_rows(old.credit_ref.rows("bias"), new.bias_eligibility)
        for c in CHANNELS:
            _assert_rows(old.credit_ref.rows("input", c), new.input_eligibility[c])
            _assert_rows(old.credit_ref.rows("gate", c), new.gate_eligibility[c])
    assert old.neural_clock == new.neural_clock == len(stream)


def test_trace_shape():
    _, new = _pair()
    new.state_step({"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0})
    n = new.node_count
    assert len(new.edge_eligibility) == new.edge_count
    assert all(len(row) == n for row in new.edge_eligibility)
    assert len(new.bias_eligibility) == n and all(len(row) == n for row in new.bias_eligibility)
    assert set(new.input_eligibility) == set(CHANNELS)
    assert set(new.gate_eligibility) == set(CHANNELS)


def test_capture_context_deep_copies_traces():
    _, new = _pair()
    new.state_step({"bit.0": 1.0, "bit.1": 1.0, "bit.2": 1.0, "bit.3": 1.0})
    ctx = new.capture_context()
    assert ctx["edge_eligibility"] == new.edge_eligibility
    ctx["edge_eligibility"][0][0] = 999.0
    assert new.edge_eligibility[0][0] != 999.0  # deep copy, not aliased


def test_core_imports_no_scaffold():
    import importlib
    from pathlib import Path
    source = Path(importlib.import_module("seed.core").__file__).read_text(encoding="utf-8")
    for forbidden in ("mind_seed", "checkpoint", "credit", "history", "ledger", "gate", "cow"):
        assert f"import {forbidden}" not in source
        assert f"from .{forbidden}" not in source
        assert f"from {forbidden}" not in source

def _bare():
    old = OldCore(OldConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    new = SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    return old, new


def test_birth_weights_identical():
    old, new = _bare()
    for c in CHANNELS:
        assert old.input_weights[c] == new.input_weights[c]
        assert old.gate_weights[c] == new.gate_weights[c]
    for c in old.output_channels:
        assert old.prediction_weights[c] == new.prediction_weights[c]
        assert old.prediction_bias[c] == new.prediction_bias[c]


def _learn_step(old, new, obs, acts, nxt):
    old.state_step(obs)
    new.state_step(obs)
    old.last_observations = dict(obs)
    new.last_observations = dict(obs)
    old.last_actions = dict(acts)
    new.last_actions = dict(acts)
    old.pending = True
    new.pending = True
    co = old.capture_context()
    cn = new.capture_context()
    eo = old.learn_action(nxt, co)
    en = new.learn_action(nxt, cn)
    return eo, en, old, new


def test_learn_parity_b3():
    old, new = _bare()
    obs = {"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": -1.0}
    acts = {"write.bit.0": 0.3, "write.bit.1": -0.2}
    nxt = {"bit.0": -1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0}
    for _ in range(3):
        eo, en, old, new = _learn_step(old, new, obs, acts, nxt)
        assert eo == en
        for c in old.output_channels:
            assert old.prediction_bias[c] == new.prediction_bias[c]
            assert old.prediction_weights[c] == new.prediction_weights[c]
            assert old.action_effects[c] == new.action_effects[c]
            assert old.observation_effects[c] == new.observation_effects[c]
            assert old.conditional_effects[c] == new.conditional_effects[c]
        for c in CHANNELS:
            assert old.input_weights[c] == new.input_weights[c]
            assert old.gate_weights[c] == new.gate_weights[c]
        for o, n in zip(old.nodes, new.nodes):
            assert o.bias == n.bias
        for o, n in zip(old.edges, new.edges):
            assert o.weight == n.weight


def test_predict_parity():
    old, new = _bare()
    obs = {"bit.0": 1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0}
    old.state_step(obs)
    new.state_step(obs)
    acts = {"write.bit.0": 0.1, "write.bit.1": 0.2}
    assert old._predict(acts) == new._predict(acts)


def test_exploration_floor_b4():
    obs = {"bit.0": 1.0, "bit.1": 1.0, "bit.2": 1.0, "bit.3": 1.0}
    # exploration=1.0: the birth policy ALWAYS samples the legal action.
    sampling = SeedCore(CoreConfig(seed=7, exploration=1.0),
                        prediction_channels=CHANNELS, action_channels=ACTIONS)
    pred, acts = sampling.tick(obs, result_channels=CHANNELS, targets={c: 1.0 for c in CHANNELS})
    assert sampling.last_selection["channel_origins"]
    assert all(o == "birth_sample" for o in sampling.last_selection["channel_origins"].values())
    # exploration=0.0: deterministic feedback-score argmax (never a sample).
    greedy = SeedCore(CoreConfig(seed=7, exploration=0.0),
                      prediction_channels=CHANNELS, action_channels=ACTIONS)
    pa, ga = greedy.tick(obs, result_channels=CHANNELS, targets={c: 1.0 for c in CHANNELS})
    assert all(o == "birth_goal" for o in greedy.last_selection["channel_origins"].values())


def test_tick_advances_and_pends():
    core = SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    obs = {"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0}
    pred, acts = core.tick(obs)
    assert core.pending is True and core.step_index == 1
    assert set(pred) == set(core.output_channels) and set(acts) == set(ACTIONS)


def _cell_finite(cell):
    if isinstance(cell, tuple):
        m, e = cell
        return math.isfinite(m) and isinstance(e, int)
    return math.isfinite(cell)


def test_wide_range_storage_no_inf():
    """B1 wide range: a trace cell beyond f64 (2^1100) must round-trip a step
    inside the in-core store without becoming inf (a plain-f64 store would inf)."""
    core = SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    obs = {"bit.0": 1.0, "bit.1": -1.0, "bit.2": 1.0, "bit.3": 1.0}
    core.state_step(obs)
    # Inject a wide cell ~2^1100 (far beyond f64 max) and a huge plain f64.
    core.edge_eligibility[0][0] = (1.0, 1100)
    core.bias_eligibility[0][0] = 1e308
    core.state_step(obs)
    for rows in (core.edge_eligibility, core.bias_eligibility):
        for row in rows:
            for cell in row:
                assert _cell_finite(cell), cell
    # The row seeded with 2^1100 stays representable (wide tuple or finite float).
    assert all(_cell_finite(c) for c in core.edge_eligibility[0])
    # A plain f64 store would have produced inf here; we must not.
    assert not any(isinstance(c, float) and math.isinf(c) for c in core.edge_eligibility[0])


def test_wide_cell_negative_exponent():
    core = SeedCore(CoreConfig(seed=7), prediction_channels=CHANNELS, action_channels=ACTIONS)
    obs = {"bit.0": 1.0, "bit.1": 1.0, "bit.2": -1.0, "bit.3": 1.0}
    core.state_step(obs)
    core.edge_eligibility[1][1] = (1.0, -1100)  # underflow past f64 subnormals
    core.state_step(obs)
    for cell in core.edge_eligibility[1]:
        assert _cell_finite(cell), cell


def _val(cell):
    """Value of a trace cell: a wide (m,e) tuple folds to its f64 value."""
    if isinstance(cell, tuple):
        from seed import wide
        return wide.to_float(cell)
    return cell


def _assert_rows_value(old_rows, new_rows):
    old_rows = list(old_rows)
    new_rows = list(new_rows)
    assert len(old_rows) == len(new_rows)
    for orow, nrow in zip(old_rows, new_rows):
        orow, nrow = list(orow), list(nrow)
        assert len(orow) == len(nrow)
        for a, b in zip(orow, nrow):
            assert _val(a) == _val(b), (_val(a), _val(b))


def test_wide_path_parity():
    """Force the RTRL wide path (P2-2): large direct sensitivities drive trace
    bands beyond the plain fast-path range, so both cores take the wide branch.
    Zero input/gate weights keep node states unsaturated (phi' != 0), so the huge
    direct term actually reaches the trace. Four families must match new==old.

    Compared by VALUE (wide.to_float): the old credit store decodes a wide-band
    cell back to f64 while the seed keeps the wide tuple, so the *representation*
    differs, but the numeric value is bit-identical (verified: to_float == old)."""
    old, new = _pair()
    n = old.node_count
    for c in CHANNELS:
        old.input_weights[c] = [0.0] * n
        new.input_weights[c] = [0.0] * n
        old.gate_weights[c] = [0.0] * n
        new.gate_weights[c] = [0.0] * n
    big = {"bit.0": 1e250, "bit.1": -1e250, "bit.2": 1e250, "bit.3": -1e250}
    for _ in range(3):
        old.state_step(big)
        new.state_step(big)
        for o, nn in zip(old.nodes, new.nodes):
            assert o.state == nn.state
        _assert_rows_value(old.credit_ref.rows("edge"), new.edge_eligibility)
        _assert_rows_value(old.credit_ref.rows("bias"), new.bias_eligibility)
        for c in CHANNELS:
            _assert_rows_value(old.credit_ref.rows("input", c), new.input_eligibility[c])
            _assert_rows_value(old.credit_ref.rows("gate", c), new.gate_eligibility[c])
    # Non-vacuous: the wide path actually engaged (a wide tuple cell exists).
    wide_cells = [cell for rows in new.input_eligibility.values()
                  for row in rows for cell in row if isinstance(cell, tuple)]
    assert wide_cells, "wide path did not engage; test would be vacuous"
