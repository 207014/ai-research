"""U 层自检：特征/迹/三个任务的解析边界与恢复。"""

from __future__ import annotations

import math

import pytest

from cno_runtime.u import experiment as U


def test_floor_w4_matches_enumeration():
    assert abs(U.F_W4 - 0.5509995010909378) < 1e-12
    assert abs(U.LN2 - math.log(2.0)) < 1e-15
    assert abs(U.DELTA_THEORY - 0.1421476794690075) < 1e-12


def test_basis_dimensions_and_normalisation():
    row = U._basis_row(0)
    assert len(row) == U.BASIS == 512
    assert abs(row[1] - 1.0 / math.sqrt(512)) < 1e-15
    # mask=0 是常数项，永远 +1；mask=1 是第一位，翻转该位则变号
    assert row[0] == 1.0 / math.sqrt(512)
    row1 = U._basis_row(1)
    assert row1[0] == row[0]
    assert row1[1] == -row[1]


def test_features_modes_differ():
    traces = (0.5, -0.5, 0.1)
    full = U.features(3, traces, "none")
    linear = U.features(3, traces, "linear")
    no_trace = U.features(3, traces, "no_trace")
    assert len(full) == U.FEATURES == len(linear) == len(no_trace)
    # linear 只保留 9 个一阶项
    nonzero = [i for i, value in enumerate(linear[:U.BASIS]) if value != 0.0]
    assert len(nonzero) <= 9
    # no_trace 的迹位置全 0
    assert all(value == 0.0 for value in no_trace[U.BASIS:U.BASIS + 3])
    assert full[U.BASIS] == math.tanh(0.5)


def test_trace_sparse_and_dense():
    state = U.default_state("delayed", 1)
    learner = U.UniversalLearner(state)
    learner.push_stream_bit(1, valid=1)  # 事件 +1
    for _ in range(20):
        learner.push_stream_bit(0, valid=0)  # 无事件：迹不累加
    value = U.h2f(state["traces"][1])  # beta=0.99
    assert abs(value - 0.99 ** 20) < 1e-12
    assert value > 0.8


def test_trace_dense_saturates():
    state = U.default_state("contextual", 1)
    learner = U.UniversalLearner(state)
    for _ in range(500):
        learner.push_stream_bit(0, valid=1)
    features = U.features(0, learner.tracers(), "none")
    assert all(abs(value) <= 1.0 for value in features[U.BASIS:U.BASIS + 3])


def test_parity_linear_has_no_information():
    """一阶特征在均匀随机 8 位异或上的期望相关性为 0（引理 G2.4 的数值版）。"""
    state = U.default_state("parity", 7)
    learner = U.UniversalLearner(state, "linear")
    consistent = 0
    for step in range(500):
        action, value, target = U.parity_step(7, step)
        state["window"] = [(value >> (U.WINDOW - 1 - i)) & 1 for i in range(U.WINDOW)]
        probability = learner.predict(learner.x9(action))
        consistent += 1 if (probability >= 0.5) == bool(target) else 0
    rate = consistent / 500
    assert abs(rate - 0.5) < 0.1


def test_state_roundtrip_and_validation():
    state = U.default_state("contextual", 5)
    U.validate_state(state)
    blob = U.P.canonical_json_bytes(state)
    import json

    assert json.loads(blob.decode("utf-8"))["schema"] == U.SCHEMA


def test_state_rejects_bad_task():
    state = U.default_state("contextual", 5)
    state["task"] = "nope"
    with pytest.raises(U.P.Inconsistent):
        U.validate_state(state)


def test_short_training_improves_contextual(tmp_path):
    """短训也要能看到方向：训练 20 episode 后留出损失应低于 ln2。"""
    run_dir = U.prepare_run_dir(tmp_path / "run")
    result = U.train("contextual", 20261150, 20, run_dir)
    held = U.held_out_contextual(result["state"], episodes=8)
    assert held < U.LN2
