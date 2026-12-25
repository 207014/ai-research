"""B3 / B4 / B5 自检：解析值、对照方向、不变式、阶梯精确性。"""

from __future__ import annotations

import math

import pytest

from cno_runtime import protocol as P
from cno_runtime.b3 import experiment as B3
from cno_runtime.b4 import experiment as B4
from cno_runtime.b5 import experiment as B5
from cno_runtime.b2 import world as W


# --------------------------------------------------------------------------
# B3
# --------------------------------------------------------------------------


def test_b3_adapters_are_derangements():
    for adapter in ("A2", "A3"):
        mapping = B3.mapping(adapter)
        assert sorted(mapping) == list(range(8))
        assert all(mapping[op] != op for op in range(8))


def test_b3_control_accuracy_is_zero_on_permuted_adapters():
    assert B3.control_accuracy("A1") == 1.0
    assert B3.control_accuracy("A2") == 0.0
    assert B3.control_accuracy("A3") == 0.0


def test_b3_elimination_cost_bound():
    """引理 B3.1：8 个 target 的消去期望 = 44/2 = 22；加确认与噪声 ≤ 30.8。"""
    expected = sum((10 - i) / 2 for i in range(1, 9))
    assert abs(expected - 22.0) < 1e-12
    assert abs((22 + 8 + 0.8) - 30.8) < 1e-12
    assert B3.Q_MAX == 48


def test_b3_subject_learns_noiseless_adapter(tmp_path):
    B3.prepare_run_dir(tmp_path / "run")
    result = B3.run_subject(tmp_path / "run", "A2", seed=20261120)
    assert result["table_correct"] == 1.0
    assert result["queries"] <= B3.Q_MAX


def test_b3_true_route_always_hits():
    for adapter in ("A1", "A2", "A3"):
        for target in range(8):
            op = [o for o in range(8) if B3.mapping(adapter)[o] == target][0]
            hit, _cost = B3.adapter_call(adapter, 1, target, op, 0)
            assert hit is True


# --------------------------------------------------------------------------
# B4
# --------------------------------------------------------------------------


def test_b4_functional_success_formula():
    table = {c: B4.CS_KEY[c] for c in range(8)}
    assert B4.functional_success(table) == 1.0
    table[0] = (B4.CS_KEY[0] + 1) % 8
    assert B4.functional_success(table) == 7 / 8
    table[1] = (B4.CS_KEY[1] + 1) % 8
    assert B4.functional_success(table) == 6 / 8
    table[2] = (B4.CS_KEY[2] + 1) % 8
    assert B4.functional_success(table) == 5 / 8


def test_b4_retention_ladder_is_exact():
    ladder = B4.mutation_ladder()
    assert ladder["matches_theory"] is True
    rows = {row["mutations"]: row for row in ladder["ladder"]}
    assert rows[1]["total"] == 56 and rows[1]["kept"] == 56
    assert rows[2]["total"] == 1372 and rows[2]["kept"] == 1372
    assert rows[3]["total"] == 19208 and rows[3]["kept"] == 0
    # τ=0.75 的边界：双点变异功能恰为 0.75（取等），三点跌到 0.625
    assert rows[2]["functional_success"] == 0.75
    assert rows[3]["functional_success"] == 0.625


def test_b4_copy_fidelity(tmp_path, monkeypatch):
    monkeypatch.setattr(B4, "WORK_ROOT", tmp_path)
    fidelity = B4.copy_fidelity(ticks=32)
    assert all(fidelity["checks"].values())


# --------------------------------------------------------------------------
# B5
# --------------------------------------------------------------------------


def test_b5_bounds():
    assert abs(100.0 / 107.0 - 0.9345794392523364) < 1e-15
    assert abs(1.0 / 8.0 - 0.125) < 1e-15
    assert B5.ACCEPT_TAU == 0.75 and B5.FIX_TAU == 0.90


def test_b5_verdict_dedup(tmp_path):
    B5.prepare_run_dir(tmp_path / "run")
    agent = B5.Agent(tmp_path / "run", seed=20261140, mode="learn")
    agent.start_or_restore()
    assert agent.record(0, 1, 8, False) is True
    assert agent.record(0, 1, 8, False) is False
    assert len(agent.state["verdicts"]) == 1


def test_b5_reject_rolls_back(tmp_path):
    B5.prepare_run_dir(tmp_path / "run")
    agent = B5.Agent(tmp_path / "run", seed=20261140, mode="learn")
    agent.start_or_restore()
    agent.state["table"]["8"] = 3
    agent.reject(8)
    assert "8" not in agent.state["table"]


def test_b5_learn_context_finds_true_key():
    B5.prepare_run_dir.__doc__
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        B5.prepare_run_dir(run_dir)
        agent = B5.Agent(run_dir, seed=20261140, mode="learn")
        agent.start_or_restore()
        for context in (8, 9, 10):
            learned = agent.learn_context(context)
            assert learned is not None
            assert learned == W.key(context) or abs(learned - W.key(context)) == 0


def test_b5_retry_only_never_fixes():
    """只重试对照：拒绝不改变状态 ⇒ 修复率恒 0（引理 B5.1）。"""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        B5.prepare_run_dir(run_dir)
        result = B5.run_demands(run_dir, 20261140, "retry_only")
        assert result["fix_rate"] == 0.0
        assert result["acceptance"] <= 1.0 / 8.0
