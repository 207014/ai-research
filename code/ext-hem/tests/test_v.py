"""V 层自检：h 的充分统计量性、可写性、干预特异性、清零恒等式。"""

from __future__ import annotations

import math

import pytest

from cno_runtime.core import learner as core_learner
from cno_runtime.core import state as CS
from cno_runtime.v import experiment as V


@pytest.fixture(scope="module")
def trained_state():
    V._CACHED.clear()
    _, state = V._subject()
    return state


def test_h_sufficient_statistic(trained_state):
    base = V._fresh_state(trained_state)
    history_a, history_b = V.histories_with_same_k()[0]
    state_a = V._feed(base, history_a, 0.8)
    state_b = V._feed(base, history_b, 0.8)
    assert state_a["belief_log_odds"] == state_b["belief_log_odds"]
    for action in (0, 1):
        assert core_learner.predict(state_a, action, CS.ARM_LEARNING) == pytest.approx(
            core_learner.predict(state_b, action, CS.ARM_LEARNING), abs=0.0)


def test_h_write_changes_prediction(trained_state):
    base = V._fresh_state(trained_state)
    base["belief_log_odds"] = CS.f2h(2.0)
    written = dict(base)
    written["belief_log_odds"] = CS.f2h(4.0)
    delta = abs(core_learner.predict(written, 0, CS.ARM_LEARNING)
                - core_learner.predict(base, 0, CS.ARM_LEARNING))
    assert delta >= V.WRITE_MIN


def test_reset_returns_to_prior(trained_state):
    base = V._fresh_state(trained_state)
    base["belief_log_odds"] = CS.f2h(2.0)
    reset = dict(base)
    reset["belief_log_odds"] = CS.f2h(0.0)
    for action in (0, 1):
        assert abs(core_learner.predict(reset, action, CS.ARM_LEARNING) - 0.5) <= V.RESET_TOL


def test_specificity_closed_form(trained_state):
    result = V.check_specificity()
    assert result["pass"] is True
    for row in result["rows"]:
        assert row["err_l"] <= V.CLOSED_FORM_TOL
        assert row["err_pi"] <= V.CLOSED_FORM_TOL
        assert abs(row["closed_ratio"] - 1.0) >= V.SPECIFICITY_MIN


def test_full_gate_passes():
    result = V.evaluate()
    assert result["status"] == "PASS"
    assert all(result["checks"].values())
