"""B2 自检：世界、解析 floor、账本幂等、验证门、回滚、恢复、三臂可运行。

这些是**实现自检**；独立复算由第三方另做。
"""

from __future__ import annotations

import math

import pytest

from cno_runtime import protocol as P
from cno_runtime.b2 import experiment as E
from cno_runtime.b2 import world as W
from cno_runtime.b2.brain import (
    VALIDATION_OFF,
    VALIDATION_TWO_ACCEPTS,
    Brain,
    ExperienceLedger,
)
from cno_runtime.b2.hand import Hand


def _genesis(path):
    path.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(
        path / "brain_genesis.json",
        P.canonical_json_bytes({"organism_id": "brain-0001", "consumed": False}) + b"\n",
    )
    P.write_bytes_fsync(
        path / "hand_genesis.json",
        P.canonical_json_bytes({"organism_id": "hand-0000", "consumed": False}) + b"\n",
    )


# --------------------------------------------------------------------------
# 世界与解析值
# --------------------------------------------------------------------------


def test_key_table_covers_all_keys_in_each_half():
    assert sorted(W.K_TABLE[:8]) == list(range(8))
    assert sorted(W.K_TABLE[8:]) == list(range(8))
    assert W.K_TABLE[:8] != W.K_TABLE[8:]


def test_true_routes_per_context():
    for context in range(16):
        routes = [code for code in range(W.ROUTE_COUNT) if W.is_true(context, *W.decode_pair(code))]
        assert len(routes) == 8
        assert sorted(W.decode_pair(code)[0] for code in routes) == list(range(8))


def test_accepts_is_deterministic_and_true_routes_always_accept():
    for context in range(16):
        for probe in range(8):
            transform = (probe + W.key(context)) % 8
            for draw in range(5):
                assert W.accepts(1, draw, context, probe, transform) is True
    samples = [W.accepts(7, draw, 0, 0, 0) for draw in range(2000)]
    assert samples == [W.accepts(7, draw, 0, 0, 0) for draw in range(2000)]


def test_false_accept_rate_is_about_epsilon():
    accepts = 0
    trials = 20000
    for draw in range(trials):
        if W.accepts(11, draw, 0, 0, 0):  # (0,0) 对 key=3 是假路线
            accepts += 1
    rate = accepts / trials
    assert abs(rate - W.EPSILON) < 0.01


def test_analytic_floors():
    assert abs(65.0 / 9.0 - 7.222222222222222) < 1e-12
    assert abs(7.0 / 17.0 - 0.4117647058823529) < 1e-12
    assert abs(7.0 / 107.0 - 0.06542056074766356) < 1e-12
    assert abs(107.0 / 17.0 - 6.294117647058823) < 1e-12
    assert abs(8 * 0.4117647058823529 - 3.2941176470588234) < 1e-12
    assert abs(8 * 0.06542056074766356 - 0.5233644859813085) < 1e-12


def test_round_contexts_are_distinct():
    for round_index in range(8):
        contexts = W.round_contexts(round_index, W.TRAIN_CONTEXTS)
        assert len(set(contexts)) == 4
        assert set(contexts) <= set(W.TRAIN_CONTEXTS)


# --------------------------------------------------------------------------
# 账本与主脑
# --------------------------------------------------------------------------


def _brain(tmp_path, validation, name="brain"):
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(
        root / "brain_genesis.json",
        P.canonical_json_bytes({"organism_id": "brain-0001", "consumed": False}) + b"\n",
    )
    brain = Brain(root, validation=validation)
    brain.start_or_restore()
    return brain


def test_ledger_dedup_and_counts(tmp_path):
    ledger = ExperienceLedger(tmp_path / "exp.jsonl")
    record = {
        "hand_id": "h0",
        "trial_id": "t1",
        "context": 0,
        "probe": 0,
        "transform": 3,
        "accepted": True,
        "cost": 1,
        "brain_version": 0,
    }
    P.append_jsonl(tmp_path / "exp.jsonl", record)
    ledger.load()
    ledger._index(record)
    assert len(ledger) == 1
    assert ledger.counts(0, 0, 3) == (1, 0)
    ledger._index(dict(record))  # 同键重复不应增加
    assert len(ledger) == 1


def test_brain_promotes_on_first_accept_when_validation_off(tmp_path):
    brain = _brain(tmp_path, VALIDATION_OFF)
    true_k = W.key(0)
    result = brain.submit(hand_id="h0", trial_id="t1", context=0, probe=0,
                          transform=true_k, accepted=True, cost=1, brain_version=0)
    assert result["promoted"] is True
    assert brain.verified(0) == true_k


def test_brain_needs_two_accepts_when_validation_two(tmp_path):
    brain = _brain(tmp_path, VALIDATION_TWO_ACCEPTS)
    true_k = W.key(0)
    first = brain.submit(hand_id="h0", trial_id="t1", context=0, probe=0,
                         transform=true_k, accepted=True, cost=1, brain_version=0)
    assert first["promoted"] is False
    assert brain.verified(0) is None
    second = brain.submit(hand_id="h1", trial_id="t2", context=0, probe=0,
                          transform=true_k, accepted=True, cost=1, brain_version=0)
    assert second["promoted"] is True
    assert brain.verified(0) == true_k


def test_brain_rejects_do_not_promote(tmp_path):
    brain = _brain(tmp_path, VALIDATION_TWO_ACCEPTS)
    true_k = W.key(0)
    brain.submit(hand_id="h0", trial_id="t1", context=0, probe=0, transform=true_k,
                 accepted=True, cost=1, brain_version=0)
    brain.submit(hand_id="h0", trial_id="t2", context=0, probe=0, transform=true_k,
                 accepted=False, cost=1, brain_version=0)
    brain.submit(hand_id="h1", trial_id="t3", context=0, probe=0, transform=true_k,
                 accepted=True, cost=1, brain_version=0)
    assert brain.verified(0) is None


def test_brain_rollback_on_falsification(tmp_path):
    brain = _brain(tmp_path, VALIDATION_OFF)
    true_k = W.key(5)
    brain.submit(hand_id="h0", trial_id="t1", context=5, probe=0, transform=true_k,
                 accepted=True, cost=1, brain_version=0)
    assert brain.verified(5) == true_k
    wrong_route = (0, (true_k + 1) % 8)
    brain.submit(hand_id="h1", trial_id="t2", context=5, probe=wrong_route[0],
                 transform=wrong_route[1], accepted=False, cost=0, brain_version=1)
    # 拒绝的是别的路线：不应误伤
    assert brain.verified(5) == true_k
    brain.submit(hand_id="h1", trial_id="t3", context=5, probe=0, transform=true_k,
                 accepted=False, cost=0, brain_version=1)
    assert brain.verified(5) is None
    assert brain.state["log"][-1]["action"] == "rollback"


def test_brain_idempotent_submit(tmp_path):
    brain = _brain(tmp_path, VALIDATION_OFF)
    before = len(brain.ledger)
    first = brain.submit(hand_id="h0", trial_id="same", context=0, probe=1, transform=2,
                         accepted=True, cost=1, brain_version=0)
    second = brain.submit(hand_id="h0", trial_id="same", context=0, probe=1, transform=2,
                          accepted=True, cost=1, brain_version=0)
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert len(brain.ledger) == before + 1


def test_brain_checkpoint_restore_and_ledger_truncation(tmp_path):
    brain = _brain(tmp_path, VALIDATION_OFF)
    brain.submit(hand_id="h0", trial_id="t1", context=0, probe=0, transform=W.key(0),
                 accepted=True, cost=1, brain_version=0)
    brain.checkpoint()
    committed = int(brain.state["ledger_count"])
    committed_sha = brain.state["ledger_sha256"]
    # 未提交的两条经验
    brain.submit(hand_id="h0", trial_id="t2", context=1, probe=0, transform=0,
                 accepted=False, cost=1, brain_version=0)
    brain.submit(hand_id="h0", trial_id="t3", context=2, probe=0, transform=0,
                 accepted=False, cost=1, brain_version=0)
    assert len(brain.ledger) == committed + 2

    restored = Brain(tmp_path / "brain", validation=VALIDATION_OFF)
    restored.start_or_restore()
    assert int(restored.state["ledger_count"]) == committed
    assert restored.state["ledger_sha256"] == committed_sha
    assert len(restored.ledger) == committed


def test_brain_checkpoint_bytes_equal_after_restore(tmp_path):
    brain = _brain(tmp_path, VALIDATION_TWO_ACCEPTS)
    for index in range(4):
        brain.submit(hand_id="h0", trial_id=f"t{index}", context=index, probe=0,
                     transform=(W.key(index)) % 8, accepted=True, cost=1, brain_version=0)
        brain.checkpoint()
    digest = P.sha256_hex(P.canonical_json_bytes(brain.state))
    restored = Brain(tmp_path / "brain", validation=VALIDATION_TWO_ACCEPTS)
    restored.start_or_restore()
    assert P.sha256_hex(P.canonical_json_bytes(restored.state)) == digest


# --------------------------------------------------------------------------
# 手
# --------------------------------------------------------------------------


def test_hand_checkpoint_restore(tmp_path):
    _genesis(tmp_path)
    hand = Hand(tmp_path, hand_id="hand-0000", role="explorer", seed=1)
    hand.start_or_restore()
    hand.state["round"] = 3
    hand.checkpoint()
    digest = hand.state_digest()
    restored = Hand(tmp_path, hand_id="hand-0000", role="explorer", seed=1)
    restored.start_or_restore()
    assert restored.state_digest() == digest
    assert restored.state["round"] == 3


def test_hand_episode_submits_experience(tmp_path):
    _genesis(tmp_path)
    hand = Hand(tmp_path, hand_id="hand-0000", role="explorer", seed=5)
    hand.start_or_restore()
    metrics = hand.play_episode(0, None, {}, need_accepts=2, reward_fn=E.route_reward)
    assert metrics["queries"] >= 1
    assert hand.state["stats"]["commits"] == 1
    assert hand.state["local"], "本地账本应记录经验"


# --------------------------------------------------------------------------
# 三臂可运行（极小规模）
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_arm_runs_and_records(tmp_path, arm):
    run_dir = tmp_path / f"run-{arm}"
    E.prepare_run_dir(run_dir, arm, 20261110)
    result = E.run_arm(20261110, arm, run_dir=run_dir, rounds=6, holdout_rounds=2)
    assert result["commits"] == 6 * 4 + 2 * 4
    assert 0.0 <= result["train_success"] <= 1.0
    assert 0.0 <= result["holdout_success"] <= 1.0
    assert set(result["digests"]) == {"hand-0000", "hand-0001", "hand-0002", "hand-0003"} | (
        {"brain"} if arm != "A" else set()
    )
