"""C1 核心主体：状态不变量、解析 floor、四臂方向、恢复等价性。

这些是**实现自检**（一次跑完）；独立复算由第三方另做。
"""

from __future__ import annotations

import math

import pytest

from cno_runtime import protocol as P
from cno_runtime.core import instrument, learner
from cno_runtime.core import state as S
from cno_runtime.core.subject import CoreSubject, read_final_state, write_genesis_intent
from cno_runtime.core.world import KIND_NULL, CoreWorld


def _run(tmp_path, name, seed, arm, life, checkpoints=False):
    run_dir = tmp_path / name
    write_genesis_intent(run_dir)
    subject = CoreSubject(run_dir, seed=seed, arm=arm, life=life, checkpoints=checkpoints)
    losses = subject.run()
    return subject, losses, run_dir


# --------------------------------------------------------------------------
# 状态 schema（I1 / I2 / I7 / I9）
# --------------------------------------------------------------------------


def test_default_state_valid_and_canonical():
    state = S.default_core_state("cno-core-0001", S.ARM_LEARNING, world_seed=7)
    S.validate_core_state(state)
    blob = S.state_bytes(state)
    assert blob == S.state_bytes(state)
    assert b'"schema":"cno-core/v1"' in blob


def test_float_hex_is_lossless():
    for value in (0.0, 0.5, 0.75, 1.0 / 3.0, math.log(2.0)):
        assert S.h2f(S.f2h(value)) == value


def test_state_rejects_bad_clock():
    state = S.default_core_state()
    state["tick"] = 1
    state["event_seq"] = 1
    with pytest.raises(P.Inconsistent):
        S.validate_core_state(state)


def test_state_rejects_non_hex_float():
    state = S.default_core_state()
    state["pi"] = 0.75
    with pytest.raises(P.Inconsistent):
        S.validate_core_state(state)


def test_state_rejects_schema_change():
    state = S.default_core_state()
    state["schema"] = "cno-core/v2"
    with pytest.raises(P.SchemaIncompatible):
        S.validate_core_state(state)


def test_belief_reset_keeps_parameters():
    state = S.default_core_state()
    state["pi"] = S.f2h(0.79)
    state["belief_log_odds"] = S.f2h(2.5)
    state["last_action"] = 1
    reset = S.reset_episode_belief(state)
    assert S.h2f(reset["belief_log_odds"]) == 0.0
    assert S.h2f(reset["pi"]) == 0.79
    assert reset["last_action"] == -1


# --------------------------------------------------------------------------
# 解析 floor：仪器必须复现预注册值
# --------------------------------------------------------------------------


def test_perfect_floor():
    assert instrument.f_perfect() == 0.5004024235381879


def test_w3_floor_from_t1_instrument():
    floors = instrument.t1_floors()
    assert abs(floors["learning"] - 0.567623910014152) < 1e-12
    assert abs(floors["no_next_action"] - math.log(2.0)) < 1e-15


def test_core_floor_closed_form():
    value = instrument.exact_core_floor()
    assert abs(value - 0.5076227066681085) < 1e-12
    assert abs((math.log(2.0) - value) - 0.1855244738918368) < 1e-12


def test_prior_learning_gap_equals_kl():
    """先验—学习分解恒等式：F_prior(π_p) − F_core == KL(Bern(0.8)‖Bern(π_p))。"""
    f_core = instrument.exact_core_floor()
    for pi_prior in (0.6, 0.7, 0.75, 0.85, 0.9):
        f_prior = instrument.exact_fixed_prior_floor(pi_prior)
        kl = instrument.kl_bernoulli(0.8, pi_prior)
        assert abs((f_prior - f_core) - kl) < 1e-9
    assert abs(instrument.kl_bernoulli(0.8, 0.75) - 0.007002106647214949) < 1e-15


def test_core_floor_matches_bruteforce():
    """T=6 全轨迹枚举必须与闭式一致（独立于二项公式的第二条路径）。"""
    episode_length = 6
    closed = instrument.exact_core_floor(episode_length)

    ln4 = math.log(4.0)
    q = 0.8
    total = 0.0
    for t in range(1, episode_length + 1):
        n = t - 1
        expected = 0.0
        for hidden in (1, 0):
            for traj in range(2 ** (2 * n)):
                prob = 1.0
                agree = 0
                for index in range(n):
                    action = (traj >> (2 * index)) & 1
                    observation = (traj >> (2 * index + 1)) & 1
                    emission = q if action == hidden else 1.0 - q
                    prob *= 0.5 * (emission if observation else 1.0 - emission)
                    agree += 1 if observation == action else 0
                post = instrument.sigmoid((2 * agree - n) * ln4)
                for action in (1, 0):
                    prediction = post * instrument.emission(q, 1, action) + (1.0 - post) * instrument.emission(
                        q, 0, action
                    )
                    truth = instrument.emission(q, hidden, action)
                    expected += 0.5 * prob * 0.5 * (
                        -(truth * math.log(prediction) + (1.0 - truth) * math.log(1.0 - prediction))
                    )
        total += expected
    brute = total / episode_length
    assert abs(brute - closed) < 1e-15


# --------------------------------------------------------------------------
# 学习器行为
# --------------------------------------------------------------------------


def _state_with_pi(pi: float) -> dict:
    return S.default_core_state(S.DEFAULT_ORGANISM_ID, S.ARM_LEARNING, pi, world_seed=1)


def test_learner_recovers_pi():
    """把真实 π=0.8 的观测流喂给学习器（用真实隐藏情境），π̂ 必须收敛到 0.8。"""
    world = CoreWorld(11)
    state = _state_with_pi(0.75)
    for episode in range(24):
        hidden = world.hidden(episode)
        state = S.reset_episode_belief(state)
        for step in range(S.EPISODE_LENGTH):
            tick = episode * S.EPISODE_LENGTH + step
            action = world.action(tick)
            observation = world.observation(episode, step, hidden, action)
            state = learner.learn(state, action, observation)
    assert abs(S.h2f(state["pi"]) - 0.8) < 0.01


def test_frozen_arm_loss_is_ln2(tmp_path):
    _, losses, _ = _run(tmp_path, "frozen", 3, S.ARM_FROZEN, 96)
    assert all(abs(loss - math.log(2.0)) < 1e-15 for loss in losses)


def test_no_action_arm_loss_is_ln2(tmp_path):
    _, losses, _ = _run(tmp_path, "noaction", 3, S.ARM_NO_ACTION, 96)
    assert all(abs(loss - math.log(2.0)) < 1e-15 for loss in losses)


def test_null_world_drives_pi_to_half(tmp_path):
    subject, losses, _ = _run(tmp_path, "null", 5, S.ARM_NULL, 24 * S.EPISODE_LENGTH)
    assert abs(S.h2f(subject.state["pi"]) - 0.5) < 0.05
    mean_loss = sum(losses) / len(losses)
    assert abs(mean_loss - math.log(2.0)) < 0.05


def test_learning_arm_beats_chance(tmp_path):
    subject, losses, _ = _run(tmp_path, "learning", 7, S.ARM_LEARNING, 40 * S.EPISODE_LENGTH)
    tail = losses[32 * S.EPISODE_LENGTH:]
    mean_tail = sum(tail) / len(tail)
    delta = math.log(2.0) - mean_tail
    assert delta > 0.10
    assert mean_tail >= instrument.f_perfect() - 0.01
    assert abs(S.h2f(subject.state["pi"]) - 0.8) < 0.02


# --------------------------------------------------------------------------
# 恢复等价性（I3 / I4 / I8）
# --------------------------------------------------------------------------


def test_checkpointing_does_not_change_state(tmp_path):
    plain, _, _ = _run(tmp_path, "plain", 9, S.ARM_LEARNING, 64, checkpoints=False)
    saved, _, _ = _run(tmp_path, "saved", 9, S.ARM_LEARNING, 64, checkpoints=True)
    assert S.state_digest(plain.state) == S.state_digest(saved.state)


def test_resume_equals_clean_run(tmp_path):
    clean, _, clean_dir = _run(tmp_path, "clean", 13, S.ARM_LEARNING, 96, checkpoints=True)
    run_dir = tmp_path / "resume"
    write_genesis_intent(run_dir)
    CoreSubject(run_dir, seed=13, arm=S.ARM_LEARNING, life=48, checkpoints=True).run()
    resumed = CoreSubject(run_dir, seed=13, arm=S.ARM_LEARNING, life=96, checkpoints=True)
    resumed.run()
    assert S.state_digest(clean.state) == S.state_digest(resumed.state)
    seqs = [record["seq"] for record in P.read_jsonl_bytes(run_dir / "output.jsonl")]
    assert seqs == list(range(96))
    final = read_final_state(run_dir)
    assert final["tick"] == 96


def test_restore_rejects_arm_change(tmp_path):
    run_dir = tmp_path / "arm"
    write_genesis_intent(run_dir)
    CoreSubject(run_dir, seed=3, arm=S.ARM_LEARNING, life=32, checkpoints=True).run()
    with pytest.raises(P.Inconsistent):
        CoreSubject(run_dir, seed=3, arm=S.ARM_NULL, life=64, checkpoints=True).start_or_restore()


def test_restore_rejects_seed_change(tmp_path):
    run_dir = tmp_path / "seed"
    write_genesis_intent(run_dir)
    CoreSubject(run_dir, seed=3, arm=S.ARM_LEARNING, life=32, checkpoints=True).run()
    with pytest.raises(P.Inconsistent):
        CoreSubject(run_dir, seed=4, arm=S.ARM_LEARNING, life=64, checkpoints=True).start_or_restore()
