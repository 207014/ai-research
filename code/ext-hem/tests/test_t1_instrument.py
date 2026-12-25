"""T1 仪器单元测试：预注册一致性、评价网格、四臂门控、K1–K10 与平凡构造回归。"""

from __future__ import annotations

import math

import pytest

from cno_runtime.t1 import calibration, continuity, instrument, spec
from cno_runtime.t1.continuity import window_label
from cno_runtime.t1.estimator import CountPredictor
from cno_runtime.t1.world import KIND_KNOWN_POSITIVE, KIND_NULL, World


def test_manifest_is_preregistered_and_revisioned():
    manifest = spec.load_manifest()
    assert manifest["revision"] == spec.REQUIRED_REVISION
    assert manifest["status"] == "PREREGISTERED"
    assert spec.arm_ids() == ["learning", "no_next_action", "random_action", "frozen_learning"]


def test_evaluation_grid_weights_and_size():
    world = World(seed=0, kind=KIND_KNOWN_POSITIVE)
    cells = instrument.build_grid(world)
    assert len(cells) == 128
    assert abs(sum(cell.weight for cell in cells) - 1.0) < 1e-12
    assert all(0.0 <= cell.p_true_one <= 1.0 for cell in cells)


def test_floors_match_preregistered_values():
    world = World(seed=0, kind=KIND_KNOWN_POSITIVE)
    floors = instrument.exact_floors(world)
    instrument.check_floors_against_manifest(world, floors)
    assert abs(floors["learning"] - 0.5676239100) < 1e-9
    assert abs(floors["no_next_action"] - math.log(2)) < 1e-12
    assert abs((floors["no_next_action"] - floors["learning"]) - 0.1255232705) < 1e-9


def test_null_world_has_no_action_information():
    world = World(seed=0, kind=KIND_NULL)
    floors = instrument.exact_floors(world)
    assert abs(floors["learning"] - math.log(2)) < 1e-12
    assert world.action_total_variation() == 0.0
    assert world.action_specific_information() == 0.0


def test_world_constants_match_manifest():
    spec.check_world_implementation(q_match=0.8, q_mismatch=0.2, window_w=3, warmup=3,
                                    episode_length=96)
    with pytest.raises(spec.SpecError):
        spec.check_world_implementation(q_match=0.9, q_mismatch=0.2, window_w=3, warmup=3,
                                        episode_length=96)


def test_world_derivation_is_stateless_and_reproducible():
    w1 = World(seed=7, kind=KIND_KNOWN_POSITIVE)
    w2 = World(seed=7, kind=KIND_KNOWN_POSITIVE)
    assert w1.hidden_state(3) == w2.hidden_state(3)
    assert [w1.action(t) for t in range(20)] == [w2.action(t) for t in range(20)]
    assert [w1.observation(0, t, w1.hidden_state(0), w1.action(t)) for t in range(20)] == \
           [w2.observation(0, t, w2.hidden_state(0), w2.action(t)) for t in range(20)]


def test_predictor_prior_is_symmetric_and_digest_covers_state():
    pred = CountPredictor(use_next_action=True)
    assert pred.predict_one((0, 0, 0, 0, 0, 0, 0)) == 0.5
    digests = set()
    for key in [(0,) * 7, (1,) * 7]:
        clone = CountPredictor.from_state_bytes(pred.state_bytes())
        clone.update(key, 1)
        digests.add(clone.state_digest())
    assert len(digests) == 2


def test_arm_runner_rejects_unregistered_arm():
    world = World(seed=0, kind=KIND_KNOWN_POSITIVE)
    with pytest.raises(spec.SpecError):
        instrument.run_arm(world, "not_an_arm", episodes=1, block_steps=32,
                           cells=instrument.build_grid(world))


def test_learning_arm_converges_toward_floor_and_control_stays_at_ln2():
    """方向性检查（非冻结尺度）：学习臂应向 floor 收敛，no_next_action 应停在 ln2 附近。"""
    world = World(seed=0, kind=KIND_KNOWN_POSITIVE)
    cells = instrument.build_grid(world)
    floors = instrument.exact_floors(world)
    learning = instrument.run_arm(world, "learning", episodes=300, block_steps=480, cells=cells)
    control = instrument.run_arm(world, "no_next_action", episodes=300, block_steps=480, cells=cells)
    learn_ce = instrument.tail_mean(learning.per_block_ce, 8)
    control_ce = instrument.tail_mean(control.per_block_ce, 8)
    assert abs(control_ce - math.log(2)) < 0.02
    assert learn_ce < math.log(2) - 0.05
    assert abs(learn_ce - floors["learning"]) < 0.05


def test_c0_gate_bites_at_insufficient_scale():
    """样本不足时不得给出 PASS：C0 必须拦下（防止未收敛对照臂抬高 Δ）。"""
    run = calibration.calibrate(KIND_KNOWN_POSITIVE, seeds=[0, 1], episodes=16, block_steps=64,
                                resamples=200)
    assert run.verdict in ("FAIL", "INCONCLUSIVE")
    c0 = next(c for c in run.criteria if c.name == "C0_floor_precondition")
    assert not c0.ok


def test_continuity_checks_all_pass_and_trivials_are_detected():
    results, trivials = continuity.run_continuity(seed=0, length=600)
    failing = [item.name for item in results if not item.ok]
    assert failing == [], failing
    undetected = [item.name for item in trivials if not item.ok]
    assert undetected == [], undetected


def test_k10_stream_is_learnable_and_balanced():
    bits = continuity.k10_stream(0, 600)
    labels = [window_label(tuple(bits[i - 8: i])) for i in range(8, len(bits))]
    assert abs(sum(labels) / len(labels) - 0.5) < 0.1
    trained = continuity.WindowPredictor()
    continuity.train(trained, bits)
    assert continuity.batch_accuracy(trained) > 0.9
    untrained = continuity.WindowPredictor()
    assert abs(continuity.batch_accuracy(untrained) - 0.5) < 1e-9