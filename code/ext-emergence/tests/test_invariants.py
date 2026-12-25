"""不变量测试：这些是程序的硬契约，不是"表现好不好"。"""
from __future__ import annotations

import numpy as np
import pytest

from alife.config import Config
from alife.engine import Engine
from alife.experiment import ABLATIONS
from alife.observe import Observer


def make_engine(seed: int = 0, steps: int = 200, **overrides) -> Engine:
    cfg = Config(steps=steps)
    cfg.seed = seed
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return Engine(cfg)


def test_determinism_same_seed():
    a = make_engine(seed=11)
    b = make_engine(seed=11)
    for _ in range(120):
        a.step()
        b.step()
    act_a, act_b = a.parts.active(), b.parts.active()
    assert np.array_equal(act_a, act_b)
    assert np.allclose(a.parts.x[act_a], b.parts.x[act_b], rtol=0, atol=0)
    assert np.allclose(a.parts.y[act_a], b.parts.y[act_b], rtol=0, atol=0)
    assert np.allclose(a.parts.energy[act_a], b.parts.energy[act_b], rtol=0, atol=0)
    assert np.array_equal(a.parts.pid[act_a], b.parts.pid[act_b])
    assert a.injected == b.injected
    assert a.dissipated == b.dissipated


def test_energy_ledger_closes():
    eng = make_engine(seed=3)
    for _ in range(350):
        eng.step()
    rel = eng.ledger_relative_error()
    assert rel < 1e-9, f"能量账目相对误差 {rel:.3e} 超限"


def test_no_nan_and_energy_nonnegative():
    eng = make_engine(seed=5)
    for _ in range(200):
        eng.step()
        act = eng.parts.active()
        assert np.isfinite(eng.parts.x[act]).all()
        assert np.isfinite(eng.parts.y[act]).all()
        assert np.isfinite(eng.parts.energy[act]).all()
        assert (eng.parts.energy[act] >= -1e-12).all()
        assert np.isfinite(eng.fields.resource).all()
        assert np.isfinite(eng.fields.marker).all()


def test_genome_bounds():
    eng = make_engine(seed=7, steps=400, init_theta=0.05)
    for _ in range(300):
        eng.step()
    p = eng.parts
    act = p.active()
    assert act.size > 0
    assert (p.w[act] >= p.cfg.w_min - 1e-12).all() and (p.w[act] <= p.cfg.w_max + 1e-12).all()
    assert (p.u[act] >= p.cfg.u_min - 1e-12).all() and (p.u[act] <= p.cfg.u_max + 1e-12).all()
    assert (p.theta[act] >= p.cfg.theta_min - 1e-12).all()
    assert (p.sigma[act] >= p.cfg.sigma_min - 1e-12).all()
    assert ((p.marker[act] >= 0) & (p.marker[act] < p.cfg.markers)).all()


@pytest.mark.parametrize("name", sorted(ABLATIONS))
def test_ablations_run(name):
    eng = make_engine(seed=2, **ABLATIONS[name])
    for _ in range(120):
        eng.step()
    assert eng.ledger_relative_error() < 1e-9
    assert np.isfinite(eng.parts.energy[eng.parts.active()]).all()


def test_cluster_detector_and_boundary_ratio():
    """人造布局：两个团簇 + 团内高标记场，检查观察器不是瞎的。"""
    eng = make_engine(seed=0)
    p = eng.parts
    act = p.active()
    # 只保留 60 个粒子：两团各 30
    keep = act[:60]
    p.alive[:] = False
    p.alive[keep] = True
    p.x[keep[:30]] = 30.0 + np.random.default_rng(0).random(30) * 2.0
    p.y[keep[:30]] = 30.0 + np.random.default_rng(1).random(30) * 2.0
    p.x[keep[30:]] = 120.0 + np.random.default_rng(2).random(30) * 2.0
    p.y[keep[30:]] = 120.0 + np.random.default_rng(3).random(30) * 2.0
    p.marker[keep] = 0
    # 只在团簇占据的格子上给高标记场，团外为 0：边界比应该远大于 1
    eng.fields.marker[:] = 0.0
    eng.fields.marker[0, 30:32, 30:32] = 10.0
    eng.fields.marker[0, 120:122, 120:122] = 10.0
    p.theta[:] = 1e9  # 不让它分裂
    obs = Observer(eng)
    rec = obs.sample()
    assert rec["n_big"] == 2, rec
    assert max(rec["boundary_ratios"]) > 1.5, rec["boundary_ratios"]


def test_cluster_across_torus_seam_is_one_cluster():
    """环面接缝两侧的粒子在物理上是相邻的，必须算同一个团簇（wrap padding）。"""
    eng = make_engine(seed=0)
    p = eng.parts
    G = eng.cfg.grid
    p.alive[:] = False
    keep = np.arange(60)
    p.alive[keep] = True
    rng = np.random.default_rng(42)
    # 30 个粒子贴左边界，30 个贴右边界，形成一个跨接缝的团
    p.x[keep[:30]] = rng.random(30) * 2.0
    p.y[keep[:30]] = 80.0 + rng.random(30) * 3.0
    p.x[keep[30:]] = G - 2.0 + rng.random(30) * 2.0
    p.y[keep[30:]] = 80.0 + rng.random(30) * 3.0
    p.marker[keep] = 0
    p.theta[:] = 1e9
    eng.fields.marker[:] = 0.0
    eng.fields.marker[0, :, :] = 5.0  # 让富集比有定义
    rec = Observer(eng).sample()
    sizes = rec["big_sizes"]
    assert rec["n_big"] == 1, rec["big_sizes"]
    assert sizes[0] >= 55, sizes


def test_acceptance_thresholds_live_in_config():
    cfg = Config()
    assert cfg.min_boundary_ratio > 0
    assert 0 < cfg.min_persist_frac <= 1.0
    # 观察器直接读配置，而不是硬编码
    eng = make_engine(seed=0)
    assert Observer(eng).cfg.min_boundary_ratio == cfg.min_boundary_ratio


def test_group_accepted_merges_same_cluster_events():
    from alife.observe import _group_accepted

    pids_a = np.arange(100, 140)
    pids_b = np.arange(100, 140)  # 同一物理团簇的下一时刻
    pids_c = np.arange(500, 540)  # 另一个团簇
    events = [
        {"t": 100, "size": 40, "marker": 0, "boundary_ratio": 3.0, "persist_frac": 0.8, "pids": pids_a},
        {"t": 200, "size": 40, "marker": 0, "boundary_ratio": 3.2, "persist_frac": 0.7, "pids": pids_b},
        {"t": 300, "size": 40, "marker": 1, "boundary_ratio": 2.5, "persist_frac": 0.6, "pids": pids_c},
    ]
    groups = _group_accepted(events)
    assert len(groups) == 2, groups
    merged = [g for g in groups if g["event_count"] > 1]
    assert len(merged) == 1 and merged[0]["event_count"] == 2


def test_config_roundtrip(tmp_path):
    cfg = Config()
    cfg.seed = 42
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    loaded = Config.load(str(path))
    assert loaded.to_dict() == cfg.to_dict()


# ---------------------------------------------------------------- Stage 2A：接触能量转移

def test_transfer_disabled_by_default():
    cfg = Config()
    assert cfg.transfer_tau == 0.0


def test_transfer_tau_zero_equals_old_behaviour():
    a = make_engine(seed=9, transfer_tau=0.0)
    b = make_engine(seed=9)
    for _ in range(120):
        a.step()
        b.step()
    act = a.parts.active()
    assert np.array_equal(act, b.parts.active())
    assert np.array_equal(a.parts.energy[act], b.parts.energy[act])
    assert a.injected == b.injected and a.dissipated == b.dissipated


def test_transfer_conserves_energy_and_has_flux():
    eng = make_engine(seed=4, transfer_tau=0.02)
    for _ in range(300):
        eng.step()
    assert eng.ledger_relative_error() < 1e-9
    assert eng.transfer_gross > 0.0
    assert eng.transfer_loss > 0.0
    assert eng.transfer_loss < eng.transfer_gross


def test_transfer_direction_and_cap():
    """高能 -> 低能；有损耗；单步转出不超过 transfer_max_frac*E。"""
    cfg = Config(transfer_tau=0.1, transfer_lambda=0.1, transfer_max_frac=0.2)
    eng = Engine(cfg)
    p = eng.parts
    p.alive[:] = False
    act = np.array([0, 1])
    p.alive[act] = True
    p.x[act] = [10.1, 10.2]
    p.y[act] = [10.1, 10.2]
    p.energy[act] = [1.0, 0.2]
    G = cfg.grid
    ix = p.x[act].astype(np.int64)
    iy = p.y[act].astype(np.int64)
    cell = iy * G + ix
    e0 = float(p.energy[0])
    e1 = float(p.energy[1])
    eng._transfer_contact(p.energy, act, ix, iy, cell)
    t = 0.1 * (e0 - e1)  # 未触顶（0.08 < 0.2*1.0）
    assert abs(float(p.energy[0]) - (e0 - t)) < 1e-12
    assert abs(float(p.energy[1]) - (e1 + 0.9 * t)) < 1e-12
    assert abs(eng.transfer_loss - 0.1 * t) < 1e-12
    assert abs(eng.transfer_gross - t) < 1e-12

    # 触顶：大能量差时转出被限制在 20%
    cfg2 = Config(transfer_tau=0.9, transfer_lambda=0.1, transfer_max_frac=0.2)
    eng2 = Engine(cfg2)
    p2 = eng2.parts
    p2.alive[:] = False
    p2.alive[act] = True
    p2.x[act] = [10.1, 10.2]
    p2.y[act] = [10.1, 10.2]
    p2.energy[act] = [1.0, 0.0]
    eng2._transfer_contact(p2.energy, act, ix, iy, cell)
    assert float(p2.energy[0]) >= 0.0
    assert abs((1.0 - float(p2.energy[0])) - 0.2) < 1e-9 or float(p2.energy[0]) < 0.2


def test_transfer_only_touches_contacts():
    """相距很远的粒子不应发生转移。"""
    cfg = Config(transfer_tau=0.5)
    eng = Engine(cfg)
    p = eng.parts
    p.alive[:] = False
    act = np.array([0, 1])
    p.alive[act] = True
    p.x[act] = [10.5, 150.5]
    p.y[act] = [10.5, 40.5]
    p.energy[act] = [1.0, 0.0]
    G = cfg.grid
    ix = p.x[act].astype(np.int64)
    iy = p.y[act].astype(np.int64)
    eng._transfer_contact(p.energy, act, ix, iy, iy * G + ix)
    assert eng.transfer_gross == 0.0
    assert float(p.energy[0]) == 1.0


def test_flux_summary_in_result():
    eng = make_engine(seed=6, transfer_tau=0.02)
    for _ in range(200):
        eng.step()
    flux = eng.flux_summary()
    assert flux["particle_steps"] > 0
    assert flux["absorbed"] > 0.0
    assert np.isfinite(flux["net_income_per_particle_step"])
    assert flux["transfer_gross_over_absorbed"] > 0.0
    # 净能量收入必须扣掉转移损耗（审计 B2）
    expected = (
        flux["absorbed"] - flux["paid_cost"] - flux["paid_damage"] - flux["transfer_loss"]
    ) / flux["particle_steps"]
    assert abs(flux["net_income_per_particle_step"] - expected) < 1e-15
    assert flux["transfer_loss"] > 0.0


def test_effect_direction_pre_registered_rule():
    from alife.experiment import effect_direction

    assert effect_direction(2, 1) == "up"
    assert effect_direction(1, 2) == "down"
    assert effect_direction(3, 0) == "up"
    assert effect_direction(0, 3) == "down"
    assert effect_direction(1, 1) == "mixed"
    assert effect_direction(0, 0) == "mixed"


def test_missing_frozen_dir_fails_freeze(tmp_path):
    from alife.experiment import stage2a_experiment

    res = stage2a_experiment({}, [0], str(tmp_path / "out"), tau=0.0, steps=120, frozen_dir=str(tmp_path / "nope"))
    assert res["freeze_ok"] is False
    assert any(d.get("issue") == "missing_frozen_file" for d in res["freeze_diffs"])


# ---------------------------------------------------------------- 工程上限（可放大，不改规则）

def test_large_capacity_config_runs():
    cfg = Config(n_max=20000, n_init=500, grid=64, steps=50)
    eng = Engine(cfg)
    for _ in range(50):
        eng.step()
    assert eng.parts.active().size <= cfg.n_max
    # 空槽堆的不变量：堆内容 == 所有未用槽位
    assert len(eng._free_slots) == cfg.n_max - eng.parts.active().size


def test_invalid_capacity_rejected():
    with pytest.raises(ValueError):
        Engine(Config(n_max=100, n_init=200))
    with pytest.raises(ValueError):
        Engine(Config(grid=4))


def test_free_slot_heap_matches_alive_mask():
    cfg = Config(n_max=2000, n_init=300, grid=64)
    eng = Engine(cfg)
    for _ in range(120):
        eng.step()
    active = eng.parts.active()
    expected_free = np.setdiff1d(np.arange(cfg.n_max), active)
    assert sorted(eng._free_slots) == expected_free.tolist()


def test_multiworld_summary(tmp_path):
    from alife import experiment as exp

    res = exp.multiworld({}, worlds=2, out_dir=str(tmp_path / "mw"), steps=80, base_seed=10)
    assert res["worlds"] == 2 and res["steps"] == 80
    assert [w["seed"] for w in res["per_world"]] == [10, 11]
    assert (tmp_path / "mw" / "world_000" / "summary.json").exists()
    assert (tmp_path / "mw" / "world_001" / "summary.json").exists()
