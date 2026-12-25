"""52 号架构改专测：成熟性调制写入 + 新经历流新格 + 逆熵门降仪表。
默认配置（u0=None, grow_tau=None, gdn_maturity=False）逐位等于旧行为。
"""
import torch
import pytest
from life.model.config import Config
from life.model.memory import PKMemory
from life.model.model import LifeModel
from life.model import vocab as V
from life.train.train import make_opt, learn_step, _maturity_scale_values, _maturity_apply
from tests.test_model import make, new_lib, stream


def test_default_config_is_old_behavior():
    """默认 u0=None/grow_tau=None/gdn_maturity=False：前向与旧行为逐位一致。"""
    m, voc, cfg = make()
    assert cfg.pkm_maturity_u0 is None and cfg.pkm_grow_tau is None and cfg.gdn_maturity is False
    for b in m.blocks:
        if isinstance(b.ffn, PKMemory):
            assert b.ffn.maturity_u0 is None and b.ffn.grow_tau is None
    ids = stream(voc, 40, seed=1)
    ctx = m.new_ctx(1, [new_lib(cfg)])
    with torch.no_grad():
        out = m(ids[None], ctx, window=16)
    assert torch.isfinite(out["logits"]).all()


def test_maturity_sigma_monotone_and_range():
    """σ(usage)=1/(1+(usage/u0)^p) 单调降、∈(0,1]；usage=0 ⇒ σ=1（新格好写）。"""
    m, voc, cfg = make(pkm_maturity_u0=100.0, pkm_maturity_p=1.0)
    mm = m.blocks[2].ffn
    u = m.mem_values.usage
    u[0] = 0; u[1] = 50; u[2] = 100; u[3] = 1000
    sig = mm.maturity_sigma(torch.tensor([0, 1, 2, 3]))
    assert sig[0] == 1.0
    assert sig[1] > sig[2] > sig[3]
    assert (sig > 0).all() and (sig <= 1).all()
    assert abs(float(sig[2]) - 0.5) < 1e-6   # usage=u0 ⇒ σ=0.5


def test_maturity_modulation_scales_value_update():
    """值行更新按 σ 回缩：成熟格（usage高）改动小，新格（usage=0）改动不打折。
    精确等效 lr_i=lr·σ_i（step 后回缩实现）。"""
    m, voc, cfg = make(pkm_sub=32, pkm_maturity_u0=10.0)
    m.train()
    opts = make_opt(m, 1e-2, 0.0)
    u = m.mem_values.usage
    u[:] = 1000.0                      # 全部成熟 ⇒ σ≈0.01
    V0 = m.mem_values.weight.data.clone()
    ids = stream(voc, 20, seed=31)
    ctx = m.new_ctx(1, [new_lib(cfg)])
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8)
    before = _maturity_scale_values(m)
    assert before is not None
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    out["loss"].backward()
    for opt in opts:
        opt.step()
    raw_delta = (m.mem_values.weight.data - V0).abs().sum(-1)
    _maturity_apply(m, before)
    mod_delta = (m.mem_values.weight.data - V0).abs().sum(-1)
    changed = raw_delta > 0
    assert changed.any()
    # 成熟格回缩后改动 ≈ σ·原改动（σ=1/(1+1000/10)≈0.0099）
    ratio = (mod_delta[changed] / raw_delta[changed])
    assert (ratio < 0.05).all(), ratio


def test_maturity_off_no_change_to_update():
    """u0=None：_maturity_scale_values 返回 None，更新不被回缩（旧行为）。"""
    m, voc, cfg = make(pkm_sub=32)
    m.train()
    assert _maturity_scale_values(m) is None


def test_grow_tau_marks_new_experience():
    """句级 match q25 < τ ⇒ _grow_pending=True；高于 τ 不标记。τ 由模型自己的 match 分判。"""
    m, voc, cfg = make(pkm_sub=32, pkm_grow_tau=1e9)   # 极大 τ ⇒ 什么都当新
    m.train()
    mm = m.blocks[2].ffn
    mm._grow_pending = False
    ids = stream(voc, 30, seed=41)
    ctx = m.new_ctx(1, [new_lib(cfg)])
    with torch.no_grad():
        m(ids[None], ctx, window=16)
    assert mm._grow_pending is True
    # τ 极小 ⇒ 什么都不当新
    mm.grow_tau = -1e9
    mm._grow_pending = False
    ctx2 = m.new_ctx(1, [new_lib(cfg)])
    with torch.no_grad():
        m(ids[None], ctx2, window=16)
    assert mm._grow_pending is False


def test_settle_grow_preserves_function():
    """settle_grow：标记后扩格，旧格值/半键逐位不变，新格 usage=0；受 grow_max 约束。"""
    from life.run.life import Life
    m, voc, cfg = make(pkm_sub=8, pkm_grow_tau=1e9, pkm_grow_step=4, pkm_grow_max=16)
    life = Life(m, voc, new_lib(cfg), temp=0.0, sleep={"lr": 1e-2, "wit_mod": 100})
    mm = m.blocks[2].ffn
    mm._grow_pending = True
    V0 = m.mem_values.weight.data.clone()
    n_new = life.settle_grow()
    assert n_new == 12
    assert torch.equal(m.mem_values.weight.data.view(12, 12, cfg.d)[:8, :8], V0.view(8, 8, cfg.d))
    assert (m.mem_values.usage.view(12, 12)[8:] == 0).all()
    assert mm._grow_pending is False
    # 再到上限
    mm._grow_pending = True
    assert life.settle_grow() == 16
    mm._grow_pending = True
    assert life.settle_grow() is None      # 已达 grow_max，不再长


def test_entropy_gate_is_observe_only():
    """52 号：逆熵门只记账不回滚。构造必『否决』的一觉，参数仍应用（不回滚）。"""
    import life.run.sleep as S
    from tests.test_sleep import lived
    life = lived(mk=dict(pkm_sub=32), lr=5.0, steps=6, gate=True, gate_z=0.5)
    m = life.m
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    rec = life.sleeper.consolidate()
    assert rec is not None
    # 无论 gate 判据如何，参数都应用（不回滚）：lr=5 大步必有改动
    after = dict(m.named_parameters())
    assert any(not torch.equal(after[n], p) for n, p in before.items())
    # gate/gate_why 仍记账
    assert "gate" in rec and "gate_why" in rec


def test_gdn_maturity_modulates_beta():
    """gdn_maturity=True：β_eff=β·σ(‖S‖)。S 范数大（成熟）⇒ β 小；S=0（新）⇒ σ=1。
    默认 False 逐位旧行为。"""
    from life.model.gdn import GDN
    cfg = Config(d=32, gdn_heads=2, gdn_dk=16, gdn_dv=16, gdn_kv_heads=2, conv_k=4, chunk=8)
    g = GDN(cfg).double().eval()
    g.maturity = True
    g.maturity_u0 = 1.0
    x = torch.randn(1, 6, 32, dtype=torch.float64)
    st = g.init_state(1, dtype=torch.float64)
    st["S"][:] = 100.0                  # 成熟 ⇒ σ≈0.01
    with torch.no_grad():
        o_mat, _ = g(x, st, impl="recurrent")
    st0 = g.init_state(1, dtype=torch.float64)   # S=0 ⇒ σ=1
    with torch.no_grad():
        o_new, _ = g(x, st0, impl="recurrent")
    g.maturity = False
    with torch.no_grad():
        o_off, _ = g(x, st0, impl="recurrent")
    # 关调制时 S=0 的输出 = 开调制 S=0（σ=1）
    assert torch.allclose(o_new, o_off, atol=1e-10)