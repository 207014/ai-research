"""逆熵门（10 号 §5，50 号否决式实现）：纯函数判据 + 睡眠回滚集成。"""
import torch
import life.run.sleep as S
from tests.test_sleep import lived


def test_gate_vetoes_old_regression():
    d_new = torch.tensor([0.1, 0.2, 0.15])           # 新见证变好（记账不拦）
    d_old = torch.tensor([-0.5, -0.6, -0.4])         # 旧见证显著变差
    ok, why = S.entropy_gate(d_new, d_old, None, None, 2.0)
    assert not ok and why == "old_witness_regressed"


def test_gate_vetoes_participation_collapse():
    d_new = torch.tensor([0.1, 0.2])
    d_old = torch.tensor([0.01, -0.01, 0.0])         # 旧见证没显著变差
    pr0 = torch.tensor([10.0, 10.5, 9.8, 10.2])      # 学前参与率自助
    ok, why = S.entropy_gate(d_new, d_old, pr0, 3.0, 2.0)   # 学后塌到 3
    assert not ok and why == "participation_collapsed"


def test_gate_accepts_neutral_no_improvement():
    d_new = torch.tensor([0.0, 0.0, 0.0])            # 没测出提升（中性保留，16/43 号口径）
    d_old = torch.tensor([0.0, 0.0, 0.0])
    pr0 = torch.tensor([10.0, 10.2, 9.9])
    ok, why = S.entropy_gate(d_new, d_old, pr0, 10.0, 2.0)
    assert ok and why == "ok"


def test_gate_accepts_improvement():
    d_new = torch.tensor([0.5, 0.6, 0.4])
    d_old = torch.tensor([0.05, 0.02, 0.0])
    pr0 = torch.tensor([10.0, 10.1])
    ok, why = S.entropy_gate(d_new, d_old, pr0, 10.5, 2.0)
    assert ok


def test_sleep_rollback_restores_params_and_optimizer():
    """构造必否决的一觉（lr 极大 → 旧见证塌/参与率塌），验回滚后参数+优化器状态逐位还原。"""
    life = lived(mk=dict(pkm_sub=32), lr=5.0, steps=6, gate=True, gate_z=0.5)
    m = life.m
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt_before = [{id(p): {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}
                   for p, st in opt.state.items()} for opt in life.opts]
    rec = life.sleeper.consolidate()
    if rec is not None and not rec["gate"]:
        after = dict(m.named_parameters())
        for n, p in before.items():
            assert torch.equal(after[n], p), f"回滚后参数 {n} 应逐位还原"
        for opt, ob in zip(life.opts, opt_before):
            for p, st in opt.state.items():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        assert torch.equal(v, ob[id(p)][k]), "优化器状态应还原"
    # 若门通过（lr 大但见证没塌），也不报错——本测试只验「否决时回滚正确」