import torch
from life.model.config import Config
from life.model.gdn import GDN, gdn_chunk, gdn_recurrent


def _rand(B=2, H=3, T=100, dk=16, dv=16, dtype=torch.float64):
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(B, H, T, dk, dtype=dtype), dim=-1) * dk ** -0.5
    k = torch.nn.functional.normalize(torch.randn(B, H, T, dk, dtype=dtype), dim=-1)
    v = torch.randn(B, H, T, dv, dtype=dtype)
    g = -torch.rand(B, H, T, dtype=dtype) * 0.5
    beta = torch.rand(B, H, T, dtype=dtype)
    S = torch.randn(B, H, dk, dv, dtype=dtype) * 0.1
    return q, k, v, g, beta, S


def test_chunk_equals_recurrent():
    q, k, v, g, beta, S = _rand()
    for C in (8, 16, 64):
        o1, S1 = gdn_recurrent(q, k, v, g, beta, S)
        o2, S2 = gdn_chunk(q, k, v, g, beta, S, C=C)
        assert (o1 - o2).abs().max() < 1e-9 and (S1 - S2).abs().max() < 1e-9


def test_layer_stepwise_equals_parallel():
    cfg = Config(d=32, heads=2, dk=16, dv=16, chunk=16)
    torch.manual_seed(1)
    layer = GDN(cfg).double()
    x = torch.randn(2, 37, 32, dtype=torch.float64)
    y, st = layer(x, impl="chunk")
    st2, ys = None, []
    for a, b in ((0, 1), (1, 9), (9, 10), (10, 37)):      # 任意切分，状态逐段接力
        yy, st2 = layer(x[:, a:b], st2)
        ys.append(yy)
    y2 = torch.cat(ys, 1)
    assert (y - y2).abs().max() < 1e-9
    assert (st["S"] - st2["S"]).abs().max() < 1e-9 and (st["conv"] - st2["conv"]).abs().max() < 1e-9
