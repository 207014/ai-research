"""新核心（纯delta+MLP，无MemRead）训练吞吐基准——定上限用，旧18号数据不适用。
候选规模（头维128保分辨率，"细靠头维不靠d"）：批量训练tokens/s + 参数量 + 单流B=1对照。
CPU 14线程。测forward+backward+opt整步。"""
import time
import torch

from life.core.config import CoreConfig
from life.core.model import CoreModel

torch.set_num_threads(14)
V = 32284


def bench(d, nl, heads, ffn, B=8, T=256, steps=40):
    cfg = CoreConfig(vocab_size=V, d=d, n_layers=nl, heads=heads, dk=128, dv=128,
                     n_lo=2, beta_max=2.0, chunk=64, use_mlp=True, ffn=ffn)
    m = CoreModel(cfg)
    P = m.param_count()
    up = m.upper_params()
    opt = torch.optim.AdamW(up, lr=1e-3, weight_decay=0.1)
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))
    # warmup
    for _ in range(3):
        lg, _ = m(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    for _ in range(steps):
        lg, _ = m(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(up, 1.0)
        opt.step()
    dt = time.time() - t0
    toks = B * T * steps / dt
    print(f"d{d}/{nl}L/{heads}h/ffn{ffn} B{B}T{T}: {P/1e6:.1f}M params, {toks:.0f} tok/s, {dt/steps*1000:.0f} ms/step", flush=True)
    return P, toks


print("=== 批量训练（预训练用，微批量≤1024token防native崩，梯度累积凑有效批量）===")
bench(256, 6, 2, 512, B=8)
bench(512, 8, 4, 1024, B=4)
bench(768, 8, 6, 1536, B=2)
print("=== 单流B=1（生命在线用，T256）===")
bench(256, 6, 2, 512, B=1)
bench(512, 8, 4, 1024, B=1)
print("DONE")