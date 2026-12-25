# 诊断大配置 CPU/DML 反向差：逐块截断 loss，定位哪一层的反向开始分叉。
# loss_L = 第 L 块输出(残差流)的平方和均值 → 只反传 blocks[L..0]。
import sys, json, time
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import torch
from verify_large_load_recall import load_model
from life.model.lib import TorchLibrary

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


class StopAt(Exception):
    def __init__(self, x):
        self.x = x


def run(m, ids, device, stop_layer):
    """stop_layer: int → 在该块 forward 后抛 StopAt 拿残差流；7 之后用 fnorm 前 x（即最后块输出）。"""
    handles = []
    if stop_layer is not None:
        def hook(mod, inp, out):
            raise StopAt(out[0])
        handles.append(m.blocks[stop_layer].register_forward_hook(hook))
    lib = TorchLibrary(card_dim=512, dtype=torch.float32, device=device)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    m.zero_grad(set_to_none=True)
    captured = None
    try:
        o = m(ids.to(device), ctx, window=128)
        x = o["h"]
    except StopAt as s:
        x = s.x
    finally:
        for h in handles:
            h.remove()
    loss = (x * x).mean()
    loss.backward()
    grads = {k: p.grad.detach().float().cpu().clone() for k, p in m.named_parameters() if p.grad is not None}
    return float(loss.detach().cpu()), x.detach().float().cpu(), grads


def main():
    mc, cfg, lv, Pk, sd = load_model("cpu", verbose=False)
    md, _, _, _, _ = load_model(DML, verbose=False)
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(300, lv.size, (1, 16), generator=g)
    out = {}
    for L in [7, 6, 5, 4, 3, 2, 1, 0]:
        t0 = time.time()
        lc, xc, gc_ = run(mc, ids, "cpu", L)
        ld, xd, gd_ = run(md, ids, DML, L)
        fd = float((xc - xd).abs().max())
        rows = []
        for k in gc_:
            a, b = gc_[k], gd_.get(k)
            if b is None:
                continue
            den = float(a.abs().max())
            if den < 1e-10:
                continue
            ad = float((a - b).abs().max())
            rows.append((ad / den, k, ad, den))
        rows.sort(reverse=True)
        out[str(L)] = {"loss_cpu": lc, "loss_dml": ld, "fwd_h_max_abs_diff": fd,
                       "worst5": [{"param": k, "rel": r, "abs": ad, "cpu_absmax": den} for r, k, ad, den in rows[:5]]}
        print(f"stop@block{L}: fwd_h差={fd:.3e} loss差={abs(lc-ld):.3e} 最大梯度rel={rows[0][0]:.3e}@{rows[0][1]} ({time.time()-t0:.0f}s)", flush=True)
        for r, k, ad, den in rows[:3]:
            print(f"    {k:40s} rel={r:.3e} |g|cpu={den:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_bwd_diag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()