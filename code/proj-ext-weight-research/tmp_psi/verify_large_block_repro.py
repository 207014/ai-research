# 用 checkpoint 真权重整块对照：block3(SWA) / block5(GDN+PKM) / block7(SWA)。
# 同一输入 x（真 emb 过的或随机），loss=(out*out).mean()，比参数梯度。
import sys, json
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import torch
from verify_large_load_recall import load_model

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def block_case(m, li, x, device):
    blk = m.blocks[li]
    m.zero_grad(set_to_none=True)
    xx = x.detach().clone().to(device)
    pos = torch.arange(x.shape[1], device=device)[None]
    if blk.kind == "G":
        y, _ = blk.mix(blk.n1(xx), None)
    else:
        y, _ = blk.mix(blk.n1(xx), pos, 128, None)
    out = xx + y
    loss = (out * out).mean()
    loss.backward()
    grads = {k: p.grad.detach().float().cpu().clone() for k, p in blk.named_parameters() if p.grad is not None}
    return float(loss.detach().cpu()), out.detach().float().cpu(), grads


def main():
    mc, cfg, lv, Pk, sd = load_model("cpu", verbose=False)
    md, _, _, _, _ = load_model(DML, verbose=False)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(1, 16, cfg.d, generator=g)
    out = {}
    for li in [3, 7, 5, 2]:
        lc, oc, gc_ = block_case(mc, li, x, "cpu")
        ld, od, gd_ = block_case(md, li, x, DML)
        fd = float((oc - od).abs().max())
        rows = []
        for k in gc_:
            a, b = gc_[k], gd_.get(k)
            if b is None:
                continue
            den = float(a.abs().max())
            ad = float((a - b).abs().max())
            rows.append((ad / max(den, 1e-12), k, ad, den, float(b.abs().max())))
        rows.sort(reverse=True)
        out[str(li)] = {"kind": mc.blocks[li].kind, "fwd_abs": fd, "loss_cpu": lc, "loss_dml": ld,
                        "worst": [{"p": k, "rel": r, "abs": ad, "cpu": den, "dml": dm} for r, k, ad, den, dm in rows[:6]]}
        print(f"block{li}({mc.blocks[li].kind}) fwd={fd:.3e} loss差={abs(lc-ld):.3e}", flush=True)
        for r, k, ad, den, dm in rows[:6]:
            print(f"   {k:24s} rel={r:.3e} |g|cpu={den:.3e} |g|dml={dm:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_block_repro.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()