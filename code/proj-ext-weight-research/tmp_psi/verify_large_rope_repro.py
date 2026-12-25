# 最小复现：life.model.attn.rope 的反向在 DML 上把梯度置零（候选根因）。
# rope: x[B,T,H,dh] → cat([x1*cos - x2*sin, x1*sin + x2*cos], -1)
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
from life.model.attn import rope

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def case(B, T, H, dh, seed=0, pos0=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, dh, generator=g)
    pos = (torch.arange(T) + pos0)[None].expand(B, T)
    gy = torch.randn(B, T, H, dh, generator=torch.Generator().manual_seed(seed + 1))

    def run(dev):
        xx = x.detach().clone().to(dev).requires_grad_(True)
        y = rope(xx, pos.to(dev))
        y.backward(gy.to(dev))
        return y.detach().float().cpu(), xx.grad.float().cpu()

    yc, gc_ = run("cpu")
    yd, gd_ = run(DML)
    fd = float((yc - yd).abs().max())
    ad = float((gc_ - gd_).abs().max())
    den = max(float(gc_.abs().max()), 1e-12)
    return {"fwd_abs": fd, "grad_abs": ad, "grad_rel": ad / den,
            "grad_cpu_absmax": den, "grad_dml_absmax": float(gd_.abs().max())}


def main():
    out = {}
    for name, kw in [
        ("B1_T16_H1_dh512", dict(B=1, T=16, H=1, dh=512)),
        ("B1_T16_H1_dh128", dict(B=1, T=16, H=1, dh=128)),
        ("B1_T16_H4_dh128", dict(B=1, T=16, H=4, dh=128)),
        ("B1_T8_H1_dh512", dict(B=1, T=8, H=1, dh=512)),
        ("B1_T16_H1_dh64", dict(B=1, T=16, H=1, dh=64)),
        ("B2_T16_H1_dh512", dict(B=2, T=16, H=1, dh=512)),
        ("B1_T16_H1_dh512_pos1000", dict(B=1, T=16, H=1, dh=512, pos0=1000)),
    ]:
        r = case(**kw)
        out[name] = r
        print(f"{name:28s} fwd={r['fwd_abs']:.3e} grad_rel={r['grad_rel']:.3e} |g|cpu={r['grad_cpu_absmax']:.3e} |g|dml={r['grad_dml_absmax']:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_rope_repro.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()