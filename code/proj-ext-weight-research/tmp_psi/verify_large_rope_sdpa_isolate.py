# 隔离：rope→transpose→SDPA 组合的反向。对照组逐个去掉 rope / 转置 / 乘法归约方式。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
import torch.nn.functional as F
from life.model.attn import rope

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()

B, H, T, dh = 1, 1, 16, 512


def build(dev, use_rope, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, dh, generator=g).to(dev).requires_grad_(True)
    pos = torch.arange(T)[None].expand(B, T).to(dev)
    k = torch.randn(B, H, T + 1, dh, generator=g).to(dev)
    v = torch.randn(B, H, T + 1, dh, generator=g).to(dev)
    gy = torch.randn(B, H, T, dh, generator=torch.Generator().manual_seed(seed + 1)).to(dev)
    P = torch.arange(-1, T)
    diff = torch.arange(T)[:, None] - P[None, :]
    mask = ((diff >= 0) | (P[None, :] < 0))[None, None].to(dev)
    q = rope(x, pos) if use_rope else x
    z = q.transpose(1, 2)
    o = F.scaled_dot_product_attention(z, k, v, attn_mask=mask)
    loss = (o * gy).sum()
    loss.backward()
    return x.grad.float().cpu(), o.detach().float().cpu()


def cmp(name, use_rope, seed=0):
    gc_, oc = build("cpu", use_rope, seed)
    gd_, od = build(DML, use_rope, seed)
    ad = float((gc_ - gd_).abs().max()); den = max(float(gc_.abs().max()), 1e-12)
    r = {"grad_rel": ad / den, "grad_abs": ad, "cpu_absmax": den, "dml_absmax": float(gd_.abs().max()),
         "fwd_abs": float((oc - od).abs().max())}
    print(f"{name:26s} grad_rel={r['grad_rel']:.3e} fwd={r['fwd_abs']:.2e} |g|cpu={den:.3e} |g|dml={r['dml_absmax']:.3e}", flush=True)
    return r


def main():
    out = {}
    out["norope"] = cmp("no_rope (x direct)", False)
    out["rope_s0"] = cmp("rope seed0", True, 0)
    out["rope_s1"] = cmp("rope seed1", True, 1)
    out["rope_s2"] = cmp("rope seed2", True, 2)
    out["norope_s1"] = cmp("no_rope seed1", False, 1)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_rope_sdpa_isolate.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()