# 最小复现候选：大配置 SWA（heads=1, dk=512）的 SDPA 反向。
# 变体：bool mask vs float mask；math 后端 vs 默认；dh=512 vs 128；T=16 vs 8。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def sdpa_case(B, H, T, dh, mask_kind="bool", backend="default", seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, dh, generator=g)
    k = torch.randn(B, H, T + 1, dh, generator=g)   # +1 = sink
    v = torch.randn(B, H, T + 1, dh, generator=g)
    pos = torch.arange(T)
    P = torch.arange(-1, T)
    diff = pos[:, None] - P[None, :]
    m = (diff >= 0) | (P[None, :] < 0)
    if mask_kind == "bool":
        mask = m[None, None]
    else:
        mask = torch.zeros(T, T + 1).masked_fill(~m, float("-inf"))[None, None]

    def run(dev):
        qq = q.detach().clone().to(dev).requires_grad_(True)
        kk = k.detach().clone().to(dev).requires_grad_(True)
        vv = v.detach().clone().to(dev).requires_grad_(True)
        mm = mask.to(dev)
        if backend == "math":
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mm)
        else:
            o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mm)
        gg = torch.randn(o.shape, generator=torch.Generator().manual_seed(seed + 1)).to(dev)
        o.backward(gg)
        return (o.detach().float().cpu(), qq.grad.float().cpu(), kk.grad.float().cpu(), vv.grad.float().cpu())

    oc, qc, kc, vc = run("cpu")
    od, qd, kd, vd = run(DML)
    res = {}
    for name, a, b in [("out", oc, od), ("dq", qc, qd), ("dk", kc, kd), ("dv", vc, vd)]:
        ad = float((a - b).abs().max())
        den = max(float(a.abs().max()), 1e-12)
        res[name] = {"abs": ad, "rel": ad / den}
    return res


def main():
    out = {}
    cases = [
        ("H1_dh512_T16_bool", dict(B=1, H=1, T=16, dh=512, mask_kind="bool")),
        ("H1_dh512_T16_float", dict(B=1, H=1, T=16, dh=512, mask_kind="float")),
        ("H1_dh512_T16_bool_math", dict(B=1, H=1, T=16, dh=512, mask_kind="bool", backend="math")),
        ("H1_dh128_T16_bool", dict(B=1, H=1, T=16, dh=128, mask_kind="bool")),
        ("H1_dh512_T8_bool", dict(B=1, H=1, T=8, dh=512, mask_kind="bool")),
        ("H1_dh512_T4_bool", dict(B=1, H=1, T=4, dh=512, mask_kind="bool")),
        ("H4_dh128_T16_bool", dict(B=1, H=4, T=16, dh=128, mask_kind="bool")),
    ]
    for name, kw in cases:
        r = sdpa_case(**kw)
        out[name] = r
        print(f"{name:28s} out_rel={r['out']['rel']:.3e} dq_rel={r['dq']['rel']:.3e} dk_rel={r['dk']['rel']:.3e} dv_rel={r['dv']['rel']:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_swa_repro.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()