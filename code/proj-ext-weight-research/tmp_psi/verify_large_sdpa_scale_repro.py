# 假设：DML SDPA 反向在输入幅值大（真权重 F=50*sqrt(512)≈1131 缩放）时 dq/dk 归零、dv 错。
# 用随机 leaf q/k/v 扫幅值；再试 math 后端。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()

B, H, T, dh = 1, 1, 16, 512


def case(scale_qk=1.0, scale_v=1.0, backend="default", seed=0, sink=True):
    g = torch.Generator().manual_seed(seed)
    q0 = torch.randn(B, H, T, dh, generator=g) * scale_qk
    k0 = torch.randn(B, H, T + 1, dh, generator=g) * scale_qk
    v0 = torch.randn(B, H, T + 1, dh, generator=g) * scale_v
    gy = torch.randn(B, H, T, dh, generator=torch.Generator().manual_seed(seed + 1))
    P = torch.arange(-1, T)
    diff = torch.arange(T)[:, None] - P[None, :]
    m = (diff >= 0) & (diff < 128)
    m[:, 0] = True
    mask = m[None, None]

    def run(dev):
        q = q0.detach().clone().to(dev).requires_grad_(True)
        k = k0.detach().clone().to(dev).requires_grad_(True)
        v = v0.detach().clone().to(dev).requires_grad_(True)
        if backend == "math":
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(dev))
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(dev))
        (o * gy.to(dev)).sum().backward()
        return q.grad.float().cpu(), k.grad.float().cpu(), v.grad.float().cpu(), o.detach().float().cpu()

    qc, kc, vc, oc = run("cpu")
    qd, kd, vd, od = run(DML)
    res = {"fwd_abs": float((oc - od).abs().max())}
    for name, a, b in [("dq", qc, qd), ("dk", kc, kd), ("dv", vc, vd)]:
        ad = float((a - b).abs().max()); den = max(float(a.abs().max()), 1e-12)
        res[name] = {"rel": ad / den, "cpu": den, "dml": float(b.abs().max())}
    return res


def main():
    out = {}
    for s in [1.0, 10.0, 100.0, 1131.0, 10000.0]:
        r = case(scale_qk=s)
        out[f"qk_scale_{s}"] = r
        print(f"qk*{s:8.1f} fwd={r['fwd_abs']:.2e} dq_rel={r['dq']['rel']:.3e}(|g|dml={r['dq']['dml']:.2e}) dk_rel={r['dk']['rel']:.3e} dv_rel={r['dv']['rel']:.3e}", flush=True)
    r = case(scale_qk=1131.0, backend="math")
    out["qk1131_math"] = r
    print(f"qk*1131 math后端 fwd={r['fwd_abs']:.2e} dq_rel={r['dq']['rel']:.3e} dk_rel={r['dk']['rel']:.3e} dv_rel={r['dv']['rel']:.3e}", flush=True)
    r = case(scale_qk=1.0, scale_v=1000.0)
    out["v_scale_1000"] = r
    print(f"v*1000  fwd={r['fwd_abs']:.2e} dq_rel={r['dq']['rel']:.3e} dk_rel={r['dk']['rel']:.3e} dv_rel={r['dv']['rel']:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_sdpa_scale_repro.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()