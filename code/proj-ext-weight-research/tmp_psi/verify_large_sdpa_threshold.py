# 钉死阈值：q=k（完全对齐、softmax 饱和）与独立随机 q/k 两种，扫 qk 幅值。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()

B, H, T, dh = 1, 1, 16, 512


def case(scale, aligned=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(B, H, T + 1, dh, generator=g)
    q0 = (base[:, :, 1:] if aligned else torch.randn(B, H, T, dh, generator=g)) * scale
    k0 = base * scale
    v0 = torch.randn(B, H, T + 1, dh, generator=g)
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
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(dev))
        (o * gy.to(dev)).sum().backward()
        return q.grad.float().cpu(), k.grad.float().cpu(), o.detach().float().cpu()

    qc, kc, oc = run("cpu")
    qd, kd, od = run(DML)
    a = float((qc - qd).abs().max()); den = max(float(qc.abs().max()), 1e-12)
    return {"dq_rel": a / den, "dq_cpu": den, "dq_dml": float(qd.abs().max()),
            "fwd_abs": float((oc - od).abs().max())}


def main():
    out = {}
    for aligned in [False, True]:
        for s in [1, 5, 10, 15, 20, 25, 30, 40, 60, 100]:
            r = case(float(s), aligned)
            out[f"{'aligned' if aligned else 'random'}_{s}"] = r
            print(f"{'q=k' if aligned else 'rand'} scale={s:4d} dq_rel={r['dq_rel']:.3e} |dq|cpu={r['dq_cpu']:.2e} |dq|dml={r['dq_dml']:.2e} fwd={r['fwd_abs']:.1e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_sdpa_threshold.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()