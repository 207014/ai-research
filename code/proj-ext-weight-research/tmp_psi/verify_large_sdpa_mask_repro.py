# 根因候选3：SDPA bool mask 里含“全屏蔽 key”（sink 列之外的因果掩码在 T>1 时第 0 行只看 sink，
# 但我们前面的 repro 里 sink 对所有行可见——没有全屏蔽行）。真实 SWA：mask 对每个 query 行都至少有 sink=1。
# 差异点：前面 sdpa_case 的 k/v 是 leaf；真实 SWA 里 q/k/v 都来自 rope/Linear（非 leaf），
# 且 sdpa 的 gy 又流回三条路。这里系统扫：mask 全屏蔽行、非 leaf q/k/v、dq 经 rope。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def case(B=1, H=1, T=16, dh=512, sink=True, nonleaf=False, seed=0, backend="default"):
    g = torch.Generator().manual_seed(seed)
    q0 = torch.randn(B, H, T, dh, generator=g)
    k0 = torch.randn(B, H, T + (1 if sink else 0), dh, generator=g)
    v0 = torch.randn(B, H, T + (1 if sink else 0), dh, generator=g)
    gy = torch.randn(B, H, T, dh, generator=torch.Generator().manual_seed(seed + 1))
    P = torch.arange(-1, T) if sink else torch.arange(T)
    diff = torch.arange(T)[:, None] - P[None, :]
    m = (diff >= 0) & (diff < 128)
    if sink:
        m[:, 0] = True
    mask = m[None, None]

    def run(dev):
        qq = q0.detach().clone().to(dev)
        kk = k0.detach().clone().to(dev)
        vv = v0.detach().clone().to(dev)
        if nonleaf:
            w = torch.eye(dh).to(dev).requires_grad_(True)
            q, k, v = qq @ w, kk @ w, vv @ w
        else:
            q = qq.requires_grad_(True)
            k = kk.requires_grad_(True)
            v = vv.requires_grad_(True)
        mm = mask.to(dev)
        if backend == "math":
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mm)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mm)
        (o * gy.to(dev)).sum().backward()
        if nonleaf:
            # 手动拿 dq/dk/dv：用 autograd.grad 更直接
            return None
        return q.grad.float().cpu(), k.grad.float().cpu(), v.grad.float().cpu(), o.detach().float().cpu()

    if nonleaf:
        def run2(dev):
            w = torch.eye(dh).to(dev).requires_grad_(True)
            q = q0.to(dev) @ w
            k = k0.to(dev) @ w
            v = v0.to(dev) @ w
            mm = mask.to(dev)
            if backend == "math":
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mm)
            else:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mm)
            (o * gy.to(dev)).sum().backward()
            return w.grad.float().cpu(), o.detach().float().cpu()
        wc, oc = run2("cpu")
        wd, od = run2(DML)
        ad = float((wc - wd).abs().max()); den = max(float(wc.abs().max()), 1e-12)
        return {"grad_rel": ad / den, "cpu_absmax": den, "dml_absmax": float(wd.abs().max()),
                "fwd_abs": float((oc - od).abs().max())}
    qc, kc, vc, oc = run("cpu")
    qd, kd, vd, od = run(DML)
    res = {"fwd_abs": float((oc - od).abs().max())}
    for name, a, b in [("dq", qc, qd), ("dk", kc, kd), ("dv", vc, vd)]:
        ad = float((a - b).abs().max()); den = max(float(a.abs().max()), 1e-12)
        res[name + "_rel"] = ad / den
        res[name + "_cpu"] = den
        res[name + "_dml"] = float(b.abs().max())
    return res


def main():
    out = {}
    cases = [
        ("sink_leaf", dict(sink=True, nonleaf=False)),
        ("nosink_leaf", dict(sink=False, nonleaf=False)),
        ("sink_nonleaf", dict(sink=True, nonleaf=True)),
        ("nosink_nonleaf", dict(sink=False, nonleaf=True)),
        ("sink_nonleaf_math", dict(sink=True, nonleaf=True, backend="math")),
        ("sink_leaf_dh128", dict(sink=True, nonleaf=False, dh=128)),
        ("sink_nonleaf_dh128", dict(sink=True, nonleaf=True, dh=128)),
        ("sink_nonleaf_T8", dict(sink=True, nonleaf=True, T=8)),
        ("sink_nonleaf_T4", dict(sink=True, nonleaf=True, T=4)),
        ("sink_nonleaf_T2", dict(sink=True, nonleaf=True, T=2)),
    ]
    for name, kw in cases:
        r = case(**kw)
        out[name] = r
        if "grad_rel" in r:
            print(f"{name:24s} grad_rel={r['grad_rel']:.3e} fwd={r['fwd_abs']:.2e} |g|cpu={r['cpu_absmax']:.3e} |g|dml={r['dml_absmax']:.3e}", flush=True)
        else:
            print(f"{name:24s} dq={r['dq_rel']:.3e} dk={r['dk_rel']:.3e} dv={r['dv_rel']:.3e} fwd={r['fwd_abs']:.2e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_sdpa_mask_repro.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()