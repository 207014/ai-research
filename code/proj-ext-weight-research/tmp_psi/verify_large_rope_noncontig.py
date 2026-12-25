# 复现候选2：rope 的上游梯度非 contiguous（真实 SWA 里 q.transpose(1,2) 进 SDPA，反向回来的 dy 是转置视图）。
import sys, json
sys.path.insert(0, r"D:\研究\life")
import torch
from life.model.attn import rope

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def case(mode, B=1, T=16, H=1, dh=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, dh, generator=g)
    pos = torch.arange(T)[None].expand(B, T)
    gy = torch.randn(B, H, T, dh, generator=torch.Generator().manual_seed(seed + 1))  # SDPA 形状

    def run(dev):
        xx = x.detach().clone().to(dev).requires_grad_(True)
        y = rope(xx, pos.to(dev))
        if mode == "contig":
            loss = (y * gy.transpose(1, 2).contiguous().to(dev)).sum()
        elif mode == "noncontig":
            z = y.transpose(1, 2)                       # 与 SWA 相同
            loss = (z * gy.to(dev)).sum()               # dy 回 rope 时是转置视图
        elif mode == "sdpa":
            import torch.nn.functional as F
            z = y.transpose(1, 2)
            k = torch.randn(B, H, T + 1, dh, generator=g).to(dev)
            v = torch.randn(B, H, T + 1, dh, generator=g).to(dev)
            P = torch.arange(-1, T)
            diff = torch.arange(T)[:, None] - P[None, :]
            mask = ((diff >= 0) | (P[None, :] < 0))[None, None].to(dev)
            o = F.scaled_dot_product_attention(z, k, v, attn_mask=mask)
            loss = (o * gy[:, :, :, :].to(dev)[:, :, :T]).sum()
        loss.backward()
        return xx.grad.float().cpu()

    gc_ = run("cpu")
    gd_ = run(DML)
    ad = float((gc_ - gd_).abs().max())
    den = max(float(gc_.abs().max()), 1e-12)
    return {"grad_rel": ad / den, "grad_abs": ad, "cpu_absmax": den, "dml_absmax": float(gd_.abs().max())}


def main():
    out = {}
    for mode in ["contig", "noncontig", "sdpa"]:
        r = case(mode)
        out[mode] = r
        print(f"{mode:10s} grad_rel={r['grad_rel']:.3e} |g|cpu={r['cpu_absmax']:.3e} |g|dml={r['dml_absmax']:.3e}", flush=True)
    # 形状扫描：noncontig 模式在不同 dh/T
    for dh in [64, 128, 256, 512]:
        for T in [4, 8, 16]:
            r = case("noncontig", T=T, dh=dh)
            out[f"noncontig_dh{dh}_T{T}"] = r
            print(f"noncontig dh={dh:3d} T={T:2d} grad_rel={r['grad_rel']:.3e} |g|dml={r['dml_absmax']:.3e}", flush=True)
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_rope_noncontig.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()