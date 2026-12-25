# 精确隔离 SWA 内部：真权重块3，retain_grad 抓 q/k/v（rope 前后）与 SDPA 输出的梯度。
import sys, json
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import torch
import torch.nn.functional as F
from life.model.attn import rope
from verify_large_load_recall import load_model

torch.set_num_threads(4)
import torch_directml
DML = torch_directml.device()


def swa_manual(sw, n1w, x, device):
    """复刻 SWA.forward（attn.py:35-55），抓中间梯度。"""
    B, T, _ = x.shape
    H, dh = sw.H, sw.dh
    xx = x.detach().clone().to(device)
    xn = F.rms_norm(xx, (xx.shape[-1],), n1w.to(device))
    pos = torch.arange(T, device=device)[None].expand(B, T)
    q_lin = sw.wq(xn); k_lin = sw.wk(xn); v_lin = sw.wv(xn)
    q = rope(q_lin.view(B, T, H, dh), pos)
    k = rope(k_lin.view(B, T, H, dh), pos)
    v = v_lin.view(B, T, H, dh)
    K, V, P = k, v, pos
    diff = pos[:, :, None] - P[:, None, :]
    mask = (diff >= 0) & (diff < 128)
    ns = sw.cfg.n_sink
    sk = sw.sink_k.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
    sv = sw.sink_v.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
    K2, V2 = torch.cat([sk, K], 1), torch.cat([sv, V], 1)
    mask2 = torch.cat([torch.ones(B, T, ns, dtype=torch.bool, device=device), mask], 2)
    qT, kT, vT = q.transpose(1, 2), K2.transpose(1, 2), V2.transpose(1, 2)
    for t in (q_lin, k_lin, v_lin, q, k, v, qT, kT, vT):
        t.retain_grad()
    o = F.scaled_dot_product_attention(qT, kT, vT, attn_mask=mask2[:, None])
    o.retain_grad()
    out = sw.wo(o.transpose(1, 2).reshape(B, T, H * dh))
    res = xx + out
    loss = (res * res).mean()
    loss.backward()
    grads = {}
    for name, t in [("q_lin", q_lin), ("k_lin", k_lin), ("v_lin", v_lin), ("q_rope", q), ("k_rope", k),
                    ("qT", qT), ("kT", kT), ("vT", vT), ("sdpa_o", o)]:
        grads[name] = None if t.grad is None else t.grad.detach().float().cpu()
    params = {k_: p.grad.detach().float().cpu() for k_, p in sw.named_parameters() if p.grad is not None}
    return grads, params, res.detach().float().cpu()


def main():
    mc, cfg, lv, Pk, sd = load_model("cpu", verbose=False)
    md, _, _, _, _ = load_model(DML, verbose=False)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(1, 16, cfg.d, generator=g)
    out = {}
    for li in [3, 7]:
        gc_, pc, rc = swa_manual(mc.blocks[li].mix, mc.blocks[li].n1.weight.data, x, "cpu")
        gd_, pd, rd = swa_manual(md.blocks[li].mix, md.blocks[li].n1.weight.data, x, DML)
        print(f"--- block{li} fwd_abs={float((rc-rd).abs().max()):.3e}", flush=True)
        rec = {}
        for name in gc_:
            a, b = gc_[name], gd_[name]
            if a is None or b is None:
                print(f"  {name:8s} grad None: cpu={a is None} dml={b is None}", flush=True)
                continue
            ad = float((a - b).abs().max()); den = max(float(a.abs().max()), 1e-12)
            rec[name] = {"rel": ad / den, "cpu_absmax": den, "dml_absmax": float(b.abs().max())}
            print(f"  {name:8s} rel={ad/den:.3e} |g|cpu={den:.3e} |g|dml={float(b.abs().max()):.3e}", flush=True)
        out[str(li)] = rec
    json.dump(out, open(r"C:\权重研究\tmp_psi\verify_large_swa_grad_isolate.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()