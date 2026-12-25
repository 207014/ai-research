# CPU vs DML 一致性：同权重（checkpoint）同输入 B=1,T=16 随机 token。
# 前向 logits 最大绝对差；再比一步反向（eval 模式、无 teacher，路径确定）的梯度最大相对差。
import sys, json, time, argparse
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import numpy as np
import torch
from verify_large_load_recall import load_model
from life.model.lib import TorchLibrary


def run_once(m, ids, targets, device, backward=False):
    lib = TorchLibrary(card_dim=512, dtype=torch.float32, device=device)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    if backward:
        m.zero_grad(set_to_none=True)
        o = m(ids.to(device), ctx, targets=targets.to(device), window=128)
        o["loss"].backward()
        grads = {k: p.grad.detach().float().cpu().clone() for k, p in m.named_parameters() if p.grad is not None}
        return o["logits"].detach().float().cpu(), float(o["loss"].detach().cpu()), grads
    with torch.no_grad():
        o = m(ids.to(device), ctx, window=128)
    return o["logits"].detach().float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--save-json", default=r"C:\权重研究\tmp_psi\verify_large_parity_raw.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    import torch_directml
    dml = torch_directml.device()
    t0 = time.time()
    mc, cfg, lv, Pk, sd = load_model("cpu")
    md, _, _, _, _ = load_model(dml)
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(300, lv.size, (1, 16), generator=g)
    targets = torch.randint(300, lv.size, (1, 16), generator=g)
    res = {"input_ids": ids.tolist()[0]}
    lc = run_once(mc, ids, targets, "cpu")
    ld = run_once(md, ids, targets, dml)
    diff = (lc - ld).abs()
    res["forward"] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                      "logits_absmax_cpu": float(lc.abs().max()), "argmax_mismatch": int((lc.argmax(-1) != ld.argmax(-1)).sum())}
    print(f"[fwd] max|Δlogits|={diff.max():.6g} mean={diff.mean():.6g} argmax不一致={res['forward']['argmax_mismatch']}/16  ({time.time()-t0:.0f}s)", flush=True)
    if args.backward:
        lcb, loss_c, gc_ = run_once(mc, ids, targets, "cpu", backward=True)
        ldb, loss_d, gd_ = run_once(md, ids, targets, dml, backward=True)
        res["backward"] = {"loss_cpu": loss_c, "loss_dml": loss_d, "loss_abs_diff": abs(loss_c - loss_d), "params": {}}
        worst = []
        for k in gc_:
            if k not in gd_:
                res["backward"]["params"][k] = {"missing_on_dml": True}
                continue
            a, b = gc_[k], gd_[k]
            ad = float((a - b).abs().max())
            den = max(float(a.abs().max()), 1e-12)
            rel = ad / den
            res["backward"]["params"][k] = {"max_abs_diff": ad, "max_rel_diff": rel, "grad_absmax_cpu": den}
            worst.append((rel, k, ad, den))
        worst.sort(reverse=True)
        res["backward"]["worst10"] = [{"param": k, "rel": r, "abs": ad, "cpu_absmax": den} for r, k, ad, den in worst[:10]]
        print(f"[bwd] loss cpu={loss_c:.6f} dml={loss_d:.6f}", flush=True)
        for r, k, ad, den in worst[:10]:
            print(f"  {k:44s} rel={r:.3e} abs={ad:.3e} |g|cpu_max={den:.3e}", flush=True)
        print(f"[bwd] 最大相对差 {worst[0][0]:.3e} @ {worst[0][1]}", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(args.save_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()