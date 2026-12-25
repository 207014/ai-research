# Psi-lang: extract MACRO-STATISTICAL structure of Qwen2.5-0.5B + find compact writing method.
# Trained weights have low-dimensional statistical structure (low effective rank).
# If a huge matrix has low effective rank, the macro rule = few factors -> write factors, not every weight.
# Quantifies how compactly the model's statistical structure can be written.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\macro_stats"; os.makedirs(OUT, exist_ok=True)


def svd_stats(W):
    W = W.float().numpy()
    s = np.linalg.svd(W, compute_uv=False)
    energy = s ** 2
    total = energy.sum() + 1e-12
    cum = np.cumsum(energy) / total
    def k_for(frac):
        return int(np.searchsorted(cum, frac) + 1)
    # effective rank (participation ratio)
    er = float((s.sum() ** 2) / (energy.sum() + 1e-12))
    return dict(shape=list(W.shape), full_params=int(W.size),
                k90=k_for(0.90), k95=k_for(0.95), k99=k_for(0.99),
                effective_rank=round(er, 1),
                top1_energy=round(float(energy[0] / total), 3))


def main():
    print("loading model...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    nL = model.config.num_hidden_layers
    print(f"analyzing {nL} layers weight matrices (SVD spectrum)...", flush=True)

    comp_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    results = {c: [] for c in comp_names}
    for li in range(nL):
        layer = model.model.layers[li]
        for c in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            W = getattr(layer.self_attn, c).weight.detach()
            results[c].append(svd_stats(W))
        for c in ["gate_proj", "up_proj", "down_proj"]:
            W = getattr(layer.mlp, c).weight.detach()
            results[c].append(svd_stats(W))
        if (li + 1) % 8 == 0:
            print(f"  layer {li+1}/{nL}", flush=True)

    print("\n=== MACRO-STATISTICAL STRUCTURE (avg across layers) ===")
    print(f"{'component':12s} {'shape':14s} {'full':>9s} {'k90':>5s} {'k95':>5s} {'k99':>5s} {'eff_rank':>9s} {'compress90':>10s}")
    summary = {}
    for c in comp_names:
        rows = results[c]
        avg_k90 = np.mean([r["k90"] for r in rows])
        avg_k95 = np.mean([r["k95"] for r in rows])
        avg_k99 = np.mean([r["k99"] for r in rows])
        avg_er = np.mean([r["effective_rank"] for r in rows])
        shape = rows[0]["shape"]; full = rows[0]["full_params"]
        # compact writing: k factors need k*(in+out) params vs full in*out
        compact90 = avg_k90 * (shape[0] + shape[1])
        ratio = full / max(compact90, 1)
        print(f"{c:12s} {str(shape):14s} {full:9d} {avg_k90:5.0f} {avg_k95:5.0f} {avg_k99:5.0f} {avg_er:9.1f} {ratio:9.1f}x")
        summary[c] = dict(shape=shape, full=full, k90=float(avg_k90), k95=float(avg_k95),
                          k99=float(avg_k99), eff_rank=float(avg_er), compress90=float(ratio))

    # concrete compact-writing demo: reconstruct down_proj layer 12 from top-k factors
    print("\n=== COMPACT WRITING DEMO: MLP down_proj layer12 from top-k SVD factors ===")
    W = model.model.layers[12].mlp.down_proj.weight.detach().float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    recon_err = {}
    for k in [10, 50, 100, 200, 400]:
        Wk = (U[:, :k] * S[:k]) @ Vh[:k]
        rel = float((W - Wk).norm() / W.norm())
        params_k = k * (W.shape[0] + W.shape[1])
        recon_err[k] = dict(rel_error=round(rel, 4), params=params_k, compress=round(W.numel() / params_k, 1))
        print(f"  k={k:3d}: rel_error={rel:.4f}  params={params_k:7d}  ({W.numel()/params_k:.1f}x compact)")

    json.dump(dict(summary=summary, recon_demo=recon_err), open(f"{OUT}/macro_stats.json", "w"), indent=1)
    print(f"\n=== saved -> {OUT}/macro_stats.json ===")
    print("MACRO-STATISTICAL STRUCTURE EXTRACTED")


if __name__ == "__main__":
    main()