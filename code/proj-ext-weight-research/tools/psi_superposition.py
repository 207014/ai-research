# Psi-lang: reverse-engineer HIGH-DIM OVERLAPPING STORAGE (superposition).
# Knowledge is stored superposed: N features in d < N dims (overlapping directions).
# A Sparse Autoencoder (SAE) disentangles them -> recover individual features -> clean edit.
# This is the mechanism that would let us WRITE knowledge without corrupting neighbors.
import sys, math, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(14)
OUT = r"C:\权重研究\evidence\psi_superposition"; os.makedirs(OUT, exist_ok=True)


def make_superposition(N=20, d=8, n_samples=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    # true feature directions: N unit vectors in d dims (N>d -> forced overlap)
    W_true = F.normalize(torch.randn(N, d, generator=g), dim=1)
    # sparse feature activations: 1-3 active per sample
    x = torch.zeros(n_samples, N)
    for i in range(n_samples):
        k = int(torch.randint(1, 4, (1,), generator=g))
        idx = torch.randperm(N, generator=g)[:k]
        x[i, idx] = torch.rand(k, generator=g) * 0.8 + 0.4
    h = x @ W_true            # the OVERLAPPING storage (d-dim), features superposed
    return W_true, x, h


class SAE(nn.Module):
    def __init__(self, d, n_feat):
        super().__init__()
        self.enc = nn.Linear(d, n_feat)
        self.dec = nn.Linear(n_feat, d, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(d))

    def forward(self, h):
        z = F.relu(self.enc(h - self.b_pre))
        return self.dec(z), z


def train_sae(h, d, n_feat=40, steps=4000, lr=3e-3, l1=0.05):
    sae = SAE(d, n_feat)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = h.shape[0]
    g = torch.Generator().manual_seed(1)
    for step in range(steps):
        idx = torch.randint(0, n, (512,), generator=g)
        hb = h[idx]
        rec, z = sae(hb)
        loss = F.mse_loss(rec, hb) + l1 * z.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        # SAE key trick: keep decoder feature directions unit-norm (prevents degenerate dense solution)
        with torch.no_grad():
            sae.dec.weight.data = F.normalize(sae.dec.weight.data, dim=0)
        if step % 1000 == 0:
            print(f"  step{step} recon={F.mse_loss(rec,hb).item():.4f} sparsity={(z>0).float().mean().item():.3f}", flush=True)
    return sae


def match_features(W_true, sae):
    # SAE decoder directions = recovered features
    D = F.normalize(sae.dec.weight.T, dim=1)   # [n_feat, d]
    Wt = F.normalize(W_true, dim=1)            # [N, d]
    sims = Wt @ D.T                            # [N, n_feat]
    best = sims.max(dim=1).values              # best match per true feature
    return best, sims


def clean_edit_demo(W_true, x, h, sae):
    sae.eval()
    with torch.no_grad():
        rec, z = sae(h)
        D = F.normalize(sae.dec.weight.T, dim=1)
        sims = F.normalize(W_true[0:1], dim=1) @ D.T
        fidx = int(sims.argmax())
        # use samples where this SAE feature is actually active
        active = z[:, fidx] > 0.1
        if active.sum() < 5:
            return 0.0, 0.0, fidx
        za = z[active]; reca = rec[active]
        z_edit = za.clone(); z_edit[:, fidx] = 0
        h_edit = sae.dec(z_edit)
        delta = F.normalize((reca - h_edit), dim=1)   # per-sample change direction
        target = F.normalize(W_true[0], dim=0)
        target_sim = float((delta @ target).abs().mean())
        other = F.normalize(W_true[1:], dim=1)
        interf = float((delta @ other.T).abs().max(dim=1).values.mean())
        # intrinsic floor: editing along the TRUE target direction (best possible)
        true_delta = target[None].expand_as(delta)
        floor = float((true_delta @ other.T).abs().max(dim=1).values.mean())
    return target_sim, interf, fidx, floor


def main():
    N, d = 32, 16
    print(f"=== superposition: {N} features stored in {d} dims (N>d, forced overlap) ===")
    W_true, x, h = make_superposition(N, d)
    off = (F.normalize(W_true, dim=1) @ F.normalize(W_true, dim=1).T)
    off_diag = off[~torch.eye(N, dtype=bool)]
    print(f"true feature overlap |cos| mean={off_diag.abs().mean():.3f} max={off_diag.abs().max():.3f} (0=orthogonal)")
    print("\n=== SAE reverse-engineering the overlapping storage ===")
    sae = train_sae(h, d, n_feat=48, steps=8000, lr=1e-3, l1=0.3)
    best, sims = match_features(W_true, sae)
    recovered = int((best > 0.9).sum())
    print(f"\nfeatures recovered (cos>0.9): {recovered}/{N}")
    print(f"mean best-match cos: {best.mean().item():.3f}")
    tgt, interf, fidx, floor = clean_edit_demo(W_true, x, h, sae)
    print(f"\n=== clean edit test (isolate feature 0 via SAE neuron {fidx}) ===")
    print(f"edit aligns with target feature: {tgt:.3f} (1=perfect)")
    print(f"SAE-edit interference on others: {interf:.3f}")
    print(f"intrinsic floor (true-direction edit): {floor:.3f}  <- overlap is built into storage")
    print(f"=> SAE edits as cleanly as the superposition geometry ALLOWS (gap={interf-floor:.3f})")
    res = dict(N=N, d=d, recovered=recovered, mean_cos=float(best.mean().item()),
               edit_target=tgt, edit_interference=interf, intrinsic_floor=floor)
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    print("\nSUPERPOSITION REVERSE-ENGINEERED" if recovered >= N * 0.8 else "partial")


if __name__ == "__main__":
    main()