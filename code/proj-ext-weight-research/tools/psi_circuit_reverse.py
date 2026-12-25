# Psi-lang: reverse superposition via MULTI-COMPONENT INTERACTION (owner's insight).
# A single component stores features hopelessly superposed. But the SAME features seen through
# TWO interacting components (two different mixings) give complementary constraints ->
# joint analysis disentangles what single-component analysis cannot.
# "从单个里很难解，从好几个共同作用的交互里能解出来" — quantified.
import sys, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(14)
OUT = r"C:\权重研究\evidence\psi_circuit"; os.makedirs(OUT, exist_ok=True)


def make_data(N=40, d=16, n=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    W1 = F.normalize(torch.randn(N, d, generator=g), dim=1)   # component 1 mixing
    W2 = F.normalize(torch.randn(N, d, generator=g), dim=1)   # component 2 mixing (different)
    x = torch.zeros(n, N)
    for i in range(n):
        k = int(torch.randint(1, 4, (1,), generator=g))
        idx = torch.randperm(N, generator=g)[:k]
        x[i, idx] = torch.rand(k, generator=g) * 0.8 + 0.4
    h1 = x @ W1     # superposed view 1 (N features in d dims)
    h2 = x @ W2     # superposed view 2 (same features, different overlap)
    return W1, W2, x, h1, h2


class SAE(nn.Module):
    def __init__(self, in_dim, n_feat, out_dims):
        super().__init__()
        self.enc = nn.Linear(in_dim, n_feat)
        self.decs = nn.ModuleList([nn.Linear(n_feat, od, bias=False) for od in out_dims])
        self.b_pre = nn.Parameter(torch.zeros(in_dim))

    def forward(self, h):
        z = F.relu(self.enc(h - self.b_pre))
        return [dec(z) for dec in self.decs], z


def train_sae(h_list, in_dim, n_feat, steps=8000, lr=1e-3, l1=0.3):
    out_dims = [h.shape[1] for h in h_list]
    sae = SAE(in_dim, n_feat, out_dims)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = h_list[0].shape[0]
    g = torch.Generator().manual_seed(1)
    for step in range(steps):
        idx = torch.randint(0, n, (512,), generator=g)
        hb = torch.cat([h[idx] for h in h_list], dim=1) if len(h_list) > 1 else h_list[0][idx]
        recs, z = sae(hb)
        loss = l1 * z.abs().mean()
        for rec, h in zip(recs, h_list):
            loss = loss + F.mse_loss(rec, h[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for dec in sae.decs:
                dec.weight.data = F.normalize(dec.weight.data, dim=0)
    return sae


def recovery(W_true, sae, dec_idx=0):
    D = F.normalize(sae.decs[dec_idx].weight.T, dim=1)
    sims = F.normalize(W_true, dim=1) @ D.T
    best = sims.max(dim=1).values
    return int((best > 0.9).sum()), float(best.mean().item())


def main():
    N, d = 40, 16
    W1, W2, x, h1, h2 = make_data(N, d)
    print(f"=== {N} features, each component {d} dims (single: heavy superposition) ===")
    print(f"joint two components = {2*d} dims (still < {N}, but complementary constraints)\n")

    print("[A] single-component SAE (view 1 only)")
    sae1 = train_sae([h1], d, n_feat=64)
    r1, c1 = recovery(W1, sae1)
    print(f"    recovered {r1}/{N}, mean cos {c1:.3f}\n")

    print("[B] joint two-component SAE (view1 + view2 interaction, shared sparse code)")
    sae2 = train_sae([h1, h2], 2 * d, n_feat=64)
    r2, c2 = recovery(W1, sae2, dec_idx=0)
    print(f"    recovered {r2}/{N}, mean cos {c2:.3f}\n")

    print(f"=== owner's insight quantified ===")
    print(f"single component: {r1}/{N} ({c1:.3f})  ->  joint interaction: {r2}/{N} ({c2:.3f})")
    print(f"gain from widening scope to interaction: +{r2-r1} features, +{c2-c1:.3f} cos")
    json.dump(dict(N=N, d=d, single=r1, single_cos=c1, joint=r2, joint_cos=c2),
              open(f"{OUT}/result.json", "w"), indent=1)
    print("INTERACTION HELPS DISENTANGLE" if r2 > r1 else "no gain")


if __name__ == "__main__":
    main()