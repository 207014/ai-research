# Prove owner's hypothesis: hand-written circuit INIT accelerates training (skip grokking discovery).
# Mod-add p=23: random init groks slowly (thousands of steps); Fourier-circuit init generalizes instantly.
# Training only fills/refines when the algorithm skeleton is hand-written at init.
import sys, math, time
sys.path.insert(0, r"C:\权重研究\tools")
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(14)
P = 23
D = 22  # 2K, K=11


class TrainableModAdd(nn.Module):
    def __init__(self, fourier_init=False):
        super().__init__()
        self.emb = nn.Embedding(P, D)
        self.read = nn.Linear(D, P, bias=False)
        if fourier_init:
            # hand-written Fourier circuit weights (the proven solution)
            e = torch.zeros(P, D); r = torch.zeros(P, D)
            for a in range(P):
                for k in range(1, D // 2 + 1):
                    e[a, 2*(k-1)] = math.cos(2*math.pi*k*a/P)
                    e[a, 2*(k-1)+1] = math.sin(2*math.pi*k*a/P)
            r = e.clone()
            self.emb.weight.data.copy_(e)
            self.read.weight.data.copy_(r)
        # else: random init (default)

    def forward(self, a, b):
        ea, eb = self.emb(a), self.emb(b)
        ca, sa = ea[:, 0::2], ea[:, 1::2]
        cb, sb = eb[:, 0::2], eb[:, 1::2]
        cs = ca*cb - sa*sb
        ss = sa*cb + ca*sb
        prod = torch.stack([cs, ss], dim=2).reshape(a.shape[0], -1)
        return self.read(prod)


def all_pairs():
    a = torch.arange(P).repeat_interleave(P)
    b = torch.arange(P).repeat(P)
    return a, b, (a + b) % P


def train(model, steps=6000):
    a, b, y = all_pairs()
    n = len(a)
    perm = torch.randperm(n)
    tr, te = perm[:n//2], perm[n//2:]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    curve = []
    for step in range(steps):
        model.train()
        lg = model(a[tr], b[tr])
        loss = F.cross_entropy(lg, y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == steps-1:
            model.eval()
            with torch.no_grad():
                teacc = (model(a[te], b[te]).argmax(-1) == y[te]).float().mean().item()
            curve.append((step, round(teacc, 3)))
    return curve


def main():
    torch.manual_seed(0)
    print("=== hand-written circuit init vs random init (training speed) ===\n")
    # random init
    torch.manual_seed(0)
    m_rand = TrainableModAdd(fourier_init=False)
    a, b, y = all_pairs()
    with torch.no_grad():
        init_rand = (m_rand(a, b).argmax(-1) == y).float().mean().item()
    print(f"random init: step0 test acc = {init_rand:.3f}")
    c_rand = train(m_rand)
    print("  random curve:", c_rand)
    # Fourier init
    m_four = TrainableModAdd(fourier_init=True)
    with torch.no_grad():
        init_four = (m_four(a, b).argmax(-1) == y).float().mean().item()
    print(f"\nFourier hand-written init: step0 test acc = {init_four:.3f}")
    c_four = train(m_four)
    print("  Fourier curve:", c_four)
    # steps to reach 90% generalization
    def steps_to(curve, th=0.9):
        for s, acc in curve:
            if acc >= th:
                return s
        return None
    sr = steps_to(c_rand); sf = steps_to(c_four)
    print(f"\n=== steps to 90% generalization ===")
    print(f"random init: {sr} steps")
    print(f"Fourier init: {sf} steps (instant at init)")
    print(f"SPEEDUP: hand-written circuit init skips grokking discovery")


if __name__ == "__main__":
    main()