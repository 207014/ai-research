# Psi-lang REAL-COMPONENT primitive registry: the 35B's actual components as composable primitives.
# Goal: a weight-language where "this + that = this capability" (compositional, like code).
# Each primitive: generates weights + composes. Parse 35B into these -> understand -> write better.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GDN_Delta(nn.Module):
    """Gated DeltaNet primitive: sequence memory via fast-weight state matrix (delta rule).
    S = S*decay + beta*(v - S k) k^T. 35B uses 30 of these (multi-timescale)."""
    def __init__(self, d, state=128, groups=32):
        super().__init__()
        self.d, self.state, self.groups = d, state, groups
        self.qkv_gate = nn.Linear(d, d * 6, bias=False)
        self.conv = nn.Conv1d(d * 4, d * 4, 4, groups=d * 4, padding=3)
        self.out = nn.Linear(d * 2, d, bias=False)
        self.a_log = nn.Parameter(torch.zeros(groups))   # decay (multi-timescale)

    def forward(self, x, state=None):
        # simplified: delta-rule recurrent memory (full impl in llama.cpp gated_delta_net)
        B, T, _ = x.shape
        qkv = self.qkv_gate(x)
        q, k, v, g, b, _ = qkv.chunk(6, dim=-1)
        decay = torch.exp(-F.softplus(self.a_log))
        if state is None:
            state = torch.zeros(B, self.groups, self.state, self.state, device=x.device)
        outs = []
        for t in range(T):
            kt = k[:, t].view(B, self.groups, -1)
            vt = v[:, t].view(B, self.groups, -1)
            # delta write: S += beta*(v - S k) k^T  (simplified)
            sk = torch.einsum('bgij,bgj->bgi', state, kt)
            state = state * decay.view(1, -1, 1, 1) + torch.einsum('bgi,bgj->bgij', vt - sk, kt) * 0.1
            qt = q[:, t].view(B, self.groups, -1)
            outs.append(torch.einsum('bgij,bgj->bgi', state, qt).reshape(B, -1))
        return self.out(torch.stack(outs, 1)[..., :self.d*2] if False else torch.stack(outs,1).reshape(B,T,-1)[..., :self.d*2]), state


class AttnHead(nn.Module):
    """Attention head primitive: find associations (QK softmax V). 35B: 16 heads x 11 layers.
    Different heads = different circuits (prev-token/induction/duplicate/BOS)."""
    def __init__(self, d, dk=128):
        super().__init__()
        self.q = nn.Linear(d, dk, bias=False)
        self.k = nn.Linear(d, dk, bias=False)
        self.v = nn.Linear(d, dk, bias=False)
        self.o = nn.Linear(dk, d, bias=False)
        self.dk = dk

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        a = F.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dk), dim=-1)
        return self.o(a @ v)


class MoE_Expert(nn.Module):
    """MoE expert primitive: a knowledge direction (SwiGLU FFN). 35B: 256 orthogonal experts, 8 active.
    Each expert = a distinct knowledge subspace (we measured cosine~0)."""
    def __init__(self, d, h=512):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class MoE_Router(nn.Module):
    """Router: select top-k experts (knowledge routing). 35B: 256 choose 8 + shared."""
    def __init__(self, d, n_exp=256, k=8):
        super().__init__()
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.k = k

    def forward(self, x):
        logits = self.gate(x)
        topv, topi = logits.topk(self.k, dim=-1)
        return F.softmax(topv, dim=-1), topi


class Engram_lookup(nn.Module):
    """Engram primitive: n-gram hash -> embedding lookup (pattern knowledge). 35B: 16x10M table.
    Stores 'which words co-occur' statistical memory."""
    def __init__(self, table_size=10000, dim=128):
        super().__init__()
        self.table = nn.Embedding(table_size, dim)
        self.dim = dim

    def forward(self, ngram_hash):
        return self.table(ngram_hash % self.table.num_embeddings)


class HyperConnect(nn.Module):
    """Hyper-connection primitive: multi-branch residual stream with learned gating.
    35B: 4 parallel streams, each layer reads/writes with learned weights (info highway)."""
    def __init__(self, d, branches=4):
        super().__init__()
        self.branches = branches
        self.norm = nn.RMSNorm(d * branches)
        self.down = nn.Linear(d * branches, d // 4, bias=False)
        self.up = nn.Linear(d // 4, d * branches, bias=False)

    def mix(self, res):
        xn = self.norm(res)
        gate = torch.sigmoid(self.up(F.silu(self.down(xn))))
        mixed = (xn * gate).view(*res.shape[:-1], self.branches, -1).mean(-2)
        return mixed


# Psi-lang composition: capability = primitive composition
# e.g. "sequence understanding" = GDN_Delta -> AttnHead -> MoE
# The language: know "GDN(memory) + Attn(association) + MoE(knowledge) = language understanding"
PRIMITIVES = {
    "GDN_Delta": GDN_Delta, "AttnHead": AttnHead, "MoE_Expert": MoE_Expert,
    "MoE_Router": MoE_Router, "Engram_lookup": Engram_lookup, "HyperConnect": HyperConnect,
}

if __name__ == "__main__":
    print("Psi-lang real-component primitives:")
    for name, cls in PRIMITIVES.items():
        print(f"  {name}: {cls.__doc__.splitlines()[0]}")
    print("\nComposition example: language understanding = GDN(memory) + Attn(association) + MoE(knowledge)")
    print("This is the weight-language: understand 'this+that=this capability', then write better.")