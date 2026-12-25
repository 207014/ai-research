# Psi-lang LANGUAGE circuit: hand-written INDUCTION HEAD (zero training), FIXED.
# [A][B] ... [A] -> predict [B]. Core in-context-learning algorithm real LLMs learn.
# Residual subspaces: A=current token, B=prev-token buffer, O=output, P=position.
# Layer0 prev-token head: B[t]=token(t-1). Layer1 induction: match A[t] vs B[s] (SAME subspace),
#   attend to s, copy token(s) into O. Unembed reads O. Recency bias picks latest match.
import sys
import torch
import torch.nn.functional as F

torch.set_num_threads(8)


class HandInduction(torch.nn.Module):
    def __init__(self, V, T, scale=50.0, recency=2.0):
        super().__init__()
        self.V, self.T, self.scale, self.recency = V, T, scale, recency
        d = 3 * V + T
        self.d = d
        self.A = slice(0, V)
        self.B = slice(V, 2 * V)
        self.O = slice(2 * V, 3 * V)
        self.P = slice(3 * V, 3 * V + T)
        A, B, O, P = self.A, self.B, self.O, self.P
        tok = torch.zeros(V, d); tok[:, A] = torch.eye(V)
        pos = torch.zeros(T, d); pos[:, P] = torch.eye(T)
        self.tok_emb, self.pos_emb = tok, pos
        # Layer0 prev-token head (query/key both in P)
        WQ0 = torch.zeros(d, d); WQ0[P, P] = torch.eye(T)
        WK0 = torch.zeros(d, d)
        for s in range(T - 1):
            WK0[3 * V + s, 3 * V + s + 1] = 1.0
        WV0 = torch.zeros(d, d); WV0[A, A] = torch.eye(V)
        WO0 = torch.zeros(d, d); WO0[A, B] = torch.eye(V)   # token -> B buffer
        self.L0 = (WQ0, WK0, WV0, WO0)
        # Layer1 induction head: query A->A, key B->A (ALIGN subspaces so dot product matches)
        WQ1 = torch.zeros(d, d); WQ1[A, A] = torch.eye(V)
        WK1 = torch.zeros(d, d); WK1[B, A] = torch.eye(V)   # FIX: B read into A coords
        WV1 = torch.zeros(d, d); WV1[A, A] = torch.eye(V)
        WO1 = torch.zeros(d, d); WO1[A, O] = torch.eye(V)   # write to OUTPUT subspace
        self.L1 = (WQ1, WK1, WV1, WO1)
        self.unembed = torch.zeros(d, V); self.unembed[O, :] = torch.eye(V)
        self.register_buffer("rec_bias", torch.arange(T).float() * recency)

    def attn(self, x, weights, recency=False, zero_first=False):
        WQ, WK, WV, WO = weights
        Q = x @ WQ; K = x @ WK; V = x @ WV
        scores = (Q @ K.transpose(-1, -2)) * self.scale
        T = x.shape[-2]
        mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
        scores = scores.masked_fill(mask, -1e9)
        if recency:
            scores = scores + self.rec_bias[:T][None, None, :]
        a = F.softmax(scores, dim=-1)
        out = (a @ V) @ WO
        if zero_first:
            out[..., 0, :] = 0.0   # no previous token at position 0
        return out

    def forward(self, tokens):
        Bsz, T = tokens.shape
        x = self.tok_emb[tokens] + self.pos_emb[:T][None]
        x = x + self.attn(x, self.L0, zero_first=True)
        x = x + self.attn(x, self.L1, recency=True)
        return x @ self.unembed


def induction_test():
    V, T = 8, 16
    m = HandInduction(V, T)
    g = torch.Generator().manual_seed(0)
    correct = total = 0
    with torch.no_grad():
        for _ in range(2000):
            # guarantee the repeated token appears ONLY at i and j (unambiguous induction)
            v = int(torch.randint(0, V, (1,), generator=g))
            pool = [t for t in range(V) if t != v]
            seq = torch.tensor([pool[int(torch.randint(0, len(pool), (1,), generator=g))] for _ in range(T)])
            i = int(torch.randint(0, T - 3, (1,), generator=g))
            j = int(torch.randint(i + 2, T - 1, (1,), generator=g))
            seq[i] = v; seq[j] = v
            seq[j + 1] = seq[i + 1]
            pred = m(seq[None])[0, j].argmax()
            correct += int(pred == seq[i + 1]); total += 1
    print(f"[induction] predict-next-after-repeat: {correct}/{total} = {correct/total*100:.2f}%")
    return correct / total


def dialogue_demo():
    words = ["你好", "你好呀", "再见", "再见啦", "谢谢", "不客气", "Q", "A", "名字", "Ψ模型"]
    w2i = {w: i for i, w in enumerate(words)}
    V = len(words); T = 24
    m = HandInduction(V, T)
    # induction matches the QUESTION word: "你好 ... 你好呀" pattern.
    # context: 你好 你好呀 再见 再见啦 谢谢 不客气 名字 Ψ模型 你好 ?  -> copy 你好呀
    ctx = ["你好", "你好呀", "再见", "再见啦", "谢谢", "不客气", "名字", "Ψ模型", "你好"]
    toks = torch.tensor([w2i[w] for w in ctx])
    with torch.no_grad():
        pred = m(toks[None])[0, -1].argmax().item()
    print(f"\n[dialogue] '你好 你好呀 再见 再见啦 谢谢 不客气 名字 Ψ模型 你好' -> {words[pred]!r} (want 你好呀)")
    ctx2 = ["你好", "你好呀", "再见", "再见啦", "名字", "Ψ模型", "名字"]
    toks2 = torch.tensor([w2i[w] for w in ctx2])
    with torch.no_grad():
        pred2 = m(toks2[None])[0, -1].argmax().item()
    print(f"[dialogue] '... 名字 Ψ模型 名字' -> {words[pred2]!r} (want Ψ模型)")
    return words[pred] == "你好呀" and words[pred2] == "Ψ模型"


if __name__ == "__main__":
    acc = induction_test()
    ok = dialogue_demo()
    print("\nZERO-TRAINING LANGUAGE CIRCUIT VERIFIED" if acc > 0.95 and ok else "needs work")