# Psi-lang: CENSUS of real language circuits in Qwen2.5-0.5B (breadth toward general language).
# Scan all 336 heads for multiple circuit types: previous-token, duplicate-token, induction,
# first-token(BOS), self-attention. Builds a real circuit map of a general-language model.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\evidence\qwen_circuits"; os.makedirs(OUT, exist_ok=True)


def head_scores(attentions, seq):
    T = seq.shape[0]
    nL = len(attentions); nH = attentions[0].shape[1]
    # masks
    prev_mask = torch.zeros(T, T)
    for t in range(1, T):
        prev_mask[t, t - 1] = 1
    dup_mask = (seq[:, None] == seq[None, :]).float() * torch.tril(torch.ones(T, T), diagonal=-1)
    first_mask = torch.zeros(T, T); first_mask[:, 0] = 1
    self_mask = torch.eye(T)
    # induction targets
    ind_targets = []
    for t in range(1, T):
        prev = (seq[:t] == seq[t]).nonzero().flatten()
        if len(prev) > 0:
            tp = int(prev[-1]) + 1
            if tp < T and tp != t:
                ind_targets.append((t, tp))
    scores = {k: torch.zeros(nL, nH) for k in ["prev", "dup", "ind", "first", "self"]}
    for li in range(nL):
        a = attentions[li][0]   # [heads, T, T]
        scores["prev"][li] = (a * prev_mask).sum(dim=(1, 2)) / max(prev_mask.sum(), 1)
        scores["dup"][li] = (a * dup_mask).sum(dim=(1, 2)) / max(dup_mask.sum(), 1)
        scores["first"][li] = (a * first_mask).sum(dim=(1, 2)) / max(first_mask.sum(), 1)
        scores["self"][li] = (a * self_mask).sum(dim=(1, 2)) / T
        if ind_targets:
            for t, tp in ind_targets:
                scores["ind"][li] += a[:, t, tp]
            scores["ind"][li] /= len(ind_targets)
    return scores


def main():
    print("loading Qwen2.5-0.5B...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    nL = model.config.num_hidden_layers; nH = model.config.num_attention_heads
    print(f"scanning {nL} layers x {nH} heads = {nL*nH} heads", flush=True)

    g = torch.Generator().manual_seed(0)
    T = 64; sub_vocab = 50; nseq = 30
    keys = ["prev", "dup", "ind", "first", "self"]
    accum = {k: torch.zeros(nL, nH) for k in keys}
    with torch.no_grad():
        for i in range(nseq):
            seq = torch.randint(0, sub_vocab, (T,), generator=g)
            out = model(seq[None], output_attentions=True)
            sc = head_scores(out.attentions, seq)
            for k in keys:
                accum[k] += sc[k]
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{nseq}", flush=True)
    avg = {k: accum[k] / nseq for k in keys}

    # classify each head by dominant circuit (score thresholds)
    thresh = {"prev": 0.3, "dup": 0.15, "ind": 0.05, "first": 0.3, "self": 0.3}
    census = {k: [] for k in keys}
    for l in range(nL):
        for h in range(nH):
            for k in keys:
                if avg[k][l, h] > thresh[k]:
                    census[k].append((l, h, float(avg[k][l, h])))
    print("\n=== REAL LANGUAGE CIRCUIT CENSUS (Qwen2.5-0.5B) ===")
    names = {"prev": "previous-token heads", "dup": "duplicate-token heads",
             "ind": "induction heads", "first": "first-token/BOS heads", "self": "self-attention heads"}
    for k in keys:
        lst = sorted(census[k], key=lambda x: -x[2])
        print(f"\n{names[k]}: {len(lst)}")
        for l, h, s in lst[:8]:
            print(f"   L{l:2d} H{h:2d}  score={s:.3f}")
    total = sum(len(v) for v in census.values())
    print(f"\n=== total classified circuit heads: {total} (of {nL*nH}) ===")
    json.dump({k: [dict(layer=l, head=h, score=s) for l, h, s in sorted(census[k], key=lambda x: -x[2])] for k in keys},
              open(f"{OUT}/circuit_census.json", "w"), indent=1)
    print("CIRCUIT CENSUS DONE")


if __name__ == "__main__":
    main()