# Reverse-engineer REAL induction heads in Qwen2.5-0.5B (real general-language model).
# Standard mech-interp method: in random sequences, an induction head at position t attends to
# the token AFTER the previous occurrence of token[t]. High induction score = induction head.
# This connects our hand-written induction circuit to what a REAL trained model actually uses.
import os, sys, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\evidence\qwen_induction"; os.makedirs(OUT, exist_ok=True)


def induction_scores(attentions, seq):
    # attentions: tuple[layer] of [1, heads, T, T]
    T = seq.shape[0]
    # for each t, find most recent previous occurrence of seq[t], target = s+1
    targets = []
    for t in range(1, T):
        prev = (seq[:t] == seq[t]).nonzero().flatten()
        if len(prev) > 0:
            s = int(prev[-1])
            tp = s + 1
            if tp < T and tp != t:
                targets.append((t, tp))
    nL = len(attentions)
    nH = attentions[0].shape[1]
    scores = torch.zeros(nL, nH)
    base = torch.zeros(nL, nH)
    if not targets:
        return scores, base
    for li in range(nL):
        a = attentions[li][0]   # [heads, T, T]
        for t, tp in targets:
            scores[li] += a[:, t, tp]
        # baseline: mean attention to all causal-valid positions
        mask = torch.tril(torch.ones(T, T), diagonal=-1)
        base[li] = (a * mask).sum(dim=(1, 2)) / mask.sum()
    scores /= len(targets)
    return scores, base


def main():
    print("loading Qwen2.5-0.5B-Instruct (eager attention)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    nL = model.config.num_hidden_layers
    nH = model.config.num_attention_heads
    V = model.config.vocab_size
    print(f"layers={nL} heads={nH} vocab={V}", flush=True)

    g = torch.Generator().manual_seed(0)
    T = 64
    accum = torch.zeros(nL, nH)
    base_accum = torch.zeros(nL, nH)
    nseq = 30
    sub_vocab = 50    # small subset so repeats are frequent (standard induction detection)
    with torch.no_grad():
        for i in range(nseq):
            seq = torch.randint(0, sub_vocab, (T,), generator=g)
            out = model(seq[None], output_attentions=True)
            sc, ba = induction_scores(out.attentions, seq)
            accum += sc; base_accum += ba
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{nseq} sequences", flush=True)
    scores = accum / nseq
    baseline = base_accum / nseq

    # rank heads by induction score
    flat = [(float(scores[l, h]), l, h, float(baseline[l, h])) for l in range(nL) for h in range(nH)]
    flat.sort(reverse=True)
    print("\n=== TOP induction heads (real Qwen2.5-0.5B) ===")
    print("score  layer head  baseline  ratio")
    for sc, l, h, ba in flat[:15]:
        print(f"{sc:.3f}  L{l:2d} H{h:2d}   {ba:.3f}    {sc/max(ba,1e-6):.1f}x")
    # induction heads: ratio > 5x baseline and score > 0.05
    n_ind = sum(1 for sc, l, h, ba in flat if sc > 0.05 and sc > 5 * ba)
    print(f"\nclear induction heads (score>0.05 & >5x baseline): {n_ind}/{nL*nH}")
    json.dump(dict(layers=nL, heads=nH, top=[dict(score=sc, layer=l, head=h, baseline=ba) for sc, l, h, ba in flat[:20]],
                   n_induction=n_ind), open(f"{OUT}/induction_heads.json", "w"), indent=1)
    print("REAL INDUCTION HEADS FOUND" if n_ind > 0 else "none found")


if __name__ == "__main__":
    main()