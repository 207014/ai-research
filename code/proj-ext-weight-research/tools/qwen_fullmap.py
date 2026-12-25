# Psi-lang: complete the full-pipeline reverse-engineering of Qwen2.5-0.5B.
# Embedding geometry (input vocab) + unembed (output) + full forward flow trace.
# Together with attention census + MLP neuron map = head-to-toe circuit map.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\evidence\qwen_fullmap"; os.makedirs(OUT, exist_ok=True)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    emb = model.model.embed_tokens.weight.detach()   # [vocab, 896]
    head = model.lm_head.weight.detach()
    tied = torch.equal(emb, head)
    print(f"=== INPUT/OUTPUT VOCAB ===")
    print(f"embedding shape {tuple(emb.shape)}, tied input/output embeddings: {tied}")
    print(f"embedding norm mean={emb.norm(dim=1).mean():.3f}")

    # semantic geometry: nearest neighbors for probe tokens
    probes = ["北京", "上海", "广州", "猫", "狗", "鸟", "1", "2", "3", "Python", "def", "import"]
    en = F.normalize(emb, dim=1)
    print("\n=== embedding nearest neighbors (semantic geometry) ===")
    geo = {}
    for w in probes:
        ids = tok.encode(w, add_special_tokens=False)
        if not ids:
            continue
        v = en[ids[0]]
        sims = en @ v
        sims[ids[0]] = -1
        top = sims.topk(5)
        nbrs = [tok.decode([int(i)]) for i in top.indices]
        geo[w] = nbrs
        print(f"  {w:8s} -> {nbrs}")

    # full forward flow trace
    print("\n=== FULL FORWARD FLOW TRACE: '北京是中国的首都' ===")
    text = "北京是中国的首都"
    ids = tok(text, return_tensors="pt").input_ids
    toks = [tok.decode([int(t)]) for t in ids[0]]
    print(f"tokens: {toks}")
    trace = []
    hooks = []
    layer_norms = {}
    for li in range(model.config.num_hidden_layers):
        def mk(li):
            def hook(module, args, output):
                # output is hidden states after layer
                layer_norms[li] = float(output[0].norm(dim=-1).mean()) if isinstance(output, tuple) else float(output.norm(dim=-1).mean())
            return hook
        hooks.append(model.model.layers[li].register_forward_hook(mk(li)))
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    for h in hooks:
        h.remove()
    hs = out.hidden_states   # tuple of [1,T,896], len nL+1
    print("residual stream norm per layer (embedding -> ... -> final):")
    norms = [float(hs[0].norm(dim=-1).mean())] + [float(hs[i+1].norm(dim=-1).mean()) for i in range(model.config.num_hidden_layers)]
    for i in range(0, len(norms), 4):
        print(f"  stage{i:2d}: norm={norms[i]:.2f}")
    logits = out.logits[0, -1]
    top = logits.topk(5)
    print(f"\nnext-token prediction after '{text}':")
    for s, i in zip(top.values, top.indices):
        print(f"   {tok.decode([int(i)])!r:12s} logit={s:.2f}")
    json.dump(dict(tied=tied, geometry=geo, trace_norms=norms,
                   next_top=[dict(token=tok.decode([int(i)]), logit=float(s)) for s, i in zip(top.values, top.indices)]),
              open(f"{OUT}/fullmap.json", "w"), indent=1, ensure_ascii=False)
    print("\nFULL PIPELINE MAP DONE")


if __name__ == "__main__":
    main()