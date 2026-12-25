# Psi-lang: reverse-engineer MLP/FFN neurons in Qwen2.5-0.5B (where knowledge lives).
# FFN = key-value memories (Geva 2021). Find what each neuron detects via top-activating tokens.
# Part of full-pipeline reverse-engineering (embedding -> attention -> MLP -> unembed).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\evidence\qwen_mlp"; os.makedirs(OUT, exist_ok=True)

CORPUS = [
    "1 2 3 4 5 6 7 8 9 10", "3.14159 2.718 100 2024 1999",
    "你好世界今天天气很好", "北京上海广州深圳是中国大城市",
    "The quick brown fox jumps over the lazy dog",
    "Machine learning and artificial intelligence research",
    "def foo(x): return x + 1", "import numpy as np",
    "apple banana orange grape fruit", "red green blue yellow color",
    "Monday Tuesday Wednesday Thursday Friday",
    "king queen prince princess royal", "doctor teacher engineer lawyer",
    "hello goodbye thanks please sorry", "!!! ??? ... --- ===",
    "猫狗鸟鱼虫兽动物", "金木水火土五行",
    "I love programming in Python", "math physics chemistry biology",
    "1+1=2 3*4=12 10/2=5", "Paris London Tokyo Berlin capital",
]


def main():
    print("loading model...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    nL = model.config.num_hidden_layers
    inter = model.config.intermediate_size
    print(f"layers={nL} MLP neurons/layer={inter}", flush=True)

    # tokenize corpus, record token ids per position
    all_ids = []; all_tokens = []
    for s in CORPUS:
        ids = tok(s, return_tensors="pt").input_ids[0]
        all_ids.append(ids)
        all_tokens.extend([tok.decode([int(t)]) for t in ids])
    flat_ids = torch.cat(all_ids)
    print(f"corpus tokens: {len(flat_ids)}", flush=True)

    # capture MLP intermediate activation (down_proj input) per layer
    acts = {}
    hooks = []
    for li in range(nL):
        def mk(li):
            def hook(module, args):
                acts[li] = args[0].detach()   # [1, T, inter]
            return hook
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))

    # run each sentence, accumulate per-neuron top-trigger token
    # for each layer: neuron -> (max_act, token_str)
    best = {li: torch.zeros(inter) for li in range(nL)}
    best_tok = {li: [""] * inter for li in range(nL)}
    with torch.no_grad():
        for ids in all_ids:
            acts.clear()
            model(ids[None])
            T = ids.shape[0]
            for li in range(nL):
                a = acts[li][0]   # [T, inter]
                mx, pos = a.max(dim=0)   # per neuron max over positions
                improve = mx > best[li]
                idx = improve.nonzero().flatten()
                for n in idx:
                    best[li][n] = mx[n]
                    best_tok[li][int(n)] = tok.decode([int(ids[pos[n]])])
    for h in hooks:
        h.remove()

    # report interpretable neurons: high selectivity (top activation strong)
    print("\n=== MLP concept neurons (top-trigger token per neuron) ===")
    report = {}
    for li in [0, 4, 8, 12, 16, 20, 23]:
        # rank neurons by max activation, show top ones with their trigger
        order = best[li].argsort(descending=True)
        rows = []
        for n in order[:12]:
            n = int(n)
            rows.append((n, best_tok[li][n], float(best[li][n])))
        report[f"layer{li}"] = [dict(neuron=n, trigger=t, act=a) for n, t, a in rows]
        print(f"\nLayer {li}:")
        for n, t, a in rows:
            print(f"   neuron{n:4d}  fires for {t!r:14s} act={a:.2f}")
    json.dump(report, open(f"{OUT}/mlp_neurons.json", "w"), indent=1, ensure_ascii=False)
    print("\nMLP NEURON MAP DONE")


if __name__ == "__main__":
    main()