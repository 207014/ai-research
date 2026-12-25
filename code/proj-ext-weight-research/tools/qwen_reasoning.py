# Psi-lang: reverse-engineer THINKING/REASONING via logit lens.
# Project each layer's hidden state through unembed -> see what the model "thinks" at each layer.
# Reveals the reasoning trajectory: when/how the answer emerges through the layers.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\reasoning"; os.makedirs(OUT, exist_ok=True)

TASKS = [
    ("3+5=", "8", "arithmetic"),
    ("7+2=", "9", "arithmetic"),
    ("9-4=", "5", "arithmetic"),
    ("6+6=", "12", "arithmetic"),
    ("中国的首都是北京，北京所在的国家是", "中国", "multihop"),
    ("所有猫都是动物，汤姆是一只猫，汤姆是", "动物", "logic"),
    ("法国的首都是巴黎，巴黎所在的国家是", "法国", "multihop"),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    head = model.lm_head.weight.detach()
    nL = model.config.num_hidden_layers
    results = []
    with torch.no_grad():
        for prompt, answer, kind in TASKS:
            ids = tok(prompt, return_tensors="pt").input_ids
            out = model(ids, output_hidden_states=True)
            hs = out.hidden_states   # nL+1 tensors [1,T,896]
            # logit lens: decode last position hidden state at each layer
            traj = []
            for li in range(len(hs)):
                h = hs[li][0, -1]
                logits = head @ h
                top = logits.topk(3)
                toks = [tok.decode([int(i)]) for i in top.indices]
                traj.append((li, toks, [round(float(s), 1) for s in top.values]))
            # find first layer where answer token appears in top-3
            emerge = None
            for li, toks, _ in traj:
                if any(answer in t or t in answer for t in toks):
                    emerge = li; break
            print(f"\n=== {prompt!r} (answer={answer}, {kind}) ===")
            for li, toks, vals in traj:
                if li % 3 == 0 or li == len(hs) - 1 or li == emerge:
                    mark = " <-- answer emerges" if li == emerge else ""
                    print(f"  L{li:2d}: {toks} {vals}{mark}")
            print(f"  answer '{answer}' first appears at layer {emerge}")
            results.append(dict(prompt=prompt, answer=answer, kind=kind, emerge_layer=emerge,
                                trajectory=[dict(layer=li, top=toks) for li, toks, _ in traj]))
    json.dump(results, open(f"{OUT}/reasoning.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n=== REASONING TRAJECTORIES MAPPED ===")
    print("REASONING DONE")


if __name__ == "__main__":
    main()