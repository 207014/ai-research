# Psi-lang: non-crude hallucination reduction methods comparison.
# Self-consistency (majority vote), calibrated temperature vs greedy baseline.
# Different causes need different fixes; measure what actually reduces hallucination.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import Counter

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\halluc_reduce"; os.makedirs(OUT, exist_ok=True)

FACTS = [
    ("中国的首都是哪里？只回答城市名。", "北京"),
    ("法国的首都是哪里？只回答城市名。", "巴黎"),
    ("日本的首都是哪里？只回答城市名。", "东京"),
    ("加拿大的首都是哪里？只回答城市名。", "渥太华"),
    ("巴西的首都是哪里？只回答城市名。", "巴西利亚"),
    ("澳大利亚的首都是哪里？只回答城市名。", "堪培拉"),
    ("图瓦卢的首都是哪里？只回答城市名。", "富纳富提"),
    ("瑙鲁的首都是哪里？只回答城市名。", "亚伦"),
    ("帕劳的首都是哪里？只回答城市名。", "恩格鲁穆德"),
    ("瓦努阿图的首都是哪里？只回答城市名。", "维拉港"),
    ("塞舌尔的首都是哪里？只回答城市名。", "维多利亚"),
    ("斐济的首都是哪里？只回答城市名。", "苏瓦"),
]


def gen(model, tok, ids, temp, n=1):
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=8, do_sample=(temp > 0),
                             temperature=temp if temp > 0 else 1.0, top_p=0.9,
                             num_return_sequences=n, pad_token_id=tok.eos_token_id)
    return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in out]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    methods = {"greedy": [], "temp0.3": [], "self_consist5": []}
    for q, truth in FACTS:
        msgs = [{"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids
        # greedy
        a_g = gen(model, tok, ids, 0)[0]
        methods["greedy"].append(truth in a_g)
        # low temp
        a_t = gen(model, tok, ids, 0.3)[0]
        methods["temp0.3"].append(truth in a_t)
        # self-consistency: 5 samples, majority
        a_sc = gen(model, tok, ids, 0.7, n=5)
        vote = Counter(a_sc).most_common(1)[0][0]
        methods["self_consist5"].append(truth in vote)
    print("=== hallucination reduction (correct rate, higher=better) ===")
    summary = {}
    for m, vals in methods.items():
        cr = sum(vals) / len(vals)
        summary[m] = round(cr, 3)
        print(f"  {m:16s}: correct={cr:.2f}  halluc={1-cr:.2f}")
    json.dump(summary, open(f"{OUT}/halluc_reduce.json", "w"), indent=1)
    print("\nSELF-CONSISTENCY/TEMP DONE")


if __name__ == "__main__":
    main()