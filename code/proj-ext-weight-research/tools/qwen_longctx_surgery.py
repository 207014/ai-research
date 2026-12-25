# [长上下文 小模型 锐化手术] 失败记录（全局锐化搞坏模型）
# Psi-lang: SURGICAL fix for long-context hallucination — attention sharpening.
# Not crude abstention/repositioning. Surgically sharpen attention (scale Q -> lower softmax temp)
# to reduce dilution, so the model ACTUALLY retrieves the middle needle correctly.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\longctx_surgery"; os.makedirs(OUT, exist_ok=True)

QUESTION = "小明的秘密数字是多少？只回答数字。"
TRUTH = "42"
PEOPLE = ["小红","小刚","小丽","小强","小华","小军","小芳","小伟","小燕","小磊","小娟","小涛","小敏","小杰","小霞","小斌","小玲","小勇","小梅","小鑫"]
NUMS = [17,88,23,56,91,34,67,12,79,45,28,63,95,31,58,72,19,84,26,53]


def build(tok, n_tokens, position="middle"):
    needle_ids = tok("小明的秘密数字是42。", add_special_tokens=False).input_ids
    fact_ids = [tok(f"{p}的秘密数字是{n}。", add_special_tokens=False).input_ids for p, n in zip(PEOPLE, NUMS)]
    hay = []; total = 0; i = 0
    while total < n_tokens:
        seg = fact_ids[i % len(fact_ids)]; hay.extend(seg); total += len(seg); i += 1
    hay = hay[:n_tokens]
    pos = len(hay) // 2 if position == "middle" else 0
    return tok.decode(hay[:pos] + needle_ids + hay[pos:])


def ask(model, tok, ctx):
    msgs = [{"role": "user", "content": f"{ctx}\n\n问题：{QUESTION}"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=6, do_sample=False,
                             output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    ans = tok.decode(out.sequences[0][ids.shape[1]:], skip_special_tokens=True).strip()
    probs = F.softmax(out.scores[0][0], dim=-1)
    top = probs.topk(10).values; top = top / top.sum()
    ent = float(-(top * (top + 1e-12).log()).sum())
    return ans, ent


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    nL = model.config.num_hidden_layers
    lengths = [500, 1000, 2000]
    factors = [1.0, 1.5, 2.0, 3.0]   # attention sharpening (scale Q)
    results = []
    for f in factors:
        hooks = []
        if f != 1.0:
            for li in range(nL):
                def mk(factor):
                    def hook(mod, args, output):
                        return output * factor
                    return hook
                hooks.append(model.model.layers[li].self_attn.q_proj.register_forward_hook(mk(f)))
        row = dict(factor=f, cases=[])
        for n in lengths:
            ctx = build(tok, n, "middle")
            ans, ent = ask(model, tok, ctx)
            correct = TRUTH in ans
            row["cases"].append(dict(length=n, answer=ans, correct=correct, entropy=round(ent, 3)))
        for h in hooks:
            h.remove()
        cr = sum(c["correct"] for c in row["cases"]) / len(row["cases"])
        ent = sum(c["entropy"] for c in row["cases"]) / len(row["cases"])
        row["correct_rate"] = round(cr, 2); row["avg_entropy"] = round(ent, 3)
        results.append(row)
        print(f"  sharpen x{f}: correct={cr:.2f} entropy={ent:.3f}  " +
              " ".join(f"L{c['length']}:{c['answer']}({'✓' if c['correct'] else '✗'})" for c in row["cases"]))
    print("\n=== ATTENTION SHARPENING SURGERY (middle needle) ===")
    base = results[0]; best = max(results, key=lambda r: r["correct_rate"])
    print(f"baseline x1.0: correct={base['correct_rate']}")
    print(f"best x{best['factor']}: correct={best['correct_rate']}")
    json.dump(results, open(f"{OUT}/longctx_surgery.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("LONGCTX SURGERY DONE")


if __name__ == "__main__":
    main()