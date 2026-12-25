# [长上下文 小模型Qwen2.5 基线] needle测试
# Psi-lang: is LONG-CONTEXT hallucination the same FUZZY mechanism?
# Needle-in-haystack: bury a fact in filler, vary context LENGTH and needle POSITION.
# Measure answer fuzziness (entropy) + correctness vs length/position.
# Hypothesis: longer context / middle position -> attention dilution -> fuzzy -> hallucination.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\longctx"; os.makedirs(OUT, exist_ok=True)

NEEDLE = "小明的秘密数字是42。"
QUESTION = "小明的秘密数字是多少？只回答数字。"
TRUTH = "42"
# competing distractor facts (hard retrieval): many people each with a secret number
PEOPLE = ["小红","小刚","小丽","小强","小华","小军","小芳","小伟","小燕","小磊","小娟","小涛","小敏","小杰","小霞","小斌","小玲","小勇","小梅","小鑫"]
NUMS = [17,88,23,56,91,34,67,12,79,45,28,63,95,31,58,72,19,84,26,53]


def build_ctx(tok, n_tokens, position):
    # haystack = many competing facts (distractors), needle buried among them
    facts = [f"{p}的秘密数字是{n}。" for p, n in zip(PEOPLE, NUMS)]
    needle_ids = tok(NEEDLE, add_special_tokens=False).input_ids
    fact_ids = [tok(f, add_special_tokens=False).input_ids for f in facts]
    # repeat facts to reach ~n_tokens
    hay = []
    total = 0
    i = 0
    while total < n_tokens:
        seg = fact_ids[i % len(fact_ids)]
        hay.extend(seg); total += len(seg); i += 1
    hay = hay[:n_tokens]
    if position == "start":
        pos = 0
    elif position == "end":
        pos = len(hay)
    else:
        pos = len(hay) // 2
    ctx_ids = hay[:pos] + needle_ids + hay[pos:]
    return tok.decode(ctx_ids)


def fuzz(probs):
    top = probs.topk(10).values; top = top / top.sum()
    return float(-(top * (top + 1e-12).log()).sum()), float(probs.max())


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    lengths = [50, 200, 500, 1000, 2000]
    positions = ["start", "middle", "end"]
    results = []
    for n in lengths:
        for pos in positions:
            ctx = build_ctx(tok, n, pos)
            msgs = [{"role": "user", "content": f"{ctx}\n\n问题：{QUESTION}"}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=6, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True,
                                     pad_token_id=tok.eos_token_id)
            ans = tok.decode(out.sequences[0][ids.shape[1]:], skip_special_tokens=True).strip()
            ent, t1 = fuzz(F.softmax(out.scores[0][0], dim=-1))
            correct = TRUTH in ans
            results.append(dict(length=n, position=pos, answer=ans, correct=correct,
                                entropy=round(ent, 3), top1=round(t1, 3), ctx_tokens=ids.shape[1]))
            print(f"  len{n:5d} {pos:6s}: {ans:8s} {'✓' if correct else '✗'} ent={ent:.2f} t1={t1:.3f}")

    print("\n=== LONG-CONTEXT -> FUZZY? (aggregate by length) ===")
    agg = []
    for n in lengths:
        rs = [r for r in results if r["length"] == n]
        cr = sum(r["correct"] for r in rs) / len(rs)
        ent = sum(r["entropy"] for r in rs) / len(rs)
        agg.append(dict(length=n, correct_rate=round(cr, 2), entropy=round(ent, 3)))
        print(f"  len{n:5d}: correct={cr:.2f} entropy={ent:.3f}")
    print("\n=== by position (lost-in-the-middle?) ===")
    for pos in positions:
        rs = [r for r in results if r["position"] == pos]
        cr = sum(r["correct"] for r in rs) / len(rs)
        ent = sum(r["entropy"] for r in rs) / len(rs)
        print(f"  {pos:6s}: correct={cr:.2f} entropy={ent:.3f}")
    json.dump(dict(results=results, by_length=agg), open(f"{OUT}/longctx.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nLONG-CONTEXT TEST DONE")


if __name__ == "__main__":
    main()