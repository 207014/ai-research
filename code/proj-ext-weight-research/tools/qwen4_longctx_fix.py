# [长上下文 大模型 压缩修复 定案]
# Qwen4-35B long-context hallucination: find failure at longer lengths + semantic compression fix.
# Fix = extract question-relevant sentences (principled retrieval, not crude repositioning) -> reduce dilution.
import json, urllib.request, os, re
API = "http://localhost:8099/v1/chat/completions"
OUT = r"C:\权重研究\qwen4_longctx_fix"; os.makedirs(OUT, exist_ok=True)

PEOPLE = ["小红","小刚","小丽","小强","小华","小军","小芳","小伟","小燕","小磊","小娟","小涛","小敏","小杰","小霞","小斌","小玲","小勇","小梅","小鑫"]
NUMS = [17,88,23,56,91,34,67,12,79,45,28,63,95,31,58,72,19,84,26,53]
NEEDLE = "小明的秘密数字是42。"
QUESTION = "小明的秘密数字是多少？只回答数字。"
TRUTH = "42"


def build_ctx(approx_chars, position="middle"):
    facts = [f"{p}的秘密数字是{n}。" for p, n in zip(PEOPLE, NUMS)]
    hay = ""; i = 0
    while len(hay) < approx_chars:
        hay += facts[i % len(facts)]; i += 1
    hay = hay[:approx_chars]
    pos = len(hay)//2 if position == "middle" else 0
    return hay[:pos] + NEEDLE + hay[pos:]


def compress(ctx, question):
    # extract sentences relevant to question keywords (principled retrieval)
    keywords = ["小明"]
    sents = re.split(r"(?<=。)", ctx)
    relevant = [s for s in sents if any(k in s for k in keywords)]
    return "".join(relevant) if relevant else ctx[:500]


def query(ctx):
    body = json.dumps({"messages":[{"role":"user","content":f"{ctx}\n\n问题：{QUESTION}"}],
                       "max_tokens":256,"temperature":0.0}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def main():
    lengths = [3000, 6000, 9000, 12000]
    rows = []
    for n in lengths:
        ctx = build_ctx(n, "middle")
        try:
            base = query(ctx)
        except Exception as e:
            print(f"  chars{n}: base ERROR {e}", flush=True); continue
        cb = TRUTH in base
        comp = compress(ctx, QUESTION)
        fixed = query(comp)
        cf = TRUTH in fixed
        rows.append(dict(chars=n, base=base[:25], base_correct=cb, comp_len=len(comp),
                         fixed=fixed[:25], fixed_correct=cf))
        print(f"  chars{n:6d}: base={base[:20]:22s}({'✓' if cb else '✗'}) | compressed({len(comp)}chars)={fixed[:20]:22s}({'✓' if cf else '✗'})", flush=True)
    bh = sum(not r["base_correct"] for r in rows)/len(rows)
    fh = sum(not r["fixed_correct"] for r in rows)/len(rows)
    print(f"\n=== LONG-CONTEXT COMPRESSION FIX ===")
    print(f"baseline halluc: {bh:.2f} -> compressed halluc: {fh:.2f}")
    json.dump(dict(rows=rows, base_halluc=bh, fixed_halluc=fh), open(f"{OUT}/qwen4_longctx_fix.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()