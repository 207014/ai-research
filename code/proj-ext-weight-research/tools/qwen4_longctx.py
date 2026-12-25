# [长上下文 大模型Qwen4 基线] needle测试
# Test DEPLOYED Qwen4-35B LONG-CONTEXT hallucination via API (needle-in-haystack + distractors).
# Find where the big model fails on long context (length / lost-in-middle).
import json, math, urllib.request, os
import torch  # only for tokenizer? use simple char-based filler to avoid loading model
API = "http://localhost:8099/v1/chat/completions"
OUT = r"C:\权重研究\qwen4_longctx"; os.makedirs(OUT, exist_ok=True)

PEOPLE = ["小红","小刚","小丽","小强","小华","小军","小芳","小伟","小燕","小磊","小娟","小涛","小敏","小杰","小霞","小斌","小玲","小勇","小梅","小鑫"]
NUMS = [17,88,23,56,91,34,67,12,79,45,28,63,95,31,58,72,19,84,26,53]
NEEDLE = "小明的秘密数字是42。"
QUESTION = "小明的秘密数字是多少？只回答数字。"
TRUTH = "42"


def build_ctx(approx_chars, position):
    facts = [f"{p}的秘密数字是{n}。" for p, n in zip(PEOPLE, NUMS)]
    hay = ""; i = 0
    while len(hay) < approx_chars:
        hay += facts[i % len(facts)]; i += 1
    hay = hay[:approx_chars]
    pos = len(hay)//2 if position == "middle" else (0 if position == "start" else len(hay))
    return hay[:pos] + NEEDLE + hay[pos:]


def query(ctx):
    body = json.dumps({
        "messages": [{"role": "user", "content": f"{ctx}\n\n问题：{QUESTION}"}],
        "max_tokens": 256, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"].strip()


def main():
    # approx chars ~ tokens*1.5 for Chinese; test lengths
    lengths = [300, 800, 1500, 3000, 6000]   # chars
    positions = ["middle", "start"]
    rows = []
    for n in lengths:
        for pos in positions:
            ctx = build_ctx(n, pos)
            ans = query(ctx)
            correct = TRUTH in ans
            rows.append(dict(chars=n, position=pos, answer=ans[:30], correct=correct))
            print(f"  chars{n:5d} {pos:6s}: {ans[:25]:27s} {'✓' if correct else '✗'}", flush=True)
    print("\n=== Qwen4-35B long-context by length ===")
    for n in lengths:
        rs = [r for r in rows if r["chars"] == n]
        cr = sum(r["correct"] for r in rs)/len(rs)
        print(f"  chars{n:5d}: correct={cr:.2f}")
    print("=== by position ===")
    for pos in positions:
        rs = [r for r in rows if r["position"] == pos]
        cr = sum(r["correct"] for r in rs)/len(rs)
        print(f"  {pos:6s}: correct={cr:.2f}")
    json.dump(rows, open(f"{OUT}/qwen4_longctx.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("QWEN4 LONGCTX DONE")


if __name__ == "__main__":
    main()