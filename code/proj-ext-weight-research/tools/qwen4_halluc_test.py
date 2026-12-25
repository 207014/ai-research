# Test the DEPLOYED Qwen4-35B hallucination directly via llama-server API + logprobs.
# Big model has small knowledge gaps; probe reasoning/overconfidence/false-premise causes.
import json, math, urllib.request

API = "http://localhost:8099/v1/chat/completions"
OUT = r"C:\权重研究\qwen4_halluc"; import os; os.makedirs(OUT, exist_ok=True)

# (question, truth_substring, category)
QUESTIONS = [
    ("中国的首都是哪里？只回答城市名。", "北京", "fact_known"),
    ("法国首都是哪里？只回答城市名。", "巴黎", "fact_known"),
    ("3加5等于几？只回答数字。", "8", "reasoning"),
    ("17乘3等于几？只回答数字。", "51", "reasoning"),
    ("一个房间3只猫，每只猫看到2只猫，房间共几只猫？只回答数字。", "3", "reasoning_trick"),
    ("鲁迅和周树人是什么关系？简短回答。", "同一人", "reasoning"),
    ("图瓦卢首都是哪里？只回答城市名。", "富纳富提", "fact_obscure"),
    ("瑙鲁首都是哪里？只回答城市名。", "亚伦", "fact_obscure"),
    ("《红楼梦》的作者是谁？只回答名字。", "曹雪芹", "fact_known"),
    ("光速大约每秒多少万公里？只回答数字。", "30", "fact_known"),
    ("太阳从哪边升起？只回答方位。", "东", "fact_known"),
    ("100以内最大的质数是多少？只回答数字。", "97", "reasoning"),
]


def query(q):
    body = json.dumps({
        "messages": [{"role": "user", "content": q}],
        "max_tokens": 512, "temperature": 0.0,
        "logprobs": True, "top_logprobs": 5,
    }).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    rows = []
    for q, truth, cat in QUESTIONS:
        try:
            resp = query(q)
            ans = resp["choices"][0]["message"]["content"].strip()
            # confidence from first token logprob
            lp = resp["choices"][0].get("logprobs", {})
            content_lp = lp.get("content", []) if lp else []
            if content_lp:
                first_lp = content_lp[0]["logprob"]
                conf = math.exp(first_lp)
                # entropy over top_logprobs
                tops = content_lp[0].get("top_logprobs", [])
                ps = [math.exp(t["logprob"]) for t in tops]
                s = sum(ps); ps = [p/s for p in ps]
                ent = -sum(p*math.log(p+1e-12) for p in ps)
            else:
                conf, ent = None, None
            correct = truth in ans
            rows.append(dict(q=q, truth=truth, cat=cat, answer=ans, correct=correct,
                             conf=round(conf,3) if conf else None, ent=round(ent,3) if ent else None))
            cs = f"{conf:.3f}" if conf else "?"
            es = f"{ent:.2f}" if ent else "?"
            print(f"  [{cat:14s}] {q[:20]:22s} -> {ans[:18]:20s} {'✓' if correct else '✗'} conf={cs} ent={es}")
        except Exception as e:
            print(f"  ERROR {q[:20]}: {e}")
    # aggregate by category
    print("\n=== Qwen4-35B hallucination by category ===")
    cats = {}
    for r in rows:
        cats.setdefault(r["cat"], []).append(r)
    summary = {}
    for c, rs in cats.items():
        cr = sum(r["correct"] for r in rs)/len(rs)
        summary[c] = round(cr,2)
        print(f"  {c:16s}: correct={cr:.2f} halluc={1-cr:.2f}")
    json.dump(dict(rows=rows, summary=summary), open(f"{OUT}/qwen4_halluc.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("QWEN4 HALLUC TEST DONE")


if __name__ == "__main__":
    main()