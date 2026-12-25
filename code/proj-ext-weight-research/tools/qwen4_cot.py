# Capture & analyze big Qwen4-35B chain-of-thought, compare with small Qwen2.5-0.5B.
# Big model: explicit reasoning_content. Small model: no explicit CoT (implicit layer thinking).
import os, json, re, urllib.request
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
OUT = r"C:\权重研究\cot_compare"; os.makedirs(OUT, exist_ok=True)

PROBLEMS = [
    ("一个房间3只猫，每只猫看到2只猫，房间共几只猫？", "3"),
    ("17乘23等于多少？", "391"),
    ("小明比小红高，小红比小刚高，谁最矮？", "小刚"),
    ("3加5乘2等于多少？", "13"),
]


def big_query(q):
    body = json.dumps({"messages":[{"role":"user","content":q}],
                       "max_tokens":1500,"temperature":0.0,"reasoning_effort":"high"}).encode()
    req = urllib.request.Request("http://localhost:8099/v1/chat/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=180).read())
    msg = r["choices"][0]["message"]
    return msg.get("reasoning_content",""), msg.get("content","")


def analyze_cot(cot):
    return dict(
        length=len(cot),
        lines=len([l for l in cot.splitlines() if l.strip()]),
        has_steps=bool(re.search(r"(\d+[\.、]|step|第.步|首先|然后|最后|因为|所以)", cot, re.I)),
        has_self_check=bool(re.search(r"(验证|检查|wait|不对|重新|confirm|check|等等)", cot, re.I)),
        language="zh" if re.search(r"[\u4e00-\u9fff]", cot) else "en",
        math_symbols=len(re.findall(r"[+\-×÷=∫Σ]", cot)),
    )


def main():
    results = []
    for q, truth in PROBLEMS:
        cot, ans = big_query(q)
        a = analyze_cot(cot)
        correct = truth in ans
        results.append(dict(q=q, truth=truth, answer=ans[:60], correct=correct,
                            cot_analysis=a, cot_preview=cot[:400]))
        print(f"\n=== {q} (truth={truth}) ===")
        print(f"  answer: {ans[:50]} {'✓' if correct else '✗'}")
        print(f"  CoT: len={a['length']} lines={a['lines']} steps={a['has_steps']} self_check={a['has_self_check']} lang={a['language']}")
        print(f"  CoT preview: {cot[:250]}")
    json.dump(results, open(f"{OUT}/big_cot.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nBIG COT CAPTURED")


if __name__ == "__main__":
    main()