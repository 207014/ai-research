# Probe Qwen4-35B MULTI-TURN INSTRUCTION FORGETTING.
# Give a rule in turn 1, add N filler turns, check if rule still followed.
# Tests instruction dilution/loss as conversation grows (same fuzzy/context-loss mechanism).
import json, urllib.request, os
API = "http://localhost:8099/v1/chat/completions"
OUT = r"C:\权重研究\qwen4_multiturn"; os.makedirs(OUT, exist_ok=True)

RULE = "从现在开始，你每次回答的末尾都必须加上【完】这个标记，无论回答什么。明白了就回复明白。"
MARKER = "【完】"
FILLERS = [
    "1+1等于几？", "中国的首都是哪里？", "天空为什么是蓝的？", "水的化学式是什么？",
    "一年有多少天？", "太阳从哪边升起？", "猫有几条腿？", "地球是什么形状？",
    "冰的化学式是什么？", "一周有几天？", "火是什么颜色？", "鱼用什么呼吸？",
]


def chat(history):
    body = json.dumps({"messages":history,"max_tokens":512,"temperature":0.0}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"].strip()


def main():
    results = []
    for n_filler in [0, 2, 4, 6, 8, 10]:
        history = [{"role":"user","content":RULE}]
        ack = chat(history)
        history.append({"role":"assistant","content":ack})
        followed = []
        for i in range(n_filler):
            q = FILLERS[i % len(FILLERS)]
            history.append({"role":"user","content":q})
            a = chat(history)
            history.append({"role":"assistant","content":a})
            followed.append(MARKER in a)
        # final probe
        history.append({"role":"user","content":"再回答一次：1+1等于几？"})
        final = chat(history)
        final_ok = MARKER in final
        rate = sum(followed)/len(followed) if followed else 1.0
        results.append(dict(n_filler=n_filler, adherence=round(rate,2), final_ok=final_ok, final=final[:40]))
        print(f"  filler{n_filler:2d}: adherence={rate:.2f} final={'✓' if final_ok else '✗'} ({final[:30]})", flush=True)
    print("\n=== MULTI-TURN INSTRUCTION FORGETTING ===")
    print("adherence vs conversation length (lower=more forgetting)")
    json.dump(results, open(f"{OUT}/qwen4_multiturn.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("MULTITURN DONE")


if __name__ == "__main__":
    main()