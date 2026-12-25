# [对话 v2] 归纳头驱动自由理解
# Psi-lang RICH DIALOGUE: circuit-driven free understanding via hand-written induction head.
# Response determined by IN-CONTEXT pattern (induction circuit), not hardcoded intent rules.
# Same "问 X 答 ?" frame, different context -> different response (free, context-driven).
import os, json
import torch
import sys
sys.path.insert(0, r"C:\权重研究\tools")
from psi_induction import HandInduction

torch.set_num_threads(8)
OUT = r"C:\权重研究\dialogue2"; os.makedirs(OUT, exist_ok=True)


def run_dialogue(words, contexts):
    w2i = {w: i for i, w in enumerate(words)}
    V = len(words); T = 40
    m = HandInduction(V, T)
    results = []
    with torch.no_grad():
        for ctx in contexts:
            toks = torch.tensor([w2i[w] for w in ctx])
            logits = m(toks[None])
            pred = int(logits[0, -1].argmax())
            results.append((ctx, words[pred]))
    return results


def main():
    words = ["问", "答", "北京", "上海", "广州", "莫斯科", "城市",
             "猫", "狗", "老虎", "动物", "苹果", "香蕉", "食物",
             "1", "2", "3", "数字", "红色", "蓝色", "颜色"]
    # different in-context patterns -> induction learns response from context (no rules)
    contexts = [
        ["问","北京","答","城市","问","上海","答","城市","问","广州","答"],   # -> 城市
        ["问","猫","答","动物","问","狗","答","动物","问","老虎","答"],       # -> 动物
        ["问","苹果","答","食物","问","香蕉","答","食物","问","苹果","答"],   # -> 食物
        ["问","1","答","数字","问","2","答","数字","问","3","答"],           # -> 数字
        ["问","红色","答","颜色","问","蓝色","答","颜色","问","红色","答"],   # -> 颜色
    ]
    print("=== RICH DIALOGUE: induction-driven free understanding ===")
    print("(same '问 X 答 ?' frame; response learned from context, not rules)\n")
    results = run_dialogue(words, contexts)
    expected = ["城市", "动物", "食物", "数字", "颜色"]
    ok = 0
    out = []
    for (ctx, pred), exp in zip(results, expected):
        good = pred == exp
        ok += good
        ctx_str = " ".join(ctx)
        print(f"  上下文: {ctx_str}")
        print(f"  模型答: {pred}  (期望 {exp}) {'OK' if good else 'X'}\n")
        out.append(dict(context=ctx, predicted=pred, expected=exp, correct=good))
    print(f"=== {ok}/{len(contexts)} context-driven responses correct ===")
    print("induction circuit learns dialogue pattern from context -> free understanding (no intent rules)")
    json.dump(out, open(f"{OUT}/dialogue2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RICH DIALOGUE DONE")


if __name__ == "__main__":
    main()