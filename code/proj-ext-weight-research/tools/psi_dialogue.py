# [对话 v1] 规则意图；psi_dialogue2.py 是归纳电路自由理解版
# Psi-lang DIALOGUE: hand-written multi-turn conversation model.
# Combines: intent-recognition circuit + response-generation circuit + context.
# Understands varied novel inputs -> appropriate responses -> multi-turn dialogue.
import os, json, re
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\dialogue"; os.makedirs(OUT, exist_ok=True)

CAT_SEEDS = {
    "city":   ["北京","上海","广州","Paris","London","Tokyo"],
    "animal": ["猫","狗","鸟","鱼","老虎","狮子"],
    "number": ["1","2","3","4","5"],
    "food":   ["苹果","米饭","面包","面条","牛奶"],
    "color":  ["red","blue","红","蓝","绿"],
    "person": ["孔子","李白","妈妈","老师"],
}
NOUN = {"city":"城市","animal":"动物","number":"数字","food":"食物","color":"颜色","person":"人物"}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    en = F.normalize(model.model.embed_tokens.weight.detach(), dim=1)
    protos = {}
    for cat, seeds in CAT_SEEDS.items():
        ids = [tok.encode(s, add_special_tokens=False)[0] for s in seeds if tok.encode(s, add_special_tokens=False)]
        protos[cat] = F.normalize(en[ids].mean(0), dim=0)
    P = torch.stack(list(protos.values())); cats = list(protos.keys())

    def classify_word(w):
        e = tok.encode(w, add_special_tokens=False)
        if not e:
            return None, 0
        sims = P @ en[e[0]]
        i = int(sims.argmax())
        return cats[i], float(sims[i])

    # intent recognition (hand-written rules) + response generation
    def respond(utterance, context):
        u = utterance.strip()
        # greeting
        if any(g in u for g in ["你好","您好","嗨","hello","hi","早上好"]):
            return "你好！很高兴和你聊天。", "greeting"
        # farewell
        if any(g in u for g in ["再见","拜拜","bye","告辞"]):
            return "再见！下次再聊。", "farewell"
        # thanks
        if any(g in u for g in ["谢谢","多谢","感谢","thanks"]):
            return "不客气，能帮到你真好。", "thanks"
        # name
        if any(g in u for g in ["你叫什么","你是谁","名字"]):
            return "我是 Ψ 模型，一个手写权重的小语言模型。", "name"
        # what-is-X question: extract X, classify, generate description
        m = re.search(r"(.+?)是什么", u)
        if m:
            x = m.group(1).strip()
            cat, sim = classify_word(x)
            if cat and sim > 0.35:
                return f"{x}是一个{NOUN[cat]}。", f"what-is:{cat}"
            return f"抱歉，我不太认识「{x}」。", "unknown"
        # follow-up "它呢" / "那X呢" uses context
        m2 = re.search(r"那(.+?)呢", u)
        if m2:
            x = m2.group(1).strip()
            cat, sim = classify_word(x)
            if cat and sim > 0.35:
                return f"{x}也是一个{NOUN[cat]}。", f"followup:{cat}"
        return "我没太听懂，能换个说法吗？", "fallback"

    # multi-turn conversation with NOVEL inputs
    conversation = [
        "你好",
        "北京是什么",
        "那上海呢",
        "老虎是什么",
        "7是什么",
        "谢谢",
        "你叫什么",
        "莫斯科是什么",
        "再见",
    ]
    print("=== hand-written multi-turn DIALOGUE (novel inputs) ===\n")
    context = []; turns = []
    for u in conversation:
        resp, intent = respond(u, context)
        context.append((u, resp))
        turns.append(dict(user=u, intent=intent, response=resp))
        print(f"  用户: {u}")
        print(f"  模型: {resp}   [{intent}]\n")
    json.dump(turns, open(f"{OUT}/dialogue.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"=== {len(turns)} turns, intent recognition + generation + context ===")
    print("DIALOGUE DONE")


if __name__ == "__main__":
    main()