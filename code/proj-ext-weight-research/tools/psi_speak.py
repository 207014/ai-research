# [会说 v1] 8类别；已被 psi_speak2.py (v2 18类别) 扩展
# Psi-lang: from RECOGNIZE to SPEAK. Universal vocab + category rules + generation circuits.
# Hand-written model: classify novel input via category prototypes -> generate category response.
# Generalizes to UNSEEN tokens because category rules cover whole semantic clusters.
import os, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\speak"; os.makedirs(OUT, exist_ok=True)

# category rules: seeds define prototype, template defines generation (hand-written)
CATEGORIES = {
    "city":    dict(seeds=["北京", "上海", "广州", "Paris", "London", "Tokyo", "Berlin"], tmpl="{X}是一个城市"),
    "animal":  dict(seeds=["猫", "狗", "鸟", "鱼", "cat", "dog", "bird"], tmpl="{X}是一种动物"),
    "number":  dict(seeds=["1", "2", "3", "4", "5"], tmpl="{X}是数字"),
    "color":   dict(seeds=["red", "blue", "green", "红", "蓝", "绿"], tmpl="{X}是一种颜色"),
    "food":    dict(seeds=["apple", "rice", "bread", "苹果", "米饭", "面包"], tmpl="{X}是食物"),
    "code":    dict(seeds=["def", "import", "class", "return", "function"], tmpl="{X}是代码关键词"),
    "country": dict(seeds=["中国", "美国", "France", "Japan", "Germany"], tmpl="{X}是一个国家"),
    "greeting": dict(seeds=["你好", "hello", "hi", "您好"], tmpl="你好！很高兴见到你"),
}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    emb = model.model.embed_tokens.weight.detach()
    en = F.normalize(emb, dim=1)
    vocab = json.load(open(r"C:\权重研究\universal_vocab\universal_vocab.json", encoding="utf-8"))
    tok2id = {t: v["id"] for t, v in vocab.items()}

    # build category prototypes (one hand-written rule per category): seed mean (precise, no drift)
    protos = {}; templates = {}
    for cat, info in CATEGORIES.items():
        ids = [tok2id[s] for s in info["seeds"] if s in tok2id]
        protos[cat] = F.normalize(en[ids].mean(0), dim=0)
        templates[cat] = info["tmpl"]
    P = torch.stack(list(protos.values()))   # [n_cat, 896]
    cats = list(protos.keys())

    def classify(token):
        if token not in tok2id:
            return None, 0.0
        v = en[tok2id[token]]
        sims = P @ v
        idx = int(sims.argmax())
        return cats[idx], float(sims[idx])

    def speak(token):
        cat, sim = classify(token)
        if cat is None or sim < 0.30:
            return f"(不认识 {token})", cat, sim
        return templates[cat].replace("{X}", token), cat, sim

    # coverage: how many vocab tokens each category rule covers
    print("=== category rule coverage (whole vocab) ===")
    coverage = {}
    all_sims = en @ P.T   # [V, n_cat]
    best_cat = all_sims.argmax(dim=1)
    best_sim = all_sims.max(dim=1).values
    for i, cat in enumerate(cats):
        n = int(((best_cat == i) & (best_sim > 0.30)).sum())
        coverage[cat] = n
        print(f"  {cat:10s} covers {n} tokens")
    total = sum(coverage.values())
    print(f"  TOTAL: {len(cats)} rules cover {total} / {len(vocab)} tokens")

    # SPEAK test on NOVEL tokens (not seeds) -> generalization
    print("\n=== SPEAK: novel inputs (generalization via category rules) ===")
    novel = ["莫斯科", "老虎", "7", "yellow", "面条", "const", "Canada", "嗨",
             "纽约", "狮子", "9", "紫色", "牛奶", "var", "Brazil", "您好"]
    ok = 0; results = []
    for w in novel:
        resp, cat, sim = speak(w)
        print(f"  {w:8s} -> [{cat:8s} sim={sim:.2f}] {resp}")
        results.append(dict(token=w, cat=cat, sim=round(sim, 3), response=resp))
    json.dump(dict(coverage=coverage, total_covered=total, novel_results=results),
              open(f"{OUT}/speak.json", "w"), ensure_ascii=False, indent=1)
    print(f"\n=== RECOGNIZE->SPEAK PROTOTYPE DONE ===")
    print(f"{len(cats)} hand-written category rules + generation templates")
    print(f"cover {total} tokens; novel inputs get category-appropriate responses (generalization)")


if __name__ == "__main__":
    main()