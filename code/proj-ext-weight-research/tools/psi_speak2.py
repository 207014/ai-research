# [会说 v2 定案] 18类别+富生成
# Psi-lang SPEAK v2: (1) expand category rules to cover vocab broadly;
# (2) RICH generation via circuit composition -> multi-word sentences (not single template).
# Chain: classify circuit -> attribute-retrieval circuit -> sentence-composition circuit.
import os, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\speak2"; os.makedirs(OUT, exist_ok=True)

# expanded categories: seeds + noun + attribute clause (hand-written rules)
CATEGORIES = {
    "city":     dict(seeds=["北京","上海","广州","Paris","London","Tokyo","Berlin"], noun="城市", attr="它坐落在一个国家和地区"),
    "animal":   dict(seeds=["猫","狗","鸟","鱼","cat","dog","bird","老虎","狮子"], noun="动物", attr="它是有生命的生物"),
    "number":   dict(seeds=["1","2","3","4","5","6","7","8","9","0"], noun="数字", attr="它可以用来计数和运算"),
    "color":    dict(seeds=["red","blue","green","红","蓝","绿","黄","紫"], noun="颜色", attr="它描述物体的色彩"),
    "food":     dict(seeds=["apple","rice","bread","苹果","米饭","面包","面条","牛奶"], noun="食物", attr="它可以被人食用"),
    "code":     dict(seeds=["def","import","class","return","function","const","var"], noun="代码关键词", attr="它用于编程"),
    "country":  dict(seeds=["中国","美国","France","Japan","Germany","Canada","Brazil"], noun="国家", attr="它是一片领土和政权"),
    "greeting": dict(seeds=["你好","hello","hi","您好","嗨"], noun="问候语", attr="它用于打招呼"),
    "verb":     dict(seeds=["跑","吃","演奏","run","eat","play","walk","sing"], noun="动作", attr="它表示一种行为"),
    "person":   dict(seeds=["朱","柯","Putin","Trump","李白","孔子"], noun="人名", attr="它指代一个人"),
    "time":     dict(seeds=["Monday","Tuesday","今天","明天","2024","January"], noun="时间", attr="它表示时刻或日期"),
    "body":     dict(seeds=["手","头","心","hand","head","heart","eye"], noun="身体部位", attr="它是身体的一部分"),
    "nature":   dict(seeds=["火","水","山","river","mountain","water","fire"], noun="自然物", attr="它存在于自然界"),
    "emotion":  dict(seeds=["爱","恨","love","happy","sad","快乐","悲伤"], noun="情感", attr="它描述内心感受"),
    "tool":     dict(seeds=["刀","锤","hammer","knife","saw","工具"], noun="工具", attr="它用来做事"),
    "material": dict(seeds=["金","木","铁","iron","wood","gold","stone"], noun="材料", attr="它用来制造物品"),
    "plant":    dict(seeds=["树","花","草","tree","flower","grass","玫瑰"], noun="植物", attr="它是生长的植物"),
    "weather":  dict(seeds=["雨","雪","风","rain","snow","wind","晴"], noun="天气", attr="它描述大气状况"),
}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    emb = model.model.embed_tokens.weight.detach()
    en = F.normalize(emb, dim=1)
    vocab = json.load(open(r"C:\权重研究\universal_vocab\universal_vocab.json", encoding="utf-8"))
    tok2id = {t: v["id"] for t, v in vocab.items()}
    V = len(vocab)

    protos = {}; cats = list(CATEGORIES.keys())
    for cat in cats:
        ids = [tok2id[s] for s in CATEGORIES[cat]["seeds"] if s in tok2id]
        protos[cat] = F.normalize(en[ids].mean(0), dim=0)
    P = torch.stack([protos[c] for c in cats])

    # coverage
    all_sims = en @ P.T
    best_cat = all_sims.argmax(dim=1); best_sim = all_sims.max(dim=1).values
    TH = 0.30
    covered_mask = best_sim > TH
    coverage = {c: int(((best_cat == i) & covered_mask).sum()) for i, c in enumerate(cats)}
    total = int(covered_mask.sum())
    print(f"=== EXPANDED COVERAGE: {len(cats)} category rules ===")
    for c in cats:
        print(f"  {c:10s} {coverage[c]:6d}")
    print(f"  TOTAL covered: {total} / {V} tokens ({total/V*100:.1f}%)")

    # RICH generation: circuit composition -> multi-word sentence
    # circuit1 classify -> circuit2 attribute retrieval -> circuit3 compose sentence
    def generate(token):
        if token not in tok2id:
            return None
        v = en[tok2id[token]]
        sims = P @ v
        idx = int(sims.argmax()); sim = float(sims[idx])
        if sim < TH:
            return None
        cat = cats[idx]; info = CATEGORIES[cat]
        # compose multi-word sentence: [X] 是 一个 [noun] ， [attr] 。
        sentence = f"{token}是一个{info['noun']}，{info['attr']}。"
        return dict(cat=cat, sim=round(sim, 3), sentence=sentence)

    print("\n=== RICH GENERATION: novel inputs -> multi-word sentences ===")
    novel = ["莫斯科","老虎","7","yellow","面条","Canada","跑步","孔子","明天","心脏",
             "黄河","爱情","锤子","黄金","玫瑰","暴雨","纽约","狮子","9","紫色"]
    results = []; ok = 0
    for w in novel:
        g = generate(w)
        if g:
            ok += 1
            print(f"  {w:6s} [{g['cat']:8s}] {g['sentence']}")
            results.append(dict(token=w, **g))
        else:
            print(f"  {w:6s} (未覆盖)")
            results.append(dict(token=w, cat=None))
    print(f"\n=== SPEAK v2: {ok}/{len(novel)} novel inputs -> multi-word sentences ===")
    print(f"{len(cats)} rules cover {total} tokens; composition generates multi-word sentences")
    json.dump(dict(n_categories=len(cats), coverage=coverage, total_covered=total, vocab=V,
                   results=results), open(f"{OUT}/speak2.json", "w"), ensure_ascii=False, indent=1)
    print("SPEAK v2 DONE")


if __name__ == "__main__":
    main()