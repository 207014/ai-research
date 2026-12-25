# Psi-lang: BATCH MLP knowledge map — understand how knowledge distributes across layers.
# Categorized corpus -> map each MLP neuron to its dominant detected category.
# Reveals knowledge storage layout: which layers store which knowledge types (搞透知识存储).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import Counter, defaultdict

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\mlp_map"; os.makedirs(OUT, exist_ok=True)

CORPUS = {
    "number": "1 2 3 4 5 6 7 8 9 10 100 2024 3.14 1+1=2 3*4=12 100 200 300 50 60 70 80 90",
    "animal": "猫 狗 鸟 鱼 老虎 狮子 马 牛 羊 兔 鸡 鸭 熊猫 大象 狼 熊 猴 蛇 cat dog bird fish lion tiger",
    "city": "北京 上海 广州 深圳 杭州 南京 成都 武汉 Paris London Tokyo Berlin 纽约 莫斯科 西安 重庆",
    "code": "def import class return function var const print for while if else import numpy def foo return x",
    "color": "红色 蓝色 绿色 黄色 白色 黑色 紫色 red blue green yellow white black purple orange",
    "food": "苹果 米饭 面包 面条 牛奶 鸡蛋 牛肉 香蕉 葡萄 西瓜 apple rice bread milk egg banana",
    "person": "孔子 李白 杜甫 妈妈 爸爸 老师 学生 医生 律师 Putin Trump 白居易 牛顿 爱因斯坦",
    "country": "中国 美国 日本 韩国 法国 德国 英国 俄罗斯 加拿大 巴西 China USA Japan France Germany",
    "verb": "跑 跳 走 吃 喝 看 听 说 读 写 唱 画 run jump walk eat drink read write sing play",
    "nature": "太阳 月亮 山 河 海 云 雨 雪 风 雷 火 水 sun moon mountain river ocean cloud rain snow",
}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    nL = model.config.num_hidden_layers
    inter = model.config.intermediate_size

    # tokenize each category, record category per token position
    cat_tokens = {}
    for cat, text in CORPUS.items():
        ids = tok(text, return_tensors="pt").input_ids[0]
        cat_tokens[cat] = ids

    # capture MLP activations per layer per category
    acts = {}
    hooks = []
    for li in range(nL):
        def mk(li):
            def hook(mod, args):
                acts[li] = args[0].detach()[0]   # [T, inter]
            return hook
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))

    # for each layer, each neuron: mean activation per category -> dominant category
    neuron_cat = {li: {} for li in range(nL)}
    cat_act = {li: {} for li in range(nL)}
    with torch.no_grad():
        for cat, ids in cat_tokens.items():
            acts.clear()
            model(ids[None])
            for li in range(nL):
                a = acts[li].mean(dim=0)   # [inter] mean over category tokens
                cat_act[li][cat] = a
    for h in hooks:
        h.remove()

    # assign each neuron to dominant category (if selective)
    layer_cat_count = {}
    for li in range(nL):
        cats = list(CORPUS.keys())
        M = torch.stack([cat_act[li][c] for c in cats])   # [n_cat, inter]
        dom = M.argmax(dim=0)                              # [inter]
        dom_val = M.max(dim=0).values
        mean_val = M.mean(dim=0)
        selective = dom_val > mean_val * 1.5               # neuron prefers a category
        counts = Counter()
        for n in range(inter):
            if selective[n]:
                counts[cats[int(dom[n])]] += 1
        layer_cat_count[li] = dict(counts)

    print("=== MLP KNOWLEDGE MAP: selective neurons per category per layer ===")
    cats = list(CORPUS.keys())
    print(f"{'layer':>5s} " + " ".join(f"{c[:6]:>7s}" for c in cats))
    for li in range(nL):
        row = layer_cat_count[li]
        print(f"L{li:2d}  " + " ".join(f"{row.get(c,0):7d}" for c in cats))
    # total per category across layers
    totals = Counter()
    for li in range(nL):
        totals.update(layer_cat_count[li])
    print("\ntotal selective neurons per category:")
    for c, n in totals.most_common():
        print(f"  {c:10s} {n}")
    json.dump(dict(layer_cat_count={str(k): v for k, v in layer_cat_count.items()}, totals=dict(totals)),
              open(f"{OUT}/mlp_map.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nMLP KNOWLEDGE MAP DONE")


if __name__ == "__main__":
    main()