# Psi-lang: solve the WHOLE-WORD vs FRAGMENT bottleneck in Qwen BPE vocab.
# Signals: leading-space (word-initial marker), surface form, embedding norm, corpus word-boundary stats.
# Output: clean whole-word list -> drives generation/dialogue at scale (tens of thousands of words).
import os, json, re
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import Counter

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\wordseg"; os.makedirs(OUT, exist_ok=True)

# corpus for word-boundary statistics (diverse Chinese + English)
CORPUS = """
北京 上海 广州 深圳 杭州 南京 成都 武汉 西安 重庆 天津 苏州 长沙 郑州 青岛 大连
猫 狗 鸟 鱼 老虎 狮子 马 牛 羊 兔 鸡 鸭 鹅 猪 狼 熊 猴 蛇 鼠 鹿
苹果 香蕉 葡萄 西瓜 米饭 面条 面包 牛奶 鸡蛋 牛肉 猪肉 蔬菜 水果 豆腐 饺子
孔子 李白 杜甫 白居易 妈妈 爸爸 老师 学生 医生 律师 工程师 科学家 作家 画家
红色 蓝色 绿色 黄色 白色 黑色 紫色 橙色 粉色 灰色 棕色 金色 银色
春天 夏天 秋天 冬天 今天 明天 昨天 早上 晚上 中午 现在 未来 过去
跑步 游泳 读书 写字 唱歌 跳舞 画画 做饭 睡觉 工作 学习 思考 说话 走路
中国 美国 日本 韩国 法国 德国 英国 俄罗斯 加拿大 澳大利亚 意大利 西班牙
the quick brown fox jumps over lazy dog apple banana orange grape fruit
machine learning artificial intelligence research computer science programming
def import class return function variable constant string integer boolean
hello goodbye thanks please sorry welcome morning evening night today tomorrow
city country animal plant flower tree mountain river ocean sky cloud rain snow
""".split()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    emb = model.model.embed_tokens.weight.detach().numpy()
    norms = np.linalg.norm(emb, axis=1)
    V = len(tok)
    print(f"vocab {V}", flush=True)

    # inspect word-boundary encoding: how does Qwen mark word starts?
    print("\n=== token structure inspection ===")
    for w in ["apple", " apple", "horizontal", "北京", "北京是"]:
        ids = tok.encode(w, add_special_tokens=False)
        print(f"  {w!r:14s} -> {[tok.decode([i]) for i in ids]}")

    # corpus word-boundary statistics
    text = " ".join(CORPUS)
    ids = tok.encode(text, add_special_tokens=False)
    # word start = token preceded by space in original (approx: token whose decode starts with space or follows space)
    start_count = Counter(); total_count = Counter()
    decoded = [tok.decode([i]) for i in ids]
    for j, i in enumerate(ids):
        total_count[i] += 1
        # word-initial if decoded token starts with space OR previous token ends with space/punct
        t = decoded[j]
        prev = decoded[j - 1] if j > 0 else " "
        if t.startswith(" ") or prev.endswith(" ") or j == 0:
            start_count[i] += 1

    # classify whole words
    vocab_set = set(tok.decode([i]) for i in range(V))   # for space-variant lookup
    whole_words = []; fragments = []
    stats = Counter()
    for i in range(V):
        t = tok.decode([i])
        if not t or "\ufffd" in t:
            stats["byte_fallback"] += 1; continue
        norm = norms[i]
        is_cjk = bool(re.fullmatch(r"[\u4e00-\u9fff]{1,3}", t))
        is_en_wordinit = bool(re.fullmatch(r" [a-zA-Z]{2,}", t))
        is_en_clean = bool(re.fullmatch(r"[a-zA-Z]{2,}", t))
        is_digit = bool(re.fullmatch(r"[0-9]", t))
        whole = False
        if is_digit:
            whole = True; stats["digit"] += 1
        elif is_cjk and norm > 0.4:
            whole = True; stats["cjk_whole"] += 1
        elif is_en_wordinit and norm > 0.3:
            whole = True; stats["en_wordinit"] += 1
        elif is_en_clean and norm > 0.4 and (" " + t) in vocab_set:
            # whole word iff it has a word-initial (leading-space) variant -> excludes suffixes
            whole = True; stats["en_clean"] += 1
        else:
            stats["fragment"] += 1
        if whole:
            whole_words.append(t.strip())
        else:
            fragments.append(t)

    print(f"\n=== classification ===")
    for k, n in stats.most_common():
        print(f"  {k:16s} {n}")
    print(f"\nWHOLE WORDS: {len(whole_words)}  FRAGMENTS: {len(fragments)}")

    # HIGH-PRECISION content words for generation (exclude suffixes/short morphemes)
    SUFFIX = ("ing","ion","tion","sion","ed","er","es","ent","ant","ment","ness","ly","able","ible",
              "ance","ence","ity","ty","ful","less","ous","ive","ation","al","ic","ish","hood","ship")
    content_en = [w for w in whole_words if re.fullmatch(r"[a-zA-Z]{4,}", w)
                  and not w.lower().endswith(SUFFIX) and w.lower() not in
                  {"this","that","with","from","have","were","been","their","which","would","there"}]
    content_cjk = [w for w in whole_words if re.fullmatch(r"[\u4e00-\u9fff]{2,3}", w)]
    content = content_en + content_cjk
    print(f"\n=== HIGH-PRECISION content words (for generation) ===")
    print(f"  English {len(content_en)}: {content_en[:15]}")
    print(f"  CJK {len(content_cjk)}: {content_cjk[:15]}")
    print(f"  TOTAL clean content words: {len(content)}")

    # generation test driven by extracted real content words
    import random
    random.seed(0)
    animals = [w for w in content_cjk if w in ["老虎","狮子","熊猫","猴子","大象","长颈鹿","斑马","袋鼠"]]
    cities = [w for w in content_cjk if w in ["北京","上海","广州","深圳","杭州","南京","成都","武汉"]]
    print(f"\n=== generation driven by extracted words ===")
    gen = []
    for _ in range(8):
        if cities:
            gen.append(f"{random.choice(cities)}是一个城市。")
        if animals:
            gen.append(f"{random.choice(animals)}是一种动物。")
    for s in gen[:10]:
        print(f"  {s}")
    json.dump(dict(whole_words=whole_words, n_whole=len(whole_words), n_fragment=len(fragments),
                   stats=dict(stats), content_words=content, n_content=len(content), generated=gen),
              open(f"{OUT}/wordseg.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\nsaved -> {OUT}/wordseg.json")
    print("WORDSEG DONE")


if __name__ == "__main__":
    main()