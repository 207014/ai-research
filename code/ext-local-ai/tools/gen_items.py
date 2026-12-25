# -*- coding: utf-8 -*-
"""K4 泛化能力测试题集生成器（零污染设计：全部用虚构符号 + 随机种子）
输出：C:/本地AI/spec/gen/items_<T>.jsonl  每类 50 条
形式：全部是"给前缀，预测下一个 token"（基座 LM 口径，不是指令口径）"""
import json, random, string
from pathlib import Path

OUT = Path(r"C:\本地AI\spec\gen"); OUT.mkdir(parents=True, exist_ok=True)
SYM = list("▲●■◆★☆◇○□△▽")   # 去掉 ▼（不在 24000 词表内）
LET = list("abcdefghijklmnopqrstuvwxyz")

def w(name, rows):
    p = OUT / ("items_%s.jsonl" % name)
    with p.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r["id"] = "%s-%03d" % (name, i + 1); r["test"] = name
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("  %-4s %d 条 -> %s" % (name, len(rows), p.name))

def pairs(rng, n, pool):
    ks = rng.sample(pool, n); vs = rng.sample(LET, n)
    return list(zip(ks, vs))

# T1 归纳/复制：给 n 对映射，问其中一对（测"从上下文学会映射"）
def t1(rng, n=50):
    rows = []
    for _ in range(n):
        np_ = rng.choice([3, 4])
        pr = pairs(rng, np_, SYM)
        q = rng.randrange(np_)
        prompt = " ".join("%s=%s" % (k, v) for k, v in pr) + " " + pr[q][0] + "="
        rows.append({"prompt": prompt, "expect": pr[q][1],
                     "candidates": [v for _, v in pr], "k": np_})
    return rows

# T2 长度外推：同一规则，例数 k=1,2,4,8 → 准确率曲线
def t2(rng, n=48):
    rows = []
    for k in (1, 2, 4, 8):
        for _ in range(n // 4):
            pr = pairs(rng, k, SYM)
            q = rng.randrange(k)
            prompt = " ".join("%s=%s" % (a, b) for a, b in pr) + " " + pr[q][0] + "="
            rows.append({"prompt": prompt, "expect": pr[q][1],
                         "candidates": [v for _, v in pr], "k": k})
    return rows

# T3 少样本迁移（举一反三核心）：隐含规则"字母后移2位"，给 0/1/3/5 例
def t3(rng, n=48):
    rows = []
    shift = 2
    def nxt(c): return chr((ord(c) - 97 + shift) % 26 + 97)
    for k in (0, 1, 3, 5):
        for _ in range(n // 4):
            keys = rng.sample(LET, k + 1)
            ex = keys[:k]; q = keys[k]
            prompt = (" ".join("%s>%s" % (c, nxt(c)) for c in ex) + " " if ex else "") + q + ">"
            rows.append({"prompt": prompt, "expect": nxt(q),
                         "candidates": [nxt(x) for x in keys], "k": k, "rule": "shift+2"})
    return rows

# T4 跨域迁移：同一"键值对"规律，换三个键域（符号/字母/数字）
def t4(rng, n=48):
    rows = []; doms = ["sym", "let", "num"]
    for d in doms:
        key_pool = SYM if d == "sym" else (LET if d == "let" else list("0123456789"))
        for _ in range(n // 3):
            kk = rng.sample(key_pool, 3); vv = rng.sample(LET, 3)
            q = rng.randrange(3)
            prompt = " ".join("%s=%s" % (a, b) for a, b in zip(kk, vv)) + " " + kk[q] + "="
            rows.append({"prompt": prompt, "expect": vv[q], "candidates": vv, "domain": d})
    return rows

# T5 反事实分辨：同一提示问两处，两处都对才算对（防止只记住一个）
def t5(rng, n=50):
    rows = []
    for _ in range(n):
        pr = pairs(rng, 3, SYM); i, j = rng.sample(range(3), 2)
        base = " ".join("%s=%s" % (k, v) for k, v in pr) + " "
        rows.append({"prompt": base + pr[i][0] + "=", "expect": pr[i][1],
                     "candidates": [v for _, v in pr], "pair_second": base + pr[j][0] + "=",
                     "expect_second": pr[j][1]})
    return rows

# T6 干扰抵抗：T1 的题 + 插入无关中文干扰句
def t6(rng, n=50):
    fill = ["今天天气不错", "会议改到下午三点", "服务器已经重启完毕", "这个函数需要重构",
            "记得更新依赖版本", "测试环境的数据是旧的"]
    rows = []
    for _ in range(n):
        pr = pairs(rng, 3, SYM); q = rng.randrange(3)
        body = " ".join("%s=%s" % (k, v) for k, v in pr)
        noise = "".join(rng.sample(fill, 2))
        rows.append({"prompt": body + " " + noise + " " + pr[q][0] + "=",
                     "expect": pr[q][1], "candidates": [v for _, v in pr],
                     "prompt_clean": body + " " + pr[q][0] + "=", "k": 3})
    return rows

print("[K4 题集生成] 输出目录:", OUT)
rng = random.Random(20260930)
w("T1", t1(rng))
w("T2", t2(rng))
w("T3", t3(rng))
w("T4", t4(rng))
w("T5", t5(rng))
w("T6", t6(rng))
print("[完成] 全部为虚构符号/随机映射 -> 预训练污染在原理上不可能")
