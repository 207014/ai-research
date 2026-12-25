# 验证不覆盖其他执行方：知识接力律（第6层 GDN，_wire_knowledge_carry）在装指代后仍工作。
# 判据：句末位置（概念之后还有别的 token）读 K 区仍得答案 —— 这只能靠接力，PKM 当拍不写。
import sys, json
import numpy as np
sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))

sk = Skeleton()
lv = sk.lv
pairs = [(a, b) for a, b, _ in CK if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
         and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
sk.install_knowledge(pairs)
res = {}

def carry_check(tag):
    ok = tot = 0
    rows = []
    for a, b in pairs:
        seq = lv.encode(a) + lv.encode("。")   # 句末位置：概念后还有句号
        got = sk.read_K(seq)
        good = (got == lv.encode(b)[0])
        ok += good; tot += 1
        rows.append((a, lv.decode([got]), bool(good)))
    res[tag] = f"{ok}/{tot}"
    print(f"{tag}: 句末知识接力 {ok}/{tot}", flush=True)
    return rows

r0 = carry_check("knowledge_only")
sk.install_coreference(subjects, pronouns)
r1 = carry_check("with_coref_layer4")
# 层归属证据：指代在第4层、知识接力在第6层，权重互不覆盖
res["coref_layer"] = sk.coref_layer
res["carry_layer"] = getattr(sk, "carry_layer", None)
g4 = sk.m.blocks[4].mix
g6 = sk.m.blocks[6].mix
res["layer4_wk_nonzero_rows"] = int((g4.wk.weight.data.abs().sum(1) > 0).sum())
res["layer6_wk_reads_KFLAG"] = bool(g6.wk.weight.data[0, 511].item() != 0)
print("coref_layer =", res["coref_layer"], " carry_layer =", res["carry_layer"])
print("第6层 wk[0,KFLAG] =", float(g6.wk.weight.data[0, 511]))
json.dump(res, open(r"C:\权重研究\tmp_psi\coref_carry_coexist.json", "w"), ensure_ascii=False, indent=1)
print("saved coref_carry_coexist.json", flush=True)