# -*- coding: utf-8 -*-
"""智能骨架证伪实验：设计内格式 vs 真实自然语言格式的退化曲线。

怀疑：满分成绩是否只因测试格式与分区由同一人一起设计（单token词+固定上下文）。
对照梯度（同一份知识、同一把尺子=整词token序列精确匹配；多token答案另列首token命中）：
  R0  旧回归口径原样复现（17对含重复、裸token、seed同旧脚本）
  G0  全量知识安装后，单token裸查询（基线，安装集扩大的影响单独可见）
  G1  +系词模板（中国的首都是 / 熊猫喜欢吃）；G1b 只加一个句号（最小扰动）
  G2  多token概念/答案，裸格式（隔离多token因素）；G2c 多token+系词
  G3  变格式（疑问句/冒号/换模板）；归纳加顿号句号；链用自然语言连接词
  G4  真实语料原句，零格式改造（CNewSum原生中文长文 + 手写科普）
失败形态：hit / first_token_only / echo(复读上文) / wrong(错词) / empty(零输出)，
另加写入/读出归因：not_written(安装格值!=答案emb，素材问题)、
route_miss_end(概念处选格对但句末选格错)、route_miss_concept(概念处选格已变)、
readout_fail(句末选格对但argmax错)。
不修改 tools/intelligence_skeleton.py；不加载35B。
"""
import sys, json, random, re, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton, A, B, O, K
from life.model.lib import TorchLibrary

ROOT = Path(r"C:\权重研究")
CK_PATH = ROOT / "reverse_35b" / "contextual_knowledge.json"
OUT_PATH = ROOT / "reverse_35b" / "skeleton_format_falsification.json"
CORPUS = [
    (r"D:\语料\四类预训练语料_最终整理\01_中文语料\01_基础语言主料\18_CNewSum_原生现代中文长文\CNewSum_训练集_仅文章正文.jsonl", "CNewSum_原生现代中文长文", 6000),
    (r"D:\语料\四类预训练语料_最终整理\01_中文语料\01_基础语言主料\01_手写高质量中文\06_科普说明.jsonl", "手写科普说明", 6000),
]
POOL_WORDS = ["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","太阳",
              "月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","沙漠"]

t0 = time.time()
CK = json.loads(CK_PATH.read_text(encoding="utf-8"))
sk = Skeleton()
lv = sk.lv

# 旧回归口径（含重复，双单token）
pairs_old = [(a, b) for a, b, _ in CK
             if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
             and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
# 全量唯一概念（同概念多答案取首次，与旧回归读法一致）
first_ans, cat_of = {}, {}
for a, b, c in CK:
    if a == "X" or b == "Y" or not lv.encode(a) or not lv.encode(b):
        continue
    if a not in first_ans:
        first_ans[a] = b
    cat_of.setdefault(a, c)
pairs_full = list(first_ans.items())
single_pairs = [(a, b) for a, b in pairs_full if len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
multi_pairs = [(a, b) for a, b in pairs_full if len(lv.encode(a)) > 1 or len(lv.encode(b)) > 1]
print(f"旧口径 {len(pairs_old)} 对；全量唯一概念 {len(pairs_full)}（单token {len(single_pairs)}，多token {len(multi_pairs)}）", flush=True)

trials, summary = [], {}

def rate(name, rows):
    rows = [r for r in rows if r]
    ok = sum(r["cls"].split("|")[0] in ("hit", "first_token_only") for r in rows)
    full = sum(r["cls"].split("|")[0] == "hit" for r in rows)
    forms = {}
    for r in rows:
        forms[r["cls"]] = forms.get(r["cls"], 0) + 1
    summary[name] = dict(n=len(rows), first_token_hit=ok, full_hit=full, forms=forms)
    print(f"{name}: 首token {ok}/{len(rows)} 整词 {full}/{len(rows)} 形态={forms}", flush=True)
    return rows

def classify(pred, exp, ctx_ids, out_norm):
    if out_norm < 1e-8:
        return "empty"
    if pred == exp[0]:
        return "first_token_only" if len(exp) > 1 else "hit"
    if pred in ctx_ids:
        return "echo"
    return "wrong"

# ---------- 写入/读出诊断（复刻 install 的捕获与选格，不改骨架文件） ----------
def set_install_diag():
    global pkm, n_sub, install_grid, install_val_ok, Vtab
    pkm = sk.m.blocks[5].ffn
    n_sub = sk.cfg.pkm_sub
    Vtab = pkm.values[0].weight.data.cpu().numpy()
    install_grid, install_val_ok = {}, {}
    for a, b in sk.knowledge_pairs:
        ia, ib = lv.encode(a), lv.encode(b)
        q, idx = capture_q(ia)
        g = int(idx[-1])
        install_grid[a] = g
        install_val_ok[a] = bool(np.linalg.norm(Vtab[g]) > 1e-9 and
                                 np.allclose(Vtab[g], sk.emb35[ib[0]], atol=1e-6))

def capture_q(ids):
    """真实前向一遍，取每个位置的 PKM 查询与选格。"""
    cap = {}
    _pf = pkm.forward
    def capf(x):
        xf = x.reshape(-1, sk.cfg.d)
        q = pkm.qn(pkm.wq(xf).view(-1, sk.cfg.pkm_heads, 2, sk.cfg.pkm_dq // 2))
        cap["q"] = q.detach().clone()
        idx, w, g = pkm.lookup(xf)
        cap["idx"] = idx.detach().clone()
        return _pf(x)
    pkm.forward = capf
    lib = TorchLibrary(card_dim=512, dtype=sk.dtype, device=sk.dev)
    ctx = sk.m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        sk.m(torch.tensor([ids], device=sk.dev), ctx, window=128)
    pkm.forward = _pf
    return cap["q"].cpu().numpy(), cap["idx"].cpu().numpy().reshape(-1)

def find_span(ids, ia):
    for i in range(len(ids) - len(ia) + 1):
        if ids[i:i + len(ia)] == ia:
            return i + len(ia) - 1
    return None

def trial_K(sentence, concept, answer, tier, src=None):
    ids = lv.encode(sentence)
    ia, ib = lv.encode(concept), lv.encode(answer)
    pos = find_span(ids, ia)
    hv = sk.forward_h(ids)[K]
    on = float(np.linalg.norm(hv))
    pred = int(np.argmax(sk.enK @ (hv / (on + 1e-9))))
    cls = classify(pred, ib, ids, on)
    q, idx = capture_q(ids)
    g_end = int(idx[-1]); g_inst = install_grid[concept]
    g_con = int(idx[pos]) if pos is not None else None
    if cls not in ("hit", "first_token_only"):
        if not install_val_ok[concept]:
            cls = "not_written"
        elif g_end != g_inst:
            cls += "|route_miss_concept" if (g_con is not None and g_con != g_inst) else "|route_miss_end"
        else:
            cls += "|readout_fail"
    return dict(tier=tier, sent=sentence, concept=concept, answer=answer,
                pred_id=pred, pred=lv.decode([pred]), exp_ids=ib,
                n_ctx=len(ids), out_norm=round(on, 4), cls=cls,
                concept_span_found=pos is not None,
                grid_install=g_inst, grid_concept=g_con, grid_end=g_end,
                written=install_val_ok[concept], src=src)

def read_O_trial(ids, exp, tier, sent, src=None, extra=None):
    hv = sk.forward_h(ids)[O]
    on = float(np.linalg.norm(hv))
    pred = int(np.argmax(sk.enO @ (hv / (on + 1e-9))))
    r = dict(tier=tier, sent=sent, pred_id=pred, pred=lv.decode([pred]),
             expect_ids=exp, n_ctx=len(ids), out_norm=round(on, 4),
             cls=classify(pred, exp, ids, on), src=src)
    if extra:
        r.update(extra)
    return r

def chain_ids(ws, steps):
    ids = []
    for i in range(steps):
        ids += lv.encode(ws[i]) + lv.encode(ws[i + 1])
    return ids

def run_chain(ids_prefix, ws, steps, tier, sent, src=None):
    ids = ids_prefix + chain_ids(ws, steps)
    q = lv.encode(ws[0])[0]; gen = []
    for _ in range(steps):
        p = sk.read_O(ids + [q]); gen.append(p); q = p
    exp = lv.encode(ws[steps])
    hv = sk.forward_h(ids + [lv.encode(ws[0])[0]])[O]
    on = float(np.linalg.norm(hv))
    cls = classify(gen[-1], exp, ids, on)
    return dict(tier=tier, sent=sent, steps=steps, gen=gen, pred_id=gen[-1],
                pred=lv.decode([gen[-1]]), expect_ids=exp, n_ctx=len(ids) + 1,
                out_norm=round(on, 4), cls=cls, src=src)

# ---------- R0 旧回归原样复现 ----------
sk.install_knowledge(pairs_old)
set_install_diag()
rows = [trial_K(a, a, b, "R0") for a, b in pairs_old]
trials += rate("R0_knowledge_17", rows)
pool = [w for w in POOL_WORDS if lv.encode(w) and len(lv.encode(w)) == 1]
random.seed(3)
rows = []
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    ids = [lv.encode(w)[0] for w in (a, b, c, a)]
    rows.append(read_O_trial(ids, lv.encode(b), "R0_induction", a + b + c + a))
trials += rate("R0_induction_30", rows)
for steps in (1, 2, 3, 4, 5):
    random.seed(1)
    rows = []
    for _ in range(30):
        ws = random.sample(pool, steps + 1)
        rows.append(run_chain([], ws, steps, f"R0_chain{steps}", " ".join(ws)))
    trials += rate(f"R0_chain{steps}_30", rows)

# ---------- 全量安装（同一份知识用于所有 G 档） ----------
sk.install_knowledge(pairs_full)
set_install_diag()
n_written = sum(install_val_ok[a] for a in first_ans)
not_written = [a for a in first_ans if not install_val_ok[a]]
print(f"写入口径：{n_written}/{len(pairs_full)} 概念捕获格值==答案emb；未写入={not_written}", flush=True)

# G0 单token裸查询
rows = [trial_K(a, a, b, "G0") for a, b in single_pairs]
trials += rate("G0_knowledge_bare_single", rows)

# G1 系词模板 / G1b 仅句号
TPL = {"国家首都": "{a}的首都是", "动物食物": "{a}喜欢吃", "职业工作": "{a}的工作是",
       "自然现象": "{a}会导致", "工具用途": "{a}用来", "材料制品": "{a}可以制成"}
rows = [trial_K(TPL.get(cat_of[a], "{a}是").format(a=a), a, b, "G1") for a, b in single_pairs]
trials += rate("G1_knowledge_copula", rows)
rows = [trial_K(a + "。", a, b, "G1b") for a, b in single_pairs]
trials += rate("G1b_knowledge_period_only", rows)

# G2 多token（裸） / G2c 多token+系词
rows = [trial_K(a, a, b, "G2") for a, b in multi_pairs]
trials += rate("G2_knowledge_multitoken_bare", rows)
rows = [trial_K(TPL.get(cat_of[a], "{a}是").format(a=a), a, b, "G2c") for a, b in multi_pairs]
trials += rate("G2c_knowledge_multitoken_copula", rows)
mpool = ["长颈鹿","铁矿石","甘蔗","羊毛","黏土","打火机","开瓶器","猴子","鳄鱼","海豚",
         "火山喷发","冰川融化","沙漠化","锤子","钳子","锯子","扳手","剪刀","刷子","尺子"]
mpool = [w for w in mpool if lv.encode(w)]
random.seed(3)
rows = []
for _ in range(30):
    a, b, c = random.sample(mpool, 3)
    ids = lv.encode(a) + lv.encode(b) + lv.encode(c) + lv.encode(a)
    rows.append(read_O_trial(ids, lv.encode(b), "G2_induction", a + b + c + a))
trials += rate("G2_induction_multitoken_bare", rows)
for steps in (1, 3):
    random.seed(1)
    rows = []
    for _ in range(30):
        ws = random.sample(mpool, steps + 1)
        rows.append(run_chain([], ws, steps, f"G2_chain{steps}", " ".join(ws)))
    trials += rate(f"G2_chain{steps}_multitoken_bare", rows)

# G3 变格式
rows = []
for a, b in single_pairs:
    c = cat_of[a]
    if c == "国家首都":
        variants = [f"{a}的首都是哪里？", f"{a}首都是", f"{a}的首都是什么？", f"请问{a}的首都是"]
    elif c == "动物食物":
        variants = [f"{a}吃什么？", f"{a}爱吃", f"{a}的食物是"]
    else:
        variants = [f"{a}是做什么的？", f"{a}：", f"{a}的用途是"]
    for v in variants:
        rows.append(trial_K(v, a, b, "G3"))
trials += rate("G3_knowledge_variants", rows)
random.seed(3)
rows = []
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    text = "、".join([a, b, c, a]) + "。"
    rows.append(read_O_trial(lv.encode(text), lv.encode(b), "G3_induction", text))
trials += rate("G3_induction_punct", rows)
for steps in (1, 3):
    random.seed(1)
    rows = []
    for _ in range(30):
        ws = random.sample(pool, steps + 1)
        text = "，".join(f"{ws[i]}之后是{ws[i+1]}" for i in range(steps)) + f"。{ws[0]}之后是"
        ids = lv.encode(text)
        # 自然语言链：上下文整句 + 裸查询，逐步生成
        q = lv.encode(ws[0])[0]; gen = []
        for _ in range(steps):
            p = sk.read_O(ids + [q]); gen.append(p); q = p
        exp = lv.encode(ws[steps])
        hv = sk.forward_h(ids + [lv.encode(ws[0])[0]])[O]
        on = float(np.linalg.norm(hv))
        rows.append(dict(tier=f"G3_chain{steps}", sent=text, steps=steps, gen=gen,
                         pred_id=gen[-1], pred=lv.decode([gen[-1]]), expect_ids=exp,
                         n_ctx=len(ids) + 1, out_norm=round(on, 4),
                         cls=classify(gen[-1], exp, ids, on)))
    trials += rate(f"G3_chain{steps}_natural", rows)

# ---------- G4 真实语料原句，零改造 ----------
concepts = list(first_ans.keys())
sent_pool = []
for path, srcname, maxlines in CORPUS:
    p = Path(path)
    if not p.exists():
        print("missing corpus", path, flush=True); continue
    with p.open(encoding="utf-8") as f:
        for li, line in enumerate(f):
            if li >= maxlines:
                break
            try:
                text = json.loads(line).get("text", "")
            except Exception:
                continue
            for sent in re.split(r"[。！？!?\n]", text):
                sent = sent.strip()
                if 6 <= len(sent) <= 60:
                    sent_pool.append((sent, srcname))
print(f"真实句池 {len(sent_pool)} 句", flush=True)
hits4 = [(s, src, [c for c in concepts if c in s]) for s, src in sent_pool]
hits4 = [(s, src, ins) for s, src, ins in hits4 if ins]
print(f"含已装概念的真实句 {len(hits4)}", flush=True)
rows = []
for sent, srcname, inside in hits4[:80]:
    a = inside[0]; b = first_ans[a]
    rows.append(trial_K(sent, a, b, "G4", src=srcname))
trials += rate("G4_knowledge_real_sentences", rows)
# G4 归纳/链：真实句直接作前缀上文（零改造）+ 设计内序列
random.seed(7)
sample_sents = random.sample(sent_pool, 40)
rows = []
for sent, srcname in sample_sents[:20]:
    a, b, c = random.sample(pool, 3)
    ids = lv.encode(sent) + [lv.encode(w)[0] for w in (a, b, c, a)]
    rows.append(read_O_trial(ids, lv.encode(b), "G4_induction", sent + "|" + a + b + c + a, src=srcname))
trials += rate("G4_induction_real_prefix", rows)
rows = []
for sent, srcname in sample_sents[20:40]:
    ws = random.sample(pool, 4)
    rows.append(run_chain(lv.encode(sent), ws, 3, "G4_chain3", sent + "|" + " ".join(ws), src=srcname))
trials += rate("G4_chain3_real_prefix", rows)

# ---------- 汇总 ----------
out = dict(
    hypothesis="满分是否只因测试格式与分区同设计：单token+固定格式",
    ruler="整词token序列精确匹配；多token答案首token命中单列（read_K/read_O结构上只返回1个token）",
    n_pairs_old=len(pairs_old), n_pairs_full=len(pairs_full),
    n_single_token_pairs=len(single_pairs), n_multi_pairs=len(multi_pairs),
    write_check=dict(n_written=n_written, not_written=not_written,
                     install_grid={a: install_grid[a] for a in first_ans}),
    summary=summary,
    corpus_files=[c[0] for c in CORPUS],
    elapsed_s=round(time.time() - t0, 1),
    trials=trials,
)
OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT_PATH, f"({time.time()-t0:.1f}s)", flush=True)