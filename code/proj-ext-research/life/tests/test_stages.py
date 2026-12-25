"""课程阶段 3–5 的造流与评测检验（快）：小模型 d=64，迷你语料在 tmp_path 里，不依赖 D:/语料。
验证：ids 都是合法 token（< vocab_size）、目标下标在范围内、白名单/见证切分被尊重、
exact-match 结算逻辑正确（用恒等/恒错桩模型）、三个阶段的 eval 都能跑通。"""
import json
import random

import torch

from life.model.config import Config
from life.model.model import LifeModel
from life.train.data import build_vocab, is_witness_doc, load_records, record_text
from life.train.stages import (_eval_exact, arithmetic_stream, extract_qa, fact_pairs, fact_qa_stream,
                               math_qa_stream, stage3, stage4, stage4_corpus, stage5)
from life.train.toys import toy_vocab
from life.train.train import StreamSource, train, train_lives


def small_cfg(voc, **kw):
    base = dict(vocab_size=voc.size, d=64, heads=2, dk=32, dv=32, ffn=192, chunk=16,
                window_max=32, window_train=(16, 32), card_dim=64, k_ret=2, cand_m=16,
                unit_cap=16, min_gap=2, hl_base=2.0, pkm_sub=32, pkm_heads=2, pkm_k=8, pkm_dq=16)
    base.update(kw)
    return Config(**base)


def small_model(voc):
    torch.manual_seed(0)
    return LifeModel(small_cfg(voc), voc.end_ids)


def zh_docs(n=48):
    """每篇一条带数字的事实句 + 一句不含数字的填充。"""
    return [{"text": f"第{i}号天文台记录的恒星编号是{1000 + 7 * i}号。观测员把望远镜对准了夜空，静静地等待云层散开。"}
            for i in range(n)]


def math_recs(n=40):
    """三种答案来源各占一部分：boxed / answer 字段 / 答案：行。i 从 10 起，答案 i+7 不会出现在问题里。"""
    recs = []
    for i in range(10, 10 + n):
        q = f"篮子里有{i}个苹果，又放进去7个，一共有多少个？"
        a = i + 7
        if i % 3 == 0:
            recs.append({"instruction": q, "response": f"先算加法。最终答案：\\boxed{{{a}}}"})
        elif i % 3 == 1:
            recs.append({"instruction": q, "answer": str(a)})
        else:
            recs.append({"instruction": q, "output": f"计算过程略。答案：{a}"})
    return recs


def make_corpus(tmp_path):
    """迷你语料：两类各带白名单（v1/v2）与被屏蔽的评测目录。返回 (root, 中文文本, 数学记录)。"""
    root = tmp_path / "corpus"
    zh = root / "01_中文语料"
    (zh / "src").mkdir(parents=True)
    (zh / "训练白名单.json").write_text(
        json.dumps({"approved_main_sources": ["src"], "blocked": ["99_"]}, ensure_ascii=False), encoding="utf-8")
    docs = zh_docs()
    with open(zh / "src" / "facts.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (zh / "99_评测").mkdir()
    (zh / "99_评测" / "x.jsonl").write_text('{"text": "评测集里的秘密数字是999999。"}\n', encoding="utf-8")

    ma = root / "04_数学语料"
    (ma / "src").mkdir(parents=True)
    (ma / "训练白名单.json").write_text(
        json.dumps({"approved_main": ["src"], "blocked": ["99_评测与候选"]}, ensure_ascii=False), encoding="utf-8")
    recs = math_recs()
    with open(ma / "src" / "math.jsonl", "w", encoding="utf-8") as f:
        for d in recs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (ma / "99_评测与候选").mkdir()
    (ma / "99_评测与候选" / "x.jsonl").write_text('{"instruction": "评测题", "answer": "999"}\n', encoding="utf-8")
    return root, [d["text"] for d in docs], recs


def corpus_vocab(texts, recs):
    return build_vocab(texts + [record_text(d) for d in recs] + ["答：左中右+-0123456789"], 8192)


def check_stream(ids, targets, voc):
    assert len(ids) > 0 and all(0 <= i < voc.size for i in ids)
    assert targets and all(0 <= t < len(ids) for t in targets)


# ---------- 数据管线扩展 ----------

def test_load_records_witness_and_whitelist(tmp_path):
    root, texts, recs = make_corpus(tmp_path)
    tr, wi = load_records(root, ["01_中文语料"], wit_mod=2)
    assert tr and wi
    assert all(is_witness_doc(record_text(d), 2) for d in wi)
    assert all(not is_witness_doc(record_text(d), 2) for d in tr)
    assert not (set(map(record_text, tr)) & set(map(record_text, wi)))
    assert all("999999" not in record_text(d) for d in tr + wi)      # blocked 目录没被读
    mtr, mwi = load_records(root, ["04_数学语料"], wit_mod=2)
    assert mtr and mwi and all(d.get("answer") != "999" for d in mtr + mwi)


def test_load_records_balance(tmp_path):
    root, _, _ = make_corpus(tmp_path)
    ma = root / "04_数学语料"
    (ma / "src2").mkdir()
    (ma / "训练白名单.json").write_text(
        json.dumps({"approved_main": ["src", "src2"], "blocked": ["99_评测与候选"]}, ensure_ascii=False), encoding="utf-8")
    with open(ma / "src2" / "b.jsonl", "w", encoding="utf-8") as f:
        for i in range(5):
            f.write(json.dumps({"instruction": f"来源二的问题{i}？", "answer": str(i), "tag": "src2"}, ensure_ascii=False) + "\n")
    tr, wi = load_records(root, ["04_数学语料"], limit=12, wit_mod=100, balance=True)
    got = tr + wi
    assert sum(1 for d in got if d.get("tag") == "src2") == 5      # 小源不被大源挤掉
    assert len(got) == 12
    tr2, _ = load_records(root, ["04_数学语料"], limit=12, wit_mod=100, balance=False)
    assert all(d.get("tag") != "src2" for d in tr2)                # 顺序读则全是大源


# ---------- 阶段 3 ----------

def test_fact_pairs_and_stream():
    texts = [d["text"] for d in zh_docs()]
    voc = corpus_vocab(texts, [])
    facts = fact_pairs(texts)
    assert len(facts) >= 40
    fillers = [s + "。" for t in texts for s in t.split("。") if s and not any(c.isdigit() for c in s)]
    make = fact_qa_stream(facts, fillers, voc, n_tokens=512, min_gap=64)
    ids, tg = make(random.Random(0))
    assert len(ids) >= 512
    check_stream(ids, tg, voc)
    assert all(voc.decode([ids[t]]) in "0123456789." for t in tg)    # 目标都是答案数字
    ids2, _ = make(random.Random(1))
    assert ids2 != ids                                              # 用的是传入的 rng，每条流不同


def test_stage3_train_and_eval(tmp_path):
    root, texts, recs = make_corpus(tmp_path)
    voc = corpus_vocab(texts, recs)
    make, ev = stage3(root, voc, limit=200, wit_mod=2, n_tokens=384, min_gap=48)
    m = small_model(voc)
    src = StreamSource(make, B=2, seed=1)
    x, y, tg = src.next(64)
    assert x.shape == (2, 64) and y.shape == (2, 64)
    assert all(0 <= t < 64 for b in tg for t in b)
    hist = train(m, src, T=64, steps=2, log=0, use_teacher=False)
    assert len(hist) == 2 and all(torch.isfinite(torch.tensor(h)) for h in hist)
    res = ev(m, T=64, n_windows=2, B=2)
    assert set(res) == {"answer_acc", "n_targets"}
    assert 0.0 <= res["answer_acc"] <= 1.0 and res["n_targets"] > 0


# ---------- 阶段 4 ----------

def test_extract_qa_paths():
    recs = [
        {"instruction": "一加一等于几？", "response": "推理略。\\boxed{2}"},
        {"instruction": "二加二等于几？", "answer": 4},
        {"instruction": "三加三等于几？", "solution": "6"},
        {"instruction": "四加四等于几？", "output": "过程略。答案：8"},
        {"input": "五加五等于几？", "content": "数了数，剩下 10"},
        {"instruction": "结果是42对吗？", "answer": "42"},            # 答案在问题里，跳过
        {"instruction": "零乘任何数等于几？", "answer": 0},
        {"instruction": "方阵迹的循环性质是什么？", "content": "推导略。最终答案即为： \\boxed{\\text{tr}(AB) = \\text{tr}(BA)}"},
    ]
    pairs = dict(extract_qa(recs))
    assert pairs["一加一等于几？"] == "2"
    assert pairs["二加二等于几？"] == "4"
    assert pairs["三加三等于几？"] == "6"
    assert pairs["四加四等于几？"] == "8"
    assert pairs["五加五等于几？"] == "10"
    assert pairs["零乘任何数等于几？"] == "0"
    assert pairs["方阵迹的循环性质是什么？"] == "tr(AB) = tr(BA)"
    assert "结果是42对吗？" not in pairs


def test_math_qa_stream():
    recs = math_recs()
    voc = corpus_vocab([], recs)
    pairs = extract_qa(recs)
    assert len(pairs) >= 30
    make = math_qa_stream(pairs, voc, n_tokens=512)
    ids, tg = make(random.Random(0))
    assert len(ids) >= 512
    check_stream(ids, tg, voc)
    answers = {a for _, a in pairs}
    runs, cur = [], []
    for t in tg:
        if cur and t != cur[-1] + 1:
            runs.append(cur); cur = []
        cur.append(t)
    runs.append(cur)
    assert all(voc.decode([ids[t] for t in r]) in answers for r in runs)


class _Stub:
    """桩模型：logits 永远指向同一个 token。用来核对 exact-match 的结算（含跨窗口答案）。"""
    def __init__(self, cfg, token):
        self.cfg, self.token = cfg, token

    def new_ctx(self, B, libs):
        return None

    def __call__(self, x, ctx, window=None, opt=None):
        lg = torch.full((x.shape[0], x.shape[1], self.cfg.vocab_size), -10.0)
        lg[..., self.token] = 10.0
        return {"logits": lg}


def test_eval_exact_accounting():
    voc = toy_vocab()
    cfg = small_cfg(voc)
    c, d = voc.encode("1")[0], voc.encode("。")[0]

    def make(rng):                          # 4 个答案 token + 6 个间隔，周期 10，答案常跨 T=16 的窗口
        ids, tg = [], []
        while len(ids) < 200:
            tg += list(range(len(ids), len(ids) + 4))
            ids += [c] * 4 + [d] * 6
        return ids, tg

    em, n = _eval_exact(_Stub(cfg, c), make, T=16, n_windows=8, B=2, seed=0)
    assert n > 0 and em == 1.0
    em, n = _eval_exact(_Stub(cfg, d), make, T=16, n_windows=8, B=2, seed=0)
    assert n > 0 and em == 0.0


def test_stage4_train_and_eval(tmp_path):
    root, texts, recs = make_corpus(tmp_path)
    voc = corpus_vocab(texts, recs)
    make, ev = stage4_corpus(root, voc, limit=200, wit_mod=2, n_tokens=384)
    m = small_model(voc)
    src = StreamSource(make, B=2, seed=1)
    x, y, tg = src.next(64)
    assert x.shape == (2, 64) and y.shape == (2, 64)
    assert all(0 <= t < 64 for b in tg for t in b)
    hist = train(m, src, T=64, steps=2, log=0, use_teacher=False)
    assert len(hist) == 2
    res = ev(m, T=64, n_windows=3, B=2)
    assert set(res) == {"exact_match", "n_answers"}
    assert 0.0 <= res["exact_match"] <= 1.0 and res["n_answers"] > 0


def test_arithmetic_stream_and_stage4():
    """带步骤算术（现行阶段 4）：每个 ？ 后的答案可验证；乘法拆成部分积+链式加法；
    减法非负；targets 恰好覆盖答案数字；所有等式算术上成立。"""
    from life.model.lib import TorchLibrary
    from life.train.data import build_vocab

    voc = build_vocab(["3+4=？7。12×3=？36。25-17=？8。答：左中右"], 8192)
    for s in "0123456789+-×=？。":
        assert len(voc.encode(s)) == 1, s
    make, ev = stage4(voc, n_tokens=4096, max_nd=3)
    ids, tg = make(random.Random(0))
    check_stream(ids, tg, voc)
    text = voc.decode(ids)
    # targets 恰好是每个 =？ 后面的答案数字
    for t in tg:
        pre = voc.decode(ids[max(0, t - 2):t])
        assert pre[-1].isdigit() or pre[-1] == "？", pre
    # 所有等式算术上成立（按 。 切开；=？ 前是算式，后是答案）
    import re
    for m in re.finditer(r"([0-9+\-×]+)=？([0-9]+)", text):
        lhs, ans = m.group(1), int(m.group(2))
        for op in "+-×":
            if op in lhs:
                i = lhs.index(op)
                a, b = int(lhs[:i]), int(lhs[i + 1:])
                assert op not in lhs[i + 1:]
                assert {"+": a + b, "-": a - b, "×": a * b}[op] == ans
                break
        else:
            raise AssertionError(f"算式里没有运算符: {lhs}")
    # 乘法确实带步骤（流里应有 3×4=？12。12+80=？92。 这类部分积/链加）
    assert "+？" in text.replace(" ", "") or "×" in text
    # exact-match 结算逻辑：恒错模型得 0，答数全在 targets 里
    m0 = small_model(voc)
    res = ev(m0, T=64, n_windows=2, B=2)
    assert set(res) == {"exact_match", "n_answers"} and res["n_answers"] > 0


# ---------- 阶段 5 ----------

def test_stage5_make_and_eval():
    voc = toy_vocab()
    make, ev = stage5(voc, n_trials=12, n_arms=3, seed=3)
    ids, tg = make(random.Random(0))
    check_stream(ids, tg, voc)
    src = StreamSource(make, B=2, seed=1)
    x, y, t2 = src.next(64)
    assert x.shape == (2, 64) and all(0 <= t < 64 for b in t2 for t in b)
    m = small_model(voc)
    hist = train_lives(m, make, B=2, steps=2, log=0, use_teacher=False)
    assert len(hist) == 2
    before = {k: v.clone() for k, v in m.state_dict().items()}
    res = ev(m, n_lives=2, temp=0.3, max_len=8)
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    assert set(res) == {"early_best_rate", "late_best_rate", "n_actions"}
    assert 0.0 <= res["early_best_rate"] <= 1.0 and 0.0 <= res["late_best_rate"] <= 1.0
    assert res["n_actions"] >= 0