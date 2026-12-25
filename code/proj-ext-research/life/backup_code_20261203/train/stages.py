"""课程阶段 3–5：造流函数 + 损失/评测。每个阶段函数返回 (make, evaluate)。

make(rng) -> (ids, targets)：与 data.make_stream / toys 同格式，可直接喂 StreamSource（阶段 5 也可喂 train_lives）。
targets 是“要评测的 token 的绝对下标”（该 token 由前一位置的输出来预测），与 toys.far_recall 一致。
造流用调用方传入的 rng（StreamSource 给每条流不同的 rng），不截断半个答案：返回 ≥ n_tokens 的完整流。

evaluate(model, ...)：在见证集（load_records 按文档哈希切出、永不训练）上量。
  阶段 3：eval_targets 量答案逐 token 准确率（事实远在窗口之外，量的是“找”）。
  阶段 4：答案级 exact-match（一个答案的 token 全对才算对）——可验证能力指标。
  阶段 5：Life + BanditWorld 闭环生活，量后半生选对臂的比例（主体自己的选择，不是老师强制）。

训练损失就是 train.py 的加权语言损失（targets 只用于评测，不改损失）；这里不另造损失。
"""
import random
import re

import torch

from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.train.data import load_records, record_text
from life.train.toys import BanditWorld, bandit_life
from life.train.train import StreamSource, eval_targets

_SENT = re.compile(r"[^。！？；\n]+[。！？；]")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_BOXED = re.compile(r"\\boxed\s*\{([^{}]+)\}")
_ANS_LINE = re.compile(r"(?:最终答案|答案)\s*(?:是|为|即为)?\s*[：:＝=]?\s*([^\n。；;]{1,48})")
_TEXT_WRAP = re.compile(r"\\text\s*\{([^{}]+)\}")
_BOXED_WRAP = re.compile(r"\\boxed\s*\{(.+)\}\s*$")


# ---------- 阶段 3：事实 / 稀疏记忆 ----------

def fact_pairs(texts, key_chars=16, min_key=4, max_sent=80):
    """从真实语料句子里提取 (key, answer, 事实句)：answer = 句中最长的数字（同长取靠后的，避开“第0号”这类编号），
    key = 该数字前最后 key_chars 个字。只留较可信的事实：句长 ≤ max_sent、数字 ≥ 两位或带小数点、
    数字前不是英文字母（避开 F9 这类键名）、key 里至少两个汉字、key 长度 ≥ min_key。返回去重后的列表（按 key）。"""
    out, seen = [], set()
    for t in texts:
        for s in _SENT.findall(t):
            if len(s) > max_sent:
                continue
            ms = list(_NUM.finditer(s))
            if not ms:
                continue
            m = max(ms, key=lambda m: (len(m.group()), m.start()))
            if m.start() < min_key:
                continue
            a = m.group()
            if len(a) < 2 and "." not in a:
                continue
            if s[m.start() - 1].isascii() and s[m.start() - 1].isalpha():
                continue
            key = s[max(0, m.start() - key_chars):m.start()].strip()
            if len(key) < min_key or sum("一" <= c <= "鿿" for c in key) < 2:
                continue
            if key in seen:
                continue
            seen.add(key)
            out.append((key, a, s.strip()))
    return out


def fact_qa_stream(facts, fillers, voc, n_tokens=4096, min_gap=512):
    """造流：事实句在前，问题在远后（≥ min_gap 个 token），答案只在事实句里。格式参考 toys.far_recall：
    事实句。 …（填充句）… key？答案。 targets = 答案数字的 token 下标。
    facts 是 fact_pairs 的返回；fillers 是不含数字的句子（填充，保证答案不泄漏在问题附近）。
    min_gap 应大于训练窗口上限，事实才落在工作窗之外、必须靠检索。"""
    if not facts:
        raise ValueError("没有可造流的事实句（fact_pairs 为空）")
    if not fillers:
        raise ValueError("没有填充句：事实-问答流需要不含数字的干扰句")
    enc = voc.encode
    facts = [(k, a, enc(s), enc(a)) for k, a, s in facts]
    fillers = [enc(s) for s in fillers]

    def make(rng):
        now, ids, targets = {}, [], []          # key -> (事实位置, 答案编码)
        while len(ids) < n_tokens:
            r = rng.random()
            old = [k for k, (p, _) in now.items() if len(ids) - p >= min_gap]
            if r < 0.25:
                k, _, sent, ae = facts[rng.randrange(len(facts))]
                now[k] = (len(ids), ae)
                ids += sent
            elif r < 0.5 and old:
                k = old[rng.randrange(len(old))]
                ids += enc(k + "？")
                ae = now[k][1]
                targets += list(range(len(ids), len(ids) + len(ae)))
                ids += ae + enc("。")
            else:
                ids += fillers[rng.randrange(len(fillers))]
        return ids, targets
    return make


def stage3(root, voc, categories=("01_中文语料",), limit=20000, wit_mod=10,
           n_tokens=4096, min_gap=512, seed=0):
    """阶段 3（事实/稀疏记忆）：返回 (make, evaluate)。
    从白名单语料（默认 01 中文；也可传 04 数学，record_text 会统一字段）按来源平衡取样，提取事实句造长程事实-问答流。
    make 是训练流；evaluate(model, T=128, n_windows=8, B=2, window=None) 在见证流上用 eval_targets
    量答案逐 token 准确率，返回 {"answer_acc", "n_targets"}。seed 只影响评测流；训练流的随机性由 StreamSource 的 seed 决定。"""
    tr, wi = load_records(root, categories, limit=limit, wit_mod=wit_mod, balance=True)
    tr_texts, wi_texts = [record_text(d) for d in tr], [record_text(d) for d in wi]

    def split(texts):
        facts = fact_pairs(texts)
        fillers = []
        for t in texts:                       # 填充句够多就行，全收会白占内存
            for s in _SENT.findall(t):
                if not _NUM.search(s):
                    fillers.append(s.strip())
                    if len(fillers) >= 4096:
                        return facts, fillers
        return facts, fillers

    tr_facts, tr_fill = split(tr_texts)
    make = fact_qa_stream(tr_facts, tr_fill, voc, n_tokens=n_tokens, min_gap=min_gap)
    wi_facts, wi_fill = split(wi_texts)
    wi_make = fact_qa_stream(wi_facts, wi_fill, voc, n_tokens=n_tokens, min_gap=min_gap) if wi_facts and wi_fill else None

    @torch.no_grad()
    def evaluate(model, T=128, n_windows=8, B=2, window=None):
        model.eval()
        if wi_make is None:
            return {"answer_acc": 0.0, "n_targets": 0}
        src = StreamSource(wi_make, B=B, seed=seed + 777)
        acc, n = eval_targets(model, src, T, n_windows, window=window)
        return {"answer_acc": acc, "n_targets": n}
    return make, evaluate


# ---------- 阶段 4：数学可验证 ----------

def _clean_answer(a):
    """规范化答案：去 \\text{} / \\boxed{} 包装、LaTeX 间距符、markdown 强调与多余空白。"""
    a = _TEXT_WRAP.sub(r"\1", a)
    a = _BOXED_WRAP.sub(r"\1", a)
    a = a.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    a = a.strip().strip("*`").strip()
    return " ".join(a.split())


def extract_qa(records, max_q=200, max_a=48):
    """从数学 jsonl 记录提取 (问题, 答案) 对。答案优先用 answer/solution 字段；
    否则从解答文本（response/output/content）取最后一个 \\boxed{}，再退到“答案：…”行，再退到末尾数字/表达式。
    问题截到 max_q 字；答案规范化后超过 max_a 字、为空、或已出现在问题里（可照抄）的都跳过。"""
    pairs = []
    for d in records:
        q = next((str(d[k]) for k in ("question", "problem", "instruction", "input", "prompt") if d.get(k)), "")
        q = " ".join(q.split())[:max_q].strip()
        if not q:
            continue
        a = d.get("answer")
        if a is None:
            a = d.get("solution")
        if a is None:
            body = str(d.get("response") or d.get("output") or d.get("content") or "")
            boxed = _BOXED.findall(body)
            lines = _ANS_LINE.findall(body)
            nums = _NUM.findall(body[-200:])
            a = boxed[-1] if boxed else (lines[-1] if lines else (nums[-1] if nums else ""))
        a = _clean_answer(str(a))[:max_a].strip()
        if not a or a.replace(" ", "") in q.replace(" ", ""):
            continue
        pairs.append((q, a))
    return pairs


def math_qa_stream(pairs, voc, n_tokens=4096):
    """造流：问题？答：答案。 targets = 答案的 token 下标（连续一段 = 一个答案，供 exact-match 分组）。
    答案紧跟问题（在窗口内可算），量的是可验证的数学结果，不是长程检索。"""
    if not pairs:
        raise ValueError("没有可造流的数学问答对（extract_qa 为空）")
    enc = voc.encode
    eps = []
    for q, a in pairs:
        pre = enc(q if q[-1] in V.END_CHARS else q + "？") + enc("答：")
        eps.append((pre, enc(a)))
    sep = enc("。")

    def make(rng):
        ids, targets = [], []
        while len(ids) < n_tokens:
            pre, ae = eps[rng.randrange(len(eps))]
            ids += pre
            targets += list(range(len(ids), len(ids) + len(ae)))
            ids += ae + sep
        return ids, targets
    return make


@torch.no_grad()
def _eval_exact(model, make, T, n_windows, B, seed, window=None):
    """在与训练同分布的连续流上量答案级 exact-match：一个答案的所有 token 都贪心预测对才算对。
    连续的目标下标 = 一个答案；跨窗口的答案用“开口段”接续，遇到间隔才结算上一段；流末尾未结算的不计。
    返回 (exact-match 比例, 结算的答案数)。"""
    src = StreamSource(make, B=B, seed=seed)
    ctx = model.new_ctx(B, [TorchLibrary(model.cfg.card_dim) for _ in range(B)])
    open_sp = [None] * B                      # 每条流尚未结算的答案 [末尾绝对下标, 已见 token 数, 已对数]
    hits = tot = 0
    for _ in range(n_windows):
        off0 = list(src.off)
        x, y, tg = src.next(T)
        pred = model(x, ctx, window=window)["logits"].argmax(-1)
        for b in range(B):
            runs = []
            for t in tg[b]:                   # tg 升序；相邻下标连成一段
                if runs and t == runs[-1][-1] + 1:
                    runs[-1].append(t)
                else:
                    runs.append([t])
            for r in runs:
                ok = sum(int(pred[b, t] == y[b, t]) for t in r)
                end = off0[b] + 1 + r[-1]
                sp = open_sp[b]
                if sp is not None and off0[b] + 1 + r[0] == sp[0] + 1:
                    sp[0], sp[1], sp[2] = end, sp[1] + len(r), sp[2] + ok
                else:
                    if sp is not None:
                        tot += 1
                        hits += int(sp[1] == sp[2])
                    open_sp[b] = [end, len(r), ok]
    return hits / max(tot, 1), tot


def stage4_corpus(root, voc, categories=("04_数学语料",), limit=8000, wit_mod=10, n_tokens=4096, seed=0):
    """阶段 4 的语料版（保留，等 S1+ 大脑子再上）：语料数学 jsonl → 问题？答：答案。
    S0 实测教不会（2026-11-30）：答案 token 只占流 3.6%（每题 155 token，答案 5 个）、题一次性出现、
    无推理过程，12.7M 只能学“答案像什么样”，exact-match 0.027。"""
    tr, wi = load_records(root, categories, limit=limit, wit_mod=wit_mod, balance=True)
    make = math_qa_stream(extract_qa(tr), voc, n_tokens=n_tokens)
    wi_pairs = extract_qa(wi)
    wi_make = math_qa_stream(wi_pairs, voc, n_tokens=n_tokens) if wi_pairs else None

    @torch.no_grad()
    def evaluate(model, T=128, n_windows=8, B=2, window=None):
        model.eval()
        if wi_make is None:
            return {"exact_match": 0.0, "n_answers": 0}
        em, n = _eval_exact(model, wi_make, T, n_windows, B, seed=seed + 777, window=window)
        return {"exact_match": em, "n_answers": n}
    return make, evaluate


def _rand_num(rng, nd):
    return rng.randint(10 ** (nd - 1), 10 ** nd - 1)


def _mul_steps(a, b):
    """a×b 的竖式：a 按位拆开（跳过 0 位），先各部分积，再链式相加，最后 a×b 整题。
    a=23,b=4 → 3×4=？12。20×4=？80。12+80=？92。23×4=？92。全部两操作数，逐步可验证。"""
    ds = [(int(c) * 10 ** i, int(c) * 10 ** i * b) for i, c in enumerate(reversed(str(a))) if c != "0"]
    if len(ds) == 1:
        return [(f"{a}×{b}", a * b)]
    eqs = [(f"{q}×{b}", p) for q, p in ds]
    s = ds[0][1]
    for q, p in ds[1:]:
        eqs.append((f"{s}+{p}", s + p))
        s += p
    eqs.append((f"{a}×{b}", a * b))
    return eqs


def arithmetic_stream(voc, n_tokens=4096, max_nd=3):
    """造流：自己出的带步骤算术（阶段 4 现行课）。每个 ？ 后面的数都是要预测的答案（targets），全部可验证：
        加 a+b=？c。   减 a-b=？c。（保证非负）   乘 3×4=？12。 / 3×4=？12。20×4=？80。12+80=？92。23×4=？92。
    位数 1..max_nd 混合（课程式难度）。词表需含 数字、+ - × = ？ 。 （中文语料词表实测都有，单 token）。"""
    enc = voc.encode

    def make(rng):
        ids, targets = [], []
        while len(ids) < n_tokens:
            nd = rng.randint(1, max_nd)
            op = rng.choice("+-×")
            a, b = _rand_num(rng, nd), _rand_num(rng, nd)
            if op == "+":
                eqs = [(f"{a}+{b}", a + b)]
            elif op == "-":
                a, b = (b, a) if a < b else (a, b)
                eqs = [(f"{a}-{b}", a - b)]
            else:
                a, b = (b, a) if a < b else (a, b)
                eqs = _mul_steps(a, b) if a >= 10 else [(f"{a}×{b}", a * b)]
            for q, ans in eqs:
                ids += enc(f"{q}=？")
                sa = str(ans)
                targets += list(range(len(ids), len(ids) + len(sa)))
                ids += enc(f"{sa}。")
        return ids, targets
    return make


def stage4(voc, n_tokens=4096, max_nd=3, seed=0):
    """阶段 4（数学可验证，现行课 = 自己出的带步骤算术）：返回 (make, evaluate)。
    evaluate(model, T=128, n_windows=8, B=2, window=None) 在不同种子的算术流上量答案级 exact-match
    （每个 ？ 的答案全对才算对，跨窗口接续结算），返回 {"exact_match", "n_answers"}——可验证能力指标。"""
    make = arithmetic_stream(voc, n_tokens=n_tokens, max_nd=max_nd)

    @torch.no_grad()
    def evaluate(model, T=128, n_windows=8, B=2, window=None):
        model.eval()
        wi_make = arithmetic_stream(voc, n_tokens=n_tokens, max_nd=max_nd)
        em, n = _eval_exact(model, wi_make, T, n_windows, B, seed=seed + 777, window=window)
        return {"exact_match": em, "n_answers": n}
    return make, evaluate


# ---------- 阶段 5：生活 / 后果 ----------

def stage5(voc, n_trials=24, n_arms=3, seed=0):
    """阶段 5（生活/后果）：返回 (make, evaluate)。
    make 包 toys.bandit_life：targets = 动作 token 下标，StreamSource 与 train_lives 都能用。
    evaluate(model, n_lives=8, temp=0.3, window=None, max_len=16) 用 Life + BanditWorld 闭环跑 n_lives 生
    （模型自己选动作，世界给后果），量后半生选对臂的比例，返回 {"early_best_rate", "late_best_rate", "n_actions"}。
    词表需含 左中右、数字、+-（toy_vocab 或中文语料词表）；缺字会走字节回退，动作变多 token。"""
    def make(rng):
        ids, acts = bandit_life(voc, rng, n_trials, n_arms)
        return ids, [i for i, _, _ in acts]

    @torch.no_grad()
    def evaluate(model, n_lives=8, temp=0.3, window=None, max_len=16):
        from life.run.life import Life        # 只有闭环评测才需要生命循环
        early, late = [], []
        for s in range(n_lives):
            world = BanditWorld(random.Random(seed * 1000 + s), n_arms)
            life = Life(model, voc, TorchLibrary(model.cfg.card_dim), window=window,
                        temp=temp, seed=seed * 1000 + s, max_len=max_len, online=False)
            life.run(world, n_trials)
            h = world.hits
            early += h[: len(h) // 2]
            late += h[len(h) // 2:]
        return {"early_best_rate": sum(early) / max(len(early), 1),
                "late_best_rate": sum(late) / max(len(late), 1),
                "n_actions": len(early) + len(late)}
    return make, evaluate