"""组合课程（经历结构，融进算法的“压缩/不变性”信号靠它承载，32号 §6.2/6.4）。
同结构异表面 episode：study 展示潜规则 → query 套用新表面。CoT=先发射归纳出的规则参数（中间符号）再答。
非算术（避开算术混淆），纯符号重写规则。held-out 规则参数测真归纳（非背实例）。"""
import random

from life.model import vocab as V


WORDS = [a + b for a in "abcd" for b in "efgh"]      # 16 个双符号词
SUFFIXES = ["X", "Y", "Z", "W"]


def rule_episode(voc, rng, k_study=3, suffixes=("X", "Y"), cot=True):
    """一个规则归纳 episode：k study(word→word+suffix) + query(newword→？[suffix]newword+suffix)。
    suffix 是潜规则参数（每 episode 随机）；query 词∉study。cot=True 时答案前先发射 suffix（中间推理符号）。
    返回 (ids, targets, suffix)；targets=答案 token 下标（含 CoT 中间符号）。"""
    enc = voc.encode
    suffix = rng.choice(suffixes)
    sw = rng.sample(WORDS, k_study)
    qw = rng.choice([w for w in WORDS if w not in sw])
    ids = []
    for w in sw:
        ids += enc(f"{w}→{w}{suffix}。")
    ids += enc(f"{qw}→？")
    ans = (suffix if cot else "") + qw + suffix + "。"
    ae = enc(ans)
    targets = list(range(len(ids), len(ids) + len(ae)))
    ids += ae
    return ids, targets, suffix


def rule_stream(voc, n_tokens=2048, k_study=3, suffixes=("X", "Y"), cot=True):
    def make(rng):
        ids, targets = [], []
        while len(ids) < n_tokens:
            e, t, _ = rule_episode(voc, rng, k_study, suffixes, cot)
            if ids:
                ids += [V.SPECIAL_ID["<空>"]]
            base = len(ids)
            ids += e
            targets += [base + x for x in t]
        return ids, targets
    return make


def compose_episode(voc, rng, r1="X", r2="Y", k_study=2):
    """Willkomm Level 2 组合测试：study 展示规则 r1(追加r1) 与 r2(追加r2) 各自，
    query 要求组合 r1∘r2（word→word+r1+r2，这组合从没训过）。符号都训过，测新结构。
    返回 (ids, targets, (r1,r2))。"""
    enc = voc.encode
    sw1 = rng.sample(WORDS, k_study)
    sw2 = rng.sample([w for w in WORDS if w not in sw1], k_study)
    qw = rng.choice([w for w in WORDS if w not in sw1 + sw2])
    ids = []
    for w in sw1:
        ids += enc(f"{w}→{w}{r1}。")
    for w in sw2:
        ids += enc(f"{w}→{w}{r2}。")
    ids += enc(f"{qw}→？")
    ae = enc(qw + r1 + r2 + "。")
    targets = list(range(len(ids), len(ids) + len(ae)))
    ids += ae
    return ids, targets, (r1, r2)