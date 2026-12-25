"""玩具世界：用来检验模型的每个机制确实在起作用。都是令牌流，直接按流格式生成。

far_recall：事实散在很远的前面，之后提问，答案只在窗口之外的那句事实里（检验“找”）。
silence_ticks：一拍两格的流，外界问了就说，没人说话就静默（检验时间流与开口）。
bandit_life：带身体和后果的小生活，最好的臂每一生不同，老师是“先试后用”的学习者（检验从后果里学）。
"""
import random
from life.model import vocab as V

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789=。？！；左中右+-"


def toy_vocab():
    return V.Vocab.build(ALPHABET, V.FIRST_CHAR + len(ALPHABET) + 4)


def far_recall(vocab, rng, n_tokens, min_gap=64, n_names=40):
    """返回 (ids, answer_targets)：answer_targets 是答案数字所在的 token 下标（它们由前一位置的输出来预测）。"""
    enc = vocab.encode
    names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(2)) for _ in range(n_names)]
    facts, ids, targets = {}, [], []             # 名字 -> (位置, 四位数字)
    while len(ids) < n_tokens:
        r = rng.random()
        old = [n for n, (p, _) in facts.items() if len(ids) - p >= min_gap]
        if r < 0.25:
            n = rng.choice(names)
            digs = "".join(rng.choice("0123456789") for _ in range(4))
            facts[n] = (len(ids), digs)
            ids += enc(f"{n}={digs}。")
        elif r < 0.5 and old:
            n = rng.choice(old)
            ids += enc(f"{n}？")
            targets += list(range(len(ids), len(ids) + 4))
            ids += enc(f"{facts[n][1]}。")
        else:
            ids += enc("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 8))) + "。")
    return ids[:n_tokens], [t for t in targets if t < n_tokens]


def silence_ticks(vocab, rng, n_ticks):
    """返回 (ids, mode_targets)：每拍自己格第一个 token（模式）所在下标及它应有的取值。"""
    S = V.SPECIAL_ID
    ids, modes = [], []
    qa = {"A": "a", "B": "b"}
    for _ in range(n_ticks):
        if rng.random() < 0.35:
            q = rng.choice("AB")
            ids += [S["<外>"]] + vocab.encode(q + "？") + [V.STOP, V.SELF]
            modes.append((len(ids), S["<说>"]))
            ids += [S["<说>"]] + vocab.encode(qa[q] + "。") + [V.STOP]
        else:
            ids += [S["<空>"], V.STOP, V.SELF]
            modes.append((len(ids), S["<静>"]))
            ids += [S["<静>"], V.STOP]
    return ids, modes


def bandit_life(vocab, rng, n_trials=24, n_arms=3):
    """一生：隐藏的最好的臂；每拍 体感(饿) → 动作 → 下一拍的后果。返回 (ids, action_idx_with_best)。"""
    S, enc = V.SPECIAL_ID, vocab.encode
    arms = "左中右"[:n_arms]
    best = rng.randrange(n_arms)
    known, hunger, ids, acts = {}, 0, [], []
    last = None
    for t in range(n_trials):
        if last is not None:
            ids += [S["<果>"]] + enc("+" if last[1] else "-") + [V.STOP]
        ids += [S["<体>"]] + enc(str(hunger)) + [V.STOP, V.SELF]
        # 老师：先试后用，带一点噪声
        good = [a for a, r in known.items() if r]
        untried = [a for a in range(n_arms) if a not in known]
        if good and rng.random() < 0.92:
            a = good[0]
        elif untried:
            a = rng.choice(untried)
        else:
            a = rng.randrange(n_arms)
        acts.append((len(ids) + 1, a, best))                 # 动作 token 的下标（<动> 之后）
        ids += [S["<动>"]] + enc(arms[a]) + [V.STOP]
        ok = a == best
        known[a] = ok
        hunger = 0 if ok else min(3, hunger + 1)
        last = (a, ok)
    return ids, acts


class BanditWorld:
    """世界侧：身体（饿）和后果。核心的自己格里没有任何能直接改体感的动作；体感和后果只由这里写入。"""

    def __init__(self, rng, n_arms=3):
        self.rng, self.n_arms, self.best = rng, n_arms, rng.randrange(n_arms)
        self.hunger, self.hits = 0, []

    def step(self, prev):
        items = []
        if prev is not None and prev.mode == "<动>":
            t = prev.text.strip()
            a = "左中右".find(t[:1]) if t else -1
            ok = a == self.best
            self.hits.append(ok)
            items.append(("<果>", "+" if ok else "-"))
            self.hunger = 0 if ok else min(3, self.hunger + 1)
        items.append(("<体>", str(self.hunger)))
        return items
