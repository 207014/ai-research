"""睡眠里的慢学习（16 号设计）：与白天同一条学习规则——成批、AdamW + SparseAdam、梯度裁剪、同量级步长。
没有门：防自我崩塌靠来源规则（只把外感/体感/后果的 token 当学习目标，自己说的、想的只当上下文），
防伤害靠学习规则统一，防丢失靠库只加不删。见证句照旧定期量，只记账不拦路——判学习机制有没有问题靠它回答。

取材按年龄分层跨全库（旧料新料交替，防新课冲旧），容量是参数：一觉可以管一整个白天。
做梦：真被一起调用过的相近句子 → 原型（归组公式用在“相近”上），标“想”、指针回原文、只加不删；
原型永远只当上下文不当学习目标——想象可以积累，学习只吃外界的饭。
"""
import json
import math
import os
from contextlib import contextmanager
import torch

from life.model import vocab as V

WORLD_SOURCES = {V.SRC_WORLD, V.SRC_BODY, V.SRC_RESULT}     # 能当学习目标、能给“想”的概括做依据的来源
WIT_MUL = 2654435761


def is_witness(j, mod):
    """见证集按条目编号哈希切分：固定、可复现，与训练互不相交。"""
    return ((j * WIT_MUL) & 0xFFFFFFFF) % mod == 0


def participation(h):
    """参与率 = (Σλ)² / Σλ²，λ 是隐状态协方差的特征值：1 = 塌成一个方向，D = 各方向均匀。"""
    c = torch.cov(h.T.double())
    return (torch.trace(c) ** 2 / (c * c).sum()).item()


def pr_boot(h, n, seed=0):
    """学前参与率的自助分布（固定种子可复现）：门用它判「塌」是否超过采样噪声。10 号 §5.3。"""
    g = torch.Generator().manual_seed(seed)
    return torch.tensor([participation(h[torch.randint(0, len(h), (len(h),), generator=g)]) for _ in range(n)])


def entropy_gate(d_new, d_old, pr0_boot, pr1, z):
    """逆熵门观测仪表（52 号：降级为只记账，不控制）。d = 学前损失 − 学后损失（正 = 变好）。
    原否决式（50 号 D9）：旧见证显著变差或参与率塌 ⇒ 回滚。52 号定案：保旧内生于更新律
    （成熟性调制 + 新经历流新格），门只做仪表——返回 (ok, 原因) 供记账，consolidate 不再据此回滚。
    判据语义保留（old_witness_regressed / participation_collapsed / ok），供 sleep_log 观测。"""
    se = lambda d: (d.std(unbiased=True) / math.sqrt(len(d))).item()
    if len(d_old) >= 2 and d_old.mean().item() < -z * se(d_old):
        return False, "old_witness_regressed"
    if pr0_boot is not None and pr1 is not None and len(pr0_boot) >= 2:
        if pr1 < pr0_boot.mean().item() - z * pr0_boot.std().item():
            return False, "participation_collapsed"
    return True, "ok"


# 时间底座：GDN 每头标量 A_log/dt_bias/wa.bias 决定 rest_rate（记多久）。
# 实测 s1→s5 被新课改写到半衰期缩短 87%（L6 1015→130 拍），曾据此假设应冻。
# **受控对照否掉该假设**（1200步，同ckpt/同数据/同年龄复习，只切此开关）：
#   不冻：旧课速率 0.0427/千步，L6 半衰期 731.5→528.3
#   冻住：旧课速率 0.0574/千步（更差），半衰期 731.5→731.5（机制生效）
#   新课两档相同 0.2353→0.3529
# ⇒ 时间尺度缩短有适应作用，冻死反而妨碍适应。故默认不冻，开关保留供后续研究。
FREEZE_TIME_SCALE = False
TIME_SCALE_SUFFIX = ("A_log", "dt_bias", "mix.wa.bias")
# 写入门 wb（beta=sigmoid(wb(x))）：诊断显示它动得最多（相对 0.16-0.30），
# 疑为「学写入强度而非知识」并导致未教探针乱变。开关仅供受控对照，默认不冻。
FREEZE_WRITE_GATE = False


def upper_params(model, freeze_time_scale=None, freeze_write_gate=None):
    """上层可终身学习的参数。冻：emb/fnorm（与输出层绑定）、ret_norm、wc_ret、wq_ret（建卡头，动一下库就失效）、blocks.0/1（下层）。
    freeze_time_scale=True（默认）再冻 GDN 的 A_log/dt_bias/wa.bias —— 时间底座，非内容。
    mem_values.usage 是 buffer 不是参数，不在其中。"""
    frozen_heads = {"emb", "fnorm", "ret_norm", "wc_ret", "wq_ret"}
    if getattr(model.cfg, "untied", False):
        frozen_heads.add("out")        # untied 读出：out 是输出字典（与 emb 对称），冻它保认字坐标；out_head 门控可写
    fts = FREEZE_TIME_SCALE if freeze_time_scale is None else freeze_time_scale
    fwg = FREEZE_WRITE_GATE if freeze_write_gate is None else freeze_write_gate
    out = []
    for n, p in model.named_parameters():
        parts = n.split(".")
        if n == "mem_values.weight":
            out.append(p)
        elif parts[0] in frozen_heads:
            continue
        elif parts[0] == "blocks" and int(parts[1]) < model.cfg.n_lo:
            continue
        elif getattr(model, "expert_store", None) is not None and ".ffn.router." in n:
            continue                 # 编译身体：路由是知识选择器，冻它保专家选择；共享专家/HC/GDN/SWA 可写
        elif fts and any(n.endswith(s) for s in TIME_SCALE_SUFFIX):
            continue
        elif fwg and ".mix.wb." in n:
            continue
        else:
            out.append(p)
    return out


@contextmanager
def only_grad(model, params):
    """临时只让给定的参数求导；退出时恢复原样。"""
    saved = {n: p.requires_grad for n, p in model.named_parameters()}
    keep = {id(p) for p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
    try:
        yield
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(saved[n])


class Sleeper:
    """一个 Life 的睡眠学习。参数属于“怎么过日子”，不属于“脑子长什么样”。
    lr/clip/wd 与白天训练同量级同规则；steps = 重放几段（容量参数，扩它就能一觉管一天）。"""

    def __init__(self, life, rep_len=256, steps=24, lr=2e-3, clip=1.0, wd=0.01, wit_mod=10, wit_n=8,
                 dream_min_co=2, dream_tau=0.5, dream_max=8, meta_steps=8, gate=True, gate_z=2.0, n_boot=20):
        self.life = life
        self.rep_len, self.steps, self.lr, self.clip, self.wd = rep_len, steps, lr, clip, wd
        self.wit_mod, self.wit_n = wit_mod, wit_n
        self.dream_min_co, self.dream_tau, self.dream_max = dream_min_co, dream_tau, dream_max
        self.meta_steps = meta_steps
        self.gate, self.gate_z, self.n_boot = gate, gate_z, n_boot   # 逆熵门（10 号；否决式，见 entropy_gate）
        self.last_n, self.log = 0, []

    # ---------- 取材 ----------
    def episode(self, j):
        """从第 j 句起，沿同一层的下一句接下去的原文（跳过见证句），最多 rep_len+1 个 token；同时给出每个 token 是否来自外界。"""
        lib, toks, ext, k = self.life.lib, [], [], j
        while k >= 0 and len(toks) < self.rep_len + 1:
            if not is_witness(k, self.wit_mod):
                toks += lib.tokens[k]
                ext += [lib.source[k] in WORLD_SOURCES] * len(lib.tokens[k])
            k = lib.nxt[k]
        return toks[: self.rep_len + 1], ext[: self.rep_len + 1]

    def witness(self, j):
        """见证句 j，前面接它之前的原文作上下文；返回 (token, 上下文长度)。只在见证句自己的 token 上计损失。"""
        lib = self.life.lib
        need = self.rep_len - len(lib.tokens[j])
        ctxt, k = [], j - 1
        while k >= 0 and len(ctxt) < need:
            if lib.level[k] == 0:
                ctxt = lib.tokens[k] + ctxt
            k -= 1
        return (ctxt[-need:] if need > 0 else []) + lib.tokens[j], max(0, min(len(ctxt), need))

    def run(self, toks, end_pos, **kw):
        """在库的只读状态下读一段（睡眠里重读不入库）。起点位置按这段末尾的绝对位置倒推（句间没入库的 token 不在 toks 里，
        所以位置是近似的：RoPE 只看相对位置不受影响，年龄偏置会差几拍）。"""
        life = self.life
        ctx = life.m.new_ctx(1, [life.lib], identity=[life.identity])
        ctx.write = False
        ctx.pos = ctx.reset_pos = end_pos - len(toks) + 1
        y = torch.tensor([toks[1:]])
        return life.m(torch.tensor([toks[:-1]]), ctx, targets=y, window=life.window, **kw), y

    @torch.no_grad()
    def measure(self, js):
        """每个见证句算一个单元（句内 token 相关，按句算标准误才老实）：平均损失，以及见证 token 的末层隐状态。"""
        L, H = [], []
        for j in js:
            toks, a = self.witness(j)
            if len(toks) < 2:
                continue
            out, _ = self.run(toks, self.life.lib.end_pos[j])
            L.append(out["nll"][0, max(a - 1, 0):].mean().item())
            H.append(out["h"][0, max(a - 1, 0):])
        return torch.tensor(L, dtype=torch.float64), (torch.cat(H) if H else None)

    # ---------- 组合 meta-replay 取材（26 号 §3.3） ----------
    def pick_meta_replay(self, n):
        """从经历库采样 n 个规则归纳 episode，返回 [(toks, target_mask, end_pos)]。
        识别 episodic 块：连续 study(a+b=c) + query 头(a+b=？) + query 答案(c。)，按 ？ 标记定界。
        structure_key 分组、轮转采样保多样性（每觉尽量覆盖多个 offset）；parse_rule_episode 防表面捷径。
        结构标签采样器侧解析、不进模型词面；重放不入库不记调用。无 episode 返回 []（数学/语言库不受影响）。"""
        from life.train.stages import structure_key, parse_rule_episode
        lib, voc = self.life.lib, self.life.v
        if lib.n == 0 or n <= 0:
            return []
        qid = voc.encode("？")[0]
        elig = [j for j in range(lib.n)
                if lib.level[j] == 0 and lib.source[j] in WORLD_SOURCES and not is_witness(j, self.wit_mod)]
        by, buf, i = {}, [], 0
        while i < len(elig):
            j = elig[i]
            if qid in lib.tokens[j]:                       # query 头：下一eligible条是答案
                if buf and i + 1 < len(elig):
                    ja = elig[i + 1]
                    toks = [t for jj in buf + [j, ja] for t in lib.tokens[jj]]
                    parsed = parse_rule_episode(toks, voc)
                    if parsed is not None:
                        off, ans = parsed
                        aset = set(ans)
                        mask = [k in aset for k in range(len(toks))]
                        by.setdefault(off, []).append((toks, mask, lib.end_pos[ja]))
                    i += 2
                    buf = []
                    continue
                buf = []
            elif structure_key(lib.tokens[j], voc) is not None:
                buf.append(j)
            else:
                buf = []
            i += 1
        if not by:
            return []
        keys = list(by)
        order = torch.randperm(len(keys), generator=self.life.rng).tolist()
        picks = []
        while len(picks) < n and any(by.values()):
            for ki in order:
                grp = by[keys[ki]]
                if grp:
                    picks.append(grp.pop(int(torch.randint(0, len(grp), (1,), generator=self.life.rng).item())))
                    if len(picks) >= n:
                        break
        return picks

    # ---------- 做梦 ----------
    @torch.no_grad()
    def dream(self):
        """原型只从“平常真的被一起调用过”的相近对里生成：共现 >= dream_min_co 且卡余弦 >= dream_tau。
        公式与分层归组完全相同（卡 = 子卡和归一、内容 = 子内容平均），只是用在“相近”而不是“相邻”上。
        标“想”、指针回原文、不进年龄归组（避免自我强化）、只加不删。返回生成的原型 id 列表。"""
        from life.model.model import _quant, _quant_rows
        m, lib = self.life.m, self.life.lib
        cfg = m.cfg
        pairs = [(a, b) for (a, b), c in lib.co_counts.items()
                 if c >= self.dream_min_co and lib.level[a] == 0 and lib.level[b] == 0
                 and lib.source[a] in WORLD_SOURCES and lib.source[b] in WORLD_SOURCES]
        if not pairs:
            return []
        ids = sorted({j for pair in pairs for j in pair})
        cards = lib.cards(torch.tensor(ids, dtype=torch.long)).double()
        where = {j: i for i, j in enumerate(ids)}
        scored = []
        for a, b in pairs:
            ca, cb = cards[where[a]], cards[where[b]]
            cos = float(ca @ cb / (ca.norm() * cb.norm() + 1e-9))
            if cos >= self.dream_tau:
                scored.append((cos, a, b))
        scored.sort(reverse=True)
        out, used = [], set()
        for cos, a, b in scored[: self.dream_max]:
            if a in used or b in used:                    # 一条经历一晚只进一个原型
                continue
            used.update((a, b))
            kids = torch.tensor([a, b])
            card = _quant(torch.nn.functional.normalize(lib.cards(kids).sum(0), dim=-1) * math.sqrt(cfg.card_dim), cfg.card_q)
            content = _quant_rows(torch.stack([lib.content[a].mean(0), lib.content[b].mean(0)]))
            ep = max(lib.end_pos[a], lib.end_pos[b], lib.end_pos[-1] if lib.end_pos else 0)
            out.append(lib.append([], card, content, ep, V.SRC_THOUGHT, 0, a, level=0))
        return out

    # ---------- 一觉 ----------
    def consolidate(self):
        """学：调用 Life.learn_replay，与在线 perceive 共用同一个 masked CE + learn_step。
        52 号：逆熵门降为观测仪表——只记账 pr/d_old/d_new，不再回滚（保旧内生于成熟调制+新格）。
        见证：d_new/d_old = 学前 − 学后（正 = 变好）。gate/gate_why 仍写 sleep_log 供观测。
        52 号机制2：睡前结算本觉的新经历标记 ⇒ grow 新格（保功能扩格，旧格原样搬）。"""
        life, lib, m = self.life, self.life.lib, self.life.m
        n = len(lib.level)
        wit = [j for j in range(n) if lib.level[j] == 0 and lib.source[j] in WORLD_SOURCES and is_witness(j, self.wit_mod)]
        w_new = [j for j in wit if j >= self.last_n][-self.wit_n:]
        old = [j for j in wit if j < self.last_n]
        w_old = old[:: max(1, len(old) // self.wit_n)][: self.wit_n]
        picks = life.pick_replay(self.steps, sources=WORLD_SOURCES, keep=lambda j: not is_witness(j, self.wit_mod))
        self.last_n = n
        eps = [(self.episode(j), lib.end_pos[j]) for j in picks]
        eps = [e for e in eps if len(e[0][0]) >= 2 and any(e[0][1])]
        meta_eps = self.pick_meta_replay(self.meta_steps)
        if not eps and not meta_eps:
            return None
        Ln0, h0 = self.measure(w_new)
        Lo0, _ = self.measure(w_old)
        # CE 复习与组合 meta-replay 轮转交错（26 §2.2）；同一 learn_replay/learn_step。
        ce = [(toks, ext, None, end) for (toks, ext), end in eps]
        meta = [(toks, None, mask, end) for toks, mask, end in meta_eps]
        merged, ci, mi = [], 0, 0
        while ci < len(ce) or mi < len(meta):
            if ci < len(ce):
                merged.append(ce[ci]); ci += 1
            if mi < len(meta):
                merged.append(meta[mi]); mi += 1
        for toks, ext, mask, end in merged:
            life.learn_replay(toks, ext, end, target_mask=mask)
        # 52 号机制2：新经历流新格。本觉学习中标记的新经历 ⇒ grow（保功能，旧格原样搬，新格 usage=0 好写）。
        grew = life.settle_grow()
        m.eval()
        Ln1, h1 = self.measure(w_new)
        Lo1, _ = self.measure(w_old)
        # 逆熵门 = 观测仪表：只算判据记账，不回滚。
        gate_ok, gate_why = True, "off"
        if self.gate:
            pr0b = pr_boot(h0, self.n_boot) if h0 is not None and len(h0) >= 2 else None
            pr1 = participation(h1) if h1 is not None else None
            gate_ok, gate_why = entropy_gate(Ln0 - Ln1, Lo0 - Lo1, pr0b, pr1, self.gate_z)
        prototypes = self.dream()
        rec = {"upper": len(upper_params(m)) - 1, "episodes": len(eps), "meta_episodes": len(meta_eps),
               "d_new": (Ln0 - Ln1).mean().item() if len(Ln0) else None,
               "d_old": (Lo0 - Lo1).mean().item() if len(Lo0) else None,
               "pr_before": participation(h0) if h0 is not None else None,
               "pr_after": participation(h1) if h1 is not None else None,
               "gate": gate_ok, "gate_why": gate_why, "grew": grew,
               "prototypes": len(prototypes)}
        self.log.append(rec)
        if life.path:
            with open(os.path.join(life.path, "sleep_log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def save_weights(model, path):
    """05 的规矩：先写临时文件、fsync、重读验证、原子换入。"""
    if not path:
        return
    os.makedirs(path, exist_ok=True)
    f = os.path.join(path, "weights.pt")
    tmp = f + ".tmp"
    torch.save({"model": model.state_dict()}, tmp, _use_new_zipfile_serialization=False)  # >2GiB zip 损坏
    with open(tmp, "rb+") as h:
        os.fsync(h.fileno())
    try:
        chk = torch.load(tmp, weights_only=True)["model"]
        ok = all(torch.equal(chk[k], v) for k, v in model.state_dict().items())
    except Exception:
        ok = False
    if not ok:
        if os.path.exists(tmp): os.remove(tmp)
        raise IOError("权重写盘后重读不一致")
    os.replace(tmp, f)