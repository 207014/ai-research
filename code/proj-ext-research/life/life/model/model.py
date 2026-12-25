"""整个模型。训练（一个窗口并行）和运行（一拍一个 token）走同一条前向计算，测试里逐位对照。

  emb → 第 0、1 层（G，因果、一生不变）→ h2
  切句；每句：整句平均（扣掉公共分量）投影成卡 / 钥匙，h2 本身就是这句的记忆内容（存下来，借回时直接用）
  句末：卡 + 内容入库，同一层满 fan 条收成上一层一条（句 → 段 → 事）
  该查的句末：找 ret_rounds 轮、每轮 k_ret 条，只在工作窗之外找；第 2 轮拿第 1 轮没解释掉的部分再找
  第 2–7 层：G 层是快权重（时间尺度逐层变长）；A 层 = 滑窗注意力 + 读记忆（每条借回的单独做注意力，按检索权重加权融合）；
           pkm_layers 的 FFN 是共享值表的稀疏键值记忆
  窗口末：最后一个查询借到的东西接力；按句内损失写重要度；库里本窗口新存的 detach
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from life.model.attn import SWA, MemKV, MemRead
from life.model.config import Config
from life.model.gdn import GDN
from life.model.hc import HCRead, hc_write
from life.model.lib import row_exp
from life.model.memory import PKMemory
from life.model import vocab as V


class FFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, cfg, kind, band, values=None):
        super().__init__()
        self.kind = kind
        self.n1, self.n2 = nn.RMSNorm(cfg.d), nn.RMSNorm(cfg.d)
        self.mix = GDN(cfg, band) if kind == "G" else SWA(cfg)
        self.ffn = PKMemory(cfg, values) if values is not None else FFN(cfg.d, cfg.ffn)
        if kind == "A":
            self.n3 = nn.RMSNorm(cfg.d)
            self.cross = MemRead(cfg)

    def forward(self, x, st, pos=None, window=None, plan=None, kv=None, qadd=None):
        if self.kind == "G":
            y, st = self.mix(self.n1(x), st)
            x = x + y
        else:
            y, st = self.mix(self.n1(x), pos, window, st)
            x = x + y
            if plan is not None:
                x = x + self.cross(self.n3(x), plan, kv, qadd)
        return x + self.ffn(self.n2(x)), st


class UnitState:
    """切句状态。没读完的那一句接力到下一窗口：已读部分的 token、h2 行、中心化激活之和（不带梯度）。
    ev_src / ev_first：事件的边界与位置（17 号）。事件 = 同一来源类型的一段（<外>…<外>），来源类型一切换就是新事件；
    ev_first = 本事件第一句的库 id，事件内按位置取细节用。"""

    def __init__(self):
        self.ulen = self.ncontent = 0
        self.since_q = 10 ** 9
        self.source = V.SRC_WORLD
        self.ev_src = V.SRC_WORLD                           # 当前事件的来源类型（_scan 判边界用）
        self.ev_first, self.ev_first_next, self.ev_carry = -1, True, False
        self.toks = []
        self.hbuf = self.hsum = None


class Ctx:
    """B 条流的接力状态。
    一生都在的：pos、gdn（快权重 S；睡眠只按各层的遗忘速度衰减）、库、身份、激活统计、分层记忆里没收满的组。
    工作记忆（reset_working = 睡觉时清）：A 层工作窗、切句状态、接力的借书。"""

    def __init__(self, B, libs, identity=None, n_ident=2):
        self.B, self.pos, self.libs = B, 0, libs
        self.identity = identity or [[[] for _ in range(n_ident)] for _ in range(B)]
        self.write, self.ptr_hint = True, -1
        self.record_calls = False                          # 生活 tick 才记调用/共现；训练与睡眠重放不记
        self.gdn, self.hn_sum, self.hn_n = {}, None, 0
        self.lvl = [dict() for _ in range(B)]
        self.ident_cache = {}
        self.reset_working()

    def detach(self):
        """截断反向图（训练里每个窗口之间调用）：状态照旧接力，梯度不跨窗口。"""
        for l, st in self.gdn.items():
            self.gdn[l] = {k: v.detach() for k, v in st.items()}

    def reset_working(self):
        self.kv = {}
        self.units = [UnitState() for _ in range(self.B)]
        self.carry = [None] * self.B
        self.reset_pos = self.pos


def _quant(x, scale):
    """int8 量化（直通梯度）：和 Rust 库里存的 int8 一一对应。"""
    r = torch.round(x * scale).clamp(-127, 127) / scale
    return x + (r - x).detach()


def _quant_rows(x):
    """按行 int8·2^e 量化（直通梯度）。乘除 2 的幂是精确的，所以 Rust 库存的整数取回来逐位相同。"""
    e = row_exp(x)[..., None]
    r = torch.ldexp(torch.round(torch.ldexp(x.detach(), -e)).clamp(-127, 127), e)
    return x + (r - x).detach()


class LifeModel(nn.Module):
    world_srcs = frozenset(V.SRC_OF_ID[k] for k in V.TYPE_IDS) | {V.SRC_EMPTY}     # 事件只在"外界类型"之间切换：体感/后果/时间/空/外

    def __init__(self, cfg: Config, end_ids):
        super().__init__()
        assert all(k == "G" for k in cfg.pattern[: cfg.n_lo]), "前两层必须是 G"
        assert all(cfg.n_lo <= l < cfg.n_layers for l in cfg.pkm_layers), "记忆层不能放在下层：下层一生不变，库才一生有效"
        assert cfg.cand_m >= cfg.k_ret
        self.cfg, self.end_ids = cfg, set(end_ids)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d)
        nn.init.normal_(self.emb.weight, std=cfg.d ** -0.5)        # 随宽度缩放；配合 GDN 输出小初始化，词身份留得住
        self.mem_values = nn.Embedding(cfg.pkm_sub ** 2, cfg.d)    # 全模型唯一的一张值表
        nn.init.normal_(self.mem_values.weight, std=cfg.d ** -0.5)
        self.mem_values.register_buffer("usage", torch.zeros(cfg.pkm_sub ** 2))   # 每格被读次数：训练时给没用过的格子一点优先权
        # 旧睡眠（SMF 选行）的背景计数：16 号起不再使用，保留仅为严格加载旧 checkpoint（s1–s5）；不再写入
        self.register_buffer("bg_presence", torch.zeros(cfg.pkm_sub ** 2, dtype=torch.int32))
        self.register_buffer("bg_batches", torch.zeros((), dtype=torch.int64))
        rank = [cfg.pattern[:i].count("G") for i in range(cfg.n_layers)]
        self.blocks = nn.ModuleList([Block(cfg, k, (cfg.hl_base ** r, cfg.hl_base ** (r + 1)), self.mem_values if i in cfg.pkm_layers else None)
                                     for i, (k, r) in enumerate(zip(cfg.pattern, rank))])
        self.fnorm, self.ret_norm = nn.RMSNorm(cfg.d), nn.RMSNorm(cfg.d)
        self.wq_ret = nn.Linear(cfg.d, cfg.card_dim, bias=False)   # 钥匙 / 卡 = 整句平均状态的投影
        self.wc_ret = nn.Linear(cfg.d, cfg.card_dim, bias=False)
        self.wq_res = nn.Linear(cfg.card_dim, cfg.card_dim, bias=False)   # 误差 → 第 2 轮钥匙的修正；零初始化 = 起步时第 2 轮取下 k 个
        nn.init.zeros_(self.wq_res.weight)
        self.age_b, self.sal_b = nn.Embedding(cfg.age_buckets, 1), nn.Embedding(cfg.sal_buckets, 1)
        self.lvl_b = nn.Embedding(cfg.n_levels, 1)
        for e in (self.age_b, self.sal_b, self.lvl_b):
            nn.init.zeros_(e.weight)
        self.pq = nn.Embedding(cfg.unit_cap + 1, cfg.d)            # 句内位置，只加在 A 层的 query 上
        nn.init.normal_(self.pq.weight, std=0.02)
        self.mem_kv = MemKV(cfg)
        self.pos_w = nn.Parameter(torch.zeros(()))       # 位置条目（事件内按位置直取）的融合权重；0 = 起步等于没借（与 MemRead.wo 零初始化同一思路）
        w = torch.ones(cfg.vocab_size)
        for i in V.LOW_WEIGHT:
            w[i] = 0.5
        self.register_buffer("loss_w", w, persistent=False)

    def new_ctx(self, B, libs, identity=None):
        return Ctx(B, libs, identity, self.cfg.n_ident)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    # ---------- 小工具 ----------
    def _card(self, pm):
        return _quant(F.normalize(self.wc_ret(pm), dim=-1) * math.sqrt(self.cfg.card_dim), self.cfg.card_q)

    def _query(self, pm):
        return _quant(F.normalize(self.wq_ret(pm), dim=-1) * math.sqrt(self.cfg.card_dim), self.cfg.card_q)

    def score_bias(self, age, sal, lvl):
        cfg = self.cfg
        ab = self.age_b(torch.log2(age.float().clamp(min=0) + 1).floor().long().clamp(max=cfg.age_buckets - 1)).squeeze(-1)
        return ab + self.sal_b((sal >> 5).clamp(max=cfg.sal_buckets - 1)).squeeze(-1) + self.lvl_b(lvl.clamp(max=cfg.n_levels - 1)).squeeze(-1)

    def _scan(self, ids, st):
        """切句。返回 ([(i, store, query, toks, source, ulen, ev_end)], 每个 token 在句内的位置；查询句末记 0）。
        ev_end：这句是它所在事件的最后一句（17 号 §1：事件 = 同一外界类型的一段，来源类型切换 = 边界；
        自己的格（说/想/动…）属于当前事件）。切换发生在窗口开头时，上一窗口的末句已经是 ev_end——由 st.ev_carry 带过来。"""
        cfg, ev, offs = self.cfg, [], []
        for i, t in enumerate(ids):
            st.ulen += 1
            offs.append(st.ulen)
            st.toks.append(t)
            src = V.SRC_OF_ID.get(t)
            if src in self.world_srcs and src != st.ev_src:                 # 外界类型切换 = 事件边界
                st.ev_src = src
                last = next((k for k in range(len(ev) - 1, -1, -1) if ev[k][1]), None)
                if last is not None:
                    ev[last] = ev[last][:-1] + (True,)                      # 本窗口内：最近一句入库的是事件末句
                else:
                    st.ev_carry = True                                      # 跨窗口：上一窗口的末句（本窗口还没入库过）
            if src is not None:
                st.source = src
            if V.is_content(t):
                st.ncontent += 1
            st.since_q += 1
            if t in self.end_ids or st.ulen >= cfg.unit_cap:
                store = st.ncontent >= 1
                query = t == V.SELF or (store and st.since_q >= cfg.min_gap)
                ev.append((i, store, query, st.toks, st.source, st.ulen, False))
                st.ulen = st.ncontent = 0
                st.toks = []
                if query:
                    st.since_q = 0
                    offs[-1] = 0              # 句末这个字自己就读刚借回的东西：下一句第一个字由它预测
        return ev, offs

    def _center(self, h2, ctx):
        """ret_norm 后扣掉“到此为止的平均激活”（因果累计、跨窗口接力）：不扣，整句平均会被所有 token 共享的大方向淹没。"""
        B, T, D = h2.shape
        hn = self.ret_norm(h2)
        ps = ctx.hn_sum if ctx.hn_sum is not None else hn.new_zeros(B, D)
        run = (ps[:, None, :] + hn.cumsum(1)) / (ctx.hn_n + torch.arange(1, T + 1, device=hn.device, dtype=hn.dtype))[None, :, None]
        ctx.hn_sum, ctx.hn_n = (ps + hn.sum(1)).detach(), ctx.hn_n + T
        return hn - run

    @staticmethod
    def _units(hn, h2, events, units):
        """每个句末：整句的中心化平均（算卡 / 钥匙）与整句的 h2 行（记忆内容）。没读完的那一句接力到下一窗口。"""
        B, T, _ = hn.shape
        cs = F.pad(hn.cumsum(1), (0, 0, 1, 0))
        pm, content = {}, {}
        for b in range(B):
            st, last = units[b], -1
            for e in events[b]:
                seg_h, seg_s = h2[b, last + 1: e[0] + 1], cs[b, e[0] + 1] - cs[b, last + 1]
                if last < 0 and st.hsum is not None:
                    seg_h = seg_h if st.hbuf.shape[0] == 0 else torch.cat([st.hbuf, seg_h])
                    seg_s = seg_s + st.hsum
                pm[(b, e[0])], content[(b, e[0])] = seg_s / e[5], seg_h
                last = e[0]
            tail_h, tail_s = h2[b, last + 1:], cs[b, T] - cs[b, last + 1]
            if last < 0 and st.hsum is not None:
                tail_h = tail_h if st.hbuf.shape[0] == 0 else torch.cat([st.hbuf, tail_h])
                tail_s = tail_s + st.hsum
            st.hbuf, st.hsum = tail_h.detach(), tail_s.detach()
        return pm, content

    # ---------- 写库与分层 ----------
    def _store(self, ctx, st, cards, content):
        """st：[(b, 事件)]，与 cards 一一对应。每句：卡 + 内容入库、进本层组。事件末句（e[6]）→ 把这个事件收成一段。
        ev_first < 0 = 这句是新事件的第一句（_scan 切换时清零），入库后记下它的 id（事件内按位置取细节的起点，17 号 §2）。
        ev_carry：切换发生在本窗口开头、上一窗口的末句早已入库 → 本窗口第一句入库前先把上一个事件收掉。"""
        entry_of = {}
        for (b, e), card in zip(st, cards):
            u, lib = ctx.units[b], ctx.libs[b]
            if u.ev_carry:                              # 跨窗口遗留的事件边界：先收上一事件
                u.ev_carry, u.ev_first_next = False, True
                self._close(ctx, b, 0)
            j = lib.append(e[3], card, _quant_rows(content[(b, e[0])]), ctx.pos + e[0], e[4], 0,
                           ctx.ptr_hint if e[4] == V.SRC_THOUGHT else -1)
            entry_of[(b, e[0])] = j
            self._roll_up(ctx, b, 0, j)
            if u.ev_first_next:                         # 新事件的第一句：记起点（事件内按位置取细节，17 号 §2）
                u.ev_first, u.ev_first_next = j, False
            if e[6]:                                    # 事件末句：收段；下一句是新事件的开头
                self._close(ctx, b, 0)
                u.ev_first_next = True
        return entry_of

    def _roll_up(self, ctx, b, lvl, j):
        """每句都进本层的组；0 层不按数量收（事件结束才收，见 _store）；1 层起每 fan 条收成上一层一条；顶层不入组。"""
        if lvl + 1 >= self.cfg.n_levels:
            return
        grp = ctx.lvl[b].setdefault(lvl, [])
        grp.append(j)
        if lvl > 0 and len(grp) == self.cfg.fan:
            self._close(ctx, b, lvl)

    def _close(self, ctx, b, lvl):
        """把第 lvl 层的一组收成第 lvl+1 层的一条：卡 = 子卡之和归一化，内容 = 各子条目内容的平均按顺序并排（整件事同时在场），
        超过 unit_cap 行时按顺序分组平均折到 unit_cap 行（事件不定长，长文几百句；骨架本来是有损压缩，顺序保留、分辨率降，
        且 MemKV 的句内位置嵌入只有 2·unit_cap+2 行——不折会越界，实测炸过这里）。
        end_pos = max(组内最大, 库里最后一条)：上层条目是“现在”造的，只有晚于库里一切已存内容才可被检索，这也正是
        库 end_pos 不减约定所要求的位置（睡前收部分组时，组内最大可能小于一条晚入库的零散句，实测炸过这里）。"""
        cfg, lib = self.cfg, ctx.libs[b]
        kids = ctx.lvl[b].pop(lvl, [])
        if len(kids) < 2:
            return
        kids = sorted(kids, key=lambda j: lib.end_pos[j])
        card = _quant(F.normalize(lib.cards(torch.tensor(kids)).sum(0), dim=-1) * math.sqrt(cfg.card_dim), cfg.card_q)
        rows = torch.stack([lib.content[c].mean(0) for c in kids])          # [K, D] 每个子条目的平均
        K = len(kids)
        if K > cfg.unit_cap:                                                 # 按顺序分 unit_cap 组（前 K % cap 组多一个），各组取平均
            g, r = divmod(K, cfg.unit_cap)
            sizes = [g + (1 if i < r else 0) for i in range(cfg.unit_cap)]
            bounds = [0] + list(torch.tensor(sizes).cumsum(0).tolist())
            rows = torch.stack([rows[bounds[i]:bounds[i + 1]].mean(0) for i in range(cfg.unit_cap)])
        content = _quant_rows(rows)
        ep = max(max(lib.end_pos[j] for j in kids), lib.end_pos[-1] if lib.end_pos else 0)
        p = lib.append([], card, content, ep, lib.source[kids[-1]], 0, kids[0], level=lvl + 1)
        self._roll_up(ctx, b, lvl + 1, p)

    def close_levels(self, ctx, b):
        """睡前收组：从下往上，下层收出来的新条目进上层的组。"""
        if ctx.write:
            for lvl in range(self.cfg.n_levels - 1):
                self._close(ctx, b, lvl)
            ctx.libs[b].detach()

    @torch.no_grad()
    def decay_state(self, ctx, n):
        """睡了 n 拍、没有输入：每个 G 层按它自己学到的遗忘速度衰减，感官缓冲清零。没有新参数。"""
        for l, blk in enumerate(self.blocks):
            if blk.kind == "G" and l in ctx.gdn:
                st = ctx.gdn[l]
                f = (n * blk.mix.rest_rate()).exp().to(st["S"].dtype)
                ctx.gdn[l] = {"S": st["S"] * f[None, :, None, None], "conv": torch.zeros_like(st["conv"])}

    @torch.no_grad()
    def grow_memory(self, n_new):
        """保持功能的生长（Net2Net 式）：把记忆格子从 n² 扩到 n_new²。旧 (i1,i2) 格子的值原样搬到新地址、旧半键行不变，
        只往外加新格子（随机初始化，日后被读到才学）。旧知识不动。调用后需重建优化器（值表换了新张量）。"""
        cfg = self.cfg
        n, D = cfg.pkm_sub, cfg.d
        assert n_new > n
        ref = self.mem_values.weight
        old_usage = self.mem_values.usage
        new = torch.randn(n_new * n_new, D, device=ref.device, dtype=ref.dtype) * (D ** -0.5)
        new.view(n_new, n_new, D)[:n, :n] = ref.data.view(n, n, D)        # 旧格子的值不变
        self.mem_values = nn.Embedding(n_new * n_new, D).to(ref.device, ref.dtype)
        self.mem_values.weight.data = new
        usage = torch.zeros(n_new * n_new, device=ref.device)
        usage.view(n_new, n_new)[:n, :n] = old_usage.view(n, n)        # 旧格子的使用次数保留，新格子从 0 起（优先权高）
        self.mem_values.register_buffer("usage", usage)
        for blk in self.blocks:
            if isinstance(blk.ffn, PKMemory):
                mm = blk.ffn
                for kp in (mm.k1, mm.k2):
                    nk = torch.randn(mm.H, n_new, mm.dq // 2, device=kp.device, dtype=kp.dtype)
                    nk[:, :n] = kp.data                                    # 旧半键行不变
                    kp.data = nk
                mm.n, mm.values = n_new, [self.mem_values]
        bg = torch.zeros(n_new, n_new, dtype=self.bg_presence.dtype, device=self.bg_presence.device)
        bg[:n, :n] = self.bg_presence.view(n, n)
        self.bg_presence = bg.flatten()
        cfg.pkm_sub = n_new

    @torch.no_grad()
    def grow_ffn(self, new_ffn):
        """保持功能的加宽（Net2Net）：上层的稠密 FFN 中间层从 cfg.ffn 扩到 new_ffn。
        新神经元的输入权重 = 旧神经元的平均；输出权重 = 0（函数严格不变，训练中逐渐分化出本事）。
        只动 FFN 内部，d 维边界（emb / 下层 / 库 / 建卡头）一个都不碰。调用后重建优化器（多了新参数）。"""
        cfg = self.cfg
        assert new_ffn > cfg.ffn
        for l, blk in enumerate(self.blocks):
            if l < cfg.n_lo or not isinstance(blk.ffn, FFN):     # 下层与建卡头一生不变；记忆层由 grow_memory 长
                continue
            w1, w2, w3 = blk.ffn.w1.weight, blk.ffn.w2.weight, blk.ffn.w3.weight
            k = new_ffn - cfg.ffn
            blk.ffn.w1 = nn.Linear(cfg.d, new_ffn, bias=False).to(w1.device, w1.dtype)
            blk.ffn.w2 = nn.Linear(cfg.d, new_ffn, bias=False).to(w2.device, w2.dtype)
            blk.ffn.w3 = nn.Linear(new_ffn, cfg.d, bias=False).to(w3.device, w3.dtype)
            blk.ffn.w1.weight.data = torch.cat([w1.data, w1.data.mean(0, keepdim=True).expand(k, -1)])
            blk.ffn.w2.weight.data = torch.cat([w2.data, w2.data.mean(0, keepdim=True).expand(k, -1)])
            blk.ffn.w3.weight.data = torch.cat([w3.data, w3.data.new_zeros(cfg.d, k)], 1)
        cfg.ffn = new_ffn

    # ---------- 找 ----------
    def _find(self, lib, q, qs, qpos, cut, train, hook, ids_row, opt):
        """一条流里这一批查询的 ret_rounds 轮检索。返回 ids [nq,R·k]、分数 [nq,R·k]、老师的检索损失（或 None）。"""
        cfg = self.cfg
        picks, scores, rl = [], [], []
        for r in range(cfg.ret_rounds):
            seen = torch.cat(picks, 1) if picks else None
            ids_c, dots = lib.candidates(q, cut, cfg.cand_m + r * cfg.k_ret)      # 多取几个，扣掉已借的还剩 M 个
            if seen is not None:
                ids_c = ids_c.masked_fill((ids_c[:, :, None] == seen[:, None, :]).any(-1), -1)
            end_c, sal_c, lv, ptr_c = lib.meta(ids_c)
            # 上层段/事不冒充经历；0 层想/原型可作上下文。无效 id 置 -1，避免全 -inf softmax 出 NaN。
            real = (ids_c >= 0) & ((ptr_c < 0) | (lv == 0))
            ids_c = ids_c.masked_fill(~real, -1)
            sc = (dots / math.sqrt(cfg.card_dim) + self.score_bias(qpos[:, None] - end_c, sal_c, lv).to(dots.dtype)).masked_fill(~real, float("-inf"))
            noisy = sc - cfg.gumbel_tau * torch.log(-torch.log(torch.rand_like(sc).clamp(1e-9, 1 - 1e-9))) if train else sc
            sel = noisy.topk(cfg.k_ret, dim=1).indices
            ch, cs = ids_c.gather(1, sel), sc.gather(1, sel)
            if train and hook is not None:
                ch, cs, l = hook(self, lib, q, qs, ids_row, cut, qpos, ch, cs, seen, opt)
                if l is not None:
                    rl.append(l)
            picks.append(ch)
            scores.append(cs)
            if r + 1 < cfg.ret_rounds:           # 误差 = 钥匙里、借回来的卡没解释掉的部分
                wr = torch.softmax(cs.masked_fill(ch < 0, -1e9), 1).masked_fill(ch < 0, 0.0)
                got = (wr[..., None] * lib.cards(ch).to(q.dtype)).sum(1)
                q = _quant(q + self.wq_res(q - got), cfg.card_q)
        return torch.cat(picks, 1), torch.cat(scores, 1), (sum(rl) / len(rl) if rl else None)

    def _positional(self, lib, ev_first, cut, exclude):
        """事件内按位置直取（17 号 §2）：本事件已入库、在工作窗之外、不是“想”的句子，最近的 ev_fetch_cap 条。
        不走相似检索——位置就是索引。exclude：相似检索已借到的，不重复。返回 id 列表。"""
        cap = self.cfg.ev_fetch_cap
        if cap <= 0 or ev_first < 0:
            return []
        out = []
        for j in range(lib.prefix_len(cut) - 1, ev_first - 1, -1):     # 从最近的往回
            if lib.level[j] != 0 or lib.source[j] == V.SRC_THOUGHT or j in exclude:
                continue
            out.append(j)
            if len(out) == cap:
                break
        return out

    def _retrieve(self, ctx, events, qv, ids_l, window, opt):
        cfg = self.cfg
        train, hook = bool(opt.get("train")), opt.get("teacher")
        buf, rl, k = [[] for _ in events], [], 0
        for b, evs in enumerate(events):
            qs = [e for e in evs if e[2]]
            if not qs:
                continue
            lib = ctx.libs[b]
            q = qv[k: k + len(qs)]
            k += len(qs)
            qpos = torch.tensor([ctx.pos + e[0] for e in qs], device=q.device)
            cut = torch.clamp(qpos - window, min=ctx.reset_pos - 1)
            ids, sc, l = self._find(lib, q, qs, qpos, cut, train, hook, ids_l[b], opt)
            if l is not None:
                rl.append(l)
            w = torch.softmax(sc.masked_fill(ids < 0, -1e9), 1).masked_fill(ids < 0, 0.0)
            if cfg.ev_fetch_cap > 0:                                    # 位置条目：无条件占 cap 个槽（没有就填 -1），每段条目数才恒定
                ev0, pw = ctx.units[b].ev_first, self.pos_w.to(w.dtype)
                pos = [self._positional(lib, ev0, int(cut[r]), set(ids[r].tolist())) for r in range(len(qs))]
                pi = torch.tensor([p + [-1] * (cfg.ev_fetch_cap - len(p)) for p in pos], device=ids.device)
                ids = torch.cat([ids, pi], 1)
                w = torch.cat([w, torch.where(pi >= 0, pw, torch.zeros_like(pw)).expand(len(qs), -1).to(w.dtype)], 1)
            for r, e in enumerate(qs):
                p = int(qpos[r])
                row = ids[r].tolist()
                cont = lib.fetch(row, p)
                if cfg.ev_fetch_cap > 0:                                # 位置条目：内容 detach——它是"按位置读旧细节"，不是"学会找"的信号；
                    for i in range(len(row) - cfg.ev_fetch_cap, len(row)):   # 不切断会让每个位置条目挂一条建卡路径进反传图（实测反传慢 4 倍）。
                        if cont[i] is not None:                           # pos_w 的梯度保留（模型仍能学会"用不用位置条目"）。
                            cont[i] = cont[i].detach()
                buf[b].append((e[0], ids[r], w[r], p, cont))
        return buf, (sum(rl) / len(rl) if rl else None)

    def _ident(self, ctx, b):
        """身份槽的内容：身份原文过下层（下层一生不变，所以运行时缓存；训练时每次现算）。"""
        out = []
        for toks in ctx.identity[b]:
            if not toks:
                continue
            t = tuple(toks[: 2 * self.cfg.unit_cap])
            h = None if self.training else ctx.ident_cache.get(t)
            if h is None:
                x = self.emb(torch.tensor([t], device=self.emb.weight.device))
                for l in range(self.cfg.n_lo):
                    x, _ = self.blocks[l](x, None)
                h = x[0]
                if not self.training:
                    h = ctx.ident_cache[t] = h.detach()
            out.append(h)
        return out

    def _plan(self, ctx, buf, B, T, ref):
        """读记忆的计划。一个“段”= 两个查询之间的 token，共用同一批借回的条目：每条流 = 接力下来的借书（段 0）+ 本窗口每个查询一段。
        条目表 h（激活，补齐成同长）；每段借了哪几条 + 身份槽 seg_i / seg_w；每个 token 属于哪一段；每段的 token 平铺下标 grp。
        全是向量运算：段在每条流里是连续的，段内序号 = 平铺下标 − 段首。"""
        cfg = self.cfg
        m = cfg.ret_rounds * cfg.k_ret + (cfg.ev_fetch_cap if cfg.ev_fetch_cap > 0 else 0)   # 每段借几条：相似 R·k + 位置 cap
        items, rows_i, rows_w, tok_seg = [], [], [], []

        def add(t):
            items.append(t)
            return len(items) - 1
        for b in range(B):
            ident = [add(t) for t in self._ident(ctx, b)]
            c = ctx.carry[b]
            groups = ([(c["items"], c["w"])] if c is not None else [([None] * m, ref.new_zeros(m))]) + [(x[4], x[2]) for x in buf[b]]
            base = len(rows_i)
            for cont, w in groups:
                rows_i.append([-1 if t is None else add(t) for t in cont] + ident + [-1] * (cfg.n_ident - len(ident)))
                rows_w.append(F.pad(w.to(ref.dtype), (0, cfg.n_ident), value=1.0))
            qi = torch.tensor([x[0] for x in buf[b]], dtype=torch.long)
            tok_seg.append(base + torch.searchsorted(qi, torch.arange(T), right=True))
        if not items:
            return None
        lens = torch.tensor([t.shape[0] for t in items])
        cnt = torch.bincount(torch.cat(tok_seg), minlength=len(rows_i))   # 每段多少 token
        start = cnt.cumsum(0) - cnt                                       # 每段第一个 token 的平铺下标（段内 token 连续）
        g = torch.arange(int(cnt.max()))
        grp = (start[:, None] + g).masked_fill(g >= cnt[:, None], -1)     # 第 s 段 = start[s], start[s]+1, …；不足补 -1
        dev = ref.device
        return {"h": pad_sequence([t.to(ref.dtype) for t in items], batch_first=True), "mask": (torch.arange(int(lens.max()))[None] < lens[:, None]).to(dev),
                "seg_i": torch.tensor(rows_i).to(dev), "seg_w": torch.stack(rows_w), "grp": grp.to(dev)}

    # ---------- 主流程 ----------
    def _read_write(self, h2, ids, ctx, window, opt):
        B, T, _ = h2.shape
        ids_l = ids.tolist()
        scans = [self._scan(ids_l[b], ctx.units[b]) for b in range(B)]
        events, offs = [x[0] for x in scans], torch.tensor([x[1] for x in scans], device=ids.device)
        hn = self._center(h2, ctx)
        pm, content = self._units(hn, h2, events, ctx.units)
        st = [(b, e) for b in range(B) for e in events[b] if e[1]] if ctx.write else []
        qe = [(b, e) for b in range(B) for e in events[b] if e[2]]
        entry_of = self._store(ctx, st, self._card(torch.stack([pm[(b, e[0])] for b, e in st])), content) if st else {}
        qv = self._query(torch.stack([pm[(b, e[0])] for b, e in qe])) if qe else None
        buf, ret_loss = self._retrieve(ctx, events, qv, ids_l, window, opt)
        plan = self._plan(ctx, buf, B, T, h2)
        info = {"events": events, "entry_of": entry_of, "buf": buf, "ret_loss": ret_loss,
                "sel": {b: [(x[0], x[1].tolist()) for x in buf[b]] for b in range(B) if buf[b]}}
        return plan, info, offs

    def forward(self, ids, ctx, targets=None, window=None, opt=None):
        """window：工作窗宽度（注意力最多看 window_max）；检索只借 window 之外的（给很大的 window = 不借）。"""
        cfg, opt = self.cfg, opt or {}
        B, T = ids.shape
        window = window or cfg.window_max
        pos = ctx.pos + torch.arange(T, device=ids.device)[None].expand(B, T)
        x = self.emb(ids)
        for l in range(cfg.n_lo):
            x, ctx.gdn[l] = self.blocks[l](x, ctx.gdn.get(l))
        plan, info, offs = self._read_write(x, ids, ctx, window, opt)
        kv = self.mem_kv(plan["h"]) if plan is not None else None
        qadd = self.pq(offs.clamp(max=cfg.unit_cap))
        aw = min(window, cfg.window_max)
        for l in range(cfg.n_lo, cfg.n_layers):
            blk = self.blocks[l]
            if blk.kind == "G":
                x, ctx.gdn[l] = blk(x, ctx.gdn.get(l))
            else:
                x, ctx.kv[l] = blk(x, ctx.kv.get(l), pos, aw, plan, kv, qadd)
        logits = F.linear(self.fnorm(x), self.emb.weight)
        out = {"logits": logits, "h": x, "aux": info}
        nll = None
        if targets is not None:
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(B, T)
            w = self.loss_w[targets]
            out["loss"] = (nll * w).sum() / w.sum()
            out["nll"] = nll
        self._finish(ctx, info, nll, T)
        return out

    def _finish(self, ctx, info, nll, T):
        """窗口末：接力最后一个查询借到的东西；记调用（真被借回的 +1，同一查询一起借回的记共现）；
        写重要度（句内逐词损失的均值，只动高 3 位）；detach 库里的新条目；位置前进。"""
        for b in range(ctx.B):
            if info["buf"][b]:
                _, _, w, _, cont = info["buf"][b][-1]
                ctx.carry[b] = {"items": [None if t is None else t.detach() for t in cont], "w": w.detach()}
            lib = ctx.libs[b]
            if ctx.record_calls and not self.training:         # 只记生活调用：训练/睡眠重放/量见证由调用方关闭
                for x in info["buf"][b]:
                    js = sorted({j for j in x[1].tolist() if j >= 0})
                    for j in js:
                        lib.bump_calls(j)
                    for a in range(len(js)):
                        for c in range(a + 1, len(js)):
                            key = (js[a], js[c])
                            lib.co_counts[key] = lib.co_counts.get(key, 0) + 1
            if ctx.write:
                if nll is not None:
                    nl = nll[b].detach().tolist()
                    for e in info["events"][b]:
                        j = info["entry_of"].get((b, e[0]))
                        if j is not None:
                            a = max(e[0] - e[5] + 1, 0)
                            lib.set_sal(j, (lib.sal[j] & 31) | (min(255, int(sum(nl[a: e[0] + 1]) / (e[0] + 1 - a) * 32)) & 0xE0))
                lib.detach()
        ctx.pos += T
