"""编译身体模型（50 号）：我们自研架构的编译变体。

复用 life 的原语（GDN/SWA/HCRead/SparseMoE/PKM/FFN）与活着机制（库/借回/睡眠/逆熵门/连续 tick），
块数/宽度/排布是我们定的容量决策。继承 LifeModel 的库机器（_scan/_store/_center/_units/_find/_retrieve/_plan/_finish），
只重写 __init__/forward/_ident 以支持宽残差（四流坐标）+ 逐类头几何 + 稀疏专家 + 独立读出。

res_mult=4：残差流 = 4 条 2048 维坐标拼接（8192）。原语在 2048 上算，经 HC 读写门进出。
冻结下层 n_lo=2；库借回零初始化（起步不干扰编译功能，生活里学会用库）。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from life.model import vocab as V
from life.model.attn import MemKV
from life.model.config import Config
from life.model.hc import HCRead, hc_write
from life.model.model import LifeModel, Block, FFN
from life.model.moe import SparseMoE


class CompiledBlock(Block):
    """宽残差块：HCRead → 原语（GDN/SWA）→ hc_write；A 层另加库借回；HCRead → ffn → hc_write。"""

    def __init__(self, cfg, kind, band, ffn):
        nn.Module.__init__(self)
        self.kind = kind
        self.hc = True
        self.n1 = HCRead(cfg.d, cfg.res_streams, hub=256, with_inject=True)
        self.n2 = HCRead(cfg.d, cfg.res_streams, hub=256, with_inject=True)
        from life.model.gdn import GDN
        from life.model.attn import SWA, MemRead
        self.mix = GDN(cfg, band) if kind == "G" else SWA(cfg)
        self.ffn = ffn
        if kind == "A":
            self.n3 = nn.RMSNorm(cfg.d_res)
            self.cross = MemRead(cfg, dim=cfg.d_res)

    def forward(self, x, st, pos=None, window=None, plan=None, kv=None, qadd=None):
        if self.kind == "G":
            m, inj = self.n1(x)
            y, st = self.mix(m, st)
            x = hc_write(x, y, inj)
        else:
            m, inj = self.n1(x)
            y, st = self.mix(m, pos, window, st)
            x = hc_write(x, y, inj)
            if plan is not None:
                x = x + self.cross(self.n3(x), plan, kv, qadd)
        m2, inj2 = self.n2(x)
        f = self.ffn(m2)
        return hc_write(x, f, inj2), st


class CompiledModel(LifeModel):
    def __init__(self, cfg: Config, end_ids, expert_store=None, ple=None):
        nn.Module.__init__(self)
        assert all(k == "G" for k in cfg.pattern[: cfg.n_lo])
        assert cfg.res_mult > 1 and cfg.res_streams == cfg.res_mult
        self.cfg, self.end_ids = cfg, set(end_ids)
        self.expert_store = expert_store
        self.ple = ple                                       # 我们的 Engram 注入原语（可选，生活/编译共用）
        self.ple_layer = 1                                   # 注入位置（源层1）
        self._ple_hist = None
        self._ple_ids = []
        D, DR = cfg.d, cfg.d_res
        self.emb = nn.Embedding(cfg.vocab_size, D)
        nn.init.normal_(self.emb.weight, std=D ** -0.5)
        self.out = nn.Embedding(cfg.vocab_size, D)          # untied 读出（读 emb / 写 out 分开）
        nn.init.normal_(self.out.weight, std=D ** -0.5)
        self.mem_values = nn.Embedding(cfg.pkm_sub ** 2, D)
        nn.init.normal_(self.mem_values.weight, std=D ** -0.5)
        self.mem_values.register_buffer("usage", torch.zeros(cfg.pkm_sub ** 2))
        self.register_buffer("bg_presence", torch.zeros(cfg.pkm_sub ** 2, dtype=torch.int32))
        self.register_buffer("bg_batches", torch.zeros((), dtype=torch.int64))
        rank = [cfg.pattern[:i].count("G") for i in range(cfg.n_layers)]
        blocks = []
        for i, (k, r) in enumerate(zip(cfg.pattern, rank)):
            if expert_store is not None:
                ffn = SparseMoE(D, 256, k=8, ffn_sh=cfg.ffn, store=expert_store, layer=i)
            else:
                ffn = FFN(D, cfg.ffn)
            blocks.append(CompiledBlock(cfg, k, (cfg.hl_base ** r, cfg.hl_base ** (r + 1)), ffn))
        self.blocks = nn.ModuleList(blocks)
        self.out_head = HCRead(D, cfg.res_streams, hub=256, with_inject=False)   # 末态四流门控均值 → D
        self.fnorm = nn.RMSNorm(DR)                          # 兼容 upper_params 冻结名（HC 路径用 out_head）
        self.ret_norm = nn.RMSNorm(DR)
        self.wq_ret = nn.Linear(DR, cfg.card_dim, bias=False)
        self.wc_ret = nn.Linear(DR, cfg.card_dim, bias=False)
        self.wq_res = nn.Linear(cfg.card_dim, cfg.card_dim, bias=False)
        nn.init.zeros_(self.wq_res.weight)
        self.age_b, self.sal_b = nn.Embedding(cfg.age_buckets, 1), nn.Embedding(cfg.sal_buckets, 1)
        self.lvl_b = nn.Embedding(cfg.n_levels, 1)
        for e in (self.age_b, self.sal_b, self.lvl_b):
            nn.init.zeros_(e.weight)
        self.pq = nn.Embedding(cfg.unit_cap + 1, DR)
        nn.init.normal_(self.pq.weight, std=0.02)
        self.mem_kv = MemKV(cfg, dim=DR)
        self.pos_w = nn.Parameter(torch.zeros(()))
        w = torch.ones(cfg.vocab_size)
        for i in V.LOW_WEIGHT:
            w[i] = 0.5
        self.register_buffer("loss_w", w, persistent=False)

    def _ident(self, ctx, b):
        out = []
        for toks in ctx.identity[b]:
            if not toks:
                continue
            t = tuple(toks[: 2 * self.cfg.unit_cap])
            h = None if self.training else ctx.ident_cache.get(t)
            if h is None:
                x = self.emb(torch.tensor([t], device=self.emb.weight.device))
                x = x.repeat(1, 1, self.cfg.res_mult)
                for l in range(self.cfg.n_lo):
                    x, _ = self.blocks[l](x, None)
                h = x[0]
                if not self.training:
                    h = ctx.ident_cache[t] = h.detach()
            out.append(h)
        return out

    def forward(self, ids, ctx, targets=None, window=None, opt=None):
        cfg, opt = self.cfg, opt or {}
        if opt.get("backbone"):
            return self.forward_backbone(ids, ctx, targets, window, offload=opt.get("offload", False))
        B, T = ids.shape
        window = window or cfg.window_max
        pos = ctx.pos + torch.arange(T, device=ids.device)[None].expand(B, T)
        x = self.emb(ids).repeat(1, 1, cfg.res_mult)         # hc_init：四流均 = emb
        for l in range(cfg.n_lo):
            x, ctx.gdn[l] = self.blocks[l](x, ctx.gdn.get(l))
        plan, info, offs = self._read_write(x, ids, ctx, window, opt)
        kv = self.mem_kv(plan["h"]) if plan is not None else None
        qadd = self.pq(offs.clamp(max=cfg.unit_cap))
        aw = min(window, cfg.window_max) if cfg.window_max > 0 else window
        for l in range(cfg.n_lo, cfg.n_layers):
            blk = self.blocks[l]
            if blk.kind == "G":
                x, ctx.gdn[l] = blk(x, ctx.gdn.get(l))
            else:
                x, ctx.kv[l] = blk(x, ctx.kv.get(l), pos, aw, plan, kv, qadd)
        rn, _ = self.out_head(x)
        logits = F.linear(rn, self.out.weight)
        out = {"logits": logits, "h": x, "aux": info}
        nll = None
        if targets is not None:
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(B, T)
            w = self.loss_w[targets]
            out["loss"] = (nll * w).sum() / w.sum()
            out["nll"] = nll
        self._finish(ctx, info, nll, T)
        return out

    def _emb_lookup(self, ids):
        """查表：emb 可在 host（int8 省显存），逐行反量化后送到主干设备。"""
        w = self.emb.weight
        if w.device == ids.device:
            return self.emb(ids)
        rows = w[ids.cpu()].to(ids.device)
        return rows

    def forward_backbone(self, ids, ctx, targets=None, window=None, offload=False):
        """纯主干（无库借回）：emb→40块→out_head→logits。编译对拍用（源没有库；我们的库零初始化，
        生活模式才启用）。状态（GDN S/conv、SWA KV、位置）跨调用接力 = 连续思维。
        offload=True：块权重留 host，逐块上 GPU 算完释放（显存不够常驻时用；PCIe 传权重）。"""
        cfg = self.cfg
        B, T = ids.shape
        window = window or cfg.window_max
        dev = self.out.weight.device if not offload else self._offload_dev
        ids = ids.to(dev)
        pos = ctx.pos + torch.arange(T, device=dev)[None].expand(B, T)
        x = self._emb_lookup(ids).repeat(1, 1, cfg.res_mult)
        aw = min(window, cfg.window_max) if cfg.window_max > 0 else window
        if self.ple is not None:
            from life.model.ple import ple_emb
            new_ids = ids[0].tolist()
            prev = getattr(ctx, "_ple_ids", [])
            pe = ple_emb(prev, new_ids, self.ple_tab)
            ctx._ple_ids = prev + new_ids
            hist = getattr(ctx, "_ple_hist", None)
            if hist is None:
                hist = torch.zeros(B, self.ple.hist, cfg.d_res, device=dev)
            pe_t = torch.from_numpy(pe)[None].to(dev)
        for l in range(cfg.n_layers):
            blk = self.blocks[l]
            if self.ple is not None and l == self.ple_layer:
                x, hist = self.ple(x, pe_t, hist)
                ctx._ple_hist = hist
            if offload:
                blk.to(dev)
                if blk.kind == "A":
                    blk.cross.cpu()      # 库借回投影（8192²）backbone 不用，留 host 省显存
            if blk.kind == "G":
                st = ctx.gdn.get(l)
                if st is not None:
                    st = {k: v.to(dev) for k, v in st.items()}
                x, st_new = blk(x, st)
                ctx.gdn[l] = {k: v.cpu() for k, v in st_new.items()} if offload else st_new
            else:
                st = ctx.kv.get(l)
                if st is not None:
                    st = {k: v.to(dev) for k, v in st.items()}
                x, st_new = blk(x, st, pos, aw, None, None, None)
                ctx.kv[l] = {k: v.cpu() for k, v in st_new.items()} if offload else st_new
            if offload:
                blk.cpu()
        if offload:
            self.out_head.to(dev)
        rn, _ = self.out_head(x)
        logits = F.linear(rn, self.out.weight.to(dev) if offload else self.out.weight)
        if offload:
            self.out_head.cpu()
        ctx.pos += T
        out = {"logits": logits, "h": x}
        if targets is not None:
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(B, T)
            out["nll"] = nll
            out["loss"] = nll.mean()
        return out