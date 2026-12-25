"""训练器：一个循环，按 v0.7 的阶段只改开关。流按窗口接力（状态、窗口缓存、库跨窗口，梯度不跨）。"""
import math
import random
import time
import torch

from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.train.teacher import LexicalTeacher
from life.run.sleep import upper_params, only_grad


def anneal(step, total):
    """老师的比例：前 90% 的训练里按余弦从 1 降到 0（RPT 的做法），之后为 0。"""
    x = min(1.0, step / max(1, 0.9 * total))
    return 0.5 * (1 + math.cos(math.pi * x))


def make_opt(model, lr, wd, params=None):
    """两个优化器：稠密 AdamW + 值表 SparseAdam。值表只更新被读到的行（稀疏梯度），学习成本与总格数无关；
    值表学习率是别的的 pkm_lr_mult 倍（PKM：1e-3 对 2.5e-4），无权重衰减。
    params=None：全部可训练参数（预训练）；params=列表：只优化这些（睡眠 = 上层 + 值表，与白天同一条学习规则）。"""
    V = model.mem_values.weight
    params = list(model.parameters()) if params is None else list(params)
    keys = [p for p in params if p is not V and any(p is getattr(b.ffn, s, None)
            for b in model.blocks if isinstance(b.ffn, PKMemory) for s in ("k1", "k2"))]
    special = {id(V)} | {id(p) for p in keys}
    rest = [p for p in params if id(p) not in special]
    if V.device.type != "cpu":
        # DML 无稀疏COO/SparseAdam ⇒ 值表并入稠密 AdamW（lr_mult 同 PKM 倍数），单优化器返回。
        dense = torch.optim.AdamW([{"params": rest, "weight_decay": wd, "lr_mult": 1.0},
                                   {"params": keys, "weight_decay": 0.0, "lr_mult": 1.0},
                                   {"params": [V], "weight_decay": 0.0, "lr_mult": model.cfg.pkm_lr_mult}],
                                  lr=lr, betas=(0.9, 0.95))
        return (dense,)
    dense = torch.optim.AdamW([{"params": rest, "weight_decay": wd, "lr_mult": 1.0},
                               {"params": keys, "weight_decay": 0.0, "lr_mult": 1.0}], lr=lr, betas=(0.9, 0.95))
    sparse = torch.optim.SparseAdam([V], lr=lr * model.cfg.pkm_lr_mult, betas=(0.9, 0.95))
    sparse.param_groups[0]["lr_mult"] = model.cfg.pkm_lr_mult
    return dense, sparse


def set_lr(opts, lr, step, steps):
    sched = min(1.0, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0) * sched


class StreamSource:
    """把一个“造流”函数变成 B 条无限的流，每次取出 [B,T+1] 的连续片段。"""

    def __init__(self, make, B, seed=0):
        self.make, self.B = make, B
        self.rngs = [random.Random(seed * 1000 + b) for b in range(B)]
        self.buf = [[] for _ in range(B)]
        self.meta = [[] for _ in range(B)]      # 每条流里“要评测的目标下标”（绝对下标）
        self.off = [0] * B

    def next(self, T):
        out, tg = [], []
        for b in range(self.B):
            while len(self.buf[b]) < T + 1:
                ids, targets = self.make(self.rngs[b])
                base = self.off[b] + len(self.buf[b])
                self.buf[b] += ids
                self.meta[b] += [base + t for t in targets]
            out.append(self.buf[b][: T + 1])
            tg.append([t - self.off[b] - 1 for t in self.meta[b] if self.off[b] < t <= self.off[b] + T])
            self.buf[b] = self.buf[b][T:]
            self.off[b] += T
            self.meta[b] = [t for t in self.meta[b] if t >= self.off[b]]
        x = torch.tensor(out)
        return x[:, :-1], x[:, 1:], tg


def mix_makes(makes, weights=None):
    """几门课混着上：按 weights 随机挑一门产一块（块内单科、块间混科）。

    现状（2026-12-01）：保留但**没有验证过有用**。它是为“五门课”这个训练结构加的，而五门课这个结构
    本身已被判定是走偏的（见交接文档）。加 3:1 复习后旧课照样塌：s4b 掺了复习，中文见证损失仍从 5.01 到 14.30。
    训练结构改成只上语言一门之后，这个函数没有调用方。"""
    weights = list(weights) if weights else [1.0] * len(makes)

    def make(rng):
        r, acc = rng.random() * sum(weights), 0.0
        for mk, w in zip(makes, weights):
            acc += w
            if r < acc:
                return mk(rng)
        return makes[-1](rng)
    return make


def _maturity_scale_values(model):
    """52 号机制1：值行 lr_i = lr·σ(usage_i)。
    AdamW/SparseAdam 归一化梯度幅度（更新=lr·m̂/(√v̂+ε)），乘 loss 或缩放梯度都被归一抵消（已验）。
    精确等效 per-row lr 的实现 = 『更新后按行回缩』：V_i ← V_old_i + σ_i·(V_new_i − V_old_i)。
    这对任意优化器精确等于 lr_i=lr·σ_i，且不动梯度/动量（动量仍按原梯度累积，下一步方向不变）。
    这里只做 step 前快照；回缩在 _maturity_apply。u0=None ⇒ 返回 None（旧行为逐位不变）。"""
    mem = getattr(model, "mem_values", None)
    if mem is None:
        return None
    pkms = [b.ffn for b in model.blocks if isinstance(b.ffn, PKMemory)]
    if not pkms or pkms[0].maturity_u0 is None:
        return None
    return mem.weight.data.clone()


def _maturity_apply(model, before):
    """step 后按行回缩：V_i ← V_old_i + σ(usage_i)·(V_new_i − V_old_i)。精确 per-row lr 调制。"""
    if before is None:
        return
    pkms = [b.ffn for b in model.blocks if isinstance(b.ffn, PKMemory)]
    if not pkms:
        return
    mm = pkms[0]
    V = model.mem_values.weight.data
    delta = V - before
    rows = torch.where(delta.abs().sum(-1) > 0)[0]     # 只回缩本步真被改的行
    if rows.numel() == 0:
        return
    sigma = mm.maturity_sigma(rows)
    if sigma is not None:
        V[rows] = before[rows] + sigma[:, None] * delta[rows]


def learn_step(model, opts, loss, clip):
    """一步学习（白天与睡眠共用同一条规则）：反传 → 稠密梯度裁剪（值表是稀疏梯度，不裁剪）→ 两个优化器各走一步。
    52 号：值表更新按行成熟度调制（lr_i=lr·σ(usage_i)，step 后回缩实现，精确等效）。"""
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    dense = [p for p in model.parameters() if p.requires_grad and p.grad is not None and not p.grad.is_sparse]
    torch.nn.utils.clip_grad_norm_(dense, clip)
    before = _maturity_scale_values(model)
    for opt in opts:
        opt.step()
    _maturity_apply(model, before)


def _step(model, opts, out, clip):
    loss = out["loss"] + (out["aux"]["ret_loss"] if out["aux"]["ret_loss"] is not None else 0.0)
    learn_step(model, opts, loss, clip)
    return out["loss"].item()


def train(model, source, T, steps, lr=2e-3, log=50, window_choices=None, use_teacher=True, wd=0.01, clip=1.0, lib_reset=4000, seed=0, teacher=None, protect_lower=False):
    cfg = model.cfg
    teacher = teacher or LexicalTeacher()
    torch.manual_seed(seed)
    B = source.B
    ctx = model.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
    # protect_lower=True 时只上层可动（在线防遗忘用，须显式传）。默认 False：
    # 12-07 把默认改 True 曾使从零预训练冻住随机底座 ⇒ 输出乱码（冒烟权重不会说话的根因）。
    # 依据 life/run/sleep.py:32 的设计理由：建卡头动一下库就失效；下层不变库才一生有效。
    params = upper_params(model) if protect_lower else None
    opts = make_opt(model, lr, wd, params)
    wins = window_choices or cfg.window_train
    rnd = random.Random(seed)
    model.train()
    t0, hist = time.time(), []
    for step in range(steps):
        set_lr(opts, lr, step, steps)
        x, y, _ = source.next(T)
        ctx.detach()
        if step and step % lib_reset == 0:      # 库只放这条流自己更早的内容；太长了就换一座新库，不跨流
            ctx = model.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
        p = anneal(step, steps) if use_teacher else 0.0
        out = model(x, ctx, targets=y, window=rnd.choice(wins), opt={"train": True, "teacher": teacher, "p_ss": p, "lam_ret": p})
        hist.append(_step(model, opts, out, clip))
        if log and (step + 1) % log == 0:
            print(f"step {step + 1}/{steps} loss {sum(hist[-log:]) / log:.4f} p_ss {p:.2f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return hist


def train_lives(model, make_life, B, steps, lr=2e-3, log=50, use_teacher=True, wd=0.01, clip=1.0, seed=0, teacher=None):
    """一生一个窗口（每步 B 条生命，等长；每步全新的库和工作记忆）。阶段 4：从后果里学。"""
    cfg = model.cfg
    teacher = teacher or LexicalTeacher()
    torch.manual_seed(seed)
    rnd = random.Random(seed)
    opts = make_opt(model, lr, wd)
    model.train()
    t0, hist = time.time(), []
    for step in range(steps):
        set_lr(opts, lr, step, steps)
        lives = [make_life(rnd)[0] for _ in range(B)]
        L = min(len(x) for x in lives)
        x = torch.tensor([l[: L - 1] for l in lives])
        y = torch.tensor([l[1:L] for l in lives])
        ctx = model.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
        p = anneal(step, steps) if use_teacher else 0.0
        out = model(x, ctx, targets=y, window=cfg.window_max, opt={"train": True, "teacher": teacher, "p_ss": p, "lam_ret": p})
        hist.append(_step(model, opts, out, clip))
        if log and (step + 1) % log == 0:
            print(f"step {step + 1}/{steps} loss {sum(hist[-log:]) / log:.4f} p_ss {p:.2f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return hist


@torch.no_grad()
def eval_targets(model, source, T, n_windows, window=None, opt=None):
    """在“目标下标”上量逐个 token 的准确率（贪心）。返回 (准确率, 目标数)。"""
    cfg = model.cfg
    ctx = model.new_ctx(source.B, [TorchLibrary(cfg.card_dim) for _ in range(source.B)])
    hit = tot = 0
    for _ in range(n_windows):
        x, y, tg = source.next(T)
        pred = model(x, ctx, window=window, opt=opt)["logits"].argmax(-1)
        for b in range(source.B):
            for t in tg[b]:                       # t 是目标 token 在 y 里的下标，对应位置 t 的预测
                hit += int(pred[b, t] == y[b, t])
                tot += 1
    return hit / max(tot, 1), tot
