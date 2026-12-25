"""生命循环：一拍一拍地活。外界格 → <自> → 自己格（说 / 静 / 想 / 动 / 睡 / 等k）。

外壳只做三件事：把外界送来的放进外界格；把“说”“动”的内容送出去；睡的时候做基础设施（清工作记忆、读回睡前的话）。
说不说、想什么、什么时候睡、等多久，全是核心自己的输出。在线学习与睡眠重放共用同一条学习规则。
"""
import json
import math
import os
from dataclasses import dataclass
import torch

from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.run.sleep import Sleeper, WORLD_SOURCES, only_grad, save_weights, upper_params
from life.train.train import learn_step, make_opt


@dataclass
class Tick:
    mode: str
    text: str = ""
    wait: int = 0


class Life:
    def __init__(self, model, vocab, lib, window=None, temp=1.0, seed=0, max_len=48, path=None, sleep_len=256, sleep=None, online=None):
        self.m, self.v, self.lib, self.path = model.eval(), vocab, lib, path
        self.cfg = model.cfg
        self.window = window or self.cfg.window_max
        self.temp, self.max_len, self.sleep_len = temp, max_len, sleep_len
        self.rng = torch.Generator().manual_seed(seed)
        self.ctx = model.new_ctx(1, [lib])
        self.ctx.pos = (lib.end_pos[len(lib.end_pos) - 1] + 1) if len(lib.end_pos) else 0
        self.ctx.reset_pos = self.ctx.pos
        self.ctx.record_calls = True
        self.tail = []
        self.content_ids = list(range(V.N_SPECIAL, self.cfg.vocab_size))
        self.identity = [[], []]
        self.born = False
        self.online_steps = 0
        # 误差驱动步长（25号文档 §3.1）：慢权重改动量 ∝ 意外程度。
        # 必须缩放 lr 而非 loss —— AdamW 归一化梯度，乘 loss 无效（已实测）。
        # 误差驱动步长 (nll/lnV)^8：在冒烟权重上「少破坏」，但在有能力的 s2 上**抑制学习**
        # （12轮命中1 vs 关掉5，见 ruler_behavior_s2.json）⇒ 默认关，开关保留供研究。
        self.error_scaled_lr = False
        self._nll_hist = []
        self.error_scale_power = 8.0   # (nll/ln V)^k；k=8 实测两组步长比 4.63
        self._online_override = online
        self.online = True if online is None else online
        self.opts = None
        if path and os.path.exists(os.path.join(path, "identity.json")):
            d = json.load(open(os.path.join(path, "identity.json"), encoding="utf-8"))
            self.identity, self.born = d["identity"], d["born"]
            self.ctx.identity[0] = self.identity
        if path and os.path.exists(os.path.join(path, "weights.pt")):
            _sd = torch.load(os.path.join(path, "weights.pt"), weights_only=True)["model"]
            import math as _math
            _nv = _sd["mem_values.weight"].shape[0]
            if _nv > model.mem_values.weight.shape[0]:
                model.grow_memory(_math.isqrt(_nv))   # 生长后恢复：先扩到存档尺寸
            model.load_state_dict(_sd)
        self.sleeper = Sleeper(self, **(sleep or {}))
        full = os.path.join(path, "life_state.pt") if path else None
        if full and os.path.exists(full):
            self._load_full_state(full)
        if self._online_override is not None:
            self.online = self._online_override
        if self.opts is None:
            self.opts = make_opt(self.m, self.sleeper.lr, self.sleeper.wd, upper_params(self.m))

    # ---------- 身份 ----------
    def birth(self, text):
        if self.born:
            raise RuntimeError("身份原件已经写下，不能再改")
        self.identity[0] = self.v.encode(text)
        self.ctx.identity[0] = self.identity
        self.born = True
        self._save_identity()

    def promote_identity(self, entry_id):
        lib = self.lib
        if lib.source[entry_id] != V.SRC_THOUGHT:
            raise ValueError("只有“想”的句子可以被提成当前自述")
        p = lib.ptr[entry_id]
        if p < 0 or lib.source[p] not in WORLD_SOURCES:
            raise ValueError("没有指向外感原文的指针，不能提成身份")
        self.identity[1] = list(lib.tokens[entry_id])
        self.ctx.identity[0] = self.identity
        self._save_identity()

    def _save_identity(self):
        if self.path:
            os.makedirs(self.path, exist_ok=True)
            with open(os.path.join(self.path, "identity.json"), "w", encoding="utf-8") as f:
                json.dump({"identity": self.identity, "born": self.born}, f, ensure_ascii=False)

    # ---------- 持久化 ----------
    @staticmethod
    def _atomic_torch_save(payload, path):
        os.makedirs(path, exist_ok=True)
        f = os.path.join(path, "life_state.pt")
        tmp = f + ".tmp"
        torch.save(payload, tmp, _use_new_zipfile_serialization=False)  # torch2.4.1 Win zip 写≥2GiB单张量损坏
        with open(tmp, "rb+") as h:
            os.fsync(h.fileno())
        try:
            chk = torch.load(tmp, weights_only=False)
            ok = all(torch.equal(chk["model"][k], v) for k, v in payload["model"].items())
        except Exception:
            ok = False
        if not ok:
            if os.path.exists(tmp): os.remove(tmp)
            raise IOError("生命状态写盘后重读不一致")
        os.replace(tmp, f)

    def save(self):
        if not self.path:
            return
        ctx_state = {k: v for k, v in self.ctx.__dict__.items() if k != "libs"}
        lib_state = self.lib.__dict__ if isinstance(self.lib, TorchLibrary) else None
        sleep_state = {k: v for k, v in self.sleeper.__dict__.items() if k != "life"}
        payload = {
            "cfg_sizes": {"pkm_sub": self.m.cfg.pkm_sub, "ffn": self.m.cfg.ffn, "d": self.m.cfg.d},
            "model": self.m.state_dict(),
            "opts": [o.state_dict() for o in self.opts],
            "ctx": ctx_state,
            "lib": lib_state,
            "rng": self.rng.get_state(),
            "online_steps": self.online_steps,
            "online": self.online,
            "window": self.window,
            "temp": self.temp,
            "max_len": self.max_len,
            "sleep_len": self.sleep_len,
            "tail": self.tail,
            "identity": self.identity,
            "born": self.born,
            "sleeper": sleep_state,
        }
        self._atomic_torch_save(payload, self.path)
        save_weights(self.m, self.path)

    def _load_full_state(self, path):
        d = torch.load(path, weights_only=False)
        # 生长后恢复：存档值表行数若大于当前，先 grow_memory 到存档尺寸再 strict load
        import math as _math
        nv = d["model"]["mem_values.weight"].shape[0]
        cur = self.m.mem_values.weight.shape[0]
        if nv > cur:
            self.m.grow_memory(_math.isqrt(nv))
            self._regrow(lambda: None)
        self.m.load_state_dict(d["model"])
        self.window, self.temp, self.max_len, self.sleep_len = d["window"], d["temp"], d["max_len"], d["sleep_len"]
        self.tail, self.identity, self.born = d["tail"], d["identity"], d["born"]
        self.online_steps = d["online_steps"]
        self.online = d.get("online", True)
        self.sleeper.__dict__.update(d["sleeper"])
        self.sleeper.life = self
        self.opts = make_opt(self.m, self.sleeper.lr, self.sleeper.wd, upper_params(self.m))
        for opt, state in zip(self.opts, d["opts"]):
            opt.load_state_dict(state)
        if d.get("lib") is not None and isinstance(self.lib, TorchLibrary):
            self.lib.__dict__.update(d["lib"])
            self.ctx.libs = [self.lib]
        self.ctx.__dict__.update(d["ctx"])
        self.ctx.libs = [self.lib]
        self.ctx.identity[0] = self.identity
        self.rng.set_state(d["rng"])
        self.m.eval()

    # ---------- 学习 ----------
    def _set_online_lr(self):
        for opt in self.opts:
            for g in opt.param_groups:
                g["lr"] = self.sleeper.lr * g.get("lr_mult", 1.0)

    def _learn_batch(self, x, y, mask, ctx):
        if not self.online or not mask.any():
            with torch.no_grad():
                out = self.m(x, ctx, window=self.window)
            ctx.detach()
            return out, None
        self._set_online_lr()
        self.m.eval()
        flags = [(b.ffn, b.ffn.sparse_grad) for b in self.m.blocks if isinstance(b.ffn, PKMemory)]
        try:
            for mm, _ in flags:
                mm.sparse_grad = True
            with only_grad(self.m, upper_params(self.m)), torch.enable_grad():
                out = self.m(x, ctx, targets=y, window=self.window)
                wt = self.m.loss_w[y] * mask.to(out["nll"].dtype)
                loss = (out["nll"] * wt).sum() / wt.sum()
                saved_lrs = None
                if self.error_scaled_lr:
                    # 绝对锚：随机猜基线 ln(vocab)，信息论下界，不随批次内部离散度变。
                    # （上一版用自身 nll 低分位，会把「批内一致」误判成「已掌握」，已实测否定）
                    # 系数 = (nll/ln V)^k：nll 是对数损失，幂次＝按相对困惑度高次方加权。
                    v = float(loss.detach())
                    self._nll_hist.append(v)
                    if len(self._nll_hist) > 256:
                        self._nll_hist.pop(0)
                    ref = math.log(max(2, self.m.cfg.vocab_size))
                    scale = min(1.0, max(0.0, (v / ref) ** self.error_scale_power))
                    saved_lrs = [g["lr"] for opt in self.opts for g in opt.param_groups]
                    i = 0
                    for opt in self.opts:
                        for g in opt.param_groups:
                            g["lr"] = saved_lrs[i] * scale
                            i += 1
                learn_step(self.m, self.opts, loss, self.sleeper.clip)
                if saved_lrs is not None:
                    i = 0
                    for opt in self.opts:
                        for g in opt.param_groups:
                            g["lr"] = saved_lrs[i]
                            i += 1
        finally:
            for mm, old in flags:
                mm.sparse_grad = old
        ctx.detach()
        self.online_steps += 1
        return out, loss.detach()

    def perceive(self, toks, target_mask):
        old = self.ctx.record_calls
        self.ctx.record_calls = True
        try:
            return self._perceive(toks, target_mask)
        finally:
            self.ctx.record_calls = old

    def _perceive(self, toks, target_mask):
        if not self.online or not any(target_mask[1:]):
            return self.feed(toks)
        last = None
        for a in range(0, len(toks) - 1, 256):
            b = min(a + 256, len(toks) - 1)
            x = toks[a:b]
            y = toks[a + 1:b + 1]
            mask = target_mask[a + 1:b + 1]
            out, _ = self._learn_batch(torch.tensor([x]), torch.tensor([y]),
                                       torch.tensor([mask], dtype=torch.bool), self.ctx)
            last = out["logits"][0, -1].detach()
        return last

    def learn_replay(self, toks, ext, end_pos, target_mask=None):
        if len(toks) < 2:
            return None
        ctx = self.m.new_ctx(1, [self.lib], identity=[self.identity])
        ctx.write = False
        ctx.record_calls = False
        ctx.pos = ctx.reset_pos = end_pos - len(toks) + 1
        x = torch.tensor([toks[:-1]])
        y = torch.tensor([toks[1:]])
        if target_mask is None:
            mask = torch.tensor([ext[1:]], dtype=torch.bool)
        else:
            assert len(target_mask) == len(toks)
            mask = torch.tensor([target_mask[1:]], dtype=torch.bool)
        _, loss = self._learn_batch(x, y, mask, ctx)
        return loss

    # ---------- 生长 ----------
    def _named_optimizer_state(self):
        names = {id(p): n for n, p in self.m.named_parameters()}
        return [{names[id(p)]: st for p, st in opt.state.items()} for opt in self.opts]

    @staticmethod
    def _remap_state_tensor(value, old_shape, new_shape):
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(old_shape):
            return value
        if tuple(old_shape) == tuple(new_shape):
            return value
        sparse = value.is_sparse
        dense = value.to_dense() if sparse else value
        out = torch.zeros(new_shape, dtype=dense.dtype, device=dense.device)
        slices = tuple(slice(0, min(a, b)) for a, b in zip(old_shape, new_shape))
        out[slices] = dense[slices]
        return out.to_sparse() if sparse else out

    @staticmethod
    def _remap_memory_state_tensor(value, old_shape, new_shape):
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(old_shape):
            return value
        old_n, new_n = math.isqrt(old_shape[0]), math.isqrt(new_shape[0])
        assert old_n * old_n == old_shape[0] and new_n * new_n == new_shape[0]
        rows = torch.arange(old_shape[0], device=value.device)
        mapped = (rows // old_n) * new_n + rows % old_n
        if value.is_sparse:
            idx = value.indices().clone()
            idx[0] = mapped[idx[0]]
            return torch.sparse_coo_tensor(idx, value.values(), new_shape, device=value.device,
                                           dtype=value.dtype, is_coalesced=value.is_coalesced)
        out = value.new_zeros(new_shape)
        out[mapped] = value
        return out

    def _restore_named_optimizer_state(self, states, old_shapes):
        params = dict(self.m.named_parameters())
        for opt, state_map in zip(self.opts, states):
            for name, state in state_map.items():
                p = params[name]
                remap = self._remap_memory_state_tensor if name == "mem_values.weight" else self._remap_state_tensor
                opt.state[p] = {k: remap(v, old_shapes[name], tuple(p.shape)) for k, v in state.items()}

    def _regrow(self, fn):
        states = self._named_optimizer_state()
        old_shapes = {n: tuple(p.shape) for n, p in self.m.named_parameters()}
        fn()
        self.opts = make_opt(self.m, self.sleeper.lr, self.sleeper.wd, upper_params(self.m))
        self._restore_named_optimizer_state(states, old_shapes)

    def grow_memory(self, n_new):
        self._regrow(lambda: self.m.grow_memory(n_new))

    def grow_ffn(self, new_ffn):
        self._regrow(lambda: self.m.grow_ffn(new_ffn))

    def settle_grow(self):
        """52 号机制2：结算新经历标记 ⇒ grow 新格。任一 PKM 层标记 _grow_pending ⇒ 扩格一次。
        保功能（旧格原样搬、旧半键不变、usage 旧保留新 0）。受 grow_step/grow_max 约束防格爆炸。
        返回新半键数（未生长返回 None）。这是结构生长，不是触发器：判据是模型自己的 match 分。"""
        from life.model.memory import PKMemory
        pkms = [b.ffn for b in self.m.blocks if isinstance(b.ffn, PKMemory)]
        if not pkms:
            return None
        pending = any(mm._grow_pending for mm in pkms)
        for mm in pkms:
            mm._grow_pending = False
        if not pending:
            return None
        mm = pkms[0]
        if mm.grow_step <= 0:
            return None
        n = self.cfg.pkm_sub
        if mm.grow_max and n >= mm.grow_max:
            return None
        n_new = n + mm.grow_step
        if mm.grow_max:
            n_new = min(n_new, mm.grow_max)
        if n_new <= n:
            return None
        self.grow_memory(n_new)
        return n_new

    # ---------- 读与采样 ----------
    def feed(self, toks):
        lg = None
        for a in range(0, len(toks), 256):
            ids = torch.tensor([toks[a:a + 256]])
            with torch.no_grad():
                lg = self.m(ids, self.ctx, window=self.window)["logits"][0, -1]
        if self.ctx.write:
            self.tail = (self.tail + list(toks))[-64:]
        return lg

    def pick(self, logits, allowed):
        sel = torch.full_like(logits, float("-inf"))
        sel[allowed] = logits[allowed]
        if self.temp <= 0:
            return int(sel.argmax())
        return int(torch.multinomial(torch.softmax(sel / self.temp, -1), 1, generator=self.rng))

    # ---------- 一拍 ----------
    def tick(self, items=None):
        """items：[(类型, 内容)]，类型是 "<外>" "<体>" "<果>" "<时>" "<空>"；内容是字符串或 token 列表。"""
        toks, target_mask = [], []
        for typ, content in (items or [("<空>", "")]):
            ids = self.v.encode(content) if isinstance(content, str) else list(content)
            src = V.SRC_OF_ID.get(V.SPECIAL_ID[typ])
            toks += [V.SPECIAL_ID[typ]] + ids + [V.STOP]
            target_mask += [False] + [src in WORLD_SOURCES and V.is_content(i) for i in ids] + [False]
        toks.append(V.SELF)
        target_mask.append(False)
        lg = self.perceive(toks, target_mask)
        mode = self.pick(lg, V.MODE_IDS)
        name = V.SPECIALS[mode]
        lg = self.feed([mode])
        text, wait = "", 0
        if name in ("<说>", "<想>", "<动>"):
            out = []
            for _ in range(self.max_len):
                t = self.pick(lg, [V.STOP] + self.content_ids)
                if t == V.STOP:
                    break
                out.append(t)
                lg = self.feed([t])
            self.feed([V.STOP])
            text = self.v.decode(out)
        else:
            self.feed([V.STOP])
            if name.startswith("<等"):
                wait = 2 ** int(name[2:-1])
        if name == "<睡>":
            self.sleep()
        return Tick(name, text, wait)

    def run(self, world, n_ticks):
        prev, log, t = None, [], 0
        while t < n_ticks:
            items = world.step(prev)
            tk = self.tick(items)
            log.append(tk)
            t += 1
            if tk.wait > 0:
                skipped = 0
                while skipped < tk.wait and t < n_ticks:
                    items = world.step(None)
                    t += 1
                    skipped += 1
                    if items:
                        break
                k = min(7, int(math.log2(skipped))) if skipped >= 1 else 0
                tk2 = self.tick([("<时>", [V.SPECIAL_ID[f"<Δ{k}>"]])] + (items or []))
                log.append(tk2)
                tk = tk2
            prev = tk
        return log

    # ---------- 睡眠 ----------
    def pick_replay(self, n, sources=None, keep=None):
        lib, now = self.lib, self.ctx.pos
        N = len(lib.end_pos)
        if N == 0:
            return []
        cand = torch.randint(0, N, (min(N, 256),), generator=self.rng).unique().tolist()
        by = {}
        for j in cand:
            if lib.level[j] != 0 or lib.source[j] == V.SRC_THOUGHT or (sources is not None and lib.source[j] not in sources):
                continue
            if keep is not None and not keep(j):
                continue
            by.setdefault(int(math.log2(now - lib.end_pos[j] + 1)), []).append(j)
        picks = []
        for b in sorted(by, key=lambda _: torch.rand(1, generator=self.rng).item())[:n]:
            js = by[b]
            w = torch.tensor([lib.sal[j] + 1.0 for j in js])
            picks.append(js[int(torch.multinomial(w, 1, generator=self.rng))])
        return picks

    def sleep(self, n_replay=3):
        ctx, lib = self.ctx, self.lib
        tail = list(self.tail)
        record, write = ctx.record_calls, ctx.write
        ctx.record_calls = False
        try:
            self.m.close_levels(ctx, 0)
            ctx.reset_working()
            self.m.decay_state(ctx, self.sleep_len)
            ids = self.pick_replay(n_replay, sources=WORLD_SOURCES)
            if ids:
                ctx.write = False
                for j in ids:
                    self.feed([V.SPECIAL_ID["<外>"]] + list(lib.tokens[j]) + [V.STOP])
                ctx.write, ctx.ptr_hint = True, ids[0]
                lg = self.feed([V.SELF, V.SPECIAL_ID["<想>"]])
                for _ in range(self.max_len):
                    t = self.pick(lg, [V.STOP] + self.content_ids)
                    if t == V.STOP:
                        break
                    lg = self.feed([t])
                self.feed([V.STOP])
                ctx.ptr_hint = -1
            self.sleeper.consolidate()
            ctx.reset_working()
            ctx.write = False
            if tail:
                self.feed(tail)
            ctx.write = True
            self.tail = tail
            ctx.record_calls = record
            self.save()
        finally:
            ctx.record_calls, ctx.write = record, write
