"""连续生命循环（统一核心）：一条汇聚流，预测误差驱动学习，态永续前进。
来源规则：只学外界（target_mask 标外感/体感/后果/时间），自生成只当上下文（防闭环）。
时间接地：现实时间永不断流喂入。待机非停机：无学习目标时只前向不自写。
累积重放：睡眠把真实经历累积重放（不替换，Gerstgrasser 防崩塌），同一学习律。
冻结坐标系：emb+前 n_lo 层(delta+MLP)不动，认字坐标系一生不变。
库只追加、仅供重放，无检索路径（31号 v0.2 裁决：精确召回是手段非目的，表面检索=捷径）。"""
import os
import random
import torch


def learn_step(model, opt, loss, clip):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    dense = [p for p in model.parameters() if p.requires_grad and p.grad is not None and not p.grad.is_sparse]
    torch.nn.utils.clip_grad_norm_(dense, clip)
    opt.step()


class CoreLife:
    def __init__(self, model, vocab, lr=2e-3, wd=0.01, clip=1.0, seed=0, path=None,
                 replay_steps=8):
        self.m, self.v, self.path = model.eval(), vocab, path
        self.cfg = model.cfg
        self.lr, self.wd, self.clip = lr, wd, clip
        self.replay_steps = replay_steps
        self.rng = random.Random(seed)
        self.states = model.init_state(1)
        self.pos = 0
        self.lib = []                      # append-only 真实经历：(toks, mask, end_pos)
        self.online_steps = 0
        self.opt = torch.optim.AdamW(model.upper_params(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))
        if path and os.path.exists(os.path.join(path, "core_state.pt")):
            self._load(os.path.join(path, "core_state.pt"))

    def _detach(self):
        self.states = [{k: v.detach() for k, v in st.items()} for st in self.states]

    def _learn(self, toks, target_mask):
        """一个 masked CE（与睡眠同一律）。target_mask 标外界真值（来源规则）。"""
        if len(toks) < 2 or not any(target_mask[1:]):
            return self.feed(toks)
        x = torch.tensor([toks[:-1]])
        y = torch.tensor([toks[1:]])
        mask = torch.tensor([target_mask[1:]], dtype=torch.bool)
        self.m.train()
        logits, self.states = self.m(x, self.states)
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        loss = (nll * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)
        learn_step(self.m, self.opt, loss, self.clip)
        self.m.eval()
        self._detach()
        self.online_steps += 1
        return logits[0, -1].detach()

    def perceive(self, toks, target_mask):
        """经历入库 + 在线学习。库只追加真实经历（存 mask 守来源规则）。"""
        lg = self._learn(toks, target_mask)
        self.lib.append((list(toks), list(target_mask), self.pos))
        self.pos += len(toks)
        return lg

    @torch.no_grad()
    def feed(self, toks):
        """待机/上下文：只前向更新态，不自写（无外界误差）。"""
        for a in range(0, len(toks), 256):
            x = torch.tensor([toks[a:a + 256]])
            lg, self.states = self.m(x, self.states)
        self.pos += len(toks)
        return lg[0, -1]

    @torch.no_grad()
    def predict(self, x, states):
        """统一评测前向：与学习/待机同一模型权重，不更新态/位置。"""
        lg, _ = self.m(x, states)
        return lg

    def sleep(self):
        """年龄分层交错重放（覆盖旧+新，防遗忘），用存的 mask 守来源规则。同一学习律。"""
        if not self.lib:
            return
        import math
        now = self.pos
        by = {}
        for toks, mask, p in self.lib:
            b = int(math.log2(max(1, now - p)))
            by.setdefault(b, []).append((toks, mask))
        picks = []
        for b in sorted(by):
            grp = by[b]
            k = min(len(grp), max(2, self.replay_steps // max(1, len(by))))
            picks += self.rng.sample(grp, k)
        self.rng.shuffle(picks)
        for toks, mask in picks:
            if len(toks) < 2:
                continue
            self._learn(toks, mask)
        self._detach()

    def save(self):
        if not self.path:
            return
        os.makedirs(self.path, exist_ok=True)
        f = os.path.join(self.path, "core_state.pt")
        tmp = f + ".tmp"
        torch.save({"model": self.m.state_dict(), "opt": self.opt.state_dict(),
                    "pos": self.pos, "lib": self.lib, "online_steps": self.online_steps}, tmp)
        with open(tmp, "rb+") as h:
            os.fsync(h.fileno())
        chk = torch.load(tmp, weights_only=True)
        if not all(torch.equal(chk["model"][k], v) for k, v in self.m.state_dict().items()):
            os.remove(tmp)
            raise IOError("权重写盘重读不一致")
        os.replace(tmp, f)

    def _load(self, f):
        d = torch.load(f, weights_only=True)
        self.m.load_state_dict(d["model"])
        self.opt.load_state_dict(d["opt"])
        self.pos, self.lib, self.online_steps = d["pos"], d["lib"], d["online_steps"]