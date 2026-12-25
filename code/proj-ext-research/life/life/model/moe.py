"""稀疏专家原语（50 号）：路由选函数 + 外存专家 + 共享加工。

我们架构的扩展（PKM 的兄弟）：PKM 稀疏读「值向量」，这里稀疏读「函数」。
每个 token：路由打分 → top-k 个专家（SwiGLU 函数，权重外存 int8 mmap）→ 加权输出
            + 共享专家（所有输入都过的公共加工，常驻可写）× 内容门。

容量与算力解耦：专家数/宽度随便长（外存），每 token 只算 k 个 + 1 个共享。
专家权重 int8 + 行 scale（源量化格式），读时反量化；LRU 槽缓存热门专家（GPU/CPU 通用）。
路由/共享专家/门是我们模型的参数（可写、可学）；外存专家默认只读（知识底座），
可写子集由 compile 决定（睡眠/在线学习只动可写部分）。
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from life.gpu.dml_fix import sigmoid as _sigmoid


# 56/58/59 号省算力候选（PrunedExpertStore/RaspExpertStore/Sparse59ExpertStore＋对应内核）
# 已证伪并删除（2026-12-10 清理，62号）：56 恒零通道仅0.014%实测慢2%；58 r<410 毁能力；
# 59 主部高秩格承载不了+残差丢silu一阶交叉项（top1 0.1617）。三者默认全关、无现行引用。
# 历史实现备份：D:\研究\tmp\cleanup_20261210\deleted_deadcode_backup\；
# 证伪证据：R35/sparse_activation_verify.json、rasp_verify.json、sparse_compile_verify.json；
# 施工/测量脚本仍在 D:\研究\tmp\{sparse56,rasp58,sparse59}_work\（历史账，勿删）。


class ExpertStore:
    """外存专家库：int8 mmap 按需读 + LRU 反量化缓存。键 = (层, 专家号)。"""

    def __init__(self, root, layers, cache_slots=512, device=None):
        self.root, self.layers = root, list(layers)
        self.cache_slots = cache_slots
        self.device = device
        self._q, self._s = {}, {}
        self._cache = {}
        self._order = []
        self.hits = self.misses = 0

    def _parts(self, name):
        if name not in self._q:
            self._q[name] = np.load(self.root / (name + ".q.npy"), mmap_mode="r")
            self._s[name] = np.load(self.root / (name + ".scale.npy"), mmap_mode="r")
        return self._q[name], self._s[name]

    def get(self, L, e):
        """返回 (gate, up, down) 三个 fp32 张量 [512,2048]/[512,2048]/[2048,512]（在 self.device）。"""
        key = (L, e)
        if key in self._cache:
            self.hits += 1
            self._order.remove(key)
            self._order.append(key)
            return self._cache[key]
        self.misses += 1
        gq, gs = self._parts(f"blk_{L}_ffn_gate_exps_weight")
        uq, us = self._parts(f"blk_{L}_ffn_up_exps_weight")
        dq, ds = self._parts(f"blk_{L}_ffn_down_exps_weight")
        gate = torch.from_numpy(np.asarray(gq[e], dtype=np.float32) * gs[e])
        up = torch.from_numpy(np.asarray(uq[e], dtype=np.float32) * us[e])
        down = torch.from_numpy(np.asarray(dq[e], dtype=np.float32) * ds[e])
        if self.device is not None:
            gate, up, down = gate.to(self.device), up.to(self.device), down.to(self.device)
        val = (gate, up, down)
        self._cache[key] = val
        self._order.append(key)
        if len(self._order) > self.cache_slots:
            old = self._order.pop(0)
            del self._cache[old]
        return val


class SparseMoE(nn.Module):
    """路由 top-k 专家（外存）+ 共享专家（常驻）。输入输出都是 d 维。"""

    def __init__(self, d, n_experts, k=8, ffn_exp=512, ffn_sh=512, store=None, layer=0):
        super().__init__()
        self.d, self.n, self.k = d, n_experts, k
        self.store, self.layer = store, layer
        self.router = nn.Linear(d, n_experts, bias=False)
        self.w1 = nn.Linear(d, ffn_sh, bias=False)     # 共享专家 SwiGLU（我们的 FFN 原语形状）
        self.w2 = nn.Linear(d, ffn_sh, bias=False)
        self.w3 = nn.Linear(ffn_sh, d, bias=False)
        self.gate_sh = nn.Linear(d, 1, bias=True)      # 共享门 sigmoid(gate_sh·x + b)；编译置 b=0

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(B * T, D)
        scores = self.router(xf)
        idx = scores.topk(self.k, dim=-1).indices                    # [N,k]
        p = torch.softmax(scores, dim=-1)
        w = p.gather(1, idx)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        if self.store is not None:
            # 按专家分组：循环本批出现的专家号，掩码选行（避开 DML argsort/gather 回退崩）。
            # 专家号集合在 host 取（小整数），行掩码在计算设备算。
            idx_cpu = idx.cpu().numpy()
            present = np.unique(idx_cpu)
            for e in present.tolist():
                mask = (idx == e)                       # [N,k] bool
                # DML any+nonzero 在真实前向偶发崩(最小复现过不了但整链崩);行号 host 算(小整数)稳妥
                rows_np = np.where((idx_cpu == e).any(axis=1))[0]
                r = torch.tensor(rows_np, device=xf.device, dtype=torch.long)
                if r.numel() == 0:
                    continue
                xe = xf[r]
                gate, up, down = self.store.get(self.layer, int(e))
                h = F.silu(xe @ gate.T) * (xe @ up.T)
                ye = h @ down.T
                wv = (w * mask.to(w.dtype)).sum(dim=1)[r]       # 该行给该专家的权重
                out.index_add_(0, r, wv[:, None] * ye)
        sh = self.w3(F.silu(self.w1(xf)) * self.w2(xf))
        out = out + sh * _sigmoid(self.gate_sh(xf))
        return out.view(B, T, D)