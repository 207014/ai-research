"""稀疏键值记忆（乘积键，PKM 1907.05242；Memory Layers at Scale 2412.09764）：取代部分 FFN 存常识。

每个 token：查询 → 两组半键各取 k → k² 个组合里取 k → 按 softmax 权重读值 → swilu 门控。
值表全模型只有一张（在 LifeModel 里建，这里只引用、不注册）；每个记忆层、每个头有自己的查询与半键。

头就是“房间”：每个头（pkm_heads 个）自己判断这一步归不归自己管，各头的输出按对口程度加权（Switch Transformer 式路由）。
复杂的东西同时进几个房间，是并行的，不比进一个房间多花时间。

每个 token 只读 heads·k 个格子：容量随格子数涨，计算几乎不涨。睡眠里只改被外界读到的那几行（run/sleep.py）。

训练时没用过的格子优先权稍高（加成 explore/(1+使用次数)，用过就降），只影响“选哪几格”，不影响读值的权重：
读值权重只看匹配程度，否则随机初始化的新格子会拿到大权重、把输出搅乱。
"""
import torch
from life.gpu.dml_fix import sort_desc as _sort_desc, gather_last as _gather_last
import torch.nn as nn
import torch.nn.functional as F


class PKMemory(nn.Module):
    def __init__(self, cfg, values):
        super().__init__()
        D, H, n, dq = cfg.d, cfg.pkm_heads, cfg.pkm_sub, cfg.pkm_dq
        self.H, self.n, self.k, self.dq = H, n, cfg.pkm_k, dq
        self.explore = cfg.pkm_explore
        self.sparse_grad = False                                  # 在线学习开启；与探索加成、model.train() 解耦
        # 在线探索开关：探索加成原受 self.training 门控，而在线学习走 m.eval() ⇒ 在线无探索。
        # 独立开关只影响「选哪几格」，不影响读值权重、usage 记账、身份缓存、调用记录。
        self.explore_online = False
        self.values = [values]                                  # 列表包住：不注册成子模块，值表只算一次参数
        self.wq = nn.Linear(D, H * dq, bias=False)
        self.qn = nn.RMSNorm(dq // 2)                           # qk-norm 的 q 侧：按 token 算，整段与逐步照样逐位一致
        self.k1 = nn.Parameter(torch.randn(H, n, dq // 2))
        self.k2 = nn.Parameter(torch.randn(H, n, dq // 2))
        self.wg = nn.Linear(D, H)                               # 房间路由：这一步各头对口到什么程度
        self.w1 = nn.Linear(D, D, bias=False)                   # swilu：(y ⊙ silu(W1 x)) W2
        self.w2 = nn.Linear(D, D, bias=False)
        self.record = None                                      # 设成 [] 时收集每个 token 读到的格子编号 [B,T,H·k]
        # 52 号机制1：成熟性调制写入。σ(usage)=1/(1+(usage/u0)^p)，乘在值行 lr 上（非 loss）。
        # u0=None ⇒ 不调制（旧行为逐位不变）。调制在 make_opt/learn_step 里按行缩放梯度实现。
        self.maturity_u0 = cfg.pkm_maturity_u0
        self.maturity_p = cfg.pkm_maturity_p
        # 52 号机制2：新经历流新格。句级 match q25 < τ ⇒ grow。τ=None ⇒ 不自动生长。
        self.grow_tau = cfg.pkm_grow_tau
        self.grow_step = cfg.pkm_grow_step
        self.grow_max = cfg.pkm_grow_max
        self._grow_pending = False                              # 本窗口有新经历待生长（睡眠/窗口末结算）

    @staticmethod
    def _kn(k):
        return k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6)

    def lookup(self, x):
        """x [N,D] → 格子编号 [N,H,k]、读值权重 [N,H,k]、房间权重 [N,H]。
        选格子和读值权重分开算（训练时选格子带探索加成，读值权重不带）。
        两组半键的 top-k 组合里取 top-k，精确等于在 n² 个完整键上取。"""
        N = x.shape[0]
        H, n, k = self.H, self.n, self.k
        q = self.qn(self.wq(x).view(N, H, 2, self.dq // 2))
        s1 = torch.einsum("bhd,hnd->bhn", q[:, :, 0], self._kn(self.k1)) * self.dq ** -0.5
        s2 = torch.einsum("bhd,hnd->bhn", q[:, :, 1], self._kn(self.k2)) * self.dq ** -0.5
        if s1.device.type == "cpu":
            v1, i1 = s1.topk(k, -1)
            v2, i2 = s2.topk(k, -1)
        else:   # DML 无 topk 反向（scatter 部分维崩）；sort+slice 等价替代
            sv1, si1 = _sort_desc(s1)
            sv2, si2 = _sort_desc(s2)
            v1, i1 = sv1[..., :k], si1[..., :k]
            v2, i2 = sv2[..., :k], si2[..., :k]
        grid = i1[..., :, None] * n + i2[..., None, :]                 # [N,H,k,k] 每个组合是哪个格子
        combo = v1[..., :, None] + v2[..., None, :]                    # [N,H,k,k] 匹配分
        if (self.training or self.explore_online) and self.explore > 0:
            combo = combo + self.explore / (1.0 + self.values[0].usage[grid])
        cf = combo.flatten(-2)
        if cf.device.type == "cpu":
            vs, j = cf.topk(k, -1)
        else:
            sv, sj = _sort_desc(cf)
            vs, j = sv[..., :k], sj[..., :k]
        r1, r2 = torch.div(j, k, rounding_mode="floor"), j % k
        # DirectML 的 gather 在三维张量上须显式指定非负轴。
        idx = _gather_last(i1, r1) * n + _gather_last(i2, r2)
        match = _gather_last(v1, r1) + _gather_last(v2, r2)                    # 只看匹配程度，不含探索加成
        return idx, torch.softmax(match, -1), torch.softmax(self.wg(x), -1)

    def forward(self, x):
        B, T, D = x.shape
        V = self.values[0].weight
        xf = x.reshape(B * T, D)
        idx, w, g = self.lookup(xf)
        if self.record is not None:
            self.record.append(idx.view(B, T, -1).detach())
        if self.training or self.explore_online:                          # 记使用次数：探索加成随之衰减
            with torch.no_grad():
                u = self.values[0].usage
                u.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=u.device, dtype=u.dtype))
        # 52 号机制2：新经历流新格。句级 match q25 < τ ⇒ 标记待生长（窗口末/睡眠结算，非逐 token 触发器）。
        # match 分是模型自己 lookup 算的（内容匹配），模型自判新旧。学习态标记（training/在线sparse_grad/explore_online），纯eval不生长。
        if self.grow_tau is not None and (self.training or self.sparse_grad or self.explore_online):
            with torch.no_grad():
                # 原始 top1 match：k² 组合里的最高（与 lookup 同式，不含探索加成）。
                q = self.qn(self.wq(xf).view(-1, self.H, 2, self.dq // 2))
                s1 = torch.einsum("bhd,hnd->bhn", q[:, :, 0], self._kn(self.k1)) * self.dq ** -0.5
                s2 = torch.einsum("bhd,hnd->bhn", q[:, :, 1], self._kn(self.k2)) * self.dq ** -0.5
                kk = min(self.k, self.n)
                v1m = s1.topk(kk, -1).values
                v2m = s2.topk(kk, -1).values
                tm = (v1m[..., :, None] + v2m[..., None, :]).flatten(-2).max(-1).values.mean(-1)  # [N]
                if tm.numel() >= 4 and float(tm.quantile(0.25)) < self.grow_tau:
                    self._grow_pending = True
        # sparse=True：值的梯度只落在被读到的行上（稀疏），配 SparseAdam 只更新这几行 → 学习不随格数变慢
        flat = B * T
        # DML 无稀疏COO ⇒ 非CPU设备强制稠密梯度（小批量可行；CPU 行为不变）
        use_sparse = (self.sparse_grad or self.training) and V.device.type == "cpu"
        vals = F.embedding(idx.reshape(flat, -1), V, sparse=use_sparse).view(flat, self.H, self.k, D)
        y = (w[..., None] * vals).sum(2)                                 # [N,H,D] 各房间读到的
        y = (g[..., None] * y).sum(1)                                    # 按对口程度加权合起来
        return self.w2(y * F.silu(self.w1(xf))).view(B, T, D)

    def maturity_sigma(self, rows):
        """52 号机制1：σ(usage)=1/(1+(usage/u0)^p)。rows [R] 格号 → [R] 写入增益 ∈(0,1]。
        u0=None ⇒ 全 1（旧行为）。成熟越高写入越弱；新格 usage=0 ⇒ σ=1 好写。"""
        if self.maturity_u0 is None:
            return None
        u = self.values[0].usage[rows]
        return 1.0 / (1.0 + (u / self.maturity_u0) ** self.maturity_p)
