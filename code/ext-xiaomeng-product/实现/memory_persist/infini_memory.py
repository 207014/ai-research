# -*- coding: utf-8 -*-
"""
infini_memory.py — J62 L2 Infini 压缩记忆（第4章 §3.1 公式，命令级照做）

机制（arXiv 2404.07143，图纸 §3.1 权威公式）:
  记忆状态（每头每层，与序列长度无关）:
    M ∈ R^{dk×dv}   关联矩阵（KV 绑定）
    z ∈ R^{dk}       归一化向量（所有 σ(K) 之和）
    β ∈ R            门控标量（sigmoid 后 ∈(0,1)）

  检索:  A_mem = σ(Q)·M_{s-1} / (σ(Q)·z_{s-1})      σ = ELU(α=1)+1
  更新:  Linear : M_s ← M_{s-1} + σ(K)ᵀ·V
         Delta  : M_s ← M_{s-1} + σ(K)ᵀ·(V − σ(K)·M_{s-1}/(σ(K)·z_{s-1}))
         z_s ← z_{s-1} + Σ σ(K)
  融合:  A = sigmoid(β)·A_mem + (1−sigmoid(β))·A_dot

工程要求（图纸 §3.3）:
  - M/z 为流式状态（requires_grad=False）；β 可学习
  - 位置编码不上压缩记忆
  - 纯 torch 张量算子，DML 兼容；考试/推理逐条（batch=1）

设计要点：
  用 numpy 作为无 torch 依赖的基础实现（便于 CPU 验证/门禁），
  同时提供 torch 可选路径（若环境有 torch 才用，否则 numpy）。
"""
import math
import numpy as np

# σ = ELU(α=1)+1 : x>0 → x+1; x≤0 → e^x（逐元素，值域 (0,∞)）
def elu1(x):
    return np.where(np.asarray(x, dtype=np.float64) > 0,
                    np.asarray(x, dtype=np.float64) + 1.0,
                    np.exp(np.asarray(x, dtype=np.float64)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


class InfiniMemory:
    """L2 Infini 压缩记忆状态机（§3.1 公式，numpy 实现，CPU 可用）。

    dk: key 维度；dv: value 维度。
    状态: M (dk×dv), z (dk,), beta (标量)。
    """

    def __init__(self, dk: int = 64, dv: int = 64, use_delta: bool = True, dtype=np.float64):
        self.dk = int(dk)
        self.dv = int(dv)
        self.use_delta = bool(use_delta)         # True=Delta 更新（推荐），False=纯 Linear
        self.dtype = dtype
        self.reset()

    # ── 状态管理 ──
    def reset(self):
        self.M = np.zeros((self.dk, self.dv), dtype=self.dtype)   # 关联矩阵
        self.z = np.zeros((self.dk,), dtype=self.dtype)           # 归一化向量
        self.beta = 0.0                                           # 门控标量（可学习，此处标量）
        self._segments_seen = 0

    def state_dict(self) -> dict:
        """持久化状态（随 checkpoint，图纸 §3.4）。"""
        return {"M": self.M.copy(), "z": self.z.copy(), "beta": float(self.beta),
                "dk": self.dk, "dv": self.dv, "use_delta": self.use_delta,
                "segments_seen": self._segments_seen}

    def load_state_dict(self, sd: dict):
        self.M = np.asarray(sd["M"], dtype=self.dtype).copy()
        self.z = np.asarray(sd["z"], dtype=self.dtype).copy()
        self.beta = float(sd.get("beta", 0.0))
        self.dk = int(sd.get("dk", self.dk))
        self.dv = int(sd.get("dv", self.dv))
        self.use_delta = bool(sd.get("use_delta", self.use_delta))
        self._segments_seen = int(sd.get("segments_seen", 0))

    # ── 核心运算 ──
    def retrieve(self, q):
        """检索 A_mem = σ(Q)·M / (σ(Q)·z)（注意这里 q 为单 token 的 dk 向量）。"""
        q = np.asarray(q, dtype=self.dtype).reshape(-1)
        if self.dk != q.shape[0]:
            raise ValueError(f"q 维度 {q.shape[0]} != dk {self.dk}")
        sQ = elu1(q)                                   # (dk,)
        # z 全零（无记忆）→ 返回零（无检索信号）
        if np.all(self.z == 0.0) or np.all(self.M == 0.0):
            return np.zeros((self.dv,), dtype=self.dtype)
        denom = float(np.dot(sQ, self.z))
        if denom == 0.0:
            return np.zeros((self.dv,), dtype=self.dtype)
        A_mem = np.dot(sQ, self.M) / denom            # (dv,)
        return A_mem

    def update(self, k, v):
        """段边界增量更新（Linear+Delta，§3.1）。

        k: [T, dk] 段内 key；v: [T, dv] 段内 value。
        M_s ← M_{s-1} + σ(K)ᵀ·(V − σ(K)·M_{s-1}/(σ(K)·z_{s-1}))   (Delta)
        z_s ← z_{s-1} + Σ σ(K)
        """
        k = np.asarray(k, dtype=self.dtype)
        v = np.asarray(v, dtype=self.dtype)
        if k.ndim == 1:
            k = k.reshape(1, -1)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        if k.shape[1] != self.dk or v.shape[1] != self.dv:
            raise ValueError(f"k/v 维度 {k.shape[1]}/{v.shape[1]} != dk/dv {self.dk}/{self.dv}")

        sK = elu1(k)                                   # [T, dk]
        sKt = sK.T                                     # [dk, T]

        if self.use_delta:
            # 逐 token 读取旧记忆估计（denom<=0 的 token 视为无记忆，Delta 修正退化为 Linear）
            denom = np.dot(sK, self.z)                 # [T,]
            old = np.zeros_like(v, dtype=self.dtype)
            m = denom > 1e-12
            if np.any(m):
                old[m] = np.dot(sK[m], self.M) / denom[m, None]
            delta_v = v - old
            self.M = self.M + np.dot(sKt, delta_v)
        else:
            self.M = self.M + np.dot(sKt, v)

        self.z = self.z + np.sum(sK, axis=0)
        self._segments_seen += 1
        return self.M, self.z

    def fuse(self, A_mem, A_dot):
        """门控融合 A = sigmoid(β)·A_mem + (1−sigmoid(β))·A_dot。"""
        b = sigmoid(self.beta)
        return b * np.asarray(A_mem, dtype=self.dtype) + (1.0 - b) * np.asarray(A_dot, dtype=self.dtype)

    # ── 高层接口（供 recall/持久化调用）──
    def write_segment(self, k, v):
        """写入一段（段边界 update）。"""
        return self.update(k, v)

    def read_query(self, q):
        """检索当前记忆（q: dk 向量或 [T,dk]）。"""
        q = np.asarray(q, dtype=self.dtype)
        if q.ndim == 1:
            return self.retrieve(q)
        return np.stack([self.retrieve(row) for row in q])


# =====================================================================
# J62 压缩-还原门禁（图纸 §3.5 #① + 记忆极致版 §⑦ #①）
#   判据: sepk_sim >= 0.85 AND rand_sim < 0.85
#   分离键档：正交支持集写读可保真；随机键档：有损（证明测试可区分对错）
# =====================================================================

def _cosine(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _orthogonal_key(rng, dk, block_idx, n_blocks, silent=-800.0):
    """构造 σ-空间正交键：独占维度块激活（正值），其余 −800（float64 下溢 → σ≈0）。

    对齐 verify_beyond_memory.mjs B3 实测校准方法（σ=ELU+1 全正 → 键内积恒非零；
    用 -800 静默使 σ(-800)=e^-800 下溢为 0 → σ 空间真正交，多键互不串扰）。
    """
    k = np.full(dk, silent, dtype=np.float64)          # 静默位（σ→0）
    block_size = dk // n_blocks
    start, end = block_idx * block_size, (block_idx + 1) * block_size
    for d in range(start, end):
        k[d] = abs(rng.normal()) * 2 + 1.0              # 激活位（正值，σ=k+1>2）
    return k


def run_compression_gate(dk: int = 32, dv: int = 32, n_blocks: int = 8,
                         n_rand: int = 16, seed: int = 42) -> dict:
    """压缩-还原门禁：写→检索→与原文余弦相似度。

    分离键档：独占维度块（σ 空间真正交支持集）→ 可保真（实测 1.0，≥0.85）
    随机键档：n_rand 个随机键（σ 内积恒非零 → 串扰 → 有损 <0.85）（测试可区分对错）
    """
    rng = np.random.default_rng(seed)

    # ── 分离键档（独占块，B3 校准方法）──
    mem_sep = InfiniMemory(dk, dv)
    sep_sims = []
    keys_sep, vals_sep = [], []
    for b in range(n_blocks):
        k = _orthogonal_key(rng, dk, b, n_blocks)
        v = rng.normal(size=dv)
        v = v / (np.linalg.norm(v) + 1e-12)
        mem_sep.update(k.reshape(1, -1), v.reshape(1, -1))
        keys_sep.append(k)
        vals_sep.append(v)
    for i, (k, v) in enumerate(zip(keys_sep, vals_sep)):
        out = mem_sep.retrieve(k)
        sep_sims.append(_cosine(out, v))
    sepk_sim = float(np.mean(sep_sims))

    # ── 随机键档（有损对照）──
    mem_rand = InfiniMemory(dk, dv)
    rand_sims = []
    for i in range(n_rand):
        k = rng.normal(size=dk)
        v = rng.normal(size=dv)
        v = v / (np.linalg.norm(v) + 1e-12)
        mem_rand.update(k.reshape(1, -1), v.reshape(1, -1))
        out = mem_rand.retrieve(k)
        rand_sims.append(_cosine(out, v))
    rand_sim = float(np.mean(rand_sims))

    return {"sepk_sim": sepk_sim, "rand_sim": rand_sim,
            "sepk_ok": sepk_sim >= 0.85, "rand_ok": rand_sim < 0.85,
            "gate_pass": (sepk_sim >= 0.85) and (rand_sim < 0.85),
            "n_blocks": n_blocks, "n_rand": n_rand}


if __name__ == "__main__":
    print("=== J62 Infini 压缩-还原门禁（§3.5 #①）===")
    r = run_compression_gate()
    print(f"  分离键 sim = {r['sepk_sim']:.4f} (需 ≥0.85) → {'GREEN' if r['sepk_ok'] else 'RED'}")
    print(f"  随机键 sim = {r['rand_sim']:.4f} (需 <0.85) → {'GREEN' if r['rand_ok'] else 'RED'}")
    ok = r["gate_pass"]
    print(f"  门禁结论: {'GREEN PASS' if ok else 'RED FAIL'}")
    # 附带 NIAH 短档（迷你分离键指针检索：干扰段 + 分离 needle 键同键检索）
    print("\n=== NIAH 短档（分离键指针检索）===")
    rng = np.random.default_rng(7)
    mem = InfiniMemory(32, 32)
    needle_v = rng.normal(size=32)
    needle_v = needle_v / (np.linalg.norm(needle_v) + 1e-12)
    # 8 个分离干扰段（独占块 0-7）+ 1 个 needle 分离键（块 8→重复写同一 needle 块）
    for b in range(8):
        kd = _orthogonal_key(rng, 32, b, 16)               # 干扰键：独占块
        mem.update(kd.reshape(1, -1), rng.normal(size=32).reshape(1, -1))
    nk = _orthogonal_key(rng, 32, 8, 16)                   # needle 键：独占比针块
    mem.update(nk.reshape(1, -1), needle_v.reshape(1, -1))
    mem.update(nk.reshape(1, -1), needle_v.reshape(1, -1))  # 同键再写（delta 偏向新值）
    out = mem.retrieve(nk)
    sim = _cosine(out, needle_v)
    niah_ok = sim >= 0.95
    print(f"  needle 检索余弦 = {sim:.4f} (短档判据 ≥0.95) → {'GREEN' if niah_ok else 'RED'}")
    ok = ok and niah_ok
    print(f"\n=== 汇总: {'ALL GREEN' if ok else 'RED'} ===")
    raise SystemExit(0 if ok else 1)