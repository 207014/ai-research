# -*- coding: utf-8 -*-
"""
ann_ivf.py — J76 IVF（倒排文件）ANNN 后端（记忆极致版 §③.2 S2 档，纯 numpy/sklearn）

方案：
  - nlist 聚类质心（默认 256，建议 ≈ sqrt(N)；sklearn KMeans 优先，自实现 kmeans 兜底）
  - 倒排索引：每质心一个桶（成员 id 列表）
  - 查询：nprobe 个最近质心 → 桶内线性 kNN → 合并 top-k
  - 接口与 ann_index.linear_knn 一致：query(q, top_k) → [(id, score)]（J74 六路想起无感切换）

判据（图纸 §③.2 / §⑥）：
  - P95 ≤ 2ms（主环预算）；Recall@k ≥ 90%（与线性档一致率）
  - 负控：nlist > N（聚类数超样本数）→ 报错（RED）

依赖探测：sklearn 已装（1.7.2）→ KMeans；未装 → 自实现 k-means++（纯 numpy）。
"""
import math
import time
import numpy as np


# =====================================================================
# KMeans（sklearn 优先，自实现兜底）
# =====================================================================

def _kmeans_self(X: np.ndarray, nlist: int, n_iter: int = 12, seed: int = 0) -> np.ndarray:
    """自实现 k-means++（纯 numpy，兜底；sklearn 不可用时）。返回 [nlist, D] 质心。"""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    centroids = np.empty((nlist, D), dtype=np.float64)
    # k-means++ 初始化
    first = rng.integers(0, N)
    centroids[0] = X[first]
    for k in range(1, nlist):
        d2 = np.min(np.sum((X[:, None, :] - centroids[:k][None, :, :]) ** 2, axis=-1), axis=1)
        d2 += 1e-12
        probs = d2 / d2.sum()
        idx = rng.choice(N, p=probs)
        centroids[k] = X[idx]
    # Lloyd 迭代
    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)  # [N, nlist]
        assign = np.argmin(dists, axis=1)
        new_c = np.zeros_like(centroids)
        cnt = np.zeros(nlist)
        np.add.at(new_c, assign, X)
        np.add.at(cnt, assign, 1.0)
        nz = cnt > 0
        new_c[nz] /= cnt[nz, None]
        centroids[nz] = new_c[nz]
    return centroids


def compute_centroids(X: np.ndarray, nlist: int, metric: str = "l2",
                      seed: int = 0) -> np.ndarray:
    """聚类质心（IVF 的 Voronoi 中心）。

    Args:
        X: [N, D] 训练集向量（建库用）
        nlist: 聚类数（负控：> N 报错）
        metric: "l2"（默认，kmeans 内积空间）/"cosine"（归一化后用 l2 等价）
        seed: 随机种子（可复现）

    Returns:
        [nlist, D] 质心
    """
    N = X.shape[0]
    if nlist > N:
        raise ValueError(f"IVF nlist={nlist} > N={N}：聚类数超样本数（负控，应 RED）")
    if nlist <= 0:
        raise ValueError(f"IVF nlist 必须 > 0，得到 {nlist}")
    Xf = np.asarray(X, dtype=np.float64)
    if metric == "cosine":
        Xf = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-12)
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=nlist, init="k-means++", n_init=2, max_iter=50,
                    random_state=seed)
        km.fit(Xf)
        return np.asarray(km.cluster_centers_, dtype=np.float64)
    except ImportError:
        return _kmeans_self(Xf, nlist, seed=seed)


# =====================================================================
# IVF 索引
# =====================================================================

class IVFIndex:
    """IVF 倒排索引（S2 档，10 万-千万条）。

    建库：聚类质心 → 每质心桶（成员 id）
    查询：q 与所有质心算距离 → 取 nprobe 个最近质心 → 桶内线性 kNN → 合并 top-k
    """

    def __init__(self, nlist: int = 256, nprobe: int = 8, metric: str = "cosine",
                 seed: int = 0):
        if nlist <= 0:
            raise ValueError(f"nlist 必须 > 0，得到 {nlist}（负控应 RED）")
        if nprobe <= 0:
            raise ValueError(f"nprobe 必须 ≥1（至少探测 1 个质心），得到 {nprobe}（负控应 RED）")
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.metric = metric
        self.seed = seed
        self.centroids: np.ndarray | None = None      # [nlist, D]（float32）
        self.inverted: list[np.ndarray] | None = None  # [nlist] 每桶成员 id 数组
        self.db_vecs: np.ndarray | None = None        # [N, D]（float32 原始/归一化）
        self.db_norm: np.ndarray | None = None        # [N, D] 预归一化（cosine，float32）
        self.cents_norm: np.ndarray | None = None     # [nlist, D] 预归一化质心
        self._built = False

    # ── 建库 ──
    def build(self, db_vecs: np.ndarray) -> "IVFIndex":
        """建索引：聚类 + 倒排。返回 self（链式）。"""
        dbs = np.asarray(db_vecs, dtype=np.float32)   # 存储 float32（热路径快）
        N, D = dbs.shape
        if self.nlist > N:
            raise ValueError(f"IVF nlist={self.nlist} > N={N}（负控应 RED）")
        # 1. 聚类质心（内部用 float64 聚，存回 float32）
        _ = self.metric
        cents = compute_centroids(dbs.astype(np.float64), self.nlist, self.metric, self.seed)
        self.centroids = np.asarray(cents, dtype=np.float32)
        # 2. 预归一化（cosine 热路径：查询零重复归一化）
        if self.metric == "cosine":
            self.db_norm = dbs / (np.linalg.norm(dbs, axis=1, keepdims=True) + 1e-12)      # float32
            self.cents_norm = self.centroids / (np.linalg.norm(self.centroids, axis=1, keepdims=True) + 1e-12)
            dists = 1.0 - self.db_norm @ self.cents_norm.T          # [N, nlist] 余弦距离
        else:
            self.db_norm = None
            self.cents_norm = None
            diff = dbs[:, None, :] - self.centroids[None, :, :]
            dists = np.sum(diff ** 2, axis=-1)                       # [N, nlist]
        assign = np.argmin(dists, axis=1)                            # [N]
        # 3. 倒排表
        self.inverted = [np.where(assign == c)[0] for c in range(self.nlist)]
        self.db_vecs = dbs
        self._built = True
        return self

    # ── 查询 ──
    def query(self, query_vec: np.ndarray, top_k: int = 10) -> list:
        """查询：[(id, score)]，与 linear_knn 接口一致。

        score: cosine 相似度（metric="cosine"）或 -L2 距离（metric="l2"）。
        热路径：全部 float32 + 预归一化复用，无重复归一化。
        """
        if not self._built:
            raise RuntimeError("IVFIndex 未 build() 先建库")
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        # 1. 找 nprobe 个最近质心
        if self.metric == "cosine":
            qn = q / (np.linalg.norm(q) + 1e-12)
            c_dists = 1.0 - self.cents_norm @ qn                     # [nlist]
        else:
            c_dists = np.sum((self.centroids - q) ** 2, axis=1)      # [nlist]
        probe_c = np.argsort(c_dists)[: min(self.nprobe, self.nlist)]
        # 2. 候选 = 各探针桶成员 id 并集
        cand_ids = np.concatenate([self.inverted[c] for c in probe_c]) if self.centroids is not None else np.array([], dtype=int)
        if cand_ids.size == 0:
            return []
        # 3. 桶内线性 kNN（cosine：直接用预归一化向量）
        if self.metric == "cosine":
            cand_n = self.db_norm[cand_ids]
            sims = cand_n @ qn
            idxs = np.argsort(-sims)[:top_k]
            return [(int(cand_ids[i]), float(sims[i])) for i in idxs]
        cand = self.db_vecs[cand_ids]
        diff = cand - q
        dists = np.linalg.norm(diff, axis=1)
        idxs = np.argsort(dists)[:top_k]
        return [(int(cand_ids[i]), -float(dists[i])) for i in idxs]

    # ── 统计/延迟 ──
    def bucket_sizes(self) -> np.ndarray:
        return np.array([len(b) for b in self.inverted]) if self.inverted is not None else np.array([])

    def stats(self) -> dict:
        sizes = self.bucket_sizes()
        return {"nlist": self.nlist, "nprobe": self.nprobe, "N": len(self.db_vecs) if self.db_vecs is not None else 0,
                "bucket_mean": float(sizes.mean()) if sizes.size else 0.0,
                "bucket_max": int(sizes.max()) if sizes.size else 0}

    def probe_p95(self, query_vecs: np.ndarray, top_k: int = 10, repeats: int = 3) -> float:
        """P95 查询延迟探针（ms）。实事求是：硬件限制达不达标都如实返回。"""
        lat = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for q in query_vecs:
                self.query(q, top_k)
            lat.append((time.perf_counter() - t0) * 1000.0 / len(query_vecs))
        return float(np.percentile(lat, 95))

    def recall_overlap(self, query_vecs: np.ndarray, top_k: int = 10,
                       linear_fn=None) -> float:
        """vs 线性 kNN 的 top-k 重叠率（Jaccard 平均）。"""
        if linear_fn is None:
            raise ValueError("需要 linear_fn（ann_index.linear_knn）")
        total = 0.0
        for q in query_vecs:
            ivf_ids = {i for i, _ in self.query(q, top_k)}
            lin_ids = {i for i, _ in linear_fn(q, self.db_vecs, top_k)}
            inter = len(ivf_ids & lin_ids)
            union = len(ivf_ids | lin_ids)
            total += (inter / union if union else 1.0)
        return total / len(query_vecs)


# =====================================================================
# 自检
# =====================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ok = 0
    total = 0

    def chk(name, cond, detail=""):
        global ok, total
        total += 1
        if cond:
            ok += 1
            print(f"  [GREEN] {name} {detail}")
        else:
            print(f"  [RED] {name} {detail}")

    # 1. 建库 + 查询含自身
    N, D = 20000, 128
    db = rng.normal(size=(N, D)).astype(np.float32)
    ivf = IVFIndex(nlist=128, nprobe=8).build(db)
    q = db[7].copy()
    hits = ivf.query(q, top_k=10)
    ids = [h[0] for h in hits]
    chk("IVF 查询 top10 含自身（N=2万 128d）", 7 in ids, f"(top={ids[:5]})")
    chk("IVF 返回按分数降序", all(hits[i][1] >= hits[i + 1][1] for i in range(len(hits) - 1)))

    # 2. 负控：nlist > N
    Nsmall = 100
    db_s = rng.normal(size=(Nsmall, 16))
    try:
        IVFIndex(nlist=256).build(db_s)
        chk("负控：nlist>N → 报错（RED）", False, "未报错！")
    except ValueError as e:
        chk("负控：nlist>N → ValueError（RED）", "nlist" in str(e), f"({e})")

    # 3. 负控：nprobe 非法
    try:
        IVFIndex(nlist=16, nprobe=0).build(db_s)
        chk("负控：nprobe=0 → 报错", False, "未报错！")
    except (ValueError, RuntimeError) as e:
        chk("负控：nprobe=0 → 报错", True, f"({type(e).__name__})")

    print(f"\nann_ivf 自检: {ok}/{total} GREEN")
    raise SystemExit(0 if ok == total else 1)