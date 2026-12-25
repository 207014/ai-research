# -*- coding: utf-8 -*-
"""
ann_index.py — J76 ANN 检索档位（记忆极致版 §③.2，命令级照做）

| 阶段 | 规模 | 方案 | 依据 |
|---|---|---|---|
| S1 | ≤10 万条 | sqlite-vec 线性 kNN(384d) | 当前 4015 条，线性够 |
| S2 | 10万-千万 | HNSW/IVF(纯 CPU,hnswlib/faiss-cpu) | O(log N) 亚线性;10M×384×4≈14.3GiB 可行 |
| S3 | 千万-十亿 | InSituANN(GPU IVF) / NeuRoute | t46 证据:十亿级工程可行 |

切换判据：实测 Recall@k 或 P95 检索延迟超主环预算 → 升下一档。
P95 ≤ 2ms（记忆极致版 §⑥ 主环预算：recall 落 4ms 槽，检索 ≤2ms）。

语义检索向量维度:384（all-MiniLM-L6-v2，与 knowledge_retriever 同源）。
"""
import math
import time
import numpy as np

EMBEDDING_DIM = 384
LINEAR_KNN_LIMIT = 100_000        # S1→S2 切换阈值（≤10 万线性 kNN）
P95_BUDGET_MS = 2.0               # 主环检索预算 P95 ≤ 2ms
S2_SIZES = (100_000, 10_000_000)  # S2 范围：10万-千万

# HNSW/IVF 后端探测（纯 CPU；不存在则如实报告不可用，不伪造）
try:
    import hnswlib  # type: ignore
    HNSWLIB_AVAILABLE = True
except ImportError:
    HNSWLIB_AVAILABLE = False

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


def ann_tier(n_items: int) -> str:
    """按条目数选择 ANN 档位：S1 线性 / S2 HNSW-IVF / S3 十亿级。"""
    if n_items <= LINEAR_KNN_LIMIT:
        return "S1-linear"
    if n_items <= S2_SIZES[1]:
        return "S2-hnswlvf"
    return "S3-billion"


def should_switch_tier(n_items: int, p95_ms: float = None, recall_at_k: float = None,
                       recall_target: float = 0.85) -> str:
    """切换判据：超主环预算或 Recall@k 不达标 → 返回建议升档；否则现行档位。

    Args:
        n_items: 当前向量条目数
        p95_ms: 实测 P95 检索延迟（ms）；None=未测
        recall_at_k: 实测 Recall@k；None=未测
        recall_target: Recall@k 目标（默认 0.85，图纸 S5 六维想起）

    Returns:
        "keep"（维持现行）或 "upgrade"（升下一档）
    """
    tier = ann_tier(n_items)
    if p95_ms is not None and p95_ms > P95_BUDGET_MS:
        return "upgrade"                       # 延迟超预算 → 升档
    if recall_at_k is not None and recall_at_k < recall_target:
        return "upgrade"                       # 召回不达标 → 升档
    return "keep"


def linear_knn(query_vec: np.ndarray, db_vecs: np.ndarray, top_k: int = 10,
               distance: str = "cosine") -> list:
    """S1 线性 kNN（384d，≤10 万条；纯 numpy，CPU）。

    Args:
        query_vec: (384,) 查询向量
        db_vecs: (N, 384) 库向量
        top_k: 返回条数
        distance: "cosine"（默认）/ "l2"

    Returns:
        [(index, score)] 按相似度降序（cosine 为相似度，l2 为 -距离）
    """
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    dbs = np.asarray(db_vecs, dtype=np.float32)
    if distance == "cosine":
        qn = q / (np.linalg.norm(q) + 1e-12)
        dn = dbs / (np.linalg.norm(dbs, axis=1, keepdims=True) + 1e-12)
        sims = dn @ qn
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in idx]
    # L2
    diff = dbs - q
    dists = np.linalg.norm(diff, axis=1)
    idx = np.argsort(dists)[:top_k]
    return [(int(i), -float(dists[i])) for i in idx]


def probe_p95(query_vecs: np.ndarray, db_vecs: np.ndarray, top_k: int = 10,
              repeats: int = 5) -> float:
    """P95 检索延迟探针（ms）：N 次查询，取 95 分位。"""
    import statistics
    lat = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for q in query_vecs:
            linear_knn(q, db_vecs, top_k)
        lat.append((time.perf_counter() - t0) * 1000.0 / len(query_vecs))
    return float(np.percentile(lat, 95))


# =====================================================================
# J76 统一 ANN 档位工厂 + 无感查询入口（t29 施工）
#   切换判据：N ≤ 100_000 → 线性 kNN；N > 100_000 → IVF（ann_ivf.IVFIndex）
# =====================================================================

class ANNIndex:
    """统一 ANN 检索器：内部按 N 自动选择线性/IVF 档位，J74 无感切换。

    用法：
        ann = ANNIndex.build(db_vecs, nlist=..., nprobe=...)   # 建库（自动选档）
        results = ann.query(q, top_k=10)                        # [(id, score)]
    """

    def __init__(self, db_vecs: np.ndarray, nlist: int = None, nprobe: int = 16,
                 metric: str = "cosine", seed: int = 0):
        dbs = np.asarray(db_vecs, dtype=np.float32)
        self.N = dbs.shape[0]
        self.tier = ann_tier(self.N)
        self.metric = metric
        self._ivf = None
        if self.tier == "S1-linear":
            self._db = dbs                              # 线性档：存库即可
        else:
            from ann_ivf import IVFIndex
            if nlist is None:
                nlist = max(64, int(math.sqrt(self.N)))  # sqrt(N) 建议
            self._ivf = IVFIndex(nlist=nlist, nprobe=nprobe, metric=metric, seed=seed).build(
                dbs.astype(np.float64))
            self._db = dbs

    @classmethod
    def build(cls, db_vecs: np.ndarray, **kw) -> "ANNIndex":
        return cls(db_vecs, **kw)

    def query(self, query_vec: np.ndarray, top_k: int = 10) -> list:
        """[(id, score)]：线性档直接 kNN；IVF 档走倒排。与 linear_knn 同接口。"""
        if self._ivf is not None:
            return self._ivf.query(query_vec, top_k)
        return linear_knn(query_vec, self._db, top_k, distance=self.metric)

    def stats(self) -> dict:
        if self._ivf is not None:
            s = self._ivf.stats()
            s["tier"] = self.tier
            return s
        return {"tier": self.tier, "N": self.N, "backend": "linear"}

    def probe_p95(self, query_vecs: np.ndarray, top_k: int = 10, repeats: int = 3) -> float:
        if self._ivf is not None:
            return self._ivf.probe_p95(query_vecs, top_k, repeats)
        return probe_p95(query_vecs, self._db, top_k, repeats)

    def recall_overlap(self, query_vecs: np.ndarray, top_k: int = 10) -> float:
        """vs 线性 kNN 的 top-k 重叠率（IVF 档才测；线性档恒 1.0）。"""
        if self._ivf is not None:
            return self._ivf.recall_overlap(query_vecs, top_k, linear_fn=linear_knn)
        return 1.0


if __name__ == "__main__":
    rng = np.random.default_rng(0)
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

    # 1. 档位判定
    chk("4015 条 → S1 线性", ann_tier(4015) == "S1-linear")
    chk("10万 → S1", ann_tier(100_000) == "S1-linear")
    chk("10万+1 → S2", ann_tier(100_001) == "S2-hnswlvf")
    chk("1000万 → S2", ann_tier(10_000_000) == "S2-hnswlvf")
    chk("1000万+1 → S3", ann_tier(10_000_001) == "S3-billion")

    # 2. 线性 kNN 正确性：构造已知近邻
    N = 200
    db = rng.normal(size=(N, 16)).astype(np.float32)   # 16d 测试，接口与 384d 相同
    q = db[7].copy()                                   # 查询 = 第 7 条 → 最近邻应含 7
    hits = linear_knn(q, db, top_k=5)
    idxs = [h[0] for h in hits]
    chk("线性 kNN top5 含查询自身", 7 in idxs, f"(top={idxs})")
    chk("kNN 返回按相似度降序", all(hits[i][1] >= hits[i + 1][1] for i in range(len(hits) - 1)))
    # 余弦归一化查询自身 sim ≈ 1.0
    self_sim = hits[0][1] if idxs and idxs[0] == 7 else max(s for _, s in hits)
    chk("自身 cosine ≈ 1.0", self_sim > 0.999, f"(got {self_sim:.6f})")

    # 3. 切换判据
    chk("延迟超预算 → upgrade", should_switch_tier(1000, p95_ms=5.0) == "upgrade")
    chk("延迟达标 → keep", should_switch_tier(1000, p95_ms=1.2) == "keep")
    chk("Recall 不达标 → upgrade", should_switch_tier(1000, recall_at_k=0.60) == "upgrade")
    chk("Recall 达标 → keep", should_switch_tier(1000, recall_at_k=0.90) == "keep")

    # 4. 后端探测（如实报告）
    print(f"  hnswlib 可用: {HNSWLIB_AVAILABLE}  faiss 可用: {FAISS_AVAILABLE}")

    # 5. J76 统一工厂：切换判据落位（t29）
    db_small = rng.normal(size=(500, 32)).astype(np.float32)
    ann_small = ANNIndex.build(db_small)
    chk("N≤10万 → 工厂选中线性档", ann_small.tier == "S1-linear" and ann_small._ivf is None,
        f"(tier={ann_small.tier})")
    r1 = ann_small.query(db_small[3], top_k=5)
    chk("线性档 query top5 含自身", 3 in [i for i, _ in r1], f"(top={[i for i,_ in r1]})")
    db_big = rng.normal(size=(150_000, 32)).astype(np.float32)   # 超 10 万 → IVF
    ann_big = ANNIndex.build(db_big, nlist=128, nprobe=8)
    chk("N>10万 → 工厂选中 IVF 档", ann_big.tier != "S1-linear" and ann_big._ivf is not None,
        f"(tier={ann_big.tier})")
    r2 = ann_big.query(db_big[7], top_k=5)
    chk("IVF 档 query top5 含自身", 7 in [i for i, _ in r2], f"(top={[i for i,_ in r2]})")

    print(f"\nann_index 自检: {ok}/{total} GREEN")
    raise SystemExit(0 if ok == total else 1)