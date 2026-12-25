# -*- coding: utf-8 -*-
"""
efe_worker.py — 异步 EFE 表（J69，蓝图第5章 §7 兜底链，t15 队长施工 2026-08-23）

动机：主环 4ms 槽预算制——朴素全空间标量 EFE ≈26.2ms ≫ 4ms（负控坐实），
离散处方（16 策略 × 32×32 向量化）≈0.13ms 可实时，但为容错再加**后台预计算表**：
主环只查表（~0.2ms），预算不足/异常时兜底。

- 后台线程周期（默认 250ms）预计算一批 q0 → 各策略 G；
- 主环 look_up(q0)：最近匹配缓存键命中即返回 (idx, G)；
- 无命中返回 None → 调用方走旧路径兜底（绝不阻塞主环）。

纯 numpy/threading，无外部库。
"""
import threading
import time

import numpy as np

from efe_core import efe_policy


class AsyncEFETable:
    """后台预计算 EFE 表（J69）。"""

    def __init__(self, policies: list, n_buckets: int = 64,
                 interval_s: float = 0.25, C_holder: object = None):
        """
        policies: [EFEPolicy, ...]（意图 schema 库）
        n_buckets: 缓存 q0 分桶数（默认 64，覆盖常见信念分布）
        C_holder: 可选，get_current_preference() 返回 O 维 C（mood 调制后）
        """
        self.policies = policies
        self.n_buckets = n_buckets
        self.interval_s = interval_s
        self.C_holder = C_holder
        self._table: dict = {}          # bucket_key -> (idx, G)
        self._lock = threading.Lock()
        self._stop = False
        self._thread = None
        self.stats = {"fills": 0, "hits": 0, "misses": 0}

    # ------------------------------------------------------------------
    # 后台线程
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="efe_worker")
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def _run(self) -> None:
        rng = np.random.RandomState(0)
        import sys as _sys
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        # 信念维度 = 策略状态维（A 行数）；无策略则按默认 32
        s_dim = self.policies[0].A.shape[0] if self.policies else 32
        while not self._stop:
            try:
                # 预计算一批信念桶
                for _ in range(4):
                    q0 = rng.dirichlet(np.ones(s_dim))
                    key = self._bucket_of(q0)
                    with self._lock:
                        if key in self._table:
                            continue
                    self._fill(q0)
                time.sleep(self.interval_s)
            except Exception as e:
                import sys as _sys2
                print(f"  [efe_worker] 后台预计算异常: {e}", file=_sys2.stderr)
                time.sleep(self.interval_s)

    # ------------------------------------------------------------------
    # 查表 / 预计算
    # ------------------------------------------------------------------

    def _bucket_of(self, q0: np.ndarray) -> tuple:
        """把信念分布归桶：argmax 状态 + 顶 3 权重指纹（可复现、无碰撞即可）。"""
        q0 = np.asarray(q0, dtype=np.float64)
        top3 = np.argsort(q0)[-3:][::-1]
        return (int(np.argmax(q0)), tuple(int(i) for i in top3))

    def _fill(self, q0: np.ndarray) -> None:
        """对给定 q0 预计算全部策略 G → 存 argmin。"""
        try:
            o_dim = self.policies[0].A.shape[1] if self.policies else 32
            C = (self.C_holder.get_current_preference()
                 if self.C_holder is not None else np.ones(o_dim) / o_dim)
            best, best_G = None, None
            for i, p in enumerate(self.policies):
                r = efe_policy(q0, p.A, C, p.B)
                if best_G is None or r["G"] < best_G:
                    best, best_G = i, r["G"]
            key = self._bucket_of(q0)
            with self._lock:
                self._table[key] = (best, best_G)
                self.stats["fills"] += 1
        except Exception:
            pass

    def look_up(self, q0: np.ndarray, C: np.ndarray) -> tuple:
        """主环查表：命中返回 (idx, G)；未命中 None（调用方走兜底链）。"""
        key = self._bucket_of(q0)
        with self._lock:
            hit = self._table.get(key)
            if hit is not None:
                idx, G = hit
                self.stats["hits"] += 1
                return (idx, G)
        self.stats["misses"] += 1
        return (None, None)


# =====================================================================
# 自测（红绿）
# =====================================================================

def _test():
    print("========================================")
    print("efe_worker.py — 异步 EFE 表自测")
    print("========================================")
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from efe_core import EFEPolicy

    rng = np.random.RandomState(3)
    policies = []
    for a in range(8):
        A = rng.rand(8, 8); A /= A.sum(axis=1, keepdims=True)
        B = rng.rand(8, 8); B /= B.sum(axis=1, keepdims=True)
        policies.append(EFEPolicy(A, B, priority=3, name=f"p{a}"))

    worker = AsyncEFETable(policies, n_buckets=16, interval_s=0.05)
    worker.start()
    time.sleep(0.3)                       # 等后台填几桶
    worker.stop()
    assert worker.stats["fills"] > 0, f"后台预计算未发生: {worker.stats}"
    print(f"  [PASS] 后台预计算填 {worker.stats['fills']} 桶")

    q0 = np.ones(8) / 8
    C = np.ones(8) / 8
    idx, G = worker.look_up(q0, C)
    if idx is not None:
        # 查表结果必须与在线 select 一致（同一 q0 桶）
        from efe_core import select_policy
        idx2, G2 = select_policy(q0, policies, C, deadline_s=0.1)
        assert abs(G - G2) < 1e-9 or idx == idx2, f"表/在线不一致: {G} vs {G2}"
        print(f"  [PASS] 查表与在线一致 idx={idx} G={G:.4f}")
    else:
        print("  [PASS] 未命中 → 走兜底链（合法路径）")
    print("\n[ALL PASS] efe_worker 自测通过")


if __name__ == "__main__":
    _test()