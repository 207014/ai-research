"""观察器：把"细胞"当成统计模式来检测，而不是程序对象。

度量语义（经独立审计修订后）：
- 团簇：粒子占据网格的 8 连通分量；环面接缝用 wrap padding 处理，不会把跨缝团簇切开。
- 标记富集比（原"边界比"）：团簇内多数标记种类浓度 / 团簇外环（膨胀 3 格）浓度。
  注意：它由粒子自己沉积的标记场定义，只能说明"标记在团簇内富集"，不能单独证明存在膜；
  其大小主要由团簇密度和扩散核决定（见 README 已知局限）。
- 持续性：用粒子身份（pid）追踪——300 步后，原团簇至少 50% 的粒子必须仍落在**同一个**
  规模 ≥20 的团簇里（按 pid 重叠找最匹配的后续团簇），而不是"任意大团簇"。
- 候选计数区分：候选事件数（每次采样每个团簇各计一次）vs 唯一候选数（按 pid 重叠 ≥50% 合并）。
- 分群指标：assortment（邻域同标记比例，含随机混合零模型 sum(freq^2)）与团簇纯度。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, label

from .config import Config
from .engine import Engine


def _cluster_labels(engine: Engine):
    """8 连通分量；跨环面接缝的标签用并查集合并，保证物理上相邻的团簇不被切开。"""
    cfg = engine.cfg
    p = engine.parts
    G = cfg.grid
    act = p.active()
    ix = np.clip(p.x[act].astype(np.int64), 0, G - 1)
    iy = np.clip(p.y[act].astype(np.int64), 0, G - 1)
    occ = np.zeros((G, G), dtype=np.int64)
    np.add.at(occ, (iy, ix), 1)
    lab, nlab = label(occ > 0, structure=np.ones((3, 3), dtype=bool))

    # 并查集：8 邻域跨接缝（滚动的边界环绕）会把原本被接缝切开的标签连起来
    parent = np.arange(nlab + 1)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            rolled = np.roll(np.roll(lab, dy, axis=0), dx, axis=1)
            both = (lab > 0) & (rolled > 0)
            if not both.any():
                continue
            pairs = np.unique(np.stack([lab[both], rolled[both]], axis=1), axis=0)
            for a, b in pairs:
                union(int(a), int(b))
    roots = np.array([find(i) if i > 0 else 0 for i in range(nlab + 1)], dtype=np.int64)
    mapped = roots[lab]
    uniq = {int(v): i + 1 for i, v in enumerate(sorted(set(mapped[mapped > 0].tolist())))}
    lab2 = np.zeros_like(lab)
    for v, new in uniq.items():
        lab2[mapped == v] = new
    return act, ix, iy, occ, lab2, len(uniq)


def _wrap_ring(mask: np.ndarray, margin: int, iterations: int) -> np.ndarray:
    """环面边界安全的膨胀环：先 wrap 填充再膨胀，最后裁回原尺寸。"""
    padded = np.pad(mask, margin, mode="wrap")
    dilated = binary_dilation(padded, iterations=iterations)
    return dilated[margin : margin + mask.shape[0], margin : margin + mask.shape[1]] & ~mask


def _group_accepted(accepted: list[dict]) -> list[dict]:
    """把相邻采样里同一物理团簇的候选事件合并成"唯一候选"（pid 重叠 ≥50%）。"""
    groups: list[dict] = []
    for cand in sorted(accepted, key=lambda c: c["t"]):
        pids = set(np.asarray(cand["pids"]).tolist())
        placed = False
        for g in groups:
            inter = len(pids & g["pids"])
            union = len(pids | g["pids"])
            if union and inter / union >= 0.5:
                g["pids"] |= pids
                g["event_count"] += 1
                placed = True
                break
        if not placed:
            groups.append(
                {
                    "pids": pids,
                    "event_count": 1,
                    "t": int(cand["t"]),
                    "size": int(cand["size"]),
                    "marker": int(cand["marker"]),
                    "marker_enrichment": float(cand["boundary_ratio"]),
                    "persist_frac": float(cand["persist_frac"]),
                }
            )
    for g in groups:
        g.pop("pids", None)
    return groups


class Observer:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.cfg: Config = engine.cfg
        self.samples: list[dict] = []
        self.cluster_records: list[dict] = []
        self.medium_records: dict[int, list[dict]] = {}
        self._medium_pids: dict[int, np.ndarray] = {}
        self._size_pool: list[np.ndarray] = []
        self._last_div_total = 0
        self._last_div_dense = 0
        # Stage 2A 观测：核心/边缘存活、团簇寿命、分裂空间分布（全部只读）
        self._survival_sets: dict[int, dict] = {}
        self._tracked: list[dict] = []
        self._lifetimes: list[float] = []

    # ---------- 采样 ----------

    def _neighbor_counts(self, act, iy, ix) -> np.ndarray:
        """每个粒子 3×3 邻域内的粒子数（几何密度定义，与能量/标记无关）。"""
        G = self.cfg.grid
        occ = np.zeros((G, G), dtype=np.float64)
        np.add.at(occ, (iy, ix), 1.0)
        local = occ.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                local = local + np.roll(np.roll(occ, dy, axis=0), dx, axis=1)
        return local[iy, ix]

    def _assortment(self, act, iy, ix) -> tuple[float, float]:
        """邻域同标记比例与随机混合零模型。空邻域粒子不计入均值。"""
        eng, cfg = self.engine, self.cfg
        p = eng.parts
        G = cfg.grid
        cell_marker = np.zeros((cfg.markers, G, G), dtype=np.float64)
        np.add.at(cell_marker, (p.marker[act], iy, ix), 1.0)
        nb = np.zeros_like(cell_marker)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb += np.roll(np.roll(cell_marker, dy, axis=1), dx, axis=2)
        tot = nb.sum(axis=0)[iy, ix]
        same = nb[p.marker[act], iy, ix]
        has = tot > 0
        assort = float((same[has] / tot[has]).mean()) if has.any() else 0.0
        freq = np.bincount(p.marker[act], minlength=cfg.markers).astype(np.float64)
        freq /= max(1.0, freq.sum())
        null = float((freq**2).sum())
        return assort, null

    def sample(self) -> dict:
        eng, cfg = self.engine, self.cfg
        p = eng.parts
        act, ix, iy, occ, lab, nlab = _cluster_labels(eng)
        G = cfg.grid
        rec: dict = {"t": int(eng.t), "pop": int(act.size)}
        if act.size == 0:
            rec.update(
                {
                    "n_clusters": 0,
                    "n_big": 0,
                    "max_cluster": 0,
                    "big_sizes": [],
                    "frac_ge5": 0.0,
                    "frac_ge10": 0.0,
                    "boundary_ratios": [],
                    "cluster_purity": 0.0,
                    "assortment": 0.0,
                    "assortment_null": 0.0,
                    "in_big_frac": 0.0,
                    "medium_frac": 0.0,
                    "resource_total": eng.fields.total_resource(),
                    "marker_total": eng.fields.total_marker().tolist(),
                    "div_total": 0,
                    "div_dense": 0,
                    "dense_energy_mean": 0.0,
                    "sparse_energy_mean": 0.0,
                    "middle_energy_mean": 0.0,
                    "dense_n": 0,
                    "sparse_n": 0,
                    "dense_frac": 0.0,
                    "sparse_frac": 0.0,
                    "big_lifetimes": [],
                    "max_lifetime_current": 0.0,
                    "traits": {},
                }
            )
            self.samples.append(rec)
            return rec

        labels_here = lab[iy, ix]
        sizes = np.bincount(labels_here, minlength=nlab + 1)
        big_labels = [int(L) for L in np.flatnonzero(sizes >= cfg.min_cluster) if L != 0]
        medium_labels = [int(L) for L in np.flatnonzero(sizes >= cfg.persistence_min_follow) if L != 0]
        big_sizes = sorted((int(sizes[L]) for L in big_labels), reverse=True)
        in_big = np.isin(labels_here, big_labels) if big_labels else np.zeros(act.size, dtype=bool)

        all_labels = np.unique(labels_here)
        all_sizes = np.array([int(sizes[L]) for L in all_labels], dtype=np.int64)
        self._size_pool.append(all_sizes)
        size_of_particle = sizes[labels_here]
        frac_ge5 = float((size_of_particle >= 5).mean())
        frac_ge10 = float((size_of_particle >= 10).mean())

        pids = p.pid[act]
        if medium_labels:
            medium_mask = np.isin(labels_here, medium_labels)
            medium_pids = pids[medium_mask]
            medium_frac = float(medium_mask.mean())
        else:
            medium_pids = np.empty(0, dtype=np.int64)
            medium_frac = 0.0
        self._medium_pids[int(eng.t)] = medium_pids
        # 记录每个中团簇的 pid，用于"同一团簇"持续性判定
        recs_here = self.medium_records.setdefault(int(eng.t), [])
        for L in medium_labels:
            mask = labels_here == L
            recs_here.append({"label": L, "size": int(sizes[L]), "pids": pids[mask].copy()})

        marker_fields = eng.fields.marker
        ratios: list[float] = []
        purity: list[float] = []
        for L in big_labels:
            cellmask = lab == L
            sel = labels_here == L
            if not sel.any() or not cellmask.any():
                continue
            sel_pids = pids[sel]
            counts = np.bincount(p.marker[act][sel], minlength=cfg.markers)
            maj = int(counts.argmax())
            purity.append(float(counts[maj] / max(1, counts.sum())))
            inside = float(marker_fields[maj][cellmask].mean())
            ringmask = _wrap_ring(cellmask, cfg.ring_width + 1, cfg.ring_width)
            ring = float(marker_fields[maj][ringmask].mean()) if ringmask.any() else 0.0
            ratio = inside / (ring + 1e-9)
            ratios.append(ratio)
            self.cluster_records.append(
                {
                    "t": int(eng.t),
                    "label": L,
                    "size": int(sizes[L]),
                    "marker": maj,
                    "boundary_ratio": float(ratio),
                    "pids": sel_pids.astype(np.int64),
                }
            )
        # ---- Stage 2A 观测：密集/稀疏粒子（3×3 邻域粒子数，几何定义）、能量、团簇寿命。
        # 注意：Stage 1 的大团簇是稀疏丝状/微团（常只占个位数到几十个格），2D 内部格几乎不存在，
        # 所以"空间核心/边缘"不可识别；改用局部邻居数定义密集（内部/拥挤）与稀疏（暴露）。 ----
        nb_particles = self._neighbor_counts(act, iy, ix)
        dense_mask = nb_particles >= cfg.dense_nb
        sparse_mask = nb_particles <= cfg.sparse_nb
        dense_pids = pids[dense_mask]
        sparse_pids = pids[sparse_mask]
        current_sets: list[set] = []
        for L in big_labels:
            sel = labels_here == L
            if sel.any():
                current_sets.append(set(pids[sel].tolist()))
        # 团簇寿命：pid 重叠 >=50% 视为同一团簇延续；关闭的团簇记入 self._lifetimes
        active = [tr for tr in self._tracked if not tr["closed"]]
        matched: set[int] = set()
        current_lifetimes: list[float] = []
        for cur in current_sets:
            best_i, best_frac = -1, 0.0
            for k, tr in enumerate(active):
                if k in matched:
                    continue
                inter = len(cur & tr["pids"])
                # 重叠系数（分母取较小集合）：团簇合并/分裂时仍能认出"同一个团簇"
                denom = max(1, min(len(cur), len(tr["pids"])))
                frac = inter / denom
                if frac > best_frac:
                    best_frac, best_i = frac, k
            if best_i >= 0 and best_frac >= 0.5:
                tr = active[best_i]
                tr["pids"] = cur
                tr["last_t"] = int(eng.t)
                tr["samples"] += 1
                matched.add(best_i)
                current_lifetimes.append(float(eng.t - tr["first_t"]))
            else:
                self._tracked.append(
                    {"pids": cur, "first_t": int(eng.t), "last_t": int(eng.t), "samples": 1, "closed": False}
                )
                current_lifetimes.append(0.0)
        for k, tr in enumerate(active):
            if k not in matched:
                tr["closed"] = True
                self._lifetimes.append(
                    {"duration": float(tr["last_t"] - tr["first_t"]), "samples": int(tr["samples"])}
                )
        # 密集 / 稀疏 / 中间 的平均能量
        e_now = p.energy[act]
        dense_e = float(e_now[dense_mask].mean()) if dense_mask.any() else 0.0
        sparse_e = float(e_now[sparse_mask].mean()) if sparse_mask.any() else 0.0
        middle_mask = ~(dense_mask | sparse_mask)
        middle_e = float(e_now[middle_mask].mean()) if middle_mask.any() else 0.0
        self._survival_sets[int(eng.t)] = {
            "dense": dense_pids,
            "sparse": sparse_pids,
            "alive": pids.copy(),
        }

        assort, assort_null = self._assortment(act, iy, ix)
        rec.update(
            {
                "n_clusters": int(nlab),
                "n_big": len(big_labels),
                "max_cluster": int(big_sizes[0]) if big_sizes else 0,
                "big_sizes": big_sizes[:20],
                "frac_ge5": frac_ge5,
                "frac_ge10": frac_ge10,
                "boundary_ratios": [float(r) for r in ratios],
                "cluster_purity": float(np.mean(purity)) if purity else 0.0,
                "assortment": assort,
                "assortment_null": assort_null,
                "in_big_frac": float(in_big.mean()),
                "medium_frac": medium_frac,
                "resource_total": eng.fields.total_resource(),
                "marker_total": eng.fields.total_marker().tolist(),
                "div_total": int(eng.div_total - self._last_div_total),
                "div_dense": int(eng.div_dense - self._last_div_dense),
                "dense_energy_mean": dense_e,
                "sparse_energy_mean": sparse_e,
                "middle_energy_mean": middle_e,
                "dense_n": int(dense_mask.sum()),
                "sparse_n": int(sparse_mask.sum()),
                "dense_frac": float(dense_mask.mean()),
                "sparse_frac": float(sparse_mask.mean()),
                "big_lifetimes": current_lifetimes[:20],
                "max_lifetime_current": float(max(current_lifetimes)) if current_lifetimes else 0.0,
                "traits": p.summary(),
            }
        )
        self._last_div_total = eng.div_total
        self._last_div_dense = eng.div_dense
        self.samples.append(rec)
        return rec

    # ---------- 汇总 ----------

    def _persistence(self, crec: dict, times: list[int]) -> tuple[float, int]:
        """300 步后，原团簇的 pid 落入"同一个" ≥20 团簇的最大比例。"""
        target_t = crec["t"] + self.cfg.persistence_steps
        later = [t for t in times if t >= target_t]
        if not later:
            return 0.0, 0
        later_t = int(later[0])
        orig = set(np.asarray(crec["pids"]).tolist())
        best_frac, best_size = 0.0, 0
        for r in self.medium_records.get(later_t, []):
            inter = len(orig & set(np.asarray(r["pids"]).tolist()))
            frac = inter / max(1, len(orig))
            if frac > best_frac:
                best_frac, best_size = frac, int(r["size"])
        return float(best_frac), int(best_size)

    def finalize(self) -> dict:
        cfg = self.cfg
        by_t = {s["t"]: s for s in self.samples}
        times = sorted(by_t)
        candidates = []
        for crec in self.cluster_records:
            if crec["size"] < cfg.min_cluster:
                continue
            persist, persist_size = self._persistence(crec, times)
            candidates.append(
                {
                    "t": crec["t"],
                    "size": crec["size"],
                    "marker": crec["marker"],
                    "boundary_ratio": crec["boundary_ratio"],
                    "persist_frac": persist,
                    "persist_size": persist_size,
                    "pids": crec["pids"],
                }
            )
        accepted = [
            c
            for c in candidates
            if c["persist_frac"] >= cfg.min_persist_frac
            and c["boundary_ratio"] >= cfg.min_boundary_ratio
        ]
        unique = _group_accepted(accepted)

        cand_persist = [c["persist_frac"] for c in candidates]
        cand_boundary = [c["boundary_ratio"] for c in candidates]
        big_fracs = [s["in_big_frac"] for s in self.samples]
        boundary_all = [r for s in self.samples for r in s["boundary_ratios"]]
        div_total = sum(s["div_total"] for s in self.samples)
        div_dense = sum(s["div_dense"] for s in self.samples)
        max_cluster = max((s["max_cluster"] for s in self.samples), default=0)
        all_size_pool = np.concatenate(self._size_pool) if self._size_pool else np.empty(0, dtype=np.int64)
        assortment = [s["assortment"] for s in self.samples if s["assortment"] > 0]
        assort_null = [s["assortment_null"] for s in self.samples if s["assortment"] > 0]
        purities = [s["cluster_purity"] for s in self.samples if s["cluster_purity"] > 0]

        # ---- Stage 2A 汇总：密集/稀疏粒子存活、团簇寿命、能量 ----
        def _later_time(t: int) -> int | None:
            later = [x for x in times if x >= t + cfg.persistence_steps]
            return int(later[0]) if later else None

        dense_surv: list[float] = []
        sparse_surv: list[float] = []
        for t, d in self._survival_sets.items():
            lt = _later_time(t)
            if lt is None:
                continue
            later_alive = self._survival_sets.get(lt, {}).get("alive")
            if later_alive is None or later_alive.size == 0:
                continue
            if d["dense"].size:
                dense_surv.append(float(np.isin(d["dense"], later_alive).mean()))
            if d["sparse"].size:
                sparse_surv.append(float(np.isin(d["sparse"], later_alive).mean()))
        lifetimes: list[dict] = list(self._lifetimes)
        for tr in self._tracked:
            if not tr["closed"]:
                lifetimes.append(
                    {"duration": float(tr["last_t"] - tr["first_t"]), "samples": int(tr["samples"])}
                )
        durations = [x["duration"] for x in lifetimes]
        persistent_durations = [x["duration"] for x in lifetimes if x["samples"] >= 2]
        n_transient = int(sum(1 for x in lifetimes if x["samples"] < 2))
        dense_e_list = [s["dense_energy_mean"] for s in self.samples if s.get("dense_n", 0) > 0]
        sparse_e_list = [s["sparse_energy_mean"] for s in self.samples if s.get("sparse_n", 0) > 0]
        middle_e_list = [s["middle_energy_mean"] for s in self.samples if s.get("pop", 0) > 0]
        summary = {
            "steps": int(self.engine.t),
            "final_pop": int(self.engine.parts.active().size),
            "peak_pop": int(max((s["pop"] for s in self.samples), default=0)),
            "min_pop": int(min((s["pop"] for s in self.samples), default=0)),
            "max_cluster": int(max_cluster),
            "mean_big_clusters": float(np.mean([s["n_big"] for s in self.samples])) if self.samples else 0.0,
            "mean_frac_ge5": float(np.mean([s.get("frac_ge5", 0.0) for s in self.samples])) if self.samples else 0.0,
            "mean_frac_ge10": float(np.mean([s.get("frac_ge10", 0.0) for s in self.samples])) if self.samples else 0.0,
            "cluster_size_p50": float(np.median(all_size_pool)) if all_size_pool.size else 0.0,
            "cluster_size_p90": float(np.percentile(all_size_pool, 90)) if all_size_pool.size else 0.0,
            "mean_in_big_frac": float(np.mean(big_fracs)) if big_fracs else 0.0,
            "mean_medium_frac": float(np.mean([s["medium_frac"] for s in self.samples])) if self.samples else 0.0,
            "max_boundary_ratio": float(max(boundary_all)) if boundary_all else 0.0,
            "median_boundary_ratio": float(np.median(boundary_all)) if boundary_all else 0.0,
            "mean_cluster_purity": float(np.mean(purities)) if purities else 0.0,
            "mean_assortment": float(np.mean(assortment)) if assortment else 0.0,
            "null_assortment": float(np.mean(assort_null)) if assort_null else 0.0,
            "div_total": int(div_total),
            "div_dense": int(div_dense),
            "div_dense_fraction": float(div_dense / div_total) if div_total else 0.0,
            "div_per_1k_steps": float(div_total / max(1, self.engine.t) * 1000.0),
            "n_candidate_events": len(accepted),
            "n_candidates_raw": len(candidates),
            "acceptance_rate": float(len(accepted) / len(candidates)) if candidates else 0.0,
            "n_candidates_unique": len(unique),
            "unique_candidates": unique,
            "candidate_persist_p50": float(np.median(cand_persist)) if cand_persist else 0.0,
            "candidate_persist_p90": float(np.percentile(cand_persist, 90)) if cand_persist else 0.0,
            "candidate_boundary_p50": float(np.median(cand_boundary)) if cand_boundary else 0.0,
            "boundary_ratio_series": boundary_all[:500],
            # ---- Stage 2A 指标：密集/稀疏（3×3 邻域粒子数几何定义） ----
            "dense_survival_300": float(np.mean(dense_surv)) if dense_surv else 0.0,
            "dense_survival_samples": len(dense_surv),
            "sparse_survival_300": float(np.mean(sparse_surv)) if sparse_surv else 0.0,
            "sparse_survival_samples": len(sparse_surv),
            "mean_dense_energy": float(np.mean(dense_e_list)) if dense_e_list else 0.0,
            "mean_sparse_energy": float(np.mean(sparse_e_list)) if sparse_e_list else 0.0,
            "mean_middle_energy": float(np.mean(middle_e_list)) if middle_e_list else 0.0,
            "mean_dense_frac": float(np.mean([s.get("dense_frac", 0.0) for s in self.samples])) if self.samples else 0.0,
            "mean_sparse_frac": float(np.mean([s.get("sparse_frac", 0.0) for s in self.samples])) if self.samples else 0.0,
            "cluster_lifetime_p50": float(np.median(durations)) if durations else 0.0,
            "cluster_lifetime_p90": float(np.percentile(durations, 90)) if durations else 0.0,
            "cluster_lifetime_max": float(max(durations)) if durations else 0.0,
            "cluster_lifetime_p50_persistent": float(np.median(persistent_durations))
            if persistent_durations
            else 0.0,
            "n_transient_clusters": n_transient,
            "n_persistent_clusters": len(persistent_durations),
            "n_long_lived_300": int(sum(1 for v in durations if v >= cfg.persistence_steps)),
            "n_clusters_tracked": len(durations),
            "flux": self.engine.flux_summary(),
            "final_traits": self.engine.parts.summary(),
            "final_resource": self.engine.fields.total_resource(),
            "ledger_relative_error": self.engine.ledger_relative_error(),
        }
        return summary
