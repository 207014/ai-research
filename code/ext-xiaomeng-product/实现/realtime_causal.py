# -*- coding: utf-8 -*-
"""
realtime_causal.py -- 实时因果更新器（增量因果图）

Step 14 实时学习通道：
  - 输入：多感官对齐事件（J51）
  - 输出：实时因果更新（回写世界模型/因果图）
  - 增量更新因果图，不阻塞主环
"""
import time, math, uuid, numpy as np
from dataclasses import dataclass, field
from typing import Optional

INITIAL_CAUSAL_WEIGHT = 0.1
CONFIDENCE_INIT = 0.2
EWMA_ALPHA = 0.3
CONFIDENCE_PER_OBS = 0.1
MAX_CONFIDENCE = 0.99
CAUSAL_DECAY_S = 3600.0
CAUSAL_THRESHOLD = 0.3
MIN_CAUSAL_DELAY_S = 0.001
MAX_CAUSAL_DELAY_S = 5.0
MAX_EDGES = 1000
MAX_VARIABLES = 500


@dataclass
class CausalEdge:
    """因果边"""
    cause: str
    effect: str
    weight: float = INITIAL_CAUSAL_WEIGHT
    confidence: float = CONFIDENCE_INIT
    observations: int = 1
    first_seen: float = 0.0
    last_seen: float = 0.0
    avg_delay_s: float = 0.0
    direction: str = "positive"

    def to_dict(self) -> dict:
        return {
            "cause": self.cause, "effect": self.effect,
            "weight": round(self.weight, 4),
            "confidence": round(self.confidence, 4),
            "observations": self.observations,
            "first_seen": self.first_seen, "last_seen": self.last_seen,
            "avg_delay_s": round(self.avg_delay_s, 4),
            "direction": self.direction,
        }


@dataclass
class CausalVariable:
    """因果变量节点"""
    name: str
    variable_type: str
    first_seen: float = 0.0
    last_seen: float = 0.0
    occurrence_count: int = 1


class RealtimeCausal:
    """实时因果更新器 -- 从 J51 事件增量学习因果图"""

    def __init__(self, max_edges=MAX_EDGES, max_vars=MAX_VARIABLES,
                 decay_s=CAUSAL_DECAY_S, threshold=CAUSAL_THRESHOLD):
        self.max_edges = max_edges
        self.max_variables = max_vars
        self.decay_s = decay_s
        self.threshold = threshold
        self.edges: dict[tuple[str, str], CausalEdge] = {}
        self.variables: dict[str, CausalVariable] = {}
        self._recent: list[tuple[float, str, str]] = []
        self.total_events_processed = 0
        self.total_edges_created = 0
        self.total_edges_updated = 0
        self._last_decay_check = time.time()

    def _extract_vars(self, event) -> list[tuple[str, str, float]]:
        """从 J51 事件提取变量"""
        def g(d, k, dv=None):
            if isinstance(d, dict):
                return d.get(k, dv)
            return getattr(d, k, dv) if d is not None else dv

        s = g(event, "sound_event")
        v = g(event, "visual_change")
        a = g(event, "action_record")
        vc = g(event, "vocal_feedback")
        ts = g(event, "timestamp", time.time())

        r = []
        if s is not None:
            c = g(s, "classification", "")
            if c:
                r.append((f"sound:{c}", "sound", ts))
        if v is not None:
            m = g(v, "change_magnitude", 0.0)
            if m > 0.1:
                lv = "high" if m > 0.5 else "medium"
                r.append((f"visual:{lv}", "visual", ts))
        if a is not None:
            t = g(a, "action_type", "")
            if t:
                r.append((f"action:{t}", "action", ts))
        if vc is not None:
            vt = g(vc, "vocal_type", "")
            if vt:
                r.append((f"vocal:{vt}", "vocal", ts))
        return r

    def observe(self, event) -> Optional[list[CausalEdge]]:
        """观察 J51 事件，增量更新因果图"""
        self.total_events_processed += 1
        now = time.time()
        if now - self._last_decay_check > 60.0:
            self._apply_decay(now)
            self._last_decay_check = now

        vars_list = self._extract_vars(event)
        if not vars_list:
            return None

        updated = []
        for name, typ, vts in vars_list:
            if name in self.variables:
                self.variables[name].last_seen = vts
                self.variables[name].occurrence_count += 1
            elif len(self.variables) < self.max_variables:
                self.variables[name] = CausalVariable(name, typ, vts, vts)

        for name, typ, vts in vars_list:
            for hts, hn, ht in self._recent:
                delay = vts - hts
                if MIN_CAUSAL_DELAY_S <= delay <= MAX_CAUSAL_DELAY_S:
                    e = self._update_edge(hn, name, delay, now)
                    if e:
                        updated.append(e)

        for name, typ, vts in vars_list:
            self._recent.append((vts, name, typ))

        cutoff = now - MAX_CAUSAL_DELAY_S
        self._recent = [(t, n, tp) for t, n, tp in self._recent if t >= cutoff]
        if len(self._recent) > 100:
            self._recent = self._recent[-50:]

        return updated if updated else None

    def _update_edge(self, cause, effect, delay, now):
        """创建或更新因果边"""
        key = (cause, effect)
        if key in self.edges:
            e = self.edges[key]
            n = e.observations
            e.weight = EWMA_ALPHA * 1.0 + (1.0 - EWMA_ALPHA) * e.weight
            e.avg_delay_s = (e.avg_delay_s * n + delay) / (n + 1)
            e.confidence = min(e.confidence + CONFIDENCE_PER_OBS, MAX_CONFIDENCE)
            e.observations += 1
            e.last_seen = now
            self.total_edges_updated += 1
        else:
            if len(self.edges) >= self.max_edges:
                ok = min(self.edges.keys(), key=lambda k: self.edges[k].last_seen)
                del self.edges[ok]
            e = CausalEdge(cause, effect, INITIAL_CAUSAL_WEIGHT, CONFIDENCE_INIT,
                           1, now, now, delay, "positive")
            self.edges[key] = e
            self.total_edges_created += 1
        return e

    def _apply_decay(self, now):
        """衰减旧因果边"""
        to_del = []
        for key, e in self.edges.items():
            el = now - e.last_seen
            if el > self.decay_s * 3:
                to_del.append(key)
            elif el > self.decay_s:
                d = math.exp(-el / self.decay_s)
                e.weight *= d
                e.confidence *= d
        for key in to_del:
            del self.edges[key]

    def get_causal_chain(self, start, max_depth=5):
        """BFS 因果链追踪"""
        chain = []
        visited = set()
        q = [(start, 0)]
        while q and len(chain) < max_depth * 2:
            cur, d = q.pop(0)
            if cur in visited or d > max_depth:
                continue
            visited.add(cur)
            for (c, e), edge in self.edges.items():
                if c == cur:
                    chain.append({
                        "cause": c, "effect": e,
                        "weight": edge.weight,
                        "confidence": edge.confidence,
                        "depth": d,
                    })
                    if e not in visited:
                        q.append((e, d + 1))
        return chain

    def get_strongest_causes(self, effect_var, top_k=5):
        """查询指定结果的最强原因"""
        cand = [e for (c, ec), e in self.edges.items()
                if ec == effect_var and e.weight > self.threshold]
        cand.sort(key=lambda e: e.weight, reverse=True)
        return cand[:top_k]

    def get_strongest_effects(self, cause_var, top_k=5):
        """查询指定原因的最强结果"""
        cand = [e for (c, ec), e in self.edges.items()
                if c == cause_var and e.weight > self.threshold]
        cand.sort(key=lambda e: e.weight, reverse=True)
        return cand[:top_k]

    def get_edges(self, min_weight=0.0):
        if min_weight <= 0:
            return list(self.edges.values())
        return [e for e in self.edges.values() if e.weight >= min_weight]

    def get_variables(self):
        return {n: {"type": v.variable_type, "count": v.occurrence_count}
                for n, v in self.variables.items()}

    def get_stats(self):
        above = len([e for e in self.edges.values() if e.weight >= self.threshold])
        return {
            "total_events_processed": self.total_events_processed,
            "total_edges_created": self.total_edges_created,
            "total_edges_updated": self.total_edges_updated,
            "active_edges": len(self.edges),
            "active_variables": len(self.variables),
            "edges_above_threshold": above,
        }


def _mk_ev(sc="", at="", vm=0.0, vt="", td=0.0):
    """构造测试 J51 事件"""
    ev = {
        "event_id": "t",
        "timestamp": time.time() + td,
        "alignment_status": "aligned",
    }
    if sc:
        ev["sound_event"] = {"classification": sc}
    if vm > 0:
        ev["visual_change"] = {"change_magnitude": vm}
    if at:
        ev["action_record"] = {"action_type": at}
    if vt:
        ev["vocal_feedback"] = {"vocal_type": vt}
    return ev


def _test():
    """实时因果更新器自测"""
    print("\n[TEST] realtime_causal.py")
    causal = RealtimeCausal(threshold=0.0)

    # T1: 数据结构
    print("  T1: CausalEdge")
    e = CausalEdge("s:a", "a:c", 0.5)
    assert e.cause == "s:a"
    d = e.to_dict()
    assert d["cause"] == "s:a"
    print("  [PASS] CausalEdge")

    # T2: 变量提取
    print("  T2: 变量提取")
    ev = _mk_ev("alarm", "click", 0.5)
    v = causal._extract_vars(ev)
    assert len(v) >= 2
    print(f"  [PASS] 变量: {[x[0] for x in v]}")

    # T3: 因果边创建
    print("  T3: 因果边")
    c3 = RealtimeCausal(threshold=0.0)
    c3.observe(_mk_ev("alarm", td=-0.5))
    edges = c3.observe(_mk_ev(at="click"))
    assert edges and len(edges) >= 1
    print(f"  [PASS] {edges[0].cause} -> {edges[0].effect}")

    # T4: 权重增量
    print("  T4: 权重增量")
    c4 = RealtimeCausal(threshold=0.0)
    for i in range(5):
        c4.observe(_mk_ev("rain", td=-0.3))
        c4.observe(_mk_ev(at="scroll"))
    for e in c4.get_edges():
        if "rain" in e.cause and "scroll" in e.effect:
            assert e.observations >= 3
            assert e.weight > INITIAL_CAUSAL_WEIGHT
            print(f"  [PASS] rain->scroll: w={e.weight:.3f} obs={e.observations} c={e.confidence:.3f}")
            break

    # T5: 时间方向
    print("  T5: 时间方向")
    c5 = RealtimeCausal(threshold=0.0)
    c5.observe(_mk_ev(at="click"))
    rev = c5.observe(_mk_ev("door", td=0.5))
    if rev:
        for e in rev:
            assert "action" in e.cause
    print("  [PASS] 时间方向")

    # T6: 因果链
    print("  T6: 因果链")
    c6 = RealtimeCausal(threshold=0.0)
    c6.observe(_mk_ev("alarm", td=-0.3))
    c6.observe(_mk_ev(at="click", td=-0.1))
    c6.observe(_mk_ev(vm=0.6))
    chain = c6.get_causal_chain("sound:alarm")
    assert isinstance(chain, list)
    print(f"  [PASS] 因果链: {len(chain)} 步")

    # T7: 最强因果
    print("  T7: 最强因果")
    c7 = RealtimeCausal(threshold=0.0)
    for i in range(3):
        c7.observe(_mk_ev("alarm", td=-0.3))
        c7.observe(_mk_ev(at="click"))
    causes = c7.get_strongest_causes("action:click")
    assert len(causes) >= 1
    print(f"  [PASS] {causes[0].cause} -> {causes[0].effect} w={causes[0].weight:.3f}")

    # T8: 衰减
    print("  T8: 衰减")
    c8 = RealtimeCausal(threshold=0.0, decay_s=0.001)
    c8.observe(_mk_ev("x", td=-0.5))
    c8.observe(_mk_ev(at="y"))
    assert len(c8.edges) >= 1
    c8._apply_decay(time.time() + 10.0)
    assert len(c8.edges) == 0
    print("  [PASS] 衰减")

    # T9: 统计
    print("  T9: 统计")
    s = causal.get_stats()
    assert "total_events_processed" in s
    print("  [PASS] 统计")

    # T10: 变量
    print("  T10: 变量")
    vd = causal.get_variables()
    assert isinstance(vd, dict)
    print(f"  [PASS] 变量数: {len(vd)}")

    print("\n  [PASS] realtime_causal 自测通过 (10 checks)")


if __name__ == "__main__":
    _test()
