# -*- coding: utf-8 -*-
"""精排打分（D3 §4 / D6 §4）：vendor workspace _competition_scores 的脱耦移植。
公式（等权相加）：score = activation + confidence + recency_norm，
recency_norm = (t-earliest)/span（span==0 时为 1.0）。
输入为朴素 dict（id/activation/confidence/timestamp），不依赖 workspace 类型。
"""
import math


def _check(items):
    seen = {}
    for it in items or []:
        if not isinstance(it, dict):
            raise ValueError("item 必须是 dict")
        iid = it.get("id")
        if not isinstance(iid, str) or not iid:
            raise ValueError("id 必须是非空字符串")
        for k in ("activation", "confidence"):
            v = it.get(k, 0.0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(k + " 必须是有限数")
            if k == "activation" and float(v) < 0.0:
                raise ValueError("activation 不能为负")
        t = it.get("timestamp", 0)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
            raise ValueError("timestamp 必须是有限数")
        seen[iid] = it
    return seen


def rank_items(items):
    """返回 {id: {score, recency}}。空输入返回 {}。同 id 取后者（与 vendor 字典语义一致）。"""
    table = _check(items)
    if not table:
        return {}
    ts = {i: float(table[i].get("timestamp", 0)) for i in table}
    lo = min(ts.values())
    hi = max(ts.values())
    span = hi - lo
    out = {}
    for i, t in ts.items():
        recency = 1.0 if span == 0 else (t - lo) / span
        act = float(table[i].get("activation", 0.0))
        conf = float(table[i].get("confidence", 0.0))
        out[i] = {"score": act + conf + recency, "recency": recency}
    return out
