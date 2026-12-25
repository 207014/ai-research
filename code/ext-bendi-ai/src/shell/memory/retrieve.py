# -*- coding: utf-8 -*-
"""检索管线（D3 §4）：改写 → 召回 → 精排（三件套，一个名字）。
改写由外部提供（Brain/人工），无则单查询。
排序口径：相关性主键 → utility 并列 → workspace 裁决（D3§11/§13）。
FAILED 默认排除注入（include_failed=False；账本保留负样本，审计调用方显式传 True）。
utility 唯一定义见本文件 utility()；workspace 打分唯一实现在 rank.py。
"""
from l3_store import recall, RRF_K
from rank import rank_items

VERDICT_CONFIDENCE = {"VERIFIED": 1.0, "FAILED": 0.2}  # S9-v1（D3 未编号；负样本降权但保留）


def utility(shown, adopted):
    """使用效用唯一定义（Laplace 平滑）：新事实 0.5，常用趋高，从未被采用趋低。"""
    s = max(int(shown or 0), 0)
    a = max(int(adopted or 0), 0)
    return (a + 1.0) / (s + 2.0)


def retrieve(db_path, task_text, rewrites=None, top_k=10, include_failed=False, stats=None):
    # task_text 接受字符串或字符串列表（列表即多条查询变体，改写阶段直接传入）
    if isinstance(task_text, str):
        queries = [task_text] + list(rewrites or [])
    else:
        queries = [q for q in (task_text or []) if isinstance(q, str) and q.strip()]
        queries += [q for q in (rewrites or []) if isinstance(q, str) and q.strip()]
    cand = recall(db_path, queries, top_k=max(top_k * 3, top_k))
    if not cand:
        return []
    items = [{"id": str(c.get("id")), "activation": 0.0,
              "confidence": VERDICT_CONFIDENCE.get(c.get("verdict", "VERIFIED"), 0.0),
              "timestamp": c.get("created_at") or 0} for c in cand]
    scores = rank_items(items)
    scored = []
    for i, c in enumerate(cand):
        s = scores[str(c.get("id"))]
        u = utility(c.get("shown", 0), c.get("adopted", 0))
        scored.append((c.get("score", 0.0), u, s["score"], c.get("id", i), c, s["recency"]))
    # 排序口径（2026-10-02 定）：相关性为主键，workspace 分只做并列裁决。
    # 反例（已修）：曾以 workspace 分为主键，等 confidence+recency 压过相关性，
    # 正确碎片被顶出 top3（gap 集 IDF 召回 6/6 → 出口 0/6）。
    scored.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3] if isinstance(t[3], (int, float, str)) else 0))
    out = []
    dropped_failed = 0
    for rel, u, ws, _i, c, recency in scored:
        if len(out) >= top_k:
            break
        if c.get("verdict") == "FAILED" and not include_failed:
            dropped_failed += 1
            continue
        conf = VERDICT_CONFIDENCE.get(c.get("verdict", "VERIFIED"), 0.0)
        out.append({"id": c.get("id"), "kind": c.get("kind"), "text": c.get("text"), "fts_hit": bool(c.get("fts_hit")), "utility": u,
                    "verdict": c.get("verdict"), "task_id": c.get("task_id"),
                    "rrf": rel, "rank": ws, "recency": recency, "confidence": conf})
    if stats is not None:
        stats["failed_excluded"] = dropped_failed
        stats["returned"] = len(out)
    return out
