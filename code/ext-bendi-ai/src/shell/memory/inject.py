# -*- coding: utf-8 -*-
"""注入（D3 §4 + §13 水位线）：命中片段按预算组装进 L1。
结构化直装（27B 吃结构化，无需自然句改写）。
调 context 接口处留缝：context 模块未建，返回组装体 + 装配记录。
"""
WINDOW_DEFAULT = 128000   # §13 默认窗口
WORK_PCT = 0.80           # §13 水位线：工作集 80%
BURST_PCT = 0.15          # §13 突发 15%
OUT_PCT = 0.05            # §13 输出 5%
RESERVED_RECENT_TOKENS = 8000  # §13 必放最近 K 轮（K 初值 8K）


def estimate_tokens(text):
    return max(1, len(text or "") // 3)  # S9-v1 启发式；context 模块以后用真分词器替换


def assemble(hits, window_tokens=WINDOW_DEFAULT, reserved_recent_tokens=RESERVED_RECENT_TOKENS):
    budget = int(window_tokens * WORK_PCT) - reserved_recent_tokens
    if budget < 0:
        budget = 0
    parts = []
    used = 0
    dropped = 0
    hit_ids = []
    for h in hits or []:
        block = "[L3#%s kind=%s verdict=%s rrf=%.4f]\n%s\n" % (
            h.get("id"), h.get("kind"), h.get("verdict"), h.get("rrf", 0.0), h.get("text", ""))
        cost = estimate_tokens(block)
        if used + cost <= budget:
            parts.append(block)
            used += cost
            hit_ids.append(h.get("id"))
        else:
            dropped += 1
    return {"text": "\n".join(parts), "used_tokens": used, "budget_tokens": budget,
            "included": len(parts), "dropped": dropped, "hit_ids": hit_ids,
            "burst_tokens": int(window_tokens * BURST_PCT),
            "output_tokens": int(window_tokens * OUT_PCT)}
