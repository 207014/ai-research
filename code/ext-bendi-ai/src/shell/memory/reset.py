# -*- coding: utf-8 -*-
"""任务分代重置协议（D3 §5）：步骤定义。
BOCPD 触发判据由 S11 接入，此处只收 fire: bool（真/假），不判。
重置 = 关键结论进 L3 + 图式进 L2 + L1 回 8K（L1 清理由 context 执行，此处只返回指令）。
"""
from l3_store import add_fact
from l2_schema import add_schema

RESET_TARGET_TOKENS = 8000  # §13 重置回 8K


def reset(l3_db=None, l2_db=None, conclusions=None, schemas=None, fired=True, reason=""):
    if not fired:
        return {"done": False, "reason": reason or "未触发",
                "archived_facts": 0, "upserted_schemas": 0,
                "l1_target_tokens": RESET_TARGET_TOKENS}
    archived = 0
    for c in conclusions or []:
        if l3_db is None:
            archived += 1
        else:
            add_fact(l3_db, c.get("kind", "fact"), c.get("text", ""),
                     verdict=c.get("verdict", "VERIFIED"), task_id=c.get("task_id"))
            archived += 1
    upserted = 0
    for s in schemas or []:
        if l2_db is None:
            upserted += 1
        else:
            add_schema(l2_db, s.get("title", ""), s.get("body", ""), s.get("task_kind"))
            upserted += 1
    return {"done": True, "reason": reason or "BOCPD 变点（S11 接入后由其判定）",
            "archived_facts": archived, "upserted_schemas": upserted,
            "l1_target_tokens": RESET_TARGET_TOKENS}
