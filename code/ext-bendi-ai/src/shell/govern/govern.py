# -*- coding: utf-8 -*-
"""治理（D3§3 落地，唯一实现）：候选→晋升→回滚→审计。
机制在 l2_schema（存），策略在此（判）；模型不参与裁决，全确定性。
"""
from l2_schema import add_schema, get_schema, record_outcome, set_status, top_schemas
from l3_store import token_jaccard

PROMOTE_CONF = 0.7  # 晋升线：Beta 置信度
PROMOTE_MIN_SUCCESS = 3  # 晋升线：至少成功次数（防 1/1 早熟晋升）
MERGE_JACCARD = 0.8  # 合并线：同类图式正文相似度


def merge_or_add(db_path, title, body, task_kind=None):
    """新图式入口唯一通道：与同类现有行（候选＋正式）正文相似度≥线→返回现有 id（合并，不建新行）；否则新建 candidate。"""
    cands = top_schemas(db_path, task_kind=task_kind, limit=200, status=None)
    best = None
    for c in cands:
        s = token_jaccard(body, c.get("body") or "")
        if best is None or s > best[0]:
            best = (s, c)
    if best is not None and best[0] >= MERGE_JACCARD:
        return best[1]["id"], False
    return add_schema(db_path, title, body, task_kind), True


def promote(db_path, schema_id, ok):
    """记一次 outcome；达线且为 candidate→active。返回 (confidence, status, promoted)。"""
    conf = record_outcome(db_path, schema_id, ok)
    s = get_schema(db_path, schema_id)
    if s is None:
        raise KeyError("无此图式: " + str(schema_id))
    promoted = False
    if s["status"] == "candidate" and conf >= PROMOTE_CONF:
        succ = s["success"]
        if succ >= PROMOTE_MIN_SUCCESS:
            set_status(db_path, schema_id, "active")
            promoted = True
    s2 = get_schema(db_path, schema_id)
    return s2["confidence"], s2["status"], promoted


def feedback(db_path, schema_id, ok):
    """结果反馈（死锁关环唯一入口）：trials+=1，再走现有 promote()（逻辑复用）。
    ok 照实记（成功记 True，失败记 fail），否则置信度学不会降。返回 promote() 的三元组。"""
    from l2_schema import bump_trials
    bump_trials(db_path, schema_id)
    return promote(db_path, schema_id, ok)


def rollback(db_path, schema_id, reason=""):
    """显式回滚：status=rolled-back＋原因；行永存（previous-best 可查）；永不自动触发。"""
    if get_schema(db_path, schema_id) is None:
        raise KeyError("无此图式: " + str(schema_id))
    set_status(db_path, schema_id, "rolled-back", reason)
    return get_schema(db_path, schema_id)


def audit(db_path, task_kind=None):
    """全量审计（不过滤状态）：[(id, status, confidence, success, fail, title)]，置信度升序（最可疑在前）。"""
    rows = top_schemas(db_path, task_kind=task_kind, limit=100000, status=None)
    out = [(r["id"], r["status"], r["confidence"], r["success"], r["fail"], r["title"]) for r in rows]
    out.sort(key=lambda t: (t[2], t[0]))
    return out



MIN_EPISODES = 3  # 归纳门槛初值（ episodes 不足不开口，宁缺毋滥；待生产复核）
INDUCE_CAP = 20  # 单次喂给 Brain 的经历上限（防 prompt 爆炸）


INDUCE_PROMPT = "以下是若干条已验证的解决经验（每条独立）。请提炼出一条通用的抽象做法（不要抄原文），只输出两行：" + chr(10) + "Title: 一句话标题" + chr(10) + "Body: 抽象做法正文" + chr(10) + chr(10) + "{episodes}"


def parse_proposal(text):
    """提案解析（严格）：Title:/Body: 两段齐全非空，否则 None（拒收）。"""
    title, body, mode = "", [], None
    for line in (text or "").split(chr(10)):
        s = line.strip()
        if s.startswith("Title:"):
            mode = "t"
            title += s[len("Title:"):].strip()
        elif s.startswith("Body:"):
            mode = "b"
            body.append(s[len("Body:"):].strip())
        elif mode == "b" and s:
            body.append(s)
    b = " ".join(x for x in body if x).strip()
    if not title or not b:
        return None
    return {"title": title, "body": b}


def induce(l3_db, l2_db, brain, task_kind=None, min_episodes=MIN_EPISODES, cap=INDUCE_CAP):
    """显式归纳：VERIFIED lesson 最新 cap 条→Brain 提案→merge 去重→candidate。不自动晋升；不足门槛/提案畸形→None。"""
    from l3_store import list_texts
    eps = list_texts(l3_db, kind="lesson", verdict="VERIFIED", limit=cap)
    if len(eps) < min_episodes:
        return None
    numbered = chr(10).join("[%d] %s" % (i + 1, e[:500]) for i, e in enumerate(eps))
    req = brain.generate(INDUCE_PROMPT.replace("{episodes}", numbered))
    raw = getattr(req, "text", req)
    if isinstance(raw, dict):
        raw = raw.get("text", "")
    prop = parse_proposal(raw if isinstance(raw, str) else str(raw))
    if prop is None:
        return None
    sid, created = merge_or_add(l2_db, prop["title"], prop["body"], task_kind)
    return {"schema_id": sid, "created": created, "title": prop["title"]}
