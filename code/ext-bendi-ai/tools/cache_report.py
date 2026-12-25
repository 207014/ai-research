# -*- coding: utf-8 -*-
"""缓存命中体检：读 Harness 会话记录里的 tokenUsage，按会话/按步统计前缀缓存命中率。

用法：python tools/cache_report.py [--top 15] [--sessions <dir>]
"""
import argparse
import glob
import io
import json
import os
import time


def load(path):
    try:
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def hit(buckets):
    r = buckets.get("cacheReadTokens") or 0
    w = buckets.get("cacheWriteTokens") or 0
    u = buckets.get("uncachedInputTokens") or 0
    allin = r + w + u
    return (r / allin * 100.0) if allin else 0.0, r, w, u


def report(sess_dir, top=15):
    rows = []
    for p in glob.glob(os.path.join(sess_dir, "*.json")):
        j = load(p)
        if not j:
            continue
        rec = j.get("record") or {}
        rws = rec.get("rows") or {}
        tu = (rws.get("tokenUsage") or {}).get("val") or {}
        totals = tu.get("totals") or {}
        if not totals:
            continue
        stats = (rws.get("sessionStats") or {}).get("val") or {}
        sel = (rws.get("modelSelection") or {}).get("val") or {}
        last = sel.get("lastUsed") or {}
        pct, r, w, u = hit(totals)
        rows.append({
            "file": os.path.basename(p)[:20],
            "turns": stats.get("turns") or 0,
            "model": "%s/%s" % (last.get("provider") or "?", last.get("model") or "?"),
            "hit": pct, "read": r, "write": w, "uncached": u,
            "mtime": os.path.getmtime(p),
        })
    rows.sort(key=lambda x: x["mtime"], reverse=True)
    print("%-21s %6s %-34s %8s %12s %12s %12s" % ("session", "turns", "model", "命中%", "读", "写", "未缓存"))
    for x in rows[:top]:
        print("%-21s %6d %-34s %8.1f %12d %12d %12d" % (
            x["file"], x["turns"], x["model"][:34], x["hit"], x["read"], x["write"], x["uncached"]))
    # 首轮/短会话的命中率数学上必然低（读缓存从第 2 轮起），单独归类，避免误判
    short = [x for x in rows if x["turns"] < 5]
    real = [x for x in rows if x["turns"] >= 5]
    good = [x for x in real if x["hit"] >= 80]
    bad = [x for x in real if x["hit"] < 80]
    print("")
    print("会话总数 %d" % len(rows))
    print("  短会话(<5轮，命中率无意义)：%d 个" % len(short))
    print("  有效会话(>=5轮)：%d 个，其中 >=80%% 命中 %d 个，<80%% %d 个" % (len(real), len(good), len(bad)))
    if real:
        avg = sum(x["hit"] for x in real) / len(real)
        print("  有效会话平均命中率：%.1f%%" % avg)
    if bad:
        print("真低命中会话（需查：压缩/修剪/换模型/后端缓存差）：")
        for x in bad[:8]:
            print("  %s turns=%d %s 命中=%.1f%% 读=%d 写=%d" % (x["file"], x["turns"], x["model"][:26], x["hit"], x["read"], x["write"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=os.environ.get(
        "BENDIAI_SESS_DIR", "C:/Users/<user>/.dsh/storages/session_projcache/sessions"))
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    return report(a.sessions, a.top)


if __name__ == "__main__":
    raise SystemExit(main())
