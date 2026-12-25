# -*- coding: utf-8 -*-
"""S9 单测（无模型可跑）：L3/L2/抽取/检索/注入/重置 + C1/C2 门禁。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))

import l3_store
import l2_schema
import extractor
import retrieve
import inject
import reset

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


tmp = tempfile.TemporaryDirectory()
L3 = os.path.join(tmp.name, "l3.db")
L2 = os.path.join(tmp.name, "l2.db")

# FTS5 可用性（环境前提，不过则全停）
try:
    import sqlite3
    cx = sqlite3.connect(":memory:")
    cx.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    cx.execute("INSERT INTO t VALUES ('hello world')")
    check("FTS5 可用", cx.execute("SELECT count(*) FROM t WHERE t MATCH 'hello'").fetchone()[0] == 1)
    cx.close()
except Exception as e:
    check("FTS5 可用", False, e)

# 1. L3 写入与 C2 往返
fid = l3_store.add_fact(L3, "path", "C:\proj\app\main.py", task_id="t1")
f = l3_store.get_fact(L3, fid)
check("C2 原文往返", f is not None and f["text"] == "C:\proj\app\main.py", f)
try:
    l3_store.add_fact(L3, "number", "   ")
    check("空事实拒收", False)
except ValueError:
    check("空事实拒收", True)
try:
    l3_store.add_fact(L3, "number", "123", verdict="MAYBE")
    check("非法 verdict 拒收", False)
except ValueError:
    check("非法 verdict 拒收", True)

# 2. C1 针检索（20 根针，含中文/路径/数字，要求 ≥95%）
needles = [
    ("fact", "deploy key alpha-7XmQ2 for prod"),
    ("fact", "部署密钥丁卯beta09上线"),
    ("path", "/var/log/app-2026-09-30.log"),
    ("path", "D:\\data\\warehouse\\snapshot.parquet"),
    ("number", "timeout 30000 ms retries 5"),
    ("api", "GET /v1/models returns id list"),
    ("error", "ConnectionError: 拒绝连接 after 3 retries"),
    ("fact", "gateway port 18080 host 127.0.0.1"),
    ("fact", "回滚点 commit 9b7f71b"),
    ("number", "batch 2048 ubatch 512 threads 4"),
    ("api", "POST /v1/chat/completions stream=true"),
    ("error", "FileNotFoundError: [WinError 2] 系统找不到指定的文件"),
    ("fact", "ngl 41 显存 12.7 GB 可用 13.4 GB"),
    ("path", "C:\\bendiAI\\src\\engine\\server.py"),
    ("fact", "KV f16 64KiB per token"),
    ("number", "temperature 1.25 top_k 100"),
    ("api", "sqlite3.connect(db_path) timeout default"),
    ("error", "ToolCallError: old_string was not found"),
    ("fact", "commit 55520d4 关闭 S2 外部路线"),
    ("path", "/tmp/llama-load2.log.err"),
]
queries = [
    "alpha-7XmQ2", "丁卯beta09", "app-2026-09-30.log", "snapshot.parquet",
    "30000", "/v1/models", "拒绝连接", "18080",
    "9b7f71b", "ubatch 512", "stream=true", "WinError 2",
    "12.7 GB", "server.py", "64KiB", "top_k 100",
    "sqlite3.connect", "old_string was not found", "55520d4", "llama-load2",
]
for kind, text in needles:
    l3_store.add_fact(L3, kind, text, task_id="needles")
found = 0
for q in queries:
    hits = l3_store.recall(L3, [q], top_k=5)
    if hits:
        found += 1
ratio = found / len(queries)
check("C1 针检索≥95%", ratio >= 0.95, "%.2f (%d/%d)" % (ratio, found, len(queries)))

# 3. RRF 融合 + verdict 排序（同针 VERIFIED 压过 FAILED）
l3_store.add_fact(L3, "fact", "shared needle zzz9", verdict="FAILED", task_id="neg")
l3_store.add_fact(L3, "fact", "shared needle zzz9 confirmed", verdict="VERIFIED", task_id="pos")
hits = retrieve.retrieve(L3, "shared needle zzz9", top_k=5)
check("召回可跑", len(hits) > 0, len(hits))
if hits:
    check("VERIFIED 排前", hits[0]["verdict"] == "VERIFIED", hits[0])
check("改写加查询有效", len(retrieve.retrieve(L3, "zzz9", rewrites=["shared needle"], top_k=5)) > 0)
r1 = retrieve.retrieve(L3, "alpha-7XmQ2", top_k=3)
r2 = retrieve.retrieve(L3, "alpha-7XmQ2", top_k=3)
check("检索确定性", [h["id"] for h in r1] == [h["id"] for h in r2])

# 4. L2 图式 + Beta
sid = l2_schema.add_schema(L2, "修 PowerShell 引号 bug", "先读原文再改，不猜转义层级", task_kind="fix")
for _ in range(7):
    l2_schema.record_outcome(L2, sid, True)
for _ in range(3):
    l2_schema.record_outcome(L2, sid, False)
s = l2_schema.get_schema(L2, sid)
check("Beta 置信 8/12", abs(s["confidence"] - 8 / 12) < 1e-9, s["confidence"])
check("门控默认 0.5 通过", l2_schema.gate(s) is True)
check("门控高线拦截", l2_schema.gate(s, threshold=0.9) is False)
check("门控裸数", l2_schema.gate(0.1) is False and l2_schema.gate(0.9) is True)
try:
    l2_schema.record_outcome(L2, 999999, True)
    check("未知图式抛错", False)
except KeyError:
    check("未知图式抛错", True)
try:
    l2_schema.add_schema(L2, "  ", "x")
    check("空标题拒收", False)
except ValueError:
    check("空标题拒收", True)

# 5. 抽取器
txt = "报错 ConnectionError 超时 30000ms，路径 C:\\x\\y.log，调 GET /v1/models 看 id 列表，见 ticket 8848，详见 https://example.com/t/8848"
facts = extractor.extract_rules(txt)
kinds = {f["kind"] for f in facts}
check("规则抽全五类", {"number", "path", "api", "error", "url"}.issubset(kinds), sorted(kinds))
check("空输入不崩", extractor.extract_rules("") == [])


class FakeBrain:
    def generate(self, prompt):
        assert "KIND" in prompt or "事实" in prompt
        return "path: /a/b/c.log\n这行没格式\nnumber: 42"


fb = extractor.extract_with_brain("whatever", FakeBrain())
check("Brain 协议解析", [f["kind"] for f in fb] == ["path", "brain", "number"],
      [f["kind"] for f in fb])
rec = {"record_id": "r1", "task_id": "t9", "verdict": "FAILED",
       "raw_output": "see ticket 12, path /tmp/a.log"}
fr = extractor.extract_from_record(rec)
check("记录抽取带追溯", len(fr) > 0 and fr[0]["verdict"] == "FAILED"
      and fr[0]["source_record_id"] == "r1", fr[:1])

# 6. 注入水位
hits = retrieve.retrieve(L3, "server.py", top_k=20)
asm = inject.assemble(hits, window_tokens=128000)
check("注入预算内", asm["used_tokens"] <= asm["budget_tokens"], (asm["used_tokens"], asm["budget_tokens"]))
check("预算=80%水位-8K", asm["budget_tokens"] == int(128000 * 0.8) - 8000, asm["budget_tokens"])
check("结构化含 id", all(("[L3#" in asm["text"]) for _ in [0]) if asm["included"] else True)
check("included+dropped=总数", asm["included"] + asm["dropped"] == len(hits), (asm["included"], asm["dropped"], len(hits)))
small = inject.assemble(hits, window_tokens=100)
check("小窗全丢弃", small["included"] == 0 and small["dropped"] == len(hits))

# 7. 重置协议
r = reset.reset(fired=False)
check("未触发不干活", r["done"] is False and r["l1_target_tokens"] == 8000)
r = reset.reset(l3_db=L3, l2_db=L2,
                conclusions=[{"kind": "fact", "text": "结论甲", "verdict": "VERIFIED", "task_id": "t9"}],
                schemas=[{"title": "图式乙", "body": "做法摘要", "task_kind": "fix"}],
                fired=True, reason="test")
check("触发写库", r["done"] is True and r["archived_facts"] == 1 and r["upserted_schemas"] == 1, r)
check("结论可捞回", len(l3_store.recall(L3, ["结论甲"], top_k=3)) > 0)
check("干跑计数", reset.reset(conclusions=[{"kind": "x", "text": "y"}], schemas=[{"title": "t", "body": "b"}])["archived_facts"] == 1)

tmp.cleanup()
print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
