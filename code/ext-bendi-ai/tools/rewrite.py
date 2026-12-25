# -*- coding: utf-8 -*-
"""查询改写（T30/D3 §4）：把任务翻成 2-3 个检索查询变体。
用 4B Brain 生成，落盘缓存（同题同结果，可复现）。
用法: python tools/rewrite.py <port> <dataset> <cache.json>
"""
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

port, dataset, cache = sys.argv[1], sys.argv[2], sys.argv[3]
base = "http://127.0.0.1:" + port
tasks = json.load(open(dataset, encoding="utf-8"))["tasks"]

PROMPT = (
    "Turn this coding task into 2-3 short search queries for a memory library."
    " Each query should name the concrete API, convention, or pitfall the task"
    " needs, in English, no sentences." + chr(10) + chr(10) + "Task:" + chr(10)
    + "{task}" + chr(10) + "Queries:"
)

# 回环请求不经系统代理（后台运行时会被代理劫持并挂死）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
cache_obj = {}
if os.path.isfile(cache):
    cache_obj = json.load(open(cache, encoding="utf-8"))


def ask(prompt):
    body = json.dumps({"model": "local", "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.0, "max_tokens": 96,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=120) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"] or ""


out = {}
for t in tasks:
    tid = t["id"]
    if tid in cache_obj:
        out[tid] = cache_obj[tid]
        print("CACHED " + tid + " -> " + json.dumps(out[tid], ensure_ascii=False)[:90])
        continue
    raw = ask(PROMPT.format(task=t["prompt"]))
    qs = [ln.strip("-*0123456789. ").strip() for ln in raw.splitlines()]
    qs = [q for q in qs if 2 < len(q) < 80][:3]
    out[tid] = qs
    print("WROTE  " + tid + " -> " + json.dumps(qs, ensure_ascii=False)[:120])
with open(cache, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("缓存已写 " + cache)
