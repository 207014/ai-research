# -*- coding: utf-8 -*-
"""T57 打擂驱动：逐题问模型，抽代码，调 t57_run 打分。用法：python tools/t57_model.py <port> <out.json>"""
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t57_run

port, out = sys.argv[1], sys.argv[2]
dataset = sys.argv[6] if len(sys.argv) > 6 else None
max_tok = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 512
no_think = len(sys.argv) > 4 and sys.argv[4] == "nothink"
inject_db = sys.argv[5] if len(sys.argv) > 5 else None
_retriever = None
if inject_db:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))
    import retrieve as _ret
    import inject as _inj
    def _ascii_ratio(s):
        s = s or ""
        return sum(1 for ch in s if ord(ch) < 128) / max(len(s), 1)
    def _retriever(prompt):
        hits = _ret.retrieve(inject_db, prompt, top_k=3)
        en = [h for h in hits if _ascii_ratio(h.get("text", "")) > 0.7]
        if not en:
            return ""
        return en[0]["text"]
base = "http://127.0.0.1:" + port
# 回环请求不经系统代理（后台运行时会被代理劫持并挂死）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
tasks = t57_run.load(dataset)
cands = {}
for t in tasks:
    prompt = t["prompt"]
    if _retriever:
        exp = _retriever(prompt)
        if exp:
            prompt = prompt + "\n\nHint: " + exp
            print("TASK %s 注入 %d 字" % (t["id"], len(exp)))
    req = {"model": "local", "messages": [{"role": "user", "content": prompt}],
           "temperature": 0.0, "max_tokens": max_tok}
    if no_think:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(req).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=300) as r:
            ans = json.loads(r.read().decode())["choices"][0]["message"]["content"] or ""
    except Exception as e:
        print("TASK %s ERROR %s" % (t["id"], str(e)[:100]))
        cands[t["id"]] = ""
        continue
    m = re.findall(r"```(?:\w+)?\n(.*?)\n```", ans, re.S)
    cands[t["id"]] = m[0] if m else ans
    print("TASK %s %d 字" % (t["id"], len(cands[t["id"]])))
with open(out + ".cands.json", "w", encoding="utf-8") as f:
    json.dump(cands, f, ensure_ascii=False, indent=1)
rep = t57_run.score(cands, out, dataset)
print("pass_rate=%.2f" % rep["pass_rate"])
for r in rep["rows"]:
    if r["pass"] is not True:
        print("MISS", r["id"], (r["msg"] or "")[:120])
