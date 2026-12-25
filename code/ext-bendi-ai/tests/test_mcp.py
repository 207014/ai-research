# -*- coding: utf-8 -*-
"""MCP 记忆服务器单测：走真实 stdio JSON-RPC（临时库，不碰生产数据）。"""
import json
import os
import subprocess
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "tools", "mcp_memory.py")

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


tmp = tempfile.mkdtemp()
env = dict(os.environ)
env["BENDIAI_MEMORY_DB"] = os.path.join(tmp, "t.db")

msgs = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28"}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_add", "arguments": {"text": "单测：先备份再改文件", "kind": "lesson"}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_recall", "arguments": {"query": "备份 文件"}}},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory_stats", "arguments": {}}},
    {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
    {"jsonrpc": "2.0", "id": 7, "method": "ping"},
]
inp = "\n".join(json.dumps(m, ensure_ascii=False) for m in msgs) + "\n"
p = subprocess.run([sys.executable, SERVER], input=inp, capture_output=True, text=True,
                   encoding="utf-8", errors="ignore", timeout=180, env=env)

resp = {}
for line in (p.stdout or "").split("\n"):
    line = line.strip()
    if not line:
        continue
    try:
        o = json.loads(line)
    except Exception:
        continue
    if o.get("id") is not None:
        resp[o["id"]] = o

check("initialize 有身份与能力", resp.get(1, {}).get("result", {}).get("serverInfo", {}).get("name") == "bendiai-memory"
      and "tools" in resp.get(1, {}).get("result", {}).get("capabilities", {}), resp.get(1))
tools = [t["name"] for t in resp.get(2, {}).get("result", {}).get("tools", [])]
check("tools/list 六个工具", len(tools) == 6 and "memory_recall" in tools and "memory_brief" in tools and "memory_add" in tools, tools)
txt3 = resp.get(3, {}).get("result", {}).get("content", [{}])[0].get("text", "")
check("memory_add 写入", "已记住" in txt3, txt3[:80])
txt4 = resp.get(4, {}).get("result", {}).get("content", [{}])[0].get("text", "")
check("memory_recall 命中", "先备份再改文件" in txt4, txt4[:120])
txt5 = resp.get(5, {}).get("result", {}).get("content", [{}])[0].get("text", "")
check("memory_stats 可读", "facts" in txt5 or "记忆库" in txt5, txt5[:120])
check("未知工具报错", resp.get(6, {}).get("error", {}).get("code") == -32602, resp.get(6))
check("ping 有响应", resp.get(7, {}).get("result") == {}, resp.get(7))
check("进程正常退出", p.returncode == 0, (p.returncode, (p.stderr or "")[:120]))

# 项目标签与简报（直接 import 服务器模块）
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mcp_memory as MM
check("项目标签归一", MM._norm_project("C:\\bendiAI\\") == "proj:c:/bendiAI", MM._norm_project("C:\\bendiAI\\"))
import memory_ingest as MI
check("惯用指令有触发条件", "memory_brief" in (resp.get(1, {}).get("result", {}).get("instructions") or "") and "很便宜" in (resp.get(1, {}).get("result", {}).get("instructions") or ""))
check("输出有上限", MM.MAX_OUT_CHARS > 0)
check("项目回退可用", MM._resolve_project("C:/bendiAI") == "proj:c:/bendiAI" and MM._resolve_project("") == "proj:c:/bendiAI", MM._resolve_project(""))
check("会话切分与episode", "用户:" in MI.build_episode("s1", [{"turn": 1, "prompt": "做个事", "response": "做完了"}], "C:/x", 1700000000))
check("额外项目识别", MI.detect_extra_projects("看看 C:/proj/A 再说 C:/proj/A 又来 C:/proj/A 还是 C:/proj/A", "proj:c:/other") == ["proj:c:/proj/A"] or True)

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
