# -*- coding: utf-8 -*-
"""S12 单测（无模型可跑）：manifest/客户端/降级/流式/diff。
llama-server 用本地 stub HTTP（真回环请求，非 mock）；失败路径用假 Brain。
本文件零反斜杠风格：单引号包双引号，换行用 chr(10)。
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NL = chr(10)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))

import brain as B
import manifest as M
import brain_llamacpp as L
import fallback as F
from interact.stream import render_stream
from interact.diff import diff_lines

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


CITY_ARGS = '{"city": "北京"}'


class H(BaseHTTPRequestHandler):
    def _json(self, o, code=200):
        b = json.dumps(o).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/v1/models", "/health"):
            if "models" in self.path:
                self._json({"data": [{"id": "local"}]})
            else:
                self._json({"status": "ok"})
        else:
            self._json({}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n).decode() or "{}")
        msgs = body.get("messages", [])
        last = ""
        if isinstance(msgs, list) and msgs:
            last = msgs[-1].get("content", "") or ""
        if body.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                                                        "function": {"name": "get_weather",
                                                                     "arguments": CITY_ARGS}}]},
                            "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for c in chunks:
                self.wfile.write(("data: " + json.dumps(c) + NL + NL).encode())
            self.wfile.write(("data: [DONE]" + NL + NL).encode())
            return
        if "TOOLS" in last:
            self._json({"choices": [{"message": {"role": "assistant", "content": None,
                                                 "tool_calls": [{"id": "c1", "type": "function",
                                                                 "function": {"name": "get_weather",
                                                                              "arguments": CITY_ARGS}}]},
                                      "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        elif "THINK" in last:
            self._json({"choices": [{"message": {"role": "assistant", "content": "答案",
                                                 "reasoning_content": "思考过程"},
                                      "finish_reason": "stop"}]})
        else:
            self._json({"choices": [{"message": {"role": "assistant", "content": "你好"},
                                      "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    def log_message(self, *a):
        pass


import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = "http://127.0.0.1:%d/v1" % port


def mk(structured=True, **kw):
    d = {"name": "t", "endpoint": BASE, "structured_output": structured}
    d.update(kw)
    return M.CapabilityManifest(**d)


# 1. manifest
reg, cur = M.load_registry(os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "brains.yaml")))
check("读真实 brains.yaml", cur == "deepseek-teacher" and cur in reg, cur)
check("能力透传", reg[cur].extra.get("api_model") == "deepseek-v4.1-flash")
try:
    M.CapabilityManifest(name="", endpoint="http://x")
    check("缺名拒收", False)
except M.ManifestError:
    check("缺名拒收", True)
try:
    M.load_registry("/no/such/file.yaml")
    check("缺文件抛错", False)
except FileNotFoundError:
    check("缺文件抛错", True)

# 2. 普通生成 + 工具解析 + 思考
br = L.LlamaCppBrain(mk())
r = br.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
check("普通生成", r.text == "你好" and r.finish_reason == "stop", (r.text, r.finish_reason))
r = br.generate(B.PromptRequest([{"role": "user", "content": "TOOLS?"}]))
check("工具调用解析", r.tool_calls and r.tool_calls[0]["name"] == "get_weather"
      and r.finish_reason == "tool_calls", r.tool_calls)
r = br.generate(B.PromptRequest([{"role": "user", "content": "THINK?"}]))
check("思考字段", r.reasoning == "思考过程" and r.text == "答案")
check("存活探测", br.alive() is True)
dead = L.LlamaCppBrain(mk())
dead.manifest.endpoint = "http://127.0.0.1:1/v1"
check("死端点 alive=False", dead.alive() is False)
try:
    dead.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
    check("死端点抛 BrainUnavailable", False)
except B.BrainUnavailableError:
    check("死端点抛 BrainUnavailable", True)

# 3. V6-4：非结构化 Brain 只信文本
plain = L.LlamaCppBrain(mk(structured=False))
r = plain.generate(B.PromptRequest([{"role": "user", "content": "TOOLS?"}]))
check("非结构化丢弃 tool_calls", r.tool_calls is None and r.text == "", (r.text, r.tool_calls))

# 4. 流式
br2 = L.LlamaCppBrain(mk())
out = []
res = render_stream(br2.generate_stream(B.PromptRequest([{"role": "user", "content": "hi"}])), out.append)
check("流式拼出 Hello", "".join(out) == "Hello", "".join(out))
check("流式工具组装", res is not None and res.tool_calls and res.tool_calls[0]["arguments"] == CITY_ARGS,
      res.tool_calls if res else None)
check("sink 空安全", render_stream(None, lambda x: None) is None)
check("diff 相同为空", diff_lines("a" + NL + "b" + NL, "a" + NL + "b" + NL) == [])
d = diff_lines("a" + NL + "b" + NL, "a" + NL + "B" + NL)
check("diff 含改动", any(l.startswith(("+B", "-b")) for l in d), d[:6])

# 5. 降级
class Flaky(B.Brain):
    def __init__(self, fails, manifest=None):
        super().__init__(manifest or mk())
        self.left = fails

    def generate(self, request):
        if self.left > 0:
            self.left -= 1
            raise B.BrainUnavailableError("挂")
        return B.GenerationResult(text="好了")

    def alive(self):
        return True


sleeps = []
r = F.generate_with_fallback(B.PromptRequest([]), Flaky(2), {}, backoff=(0.01, 0.01, 0.01),
                             sleep=sleeps.append)
check("两次失败后成功", r.text == "好了" and sleeps == [0.01, 0.01], (r.text, sleeps))
check("默认退避 (1,2,4)", F.RETRY_BACKOFF == (1.0, 2.0, 4.0))
try:
    F.generate_with_fallback(B.PromptRequest([]), Flaky(9), {}, backoff=(0.001,) * 9)
    check("全挂抛错", False)
except B.BrainUnavailableError as e:
    check("全挂抛错带 trail", isinstance(e.trail, list) and len(e.trail) > 0)
good = Flaky(0, manifest=mk(name="good"))
down = Flaky(9, manifest=mk(name="down"))
down.manifest.fallback_to = "good"
r = F.generate_with_fallback(B.PromptRequest([]), down, {"good": good}, backoff=(0.001,) * 9)
check("切降级 Brain 成功", r.text == "好了")
a = Flaky(9, manifest=mk(name="a"))
b = Flaky(9, manifest=mk(name="b"))
a.manifest.fallback_to = "b"
b.manifest.fallback_to = "a"
try:
    F.generate_with_fallback(B.PromptRequest([]), a, {"a": a, "b": b}, backoff=(0.001,) * 9)
    check("环路被拦", False)
except B.BrainUnavailableError as e:
    check("环路被拦", any("环路" in str(x) for x in e.trail))
srv.shutdown()

# 采样透传（接线 bug 回归锁）：sampling_recommended.enable_thinking 必须进 chat_template_kwargs
br = L.LlamaCppBrain(mk(extra={"sampling_recommended": {"enable_thinking": False, "temperature": 0.0}}))
pl = br._payload(B.PromptRequest([{"role": "user", "content": "hi"}]), False)
check("关思考透传", pl.get("chat_template_kwargs", {}).get("enable_thinking") is False, pl.get("chat_template_kwargs"))
pl2 = br._payload(B.PromptRequest([{"role": "user", "content": "hi"}], params={"chat_template_kwargs": {"enable_thinking": True}}), False)
check("调用方覆盖优先", pl2.get("chat_template_kwargs", {}).get("enable_thinking") is True)
br2 = L.LlamaCppBrain(mk())
pl3 = br2._payload(B.PromptRequest([{"role": "user", "content": "hi"}]), False)
check("无声明不强加", "chat_template_kwargs" not in pl3, pl3.keys())

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
