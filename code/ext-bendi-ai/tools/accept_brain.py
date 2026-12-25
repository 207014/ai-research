# -*- coding: utf-8 -*-
"""Brain 服务验收（唯一实现；目标取自 config/brains.yaml 当前 Brain，端口不再写死）。
用法: python tools/accept_brain.py [all|models|chat|tools|thinking|sampler|code]
  models   - GET /v1/models
  chat     - 普通聊天（你好一句话介绍）
  tools    - 工具调用 get_weather（北京天气）
  thinking - A/B：默认思考 vs 关思考（快速排序一句话）
  sampler  - C：模型卡建议采样组
  code     - D：is_prime 代码快测（关思考）
"""
import json
import sys
import time
import urllib.request

def _default_base():
    """从 brains.yaml 读当前 Brain 的 endpoint，去掉末尾 /v1（O8：27B 18080 已作废）。"""
    import os
    import re
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "brains.yaml")
    try:
        txt = open(cfg, encoding="utf-8").read()
        m = re.search(r"endpoint:\s*(\S+)", txt)
        if m:
            return m.group(1).rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:18081/v1"


BASE = _default_base()
if BASE.endswith("/v1"):
    BASE = BASE[:-3]

def post(path, payload, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, time.time() - t0

def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())

def t_models():
    print("=== ① /v1/models ===")
    m = get("/v1/models")
    print("   模型:", [x.get("id") for x in m.get("data", [])])

def t_chat():
    print("=== ② 普通聊天 ===")
    body, dt = post("/v1/chat/completions", {
        "model": "local",
        "messages": [{"role": "user", "content": "你好，用一句话介绍你自己"}],
        "max_tokens": 48, "temperature": 0.6, "stream": False,
    })
    txt = body["choices"][0]["message"]["content"]
    print("   耗时 %.1fs | 输出 %d tokens" % (dt, body.get("usage", {}).get("completion_tokens", -1)))
    print("   回复:", txt.strip()[:160])

def t_tools():
    print("=== ③ 工具调用（function calling）===")
    body2, dt2 = post("/v1/chat/completions", {
        "model": "local",
        "messages": [{"role": "user", "content": "北京今天天气怎么样？"}],
        "max_tokens": 128, "temperature": 0.3, "stream": False,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询指定城市的实时天气",
                "parameters": {"type": "object",
                               "properties": {"city": {"type": "string", "description": "城市名"}},
                               "required": ["city"]},
            },
        }],
    })
    msg = body2["choices"][0]["message"]
    tc = msg.get("tool_calls")
    print("   耗时 %.1fs" % dt2)
    if tc:
        print("   工具调用成功:", json.dumps(tc, ensure_ascii=False)[:300])
    else:
        print("   没返回 tool_calls，内容:", (msg.get("content") or "")[:200])
    print("   finish_reason:", body2["choices"][0].get("finish_reason"))

def t_thinking():
    print("=== A) 默认（模型自己决定是否思考）max_tokens=192 ===")
    b, dt = post("/v1/chat/completions",
                 {"model": "local",
                  "messages": [{"role": "user", "content": "用一句话说明什么是快速排序"}],
                  "max_tokens": 192, "temperature": 0.6, "stream": False}, 400)
    m = b["choices"][0]["message"]
    print("   耗时 %.1fs | tokens=%s | finish=%s" % (dt, b.get("usage", {}).get("completion_tokens"), b["choices"][0].get("finish_reason")))
    print("   content 长度:", len(m.get("content") or ""))
    print("   reasoning 长度:", len(m.get("reasoning_content") or ""))
    print("   content:", (m.get("content") or "")[:200].replace(chr(10), " "))
    print("   reasoning 开头:", (m.get("reasoning_content") or "")[:120].replace(chr(10), " "))
    print()
    print("=== B) 关思考（enable_thinking=false）max_tokens=192 ===")
    b2, dt2 = post("/v1/chat/completions",
                   {"model": "local",
                    "messages": [{"role": "user", "content": "用一句话说明什么是快速排序"}],
                    "max_tokens": 192, "temperature": 0.6, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False}}, 400)
    m2 = b2["choices"][0]["message"]
    print("   耗时 %.1fs | tokens=%s | finish=%s" % (dt2, b2.get("usage", {}).get("completion_tokens"), b2["choices"][0].get("finish_reason")))
    print("   content 长度:", len(m2.get("content") or ""))
    print("   content:", (m2.get("content") or "")[:220].replace(chr(10), " "))

def t_sampler():
    prompt = "用一句话说明什么是快速排序"
    print("=== C) 模型卡建议采样 ===")
    b, dt = post("/v1/chat/completions",
                 {"model": "local", "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 128, "temperature": 1.25, "top_k": 100, "top_p": 0.95, "min_p": 0.05,
                  "repeat_penalty": 1.05, "stream": False,
                  "chat_template_kwargs": {"enable_thinking": False}})
    m = b["choices"][0]["message"]
    print("   耗时 %.1fs | tokens=%s" % (dt, b.get("usage", {}).get("completion_tokens")))
    print("   内容:", (m.get("content") or "").strip()[:200].replace(chr(10), " "))

def t_code():
    code_prompt = "写一个 Python 函数 is_prime(n)，判断 n 是否素数，只要代码，不要解释"
    print("=== D) 代码能力快测（关思考）===")
    b2, dt2 = post("/v1/chat/completions",
                   {"model": "local", "messages": [{"role": "user", "content": code_prompt}],
                    "max_tokens": 220, "temperature": 1.0, "top_k": 80, "top_p": 0.95, "min_p": 0.05,
                    "repeat_penalty": 1.05, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False}})
    print("   耗时 %.1fs | tokens=%s" % (dt2, b2.get("usage", {}).get("completion_tokens")))
    print((b2["choices"][0]["message"].get("content") or "").strip()[:500])

MODES = {"models": t_models, "chat": t_chat, "tools": t_tools,
         "thinking": t_thinking, "sampler": t_sampler, "code": t_code}

if __name__ == "__main__":
    want = sys.argv[1:] or ["all"]
    if want == ["all"]:
        want = ["models", "chat", "tools", "thinking", "sampler", "code"]
    for w in want:
        if w in MODES:
            MODES[w]()
            print()
        else:
            print("未知模式:", w, "可选:", sorted(MODES))
