# -*- coding: utf-8 -*-
"""C-6 眼睛测试：给 VLM 看图，记录它说什么（与 read_image 人工核对）。
用法: python tools/vlm_eye.py <port> <image.png> "<prompt>" [out.json]
"""
import base64
import json
import os
import sys
import urllib.request

port, img, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
out = sys.argv[4] if len(sys.argv) > 4 else None
with open(img, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()
body = json.dumps({
    "model": "local",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
    "temperature": 0.0,
    "max_tokens": 256,
}).encode()
req = urllib.request.Request("http://127.0.0.1:" + port + "/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        ans = json.loads(r.read().decode())["choices"][0]["message"]["content"] or ""
except Exception as e:
    ans = "__ERROR__ " + str(e)[:200]
print(ans)
if out:
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"image": img, "prompt": prompt, "answer": ans}, f,
                  ensure_ascii=False, indent=2)
    print("wrote " + out)
