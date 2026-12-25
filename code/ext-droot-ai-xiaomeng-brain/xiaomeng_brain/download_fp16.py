# -*- coding: utf-8 -*-
"""重新下载 Qwen2.5-0.5B-Instruct FP16（官方 1,266,425,696 字节）"""
import os, sys, urllib.request

BASE = "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/repo"
DEST_DIR = r"D:\ai\xiaomeng_brain\models"
NAME = "qwen2.5-0.5b-instruct-fp16.gguf"
EXPECT = 1_266_425_696
CHUNK = 1 << 20

dest = os.path.join(DEST_DIR, NAME)
url = f"{BASE}?Revision=master&FilePath={NAME}"
opener = urllib.request.build_opener()
req = urllib.request.Request(url)
print(f"[{NAME}] 重新下载，目标 {EXPECT/1e6:.0f}MB", flush=True)
try:
    resp = opener.open(req, timeout=60)
except Exception as e:
    print(f"请求失败: {e}", flush=True)
    sys.exit(1)
total = int(resp.headers.get("Content-Length", 0))
print(f"Content-Length={total}", flush=True)
have = 0
with open(dest, "wb") as f:
    while True:
        chunk = resp.read(CHUNK)
        if not chunk:
            break
        f.write(chunk)
        have += len(chunk)
        if have % (100 * CHUNK) == 0:
            print(f"{have/1e6:.0f}MB / {total/1e6:.0f}MB", flush=True)
ok = os.path.getsize(dest) == EXPECT
print(f"下载完成 {have/1e6:.0f}MB, 校验={'OK' if ok else f'FAIL size={os.path.getsize(dest)}'}", flush=True)
sys.exit(0 if ok else 1)
