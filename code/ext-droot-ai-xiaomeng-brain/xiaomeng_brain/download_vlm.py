# -*- coding: utf-8 -*-
"""Qwen2.5-VL 视觉模型下载脚本（ModelScope 直连 + 断点续传）
Repo: unsloth/Qwen2.5-VL-7B-Instruct-GGUF
Files:
  - Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf  (~5GB)
  - mmproj-F16.gguf                     (~2.7GB)
"""
import os
import sys
import urllib.request

BASE = "https://modelscope.cn/api/v1/models/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/repo"
DEST_DIR = r"D:\ai\xiaomeng_brain\models"
TASKS = [
    ("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", 5_400_000_000),
    ("mmproj-F16.gguf", 2_900_000_000),
]
CHUNK = 1 << 20  # 1MB


def download(name, expect):
    dest = os.path.join(DEST_DIR, name)
    url = f"{BASE}?Revision=master&FilePath={name}"
    opener = urllib.request.build_opener()  # 直连，不走代理
    if os.path.exists(dest):
        have = os.path.getsize(dest)
        print(f"[{name}] 已有 {have/1e6:.1f}MB，尝试断点续传", flush=True)
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
    else:
        have = 0
        req = urllib.request.Request(url)
    try:
        resp = opener.open(req, timeout=60)
    except Exception as e:
        print(f"[{name}] 请求失败: {e}", flush=True)
        return False
    total = int(resp.headers.get("Content-Length", 0))
    if resp.status == 200:  # 服务器忽略 Range，从头写
        print(f"[{name}] 服务器返回 200，从头下载（total={total/1e6:.0f}MB）", flush=True)
        mode = "wb"
        have = 0
    else:
        mode = "ab"
        total += have
    print(f"[{name}] 开始下载，总大小约 {total/1e6:.0f}MB，从 {have/1e6:.0f}MB 续传", flush=True)
    with open(dest, mode) as f:
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
            have += len(chunk)
            if have % (50 * CHUNK) == 0:
                print(f"[{name}] {have/1e6:.0f}MB / {total/1e6:.0f}MB", flush=True)
    print(f"[{name}] 下载完成 {have/1e6:.0f}MB", flush=True)
    return True


def main():
    for name, expect in TASKS:
        ok = download(name, expect)
        if not ok:
            print(f"[{name}] 失败，退出", flush=True)
            sys.exit(1)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
