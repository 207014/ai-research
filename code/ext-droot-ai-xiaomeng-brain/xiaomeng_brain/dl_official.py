# -*- coding: utf-8 -*-
"""下载官方 MSVC CPU 构建并测试"""
import urllib.request, os, zipfile, subprocess, time

URL = 'https://github.com/ggml-org/llama.cpp/releases/download/b10286/llama-b10286-bin-win-cpu-x64.zip'
DEST = r'D:\ai\xiaomeng_brain\official-b10286-cpu.zip'
OUT = r'D:\ai\xiaomeng_brain\official-b10286-cpu'

# 用代理下载（GitHub 需代理）
def download(url, dest):
    # 尝试带代理
    proxy = urllib.request.ProxyHandler({'http': 'http://127.0.0.1:7890', 'https': 'http://127.0.0.1:7890'})
    opener = urllib.request.build_opener(proxy)
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    print('下载中...', flush=True)
    with opener.open(req, timeout=120) as resp, open(dest, 'wb') as f:
        total = int(resp.headers.get('Content-Length', 0))
        have = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            have += len(chunk)
            if have % (10 << 20) == 0:
                print(f'  {have/1e6:.0f}MB / {total/1e6:.0f}MB', flush=True)
    print(f'完成: {os.path.getsize(dest)/1e6:.1f}MB', flush=True)

if not os.path.exists(DEST):
    download(URL, DEST)
else:
    print('zip 已存在')

if os.path.exists(OUT):
    import shutil; shutil.rmtree(OUT)
os.makedirs(OUT)
with zipfile.ZipFile(DEST) as z:
    z.extractall(OUT)
print('解压完成')
for f in sorted(os.listdir(OUT)):
    print(' ', f)
