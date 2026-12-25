# -*- coding: utf-8 -*-
"""llama-cli 测试封装：限时运行 + 文件输出捕获"""
import subprocess, os, sys, time

exe = r"D:\ai\xiaomeng_brain\llama-b10211\llama-cli.exe"
model = r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf"
outfile = r"D:\ai\xiaomeng_brain\fusion_test_out.txt"

env = dict(os.environ)
if len(sys.argv) > 1 and sys.argv[1] == "fusion":
    env["GGML_CPU_DISABLE_FUSION"] = "1"

cmd = [exe, "-m", model, "-p", "Hello world,", "-n", "32", "-t", "4", "--no-warmup"]
t0 = time.time()
with open(outfile, "w", encoding="utf-8") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    try:
        rc = p.wait(timeout=90)
        print(f"EXIT_CODE: {rc}  elapsed: {time.time()-t0:.1f}s")
    except subprocess.TimeoutExpired:
        p.kill()
        print(f"TIMEOUT after {time.time()-t0:.1f}s (进程存活，未崩溃)")

with open(outfile, encoding="utf-8") as f:
    content = f.read()
print("--- 输出末尾 ---")
print("\n".join(content.splitlines()[-15:]))
