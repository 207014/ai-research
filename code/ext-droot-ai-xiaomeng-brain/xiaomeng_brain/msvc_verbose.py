# -*- coding: utf-8 -*-
import subprocess, time
EXE = r"D:\ai\xiaomeng_brain\official-b10286-cpu\llama-cli.exe"
MODEL = r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf"
LOG = r"D:\ai\xiaomeng_brain\msvc_verbose.log"
t0 = time.time()
with open(LOG, "w", encoding="utf-8", errors="replace") as f:
    try:
        p = subprocess.run([EXE, "-m", MODEL, "-p", "Hello world,", "-n", "16", "-t", "4", "--verbose"],
                           stdout=f, stderr=subprocess.STDOUT, timeout=120)
        print(f"exit={p.returncode} (0x{p.returncode & 0xFFFFFFFF:08X}) elapsed={time.time()-t0:.1f}s")
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
import os
print(f"log size: {os.path.getsize(LOG)}")
