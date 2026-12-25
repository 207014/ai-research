# -*- coding: utf-8 -*-
import subprocess, time, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-stack8\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

t0 = time.time()
with open('stack8_test.log', 'w', encoding='utf-8', errors='replace') as f:
    r = subprocess.run([CLI, '-m', MODEL, '-p', 'Hello world,', '-n', '16', '-t', '4'],
                       stdout=f, stderr=subprocess.STDOUT, timeout=120)
dt = time.time() - t0
print(f'EXIT={r.returncode} ({dt:.1f}s) log={os.path.getsize("stack8_test.log")}B')
lines = open('stack8_test.log', encoding='utf-8', errors='replace').readlines()
print('--- tail ---')
print(''.join(lines[-12:]))
