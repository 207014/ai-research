# -*- coding: utf-8 -*-
import subprocess, time

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

# 13600K: 6 P-core (逻辑 CPU 0-11, 含超线程) + 8 E-core (逻辑 12-19)
# llama.cpp --cpu-range 限制线程运行范围
CASES = [
    ('P-core only (0-11)', ['--cpu-range', '0-11']),
    ('P-core phys (0-5)',   ['--cpu-range', '0-5']),
    ('E-core only (12-19)', ['--cpu-range', '12-19']),
    ('single P-core (0)',   ['--cpu-range', '0']),
]
for label, extra in CASES:
    cmd = [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '8'] + extra
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        dt = time.time() - t0
        out = (r.stdout or '')[-200:].replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({dt:.1f}s) out[{out}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT ({time.time()-t0:.1f}s)')
    except Exception as e:
        print(f'{label}: EXC {e}')
