# -*- coding: utf-8 -*-
import subprocess, time

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'
TINY  = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-test-f16.gguf'  # 5.9MB

CASES = [
    ('no-mmap',    [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4', '--no-mmap']),
    ('tiny-f16',   [CLI, '-m', TINY,  '-p', 'Hi', '-n', '8', '-t', '4']),
    ('no-warmup',  [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4', '--no-warmup']),
    ('no-mmap+nowarmup', [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4', '--no-mmap', '--no-warmup']),
]
for label, cmd in CASES:
    t0 = time.time()
    try:
        with open(f'mmap_{label}.log', 'w', encoding='utf-8', errors='replace') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=60)
        dt = time.time() - t0
        import os
        sz = os.path.getsize(f'mmap_{label}.log')
        lines = open(f'mmap_{label}.log', encoding='utf-8', errors='replace').readlines()
        tail = ''.join(lines[-6:]).replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({dt:.1f}s) log={sz}B tail[{tail}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT ({time.time()-t0:.1f}s)')
    except Exception as e:
        print(f'{label}: EXC {e}')
