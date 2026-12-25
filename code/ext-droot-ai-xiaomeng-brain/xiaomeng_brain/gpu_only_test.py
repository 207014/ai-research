# -*- coding: utf-8 -*-
import subprocess, time, os

VULKAN = r'D:\ai\xiaomeng_brain\llama-b10211'
CPU = r'D:\ai\xiaomeng_brain\llama-b10285-cpu'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

CASES = [
    # Vulkan 构建纯 GPU：全部层上 GPU
    ('vulkan-ngl99',   [os.path.join(VULKAN, 'llama-cli.exe'), '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4', '-ngl', '99']),
    # Vulkan 构建 -ngl 0（纯 CPU，验证同构建 CPU 路径）
    ('vulkan-ngl0',    [os.path.join(VULKAN, 'llama-cli.exe'), '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4', '-ngl', '0']),
    # CPU 构建 imatrix（计算密集工具，确认是否计算路径问题）
    ('cpu-imatrix',    [os.path.join(CPU, 'llama-imatrix.exe'), '-m', MODEL, '-f', 'nonexistent.txt', '-n', '4', '-t', '4']),
]
for label, cmd in CASES:
    t0 = time.time()
    try:
        with open(f'gpu_{label}.log', 'w', encoding='utf-8', errors='replace') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=120)
        dt = time.time() - t0
        sz = os.path.getsize(f'gpu_{label}.log')
        lines = open(f'gpu_{label}.log', encoding='utf-8', errors='replace').readlines()
        tail = ''.join(lines[-8:]).replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({dt:.1f}s) log={sz}B tail[{tail}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT ({time.time()-t0:.1f}s)')
    except Exception as e:
        print(f'{label}: EXC {e}')
