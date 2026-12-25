import subprocess, time, os

# 决定性测试：FP16 非量化模型 + 纯 CPU 构建 b10285
# 若此前所有 Q4_K_M 崩溃都源于量化内核(MMQ alderlake/VNNI 路径)，
# 则 FP16 应该能跑通 warmup 并输出文本
cmd = [
    r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe',
    '-m', r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-instruct-fp16.gguf',
    '-p', 'Hello world,', '-n', '32', '-t', '4',
    '--no-display-prompt',
]
print('CMD:', ' '.join(cmd))
t0 = time.time()
try:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    dt = time.time() - t0
    print(f'=== EXIT CODE: {r.returncode} (after {dt:.1f}s) ===')
    out = (r.stdout or '')[-3000:]
    err = (r.stderr or '')[-1500:]
    print('--- STDOUT tail ---')
    print(out)
    print('--- STDERR tail ---')
    print(err)
    if 'warmup' in (r.stdout or '').lower() or 'warmup' in err.lower():
        print('WARMUP REACHED')
    if r.returncode != 0:
        print('RESULT: CRASHED' if r.returncode not in (0, 1) else 'RESULT: ERROR-EXIT')
    else:
        print('RESULT: SUCCESS')
except subprocess.TimeoutExpired:
    dt = time.time() - t0
    print(f'=== TIMEOUT after {dt:.1f}s (warmup 未崩溃但推理卡住？) ===')
except Exception as e:
    print('EXCEPTION:', e)
