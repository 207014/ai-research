import subprocess, time, os
# 同构建 Q4_K_M 对比
cmd = [
    r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe',
    '-m', r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf',
    '-p', 'Hello world,', '-n', '16', '-t', '4',
]
t0 = time.time()
with open('q4_cmp.log', 'w', encoding='utf-8', errors='replace') as logf:
    r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, timeout=120)
dt = time.time() - t0
print(f'EXIT={r.returncode} ({dt:.1f}s)')
print(f'log size: {os.path.getsize("q4_cmp.log")}')
