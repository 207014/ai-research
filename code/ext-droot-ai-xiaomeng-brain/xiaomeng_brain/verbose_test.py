import subprocess, time, os

cmd = [
    r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe',
    '-m', r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf',
    '-p', 'Hi', '-n', '4', '-t', '4', '-v',  # verbose
]
t0 = time.time()
with open('verbose_test.log', 'w', encoding='utf-8', errors='replace') as f:
    # stderr 合并到同一文件，实时写入
    r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=60)
dt = time.time() - t0
print(f'EXIT={r.returncode} ({dt:.1f}s) size={os.path.getsize("verbose_test.log")}')
