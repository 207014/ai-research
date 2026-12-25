import subprocess, time, os

cmd = [
    r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe',
    '-m', r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-instruct-fp16.gguf',
    '-p', 'Hello world,', '-n', '16', '-t', '4',
]
t0 = time.time()
with open('fp16_test2.log', 'w', encoding='utf-8', errors='replace') as logf:
    r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, timeout=120)
dt = time.time() - t0
print(f'EXIT={r.returncode} ({dt:.1f}s)')
size = os.path.getsize('fp16_test2.log')
print(f'log size: {size}')
