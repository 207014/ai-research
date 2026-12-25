import subprocess, time, os

cmd = [
    r'D:\ai\xiaomeng_brain\variant-exp\llama-cli.exe',
    '-m', r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf',
    '-p', 'Hi', '-n', '8', '-t', '4', '-v',
]
t0 = time.time()
with open('variant_run2.log', 'w', encoding='utf-8', errors='replace') as f:
    r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=60)
dt = time.time() - t0
print(f'EXIT={r.returncode} ({dt:.1f}s) size={os.path.getsize("variant_run2.log")}')
print('--- load_backend / variant lines ---')
for l in open('variant_run2.log', encoding='utf-8', errors='replace'):
    if 'load_backend' in l or 'ggml-cpu' in l or 'variant' in l.lower():
        print(l.rstrip())
print('--- tail 8 ---')
lines = open('variant_run2.log', encoding='utf-8', errors='replace').readlines()
print(''.join(lines[-8:]))
