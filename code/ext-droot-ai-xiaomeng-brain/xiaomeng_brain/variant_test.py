import subprocess, time, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

CASES = [
    ('FORCE_AVX2', {'GGML_CPU_FORCE_AVX2': '1'}),
    ('FORCE_AVX',  {'GGML_CPU_FORCE_AVX': '1'}),
    ('FORCE_SSE42',{'GGML_CPU_FORCE_SSE42': '1'}),
    ('NO_VARIANT', {'GGML_CPU_ENABLE_VARIANT': '0'}),
    ('DISABLE_VNNI', {'GGML_CPU_FORCE_AVX2': '1', 'GGML_CPU_DISABLE_VNNI': '1'}),
]
for label, extra in CASES:
    env = dict(os.environ); env.update(extra)
    t0 = time.time()
    try:
        r = subprocess.run([CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'],
                           capture_output=True, text=True, timeout=60, env=env)
        dt = time.time() - t0
        # 找 backend 加载行和输出
        lines = (r.stderr or '').split('\n')
        bl = [l for l in lines if 'load_backend' in l or 'ggml-cpu' in l]
        out = (r.stdout or '')[-150:].replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({dt:.1f}s) backends={bl} out[{out}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT ({time.time()-t0:.1f}s)')
