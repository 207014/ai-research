import subprocess, time, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
BENCH = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-bench.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

CASES = [
    ('bench-05b', [BENCH, '-m', MODEL, '-ngl', '0', '-t', '4', '-p', '64', '-n', '64']),
    ('cli-OMP1',  [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'], {'OMP_NUM_THREADS': '1'}),
    ('cli-KMP0',  [CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'], {'KMP_BLOCKTIME': '0'}),
    ('cli-omp1-t1',[CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '1'], {'OMP_NUM_THREADS': '1'}),
]
for label, cmd, *env_extra in CASES:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra[0])
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=env)
        dt = time.time() - t0
        out = (r.stdout or '')
        err = (r.stderr or '')[-400:]
        tail = out[-300:].replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({dt:.1f}s) tail[{tail}] err[{err[-200:]}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT')
    except Exception as e:
        print(f'{label}: EXC {e}')
