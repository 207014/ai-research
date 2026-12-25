import subprocess, time, os

CASES = [
    ('b10285 --version', [r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe', '--version']),
    ('b10285 --help',     [r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe', '--help']),
    ('b10211 --version',  [r'D:\ai\xiaomeng_brain\llama-b10211\llama-cli.exe', '--version']),
    ('b10285 bench --help', [r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-bench.exe', '--help']),
]
for label, cmd in CASES:
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        out = (r.stdout or '')[:200].replace('\n', ' | ')
        err = (r.stderr or '')[:200].replace('\n', ' | ')
        print(f'{label}: EXIT={r.returncode} ({time.time()-t0:.1f}s) OUT[{out}] ERR[{err}]')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT')
    except Exception as e:
        print(f'{label}: EXC {e}')
