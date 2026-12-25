import subprocess, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'

cases = [
    ('default', {}),
    ('FORCE_AVX2', {'GGML_CPU_FORCE_AVX2': '1'}),
    ('FORCE_AVX', {'GGML_CPU_FORCE_AVX': '1'}),
    ('DISABLE_VNNI', {'GGML_CPU_DISABLE_VNNI': '1'}),
    ('DISABLE_AVX2', {'GGML_CPU_DISABLE_AVX2': '1'}),
]
for label, extra in cases:
    env = dict(os.environ); env.update(extra)
    try:
        r = subprocess.run([CLI, '-m', 'nonexistent.gguf', '-v'],
                           capture_output=True, text=True, timeout=30, env=env)
        err = r.stderr or ''
        for line in err.split('\n'):
            if 'system_info' in line or 'CPU :' in line:
                print(f'{label}: {line.strip()[:220]}')
                break
        else:
            print(f'{label}: no system_info in stderr ({len(err)} bytes)')
    except Exception as e:
        print(f'{label}: EXC {e}')
