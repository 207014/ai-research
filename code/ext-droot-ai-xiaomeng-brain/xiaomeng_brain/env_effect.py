import subprocess, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'

# 用 -v 并立即退出（加载模型前）——用 --version 不行，需要 system_info 行
# 用不存在的模型触发加载，但 system_info 在加载前打印
cases = [
    ('default', {}),
    ('FORCE_AVX2', {'GGML_CPU_FORCE_AVX2': '1'}),
    ('FORCE_AVX', {'GGML_CPU_FORCE_AVX': '1'}),
    ('DISABLE_VNNI', {'GGML_CPU_DISABLE_VNNI': '1'}),
    ('DISABLE_AVX', {'GGML_CPU_DISABLE_AVX': '1'}),
    ('DISABLE_AVX2', {'GGML_CPU_DISABLE_AVX2': '1'}),
]
for label, extra in cases:
    env = dict(os.environ); env.update(extra)
    try:
        r = subprocess.run([CLI, '-m', 'nonexistent.gguf', '-v'],
                           capture_output=True, text=True, timeout=30, env=env)
        out = r.stdout or ''
        for line in out.split('\n'):
            if 'system_info' in line or 'CPU :' in line:
                print(f'{label}: {line.strip()[:200]}')
                break
        else:
            print(f'{label}: no system_info line')
    except Exception as e:
        print(f'{label}: EXC {e}')
