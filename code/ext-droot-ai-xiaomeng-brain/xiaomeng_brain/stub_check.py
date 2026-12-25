import subprocess

cases = [
    ('cli --help',  [r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe', '--help']),
    ('server --help',[r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-server.exe', '--help']),
]
for label, cmd in cases:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        out = r.stdout or ''
        first = [l for l in out.split('\n') if l.strip()][:4]
        print(f'=== {label} (exit={r.returncode}) ===')
        print('\n'.join(first))
        print('...')
    except Exception as e:
        print(f'{label}: {e}')
