import subprocess

cases = [
    ('cli --help',  [r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe', '--help']),
    ('server --help',[r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-server.exe', '--help']),
]
for label, cmd in cases:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        out = r.stdout or ''
        # 找 cli/server 独有参数
        for marker in ['--interactive', '--in-prefix', '--port', '--host', '--api-key', '--ctx-size']:
            if marker in out:
                print(f'{label}: contains [{marker}]')
        print(f'{label}: total_len={len(out)}')
    except Exception as e:
        print(f'{label}: {e}')
