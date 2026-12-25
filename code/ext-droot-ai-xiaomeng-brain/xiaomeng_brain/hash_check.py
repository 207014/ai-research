import hashlib, os
base = r'D:\ai\xiaomeng_brain\llama-b10285-cpu'
for f in ['llama-cli.exe', 'llama-server.exe', 'llama-cli-impl.dll', 'llama-server-impl.dll']:
    p = os.path.join(base, f)
    with open(p, 'rb') as fh:
        print(f, hashlib.md5(fh.read()).hexdigest(), os.path.getsize(p))
