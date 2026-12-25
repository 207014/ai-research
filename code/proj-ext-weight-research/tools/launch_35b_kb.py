import subprocess, os, urllib.request, time, json
SERVER = r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe"
path = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
cmd = [SERVER, "-m", path, "--alias", "qwen4-35b",
       "-ngl", "99", "--n-cpu-moe", "38", "-fa", "on",
       "-ctk", "q8_0", "-ctv", "q8_0", "-c", "16384", "-t", "4",
       "-ub", "1024", "--load-mode", "mmap", "--lazy-mode", "on",
       "-ot", "per_layer_token_embd=CPU", "--parallel", "1",
       "--host", "0.0.0.0", "--port", "8097"]
log = open(r"C:\aimodels\server_35b_kb.log", "w")
DETACHED = 0x00000008 | 0x00000200
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=DETACHED, close_fds=True)
print("35B KB-gen server PID", p.pid)
for _ in range(90):
    try:
        urllib.request.urlopen("http://localhost:8097/health", timeout=2); print("ready"); break
    except Exception:
        time.sleep(2)