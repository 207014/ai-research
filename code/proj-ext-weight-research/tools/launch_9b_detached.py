import subprocess, os, urllib.request, time, json
SERVER = r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe"
path = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf"
# 9B dense: fully on GPU (no CPU moe), fast. 32K ctx fits VRAM easily.
cmd = [SERVER, "-m", path, "--alias", "qwen3.5-9b",
       "-ngl", "99", "-fa", "on",
       "-ctk", "q8_0", "-ctv", "q8_0", "-c", "32768", "-t", "8",
       "-ub", "1024", "--cache-reuse", "256",
       "--load-mode", "mmap",
       "--host", "0.0.0.0", "--port", "8099"]
log = open(r"C:\aimodels\server_qwen35_9b.log", "w")
DETACHED = 0x00000008 | 0x00000200
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=DETACHED, close_fds=True)
print("9B server launched detached PID", p.pid)
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:8099/health", timeout=2); break
    except Exception:
        time.sleep(2)
try:
    body = json.dumps({"messages":[{"role":"user","content":"hi"}],"max_tokens":1}).encode()
    req = urllib.request.Request("http://localhost:8099/v1/chat/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    urllib.request.urlopen(req, timeout=120).read()
    print("9B warmup done")
except Exception as e:
    print("warmup skipped:", e)