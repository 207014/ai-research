import subprocess, os
SERVER = r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe"
path = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS-PQ-BF16\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
cmd = [SERVER, "-m", path, "--alias", "qwen4-pq",
       "-ngl", "99", "--n-cpu-moe", "28", "-fa", "on",
       "-ctk", "q8_0", "-ctv", "q8_0", "-c", "278528", "-t", "4",
       "-ub", "1024", "--load-mode", "mmap", "--lazy-mode", "on",
       "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--cache-reuse", "256",
       "-ot", "per_layer_token_embd=CPU", "--parallel", "1",
       "--host", "0.0.0.0", "--port", "8099"]
log = open(r"C:\aimodels\server_qwen4-pq.log", "w")
DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=DETACHED, close_fds=True)
print("server launched detached PID", p.pid)
# warmup: wait for ready then send dummy request to preload mmap pages (avoid 70s cold first token)
import urllib.request, time, json
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:8099/health", timeout=2); break
    except Exception:
        time.sleep(2)
try:
    body = json.dumps({"messages":[{"role":"user","content":"hi"}],"max_tokens":1}).encode()
    req = urllib.request.Request("http://localhost:8099/v1/chat/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    urllib.request.urlopen(req, timeout=180).read()
    print("warmup done (first real request will be fast)")
except Exception as e:
    print("warmup skipped:", e)