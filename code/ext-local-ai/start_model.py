import subprocess, sys, time, os
import urllib.request

SERVER = r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe"
ROOT = r"C:\aimodels\Qwen4-35B-A3B-GGUF"
MODELS = {
    "qwen4-original": (os.path.join(ROOT, "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"), "原版字典(IQ4_NL)"),
    "qwen4-pq":       (os.path.join(ROOT, "UD-IQ4_XS-PQ-BF16", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"), "BF16压缩字典(PQ,省6.4G)"),
}
PORT = 8099

def stop_existing():
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                   capture_output=True, text=True)
    time.sleep(2)

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODELS:
        print("用法: python start_model.py <模型名>")
        print("可选:")
        for k, (_, desc) in MODELS.items():
            print(f"  {k:18s} {desc}")
        print("\nAgent 接口配置:")
        print(f"  base_url = http://localhost:{PORT}/v1")
        print(f"  api_key  = EMPTY")
        print(f"  model    = <上面模型名>")
        return
    name = sys.argv[1]
    path, desc = MODELS[name]
    if not os.path.exists(path):
        print(f"模型文件不存在: {path}"); return
    stop_existing()
    cmd = [SERVER, "-m", path, "--alias", name,
           "-ngl", "99", "--n-cpu-moe", "28", "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0", "-c", "278528", "-t", "4",
           "-ub", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--cache-reuse", "256",
           "--load-mode", "mmap", "--lazy-mode", "on",
           "-ot", "per_layer_token_embd=CPU", "--parallel", "1",
           "--host", "0.0.0.0", "--port", str(PORT)]
    log = open(rf"C:\aimodels\server_{name}.log", "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"启动 {name} ({desc}) ...")
    for _ in range(90):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            print(f"就绪! PID={p.pid}")
            print(f"\nAgent 接口:")
            print(f"  base_url = http://localhost:{PORT}/v1")
            print(f"  api_key  = EMPTY")
            print(f"  model    = {name}")
            print(f"  浏览器聊天 = http://localhost:{PORT}")
            p.wait()
            return
        except Exception:
            time.sleep(2)
    print("启动超时, 看日志 C:\\aimodels\\server_%s.log" % name)

if __name__ == "__main__":
    main()