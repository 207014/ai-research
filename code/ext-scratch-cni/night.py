import json, os, subprocess, sys, time, urllib.request
R = "C:/bendiAI"
MM = "C:/scratch/cni-x-proto"
LOG = os.path.join(MM, "night-log.jsonl")
TASKS = [
  ("night-causal", "Write a Python module with one function link_cause(parent, new_id) returning a new event dict. parent is a dict with event_id and correlation_id; the new record gets event_id equal to new_id, causation_id equal to parent event_id, correlation_id equal to parent correlation_id. Do not modify parent. Raise KeyError, ValueError or TypeError when parent lacks correlation_id.", "test_causal.py"),
  ("night-ranges", "Write a Python module with one function check_scores(rec) returning True or False and never raising. rec is a dict with importance and confidence; both must be real numbers in [0.0, 1.0] inclusive. Return False for bool, strings, NaN, missing keys, or out-of-range values.", "test_ranges.py"),
  ("night-seqgap", "Write a Python module with one function find_gaps(events) returning a sorted list of missing positive integer seq values. events is a list of dicts each with seq. Ignore input order. Empty list returns empty list.", "test_seqgap.py"),
  ("night-leases", "Write a Python module with one function run_leases(stored, active, ops) returning a list of bool, one per op. ops is a list of (instance_id, epoch) pairs processed in order with running lease state. Epochs must be int (reject bool, float, str with ValueError). Accept and take over (updating stored and active) when incoming epoch is greater; reject when smaller; when equal accept only if the instance matches the active holder.", "test_leases.py"),
]

def log(obj):
    open(LOG, "a", encoding="utf-8").write(json.dumps(obj, ensure_ascii=False) + chr(10))

def wait_server(port, timeout_s=240):
    import urllib.request as U
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            U.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=5).read()
            return True
        except Exception:
            time.sleep(5)
    return False

def main():
    log({"event": "night-start"})
    exe = R + "/build/llama/bin/Release/llama-server.exe"
    srv = subprocess.Popen([exe, "-m", "D:/models/small/Qwen3-4B-Q6_K.gguf", "-ngl", "99", "-t", "4", "-c", "16384", "--host", "127.0.0.1", "--port", "18081", "--parallel", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log({"event": "server-pid", "pid": srv.pid})
    try:
        if not wait_server(18081):
            log({"event": "server-failed"}); return 2
        for tid, tx, gate in TASKS:
            out = os.path.join(MM, tid + ".json")
            cmd = [sys.executable, "-u", "tools/do_task.py", tx, "--verify-cmd", "python " + os.path.join(MM, "tests", gate) + " {code_file}", "--memory", os.path.join(MM, "memory", "prod-l3.db"), "--l2", os.path.join(MM, "memory", "prod-l2.db"), "--auto-induce", "--out", out]
            try:
                subprocess.run(cmd, cwd=R, timeout=1500, capture_output=True)
            except subprocess.TimeoutExpired:
                log({"task": tid, "verdict": "TIMEOUT"})
                continue
            try:
                r = json.load(open(out, encoding="utf-8"))
                log({"task": tid, "verdict": r.get("verdict"), "rounds": r.get("rounds"), "hints": r.get("hint_used"), "persisted": r.get("persisted")})
            except Exception as e:
                log({"task": tid, "verdict": "NO-OUTPUT", "err": str(e)[:100]})
    finally:
        try: srv.terminate(); srv.wait(timeout=30)
        except Exception:
            try: srv.kill()
            except Exception: pass
        log({"event": "server-stopped"})
    log({"event": "night-done"})
    return 0

if __name__ == "__main__":
    sys.exit(main())
