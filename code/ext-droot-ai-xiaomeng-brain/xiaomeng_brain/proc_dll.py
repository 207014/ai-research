# -*- coding: utf-8 -*-
"""启动 llama-cli 并抓取它加载的 DLL 列表（ctypes 读 PEB）"""
import subprocess, time, ctypes, struct

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

p = subprocess.Popen([CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.35)
pid = p.pid
print(f'PID={pid}')

# 用 wmic 替代（不涉及 powershell）
try:
    r = subprocess.run(['wmic', 'process', 'where', f'ProcessId={pid}', 'get', 'ExecutablePath', '/format:list'],
                       capture_output=True, text=True, timeout=15)
    print('WMIC:', (r.stdout or '').strip()[:200])
except Exception as e:
    print('wmic err:', e)

try:
    p.terminate()
except Exception:
    pass
