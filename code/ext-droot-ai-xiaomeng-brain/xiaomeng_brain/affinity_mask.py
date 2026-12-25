# -*- coding: utf-8 -*-
"""进程级亲和性测试：用 SetProcessAffinityMask 绑定全部线程到 P-core / E-core"""
import subprocess, time, ctypes, os

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

kernel32 = ctypes.windll.kernel32

def run_with_mask(label, mask):
    env = dict(os.environ)
    env['GGML_CPU_DISABLE_AVX'] = ''  # 占位，确保 env 传递正常
    p = subprocess.Popen([CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env=env, cwd=r'D:\ai\xiaomeng_brain')
    # 立即设置进程亲和性（崩溃在 ~0.7s，0.15s 时设置）
    time.sleep(0.15)
    ok = kernel32.SetProcessAffinityMask(ctypes.c_void_p(p._handle), mask)
    t0 = time.time()
    try:
        rc = p.wait(timeout=60)
        print(f'{label} (mask=0x{mask:X}, set_ok={bool(ok)}): EXIT={rc} ({time.time()-t0:.1f}s)')
    except subprocess.TimeoutExpired:
        print(f'{label}: TIMEOUT')
        p.kill()
    except Exception as e:
        print(f'{label}: EXC {e}')

# 13600K: 逻辑 CPU 0-11 = P-core (6c12t), 12-19 = E-core (8c)
run_with_mask('P-core-mask',   0x0000_0FFF)  # 0-11
run_with_mask('E-core-mask',   0x00FF_F000)  # 12-19
run_with_mask('ALL-core-mask', 0x000F_FFFF)  # 0-19 全开
