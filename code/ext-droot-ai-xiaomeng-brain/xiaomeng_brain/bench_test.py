# -*- coding: utf-8 -*-
"""CPU vs GPU 基准测试：1.5B Q4_K_M（llama-bench）"""
import subprocess, time, sys

BUILD_GPU = r'D:\ai\xiaomeng_brain\llama-b10211'
BUILD_CPU = r'D:\ai\xiaomeng_brain\llama-b10285-cpu'
MODEL_15 = r'D:\ai\xiaomeng_brain\models\qwen2.5-1.5b-q4_k_m.gguf'

def run_bench(build, model, ngpu, label):
    bench = build + r'\llama-bench.exe'
    cmd = [bench, '-m', model, '-ngl', str(ngpu), '-t', '8', '-p', '128', '-n', '128']
    print(f'\n===== {label}: ngl={ngpu} =====', flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(f'exit={r.returncode} ({time.time()-t0:.0f}s)', flush=True)
        print((r.stdout or '')[-2500:], flush=True)
        if r.stderr: print('ERR:', (r.stderr or '')[-800:], flush=True)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        print(f'TIMEOUT ({time.time()-t0:.0f}s)', flush=True)
        return False
    except Exception as e:
        print(f'EXC: {e}', flush=True)
        return False

if __name__ == '__main__':
    # 参数: all | gpu | cpu
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    results = {}
    if mode in ('all', 'cpu'):
        results['cpu_ngl0'] = run_bench(BUILD_CPU, MODEL_15, 0, 'CPU-only (b10285)')
    if mode in ('all', 'gpu'):
        results['gpu_ngl99'] = run_bench(BUILD_GPU, MODEL_15, 99, 'GPU Vulkan (b10211)')
    print('\n===== SUMMARY =====')
    for k, v in results.items():
        print(f'{k}: {"PASS" if v else "FAIL/CRASH"}')
