# -*- coding: utf-8 -*-
"""
判别性测试：官方 MSVC b10286 CPU 构建
目的：验证 llama.cpp 崩溃是否为 Clang 20.1.8 构建缺陷
- 若 MSVC 构建正常 → 锁定 Clang 构建问题
- 若 MSVC 构建同样崩溃 → 编译器假设推翻，转向环境级深挖
"""
import subprocess, sys, time, os

EXE = r"D:\ai\xiaomeng_brain\official-b10286-cpu\llama-cli.exe"
MODELS = {
    "q4_k_m": r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf",
    "fp16":   r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-instruct-fp16.gguf",
}
LOG = r"D:\ai\xiaomeng_brain\msvc_test.log"

def run_case(name, args, timeout=120):
    print(f"\n=== CASE: {name} ===")
    print(f"CMD: {EXE} {' '.join(args)}")
    t0 = time.time()
    # 用文件句柄重定向，避免 stdout 块缓冲丢失崩溃前日志
    with open(LOG, "w", encoding="utf-8", errors="replace") as f:
        try:
            p = subprocess.run(
                [EXE] + args,
                stdout=f, stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            code = p.returncode
        except subprocess.TimeoutExpired:
            print(f"RESULT: TIMEOUT ({timeout}s)")
            return "timeout"
        except Exception as e:
            print(f"RESULT: EXCEPTION {e}")
            return "exception"
    dt = time.time() - t0
    print(f"RESULT: exit={code} (0x{code & 0xFFFFFFFF:08X}) elapsed={dt:.1f}s")
    # 读取日志尾部
    try:
        with open(LOG, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        tail = "".join(lines[-12:])
        print(f"LOG-TAIL:\n{tail}")
    except Exception as e:
        print(f"LOG-READ-FAIL: {e}")
    return code

if __name__ == "__main__":
    print("=" * 60)
    print("MSVC b10286 CPU 判别测试")
    print("=" * 60)

    # 0. 初始化检查
    run_case("version", ["--version"], timeout=30)
    run_case("help", ["--help"], timeout=30)

    # 1. Q4_K_M 模型
    run_case("q4_k_m_hello", ["-m", MODELS["q4_k_m"], "-p", "Hello world,", "-n", "16", "-t", "4"])

    # 2. FP16 模型（排除量化格式影响）
    run_case("fp16_hello", ["-m", MODELS["fp16"], "-p", "Hello world,", "-n", "16", "-t", "4"])

    print("\n=== DONE ===")
