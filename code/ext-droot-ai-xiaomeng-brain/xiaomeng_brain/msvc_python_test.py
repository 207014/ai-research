# -*- coding: utf-8 -*-
"""
MSVC 判别测试：llama-cpp-python 0.3.34（MSVC 构建）
- 若正常 → 锁定 Clang 20.1.8 构建链问题
- 若崩溃 → 环境级问题实锤（MSVC 也崩）
"""
import sys, time, os, traceback

print("Python:", sys.version)
try:
    import llama_cpp
    print("llama_cpp version:", llama_cpp.__version__)
    # version attr removed
except Exception as e:
    print("IMPORT FAIL:", e)
    traceback.print_exc()
    sys.exit(2)

MODEL = r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf"
LOG = r"D:\ai\xiaomeng_brain\msvc_python_test.log"

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# 清空旧日志
open(LOG, "w", encoding="utf-8").close()

log("=== MSVC 判别测试开始 ===")
log("模型: " + MODEL)
log("模型大小: " + str(os.path.getsize(MODEL)))

t0 = time.time()
try:
    # 1. 加载模型（CPU 推理，n_gpu_layers=0 保证走 CPU 路径）
    log("加载模型中...")
    llm = llama_cpp.Llama(
        model_path=MODEL,
        n_ctx=512,
        n_threads=4,
        n_gpu_layers=0,
        verbose=True,
    )
    log(f"加载成功: {time.time()-t0:.1f}s")

    # 2. 推理测试（warmup + 实际生成）
    log("开始推理...")
    t1 = time.time()
    out = llm("Hello world,", max_tokens=16, echo=False)
    t2 = time.time()
    log(f"推理完成: {t2-t1:.1f}s")
    text = out["choices"][0]["text"] if out.get("choices") else "(no choices)"
    log("输出: " + repr(text[:100]))
    log("=== MSVC 判别: 通过（正常推理）===")
    sys.exit(0)
except Exception as e:
    log("EXCEPTION: " + repr(e))
    log("=== MSVC 判别: 异常（见上方 traceback）===")
    traceback.print_exc()
    sys.exit(1)
