# -*- coding: utf-8 -*-
"""
基准测试：0.5B / 1.5B CPU 推理性能（MSVC 构建 llama-cpp-python 0.3.34）
- prompt eval 速度（输入 token/s）
- eval 速度（输出 token/s）
"""
import time, os, sys

LOG = r"D:\ai\xiaomeng_brain\bench_final.log"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(LOG, "w", encoding="utf-8").close()
log("=== 基准测试 (MSVC llama-cpp-python 0.3.34) ===")
log(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

import llama_cpp
log(f"llama_cpp {llama_cpp.__version__}")

MODELS = [
    ("0.5B Q4_K_M", r"D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf"),
    ("1.5B Q4_K_M", r"D:\ai\xiaomeng_brain\models\qwen2.5-1.5b-q4_k_m.gguf"),
]

PROMPT = "用中文写一段关于人工智能未来发展的短文，200字左右。"

for name, path in MODELS:
    log(f"\n--- {name} ---")
    if not os.path.exists(path):
        log(f"模型不存在，跳过: {path}")
        continue
    t0 = time.time()
    llm = llama_cpp.Llama(
        model_path=path,
        n_ctx=1024,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
        chat_format="qwen",
    )
    log(f"加载: {time.time()-t0:.1f}s")

    # prompt eval 计时（eval 模式）
    t1 = time.time()
    eval_out = llm(PROMPT, max_tokens=1, echo=True, temperature=0)
    t2 = time.time()
    try:
        n_in = eval_out["usage"]["prompt_tokens"]
    except Exception:
        n_in = len(eval_out["choices"][0]["tokens"]) if eval_out.get("choices") else 0
    prompt_tps = n_in / (t2 - t1) if (t2 - t1) > 0 else 0
    log(f"prompt eval: {t2-t1:.2f}s / {n_in} tok = {prompt_tps:.1f} tok/s")

    # 生成计时
    t3 = time.time()
    gen_out = llm(PROMPT, max_tokens=64, temperature=0.7)
    t4 = time.time()
    try:
        n_out = gen_out["usage"]["completion_tokens"]
    except Exception:
        n_out = len(gen_out["choices"][0]["tokens"]) if gen_out.get("choices") else 0
    gen_tps = n_out / (t4 - t3) if (t4 - t3) > 0 else 0
    text = gen_out["choices"][0]["text"][:50] if gen_out.get("choices") else "(no output)"
    log(f"生成: {t4-t3:.2f}s / {n_out} tok = {gen_tps:.1f} tok/s")
    log(f"样例: {text!r}")

log("\n=== 完成 ===")
