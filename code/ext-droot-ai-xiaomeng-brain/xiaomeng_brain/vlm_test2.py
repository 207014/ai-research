# -*- coding: utf-8 -*-
"""
VLM 视觉测试 v2：Qwen2.5-VL-7B（mmproj 通过 kwargs 透传）
"""
import sys, time, os, traceback

LOG = r"D:\ai\xiaomeng_brain\vlm_test2.log"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(LOG, "w", encoding="utf-8").close()
log("=== VLM 测试 v2 ===")

MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"
IMG = r"D:\ai\xiaomeng_brain\test_img.png"

import llama_cpp
log(f"llama_cpp {llama_cpp.__version__}")

# 方式1: kwargs 传 mmproj
t0 = time.time()
try:
    vl = llama_cpp.Llama(
        model_path=MODEL_VL,
        mmproj=MMPROJ,
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
        chat_format="qwen2-vl",
    )
    log(f"VLM 加载成功 (kwargs mmproj): {time.time()-t0:.1f}s")
    # 用 openai v1 接口传图片
    t1 = time.time()
    out = vl.create_chat_completion_openai_v1(
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "描述这张图片里有什么？"},
                {"type": "image_url", "image_url": {"url": IMG}},
            ],
        }],
        max_tokens=32,
    )
    t2 = time.time()
    try:
        text = out["choices"][0]["message"]["content"]
    except Exception:
        text = str(out)[:200]
    log(f"VLM 推理: {t2-t1:.1f}s 输出: {text!r}")
    log("VLM: ✅ 通过")
except Exception as e:
    log(f"方式1 kwargs 失败: {e!r}")
    traceback.print_exc()
    log("尝试方式2: create_completion 直接调用...")
    try:
        t1 = time.time()
        out = vl("描述这张图片", max_tokens=16, echo=False)
        t2 = time.time()
        text = out["choices"][0]["text"] if out.get("choices") else "(no choices)"
        log(f"方式2 输出: {text[:150]!r} ({t2-t1:.1f}s)")
    except Exception as e2:
        log(f"方式2 也失败: {e2!r}")

log("\n=== 完成 ===")
