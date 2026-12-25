# -*- coding: utf-8 -*-
"""
MSVC 构建扩展验证：1.5B 模型 + VLM 视觉
"""
import sys, time, os, traceback

LOG = r"D:\ai\xiaomeng_brain\msvc_extended_test.log"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(LOG, "w", encoding="utf-8").close()
log("=== MSVC 扩展验证 ===")

import llama_cpp
log(f"llama_cpp {llama_cpp.__version__} (MSVC build)")

# ===== 测试 1: 1.5B Q4_K_M =====
MODEL_15B = r"D:\ai\xiaomeng_brain\models\qwen2.5-1.5b-q4_k_m.gguf"
log(f"\n--- 测试1: 1.5B Q4_K_M ---")
t0 = time.time()
try:
    llm = llama_cpp.Llama(model_path=MODEL_15B, n_ctx=512, n_threads=8, n_gpu_layers=0, verbose=False)
    log(f"1.5B 加载成功: {time.time()-t0:.1f}s")
    t1 = time.time()
    out = llm("写一句关于人工智能的中文短句：", max_tokens=32, echo=False)
    t2 = time.time()
    text = out["choices"][0]["text"] if out.get("choices") else "(no choices)"
    log(f"1.5B 推理: {t2-t1:.1f}s 输出: {text[:120]!r}")
    log("1.5B: ✅ 通过")
except Exception as e:
    log(f"1.5B: ❌ 失败 {e!r}")
    traceback.print_exc()
    log("1.5B: ❌ FAIL")
    del llm  # 释放

# ===== 测试 2: VLM 视觉（Qwen2.5-VL-7B + mmproj）=====
MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"
log(f"\n--- 测试2: VLM 视觉 Qwen2.5-VL-7B ---")
# 先生成测试图片
log("生成测试图片...")
try:
    from PIL import Image
    img = Image.new("RGB", (224, 224), (200, 60, 60))
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.text((50, 100), "HELLO", fill=(255, 255, 255))
    img.save(r"D:\ai\xiaomeng_brain\test_img.png")
    log("图片已生成: test_img.png")
    HAS_PIL = True
except ImportError:
    log("PIL 不可用，跳过图片生成")
    HAS_PIL = False

t0 = time.time()
try:
    vl = llama_cpp.Llama(
        model_path=MODEL_VL,
        mmproj=MMPROJ,
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
    )
    log(f"VLM 加载成功: {time.time()-t0:.1f}s")
    if HAS_PIL:
        t1 = time.time()
        out = vl.create_chat_completion(
            messages=[{"role": "user", "content": "描述这张图片里有什么？"}],
            image_data=[r"D:\ai\xiaomeng_brain\test_img.png"],
            max_tokens=32,
        )
        t2 = time.time()
        text = out["choices"][0]["message"]["content"] if out.get("choices") else "(no choices)"
        log(f"VLM 推理: {t2-t1:.1f}s 输出: {text[:150]!r}")
        log("VLM: ✅ 通过")
    else:
        log("VLM: 跳过（无 PIL）")
except Exception as e:
    log(f"VLM: ❌ 失败 {e!r}")
    traceback.print_exc()
    log("VLM: ❌ FAIL")

log("\n=== 扩展验证完成 ===")
