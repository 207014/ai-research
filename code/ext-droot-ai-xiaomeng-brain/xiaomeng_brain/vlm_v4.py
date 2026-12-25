# -*- coding: utf-8 -*-
"""
VLM 正式验证 v4：Qwen2.5-VL-7B + mmproj-F16
正确用法：Llava15ChatHandler(clip_model_path=mmproj) + chat_handler 参数
- 标准 OpenAI 接口 create_chat_completion_openai_v1（带图片）
- 量化：加载耗时 / 推理耗时 / tok/s / 内存
"""
import sys, time, os, traceback, psutil

LOG = r"D:\ai\xiaomeng_brain\vlm_v4.log"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(LOG, "w", encoding="utf-8").close()
log("=== VLM 正式验证 v4 (Llava15ChatHandler) ===")
log(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"
IMG = "file:///D:/ai/xiaomeng_brain/test_img.png"

proc = psutil.Process(os.getpid())
def mem_mb():
    return proc.memory_info().rss / 1024 / 1024

import llama_cpp
from llama_cpp.llama_chat_format import Llava15ChatHandler
log(f"llama_cpp {llama_cpp.__version__} | 基线内存: {mem_mb():.0f} MB")

# ---- 加载（chat_handler 方式）----
t0 = time.time()
try:
    handler = Llava15ChatHandler(clip_model_path=MMPROJ, verbose=False)
    vl = llama_cpp.Llama(
        model_path=MODEL_VL,
        chat_handler=handler,
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
    )
    load_s = time.time() - t0
    log(f"加载成功(chat_handler): {load_s:.1f}s | 加载后内存: {mem_mb():.0f} MB")
except Exception as e:
    log(f"加载失败: {e!r}")
    traceback.print_exc()
    sys.exit(1)

# ---- 标准 OpenAI 接口推理 ----
for prompt in [
    "描述这张图片里有什么？请用中文回答。",
    "图片背景是什么颜色？上面写了什么字？",
]:
    t1 = time.time()
    try:
        out = vl.create_chat_completion_openai_v1(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": IMG}},
                ],
            }],
            max_tokens=64,
        )
        elapsed = time.time() - t1
        # ChatCompletion 是 pydantic 对象，用属性访问
        text = out.choices[0].message.content if out.choices else "(no choices)"
        usage = out.usage or {}
        tok_out = usage.completion_tokens if usage else "?"
        tok_in = usage.prompt_tokens if usage else "?"
        tps = tok_out / elapsed if isinstance(tok_out, int) and tok_out > 0 and elapsed > 0 else 0
        log(f"\nPrompt: {prompt}")
        log(f"输出: {text!r}")
        log(f"指标: 耗时 {elapsed:.1f}s | 输入 {tok_in} tok | 输出 {tok_out} tok | {tps:.1f} tok/s | 内存 {mem_mb():.0f} MB")
    except Exception as e:
        log(f"推理失败: {e!r}")
        traceback.print_exc()

log("\n=== 完成 ===")
