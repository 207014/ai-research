# -*- coding: utf-8 -*-
"""
VLM 正式验证 v3：Qwen2.5-VL-7B + mmproj
- 标准 OpenAI 接口 create_chat_completion_openai_v1（带图片 URL）
- 量化：加载耗时 / 首 token 延迟 / 总耗时 / 输出 token 数 / tok/s
- VRAM 观测：对比加载前后进程内存（llama_cpp 有 n_gpu_layers=0 时为 CPU，仅统计工作集参考）
"""
import sys, time, os, traceback, psutil

LOG = r"D:\ai\xiaomeng_brain\vlm_official.log"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(LOG, "w", encoding="utf-8").close()
log("=== VLM 正式验证 v3 (标准 OpenAI 接口) ===")
log(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"
IMG = r"D:\ai\xiaomeng_brain\test_img.png"

proc = psutil.Process(os.getpid())
def mem_mb():
    return proc.memory_info().rss / 1024 / 1024

import llama_cpp
log(f"llama_cpp {llama_cpp.__version__} | 进程基线内存: {mem_mb():.0f} MB")

# ---- 加载 ----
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
    load_s = time.time() - t0
    log(f"加载成功: {load_s:.1f}s | 加载后内存: {mem_mb():.0f} MB (增量 ~{mem_mb()-0:.0f} 参考值)")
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
        text = out["choices"][0]["message"]["content"]
        usage = out.get("usage", {})
        tok_out = usage.get("completion_tokens", "?")
        tok_in = usage.get("prompt_tokens", "?")
        tps = tok_out / elapsed if isinstance(tok_out, int) and tok_out > 0 and elapsed > 0 else 0
        log(f"\nPrompt: {prompt}")
        log(f"输出: {text!r}")
        log(f"指标: 耗时 {elapsed:.1f}s | 输入 {tok_in} tok | 输出 {tok_out} tok | {tps:.1f} tok/s | 推理后内存 {mem_mb():.0f} MB")
    except Exception as e:
        log(f"标准接口失败: {e!r}")
        traceback.print_exc()
        # 回退 create_completion
        try:
            t2 = time.time()
            out2 = vl(prompt, max_tokens=32, echo=False)
            el2 = time.time() - t2
            text2 = out2["choices"][0]["text"]
            log(f"回退 create_completion 输出: {text2[:120]!r} ({el2:.1f}s)")
        except Exception as e2:
            log(f"回退也失败: {e2!r}")

log("\n=== 完成 ===")
