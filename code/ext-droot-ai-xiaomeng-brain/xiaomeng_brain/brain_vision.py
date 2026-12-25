# -*- coding: utf-8 -*-
"""
brain_vision.py — 小梦本地视觉理解（7B VLM，MSVC 构建 llama-cpp-python）
报告 14 指南 2.2 节模板，实测验证用
"""
import llama_cpp
from llama_cpp.llama_chat_format import Llava15ChatHandler

MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ   = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"

def make_vlm():
    handler = Llava15ChatHandler(clip_model_path=MMPROJ, verbose=False)
    return llama_cpp.Llama(
        model_path=MODEL_VL,
        chat_handler=handler,
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
    )

def ask_image(vl, image_path: str, question: str) -> str:
    out = vl.create_chat_completion_openai_v1(
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"file:///{image_path}"}},
            ],
        }],
        max_tokens=64,
        stop=["USER:", "\nUSER", "<|im_end|>", "<|endoftext|>"],
    )
    return out.choices[0].message.content.strip()

if __name__ == "__main__":
    import sys, time
    vlm = make_vlm()
    print("小梦视觉就绪")
    img = sys.argv[1] if len(sys.argv) > 1 else r"D:\ai\xiaomeng_brain\test_img.png"
    q = sys.argv[2] if len(sys.argv) > 2 else "描述这张图片里有什么？"
    t0 = time.time()
    print(ask_image(vlm, img, q))
    print(f"(耗时 {time.time()-t0:.1f}s)")
