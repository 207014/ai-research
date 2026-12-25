# -*- coding: utf-8 -*-
"""
brain_text.py — 小梦本地文本推理（1.5B，MSVC 构建 llama-cpp-python）
报告 14 指南 2.1 节模板，实测验证用
"""
import llama_cpp

MODEL = r"D:\ai\xiaomeng_brain\models\qwen2.5-1.5b-q4_k_m.gguf"

def make_llm():
    return llama_cpp.Llama(
        model_path=MODEL,
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=0,
        verbose=False,
        chat_format="qwen",
    )

if __name__ == "__main__":
    llm = make_llm()
    print("小梦本地 1.5B 就绪（输入 exit 退出）")
    while True:
        q = input("你: ").strip()
        if q in ("exit", "quit"):
            break
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": q}],
            max_tokens=128,
            temperature=0.7,
        )
        print("小梦:", out["choices"][0]["message"]["content"])
