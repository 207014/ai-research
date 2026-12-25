# 报告 14：小梦 Phase5 大脑 - 本地推理层实现指南（可照做版）

- **报告人**：专家团1（软件开发团队）主理人 齐活林 · 交付总监
- **日期**：2026-08-06
- **依据**：报告 13 验证报告（MSVC 判别通过 + 基准 + VLM 实测）
- **适用硬件**：i5-13600K / 32GB 双通道 / RX 6800XT 16GB / 2×1TB SSD

> 本指南基于**已验证可行的技术栈**编写，每一步都可直接照做。不再包含任何未经验证的假设。

---

## 〇、总体架构（本地 + 云端双轨）

```
┌─────────────────────────────────────────────────────────────┐
│                   小梦 Phase5 大脑（B-M1 最小闭环）              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌───────────┐    ┌──────────────┐    ┌─────────────────┐   │
│  │ 感知层      │    │  推理层       │    │  记忆层          │   │
│  │ (输入处理)  │ →  │ (决策/思考)   │ →  │ (经验积累)       │   │
│  └───────────┘    └──────────────┘    └─────────────────┘   │
│       │                 │   │                    ↑           │
│       │                 │   └── 云端 API 兜底      │           │
│       │                 │      (OpenAI 兼容)      │           │
│       ▼                 ▼                        │           │
│  ┌───────────┐    ┌──────────────┐               │           │
│  │ 视觉理解    │    │ 文本生成      │───────────────┘           │
│  │ (VLM 7B)   │    │ (1.5B/0.5B)  │                          │
│  └───────────┘    └──────────────┘                          │
│                                                             │
│  运行时底座：llama-cpp-python 0.3.34（MSVC 构建，已验证）        │
└─────────────────────────────────────────────────────────────┘
```

---

## 一、环境准备（已验证路径）

### 1.1 Python 环境（已就绪）

| 项 | 值 |
|----|-----|
| Python | nuget 便携 3.12.10（完整版含 pip） |
| 路径 | `D:\ai\xiaomeng_brain\py312\tools\python.exe` |
| 说明 | 完整版 Python，避开系统 Python 3.13 无 wheel 限制 |

### 1.2 依赖安装（已就绪）

```bash
PY="D:\ai\xiaomeng_brain\py312\tools\python.exe"

# 核心：llama-cpp-python 0.3.34 CPU wheel（MSVC 构建，本机唯一可用版本）
"$PY" -m pip install D:\ai\xiaomeng_brain\llama_cpp_python-0.3.34-py3-none-win_amd64.whl

# 可选：
"$PY" -m pip install openai psutil -i https://mirrors.cloud.tencent.com/pypi/simple
```

> ⚠️ **铁律**：本机禁用 Clang 构建的 llama.cpp（官方 release / 自编译 / 所有变体全线崩溃）。只认 MSVC 构建。判断方法：`llama_cpp.__version__` 可用即 MSVC wheel；`llama.exe --version` 显示 `built with Clang` 的必崩。

### 1.3 模型文件（已就绪）

| 模型 | 路径 | 大小 | 用途 |
|------|------|------|------|
| Qwen2.5-0.5B Q4_K_M | `models\qwen2.5-0.5b-q4_k_m.gguf` | 0.49GB | 快速响应/闲聊 |
| Qwen2.5-1.5B Q4_K_M | `models\qwen2.5-1.5b-q4_k_m.gguf` | 1.1GB | 日常思考（推荐） |
| Qwen2.5-VL-7B Q4_K_M | `models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` | 4.7GB | 视觉理解 |
| mmproj-F16 | `models\mmproj-F16.gguf` | 1.4GB | VLM 视觉投影 |

---

## 二、核心代码模板（已验证可运行）

### 2.1 文本推理（1.5B 日常思考）

```python
# brain_text.py
import llama_cpp

MODEL = r"D:\ai\xiaomeng_brain\models\qwen2.5-1.5b-q4_k_m.gguf"

def make_llm():
    return llama_cpp.Llama(
        model_path=MODEL,
        n_ctx=2048,          # 上下文长度
        n_threads=8,         # i5-13600K 8 核（物理核）
        n_gpu_layers=0,      # CPU 推理（当前 wheel 无 GPU）
        verbose=False,
        chat_format="qwen",
    )

if __name__ == "__main__":
    llm = make_llm()
    while True:
        q = input("你: ")
        if q in ("exit", "quit"):
            break
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": q}],
            max_tokens=256,
            temperature=0.7,
        )
        print("小梦:", out["choices"][0]["message"]["content"])
```

### 2.2 VLM 视觉理解（7B，正确用法）

```python
# brain_vision.py
import llama_cpp
from llama_cpp.llama_chat_format import Llava15ChatHandler

MODEL_VL = r"D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ   = r"D:\ai\xiaomeng_brain\models\mmproj-F16.gguf"

def make_vlm():
    handler = Llava15ChatHandler(clip_model_path=MMPROJ, verbose=False)
    return llama_cpp.Llama(
        model_path=MODEL_VL,
        chat_handler=handler,   # ★ 必须：mmproj 走 chat_handler，不能走 mmproj= 参数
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
                # ★ 本地图片必须用 file:/// 前缀，D:\ 会被 urllib 解析失败
                {"type": "image_url", "image_url": {"url": f"file:///{image_path}"}},
            ],
        }],
        max_tokens=64,
        stop=["USER:", "\nUSER", "<|im_end|>", "<|endoftext|>"],  # 防继续生成多余轮次
    )
    # ★ 返回 pydantic 对象，属性访问（不是 dict）
    return out.choices[0].message.content.strip()

if __name__ == "__main__":
    vlm = make_vlm()   # 加载 ~2.5s，内存 ~6.2GB
    print(ask_image(vlm, r"D:\ai\xiaomeng_brain\test_img.png", "描述这张图片里有什么？"))
```

### 2.3 本地 + 云端双轨切换

```python
# brain_router.py — 智能路由：本地优先，复杂/超时/超长走云端
import os, time

class BrainRouter:
    def __init__(self, local_llm, vlm, cloud_cfg: dict | None = None):
        self.local = local_llm      # 本地 1.5B
        self.vlm = vlm              # 本地 7B VLM
        self.cloud = cloud_cfg      # {"base_url": ..., "api_key": ..., "model": ...}

    def think(self, prompt: str, max_tokens: int = 256) -> str:
        """本地优先思考"""
        t0 = time.time()
        try:
            out = self.local.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.7,
            )
            text = out["choices"][0]["message"]["content"]
            if time.time() - t0 > 60 or len(text) < 5:   # 超时/空输出 → 云端
                return self._cloud(prompt, max_tokens)
            return text
        except Exception:
            return self._cloud(prompt, max_tokens)

    def see(self, image_path: str, question: str) -> str:
        """视觉理解：本地 VLM 优先"""
        try:
            from brain_vision import ask_image
            return ask_image(self.vlm, image_path, question)
        except Exception:
            return self._cloud_vision(image_path, question)

    def _cloud(self, prompt: str, max_tokens: int) -> str:
        if not self.cloud:
            return "(云端未配置)"
        from openai import OpenAI
        client = OpenAI(base_url=self.cloud["base_url"], api_key=self.cloud["api_key"])
        r = client.chat.completions.create(
            model=self.cloud["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content

    def _cloud_vision(self, image_path: str, question: str) -> str:
        if not self.cloud:
            return "(云端未配置)"
        from openai import OpenAI
        client = OpenAI(base_url=self.cloud["base_url"], api_key=self.cloud["api_key"])
        import base64
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        r = client.chat.completions.create(
            model=self.cloud["vision_model"],
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
            max_tokens=128,
        )
        return r.choices[0].message.content
```

---

## 三、B-M1 模块要点（Phase5 大脑最小闭环）

| 模块 | 功能 | 实现要点 |
|------|------|---------|
| **感知层** | 接收文本/图片输入 | 图片→VLM 视觉描述；文本→直通 |
| **推理层** | 决策与思考 | 1.5B 本地优先；路由规则：本地优先→超时/失败→云端 |
| **记忆层** | 经验积累 | 对话历史入库（JSONL/SQLite），上下文拼装进 prompt |
| **视觉理解** | 看图说话 | 7B VLM + mmproj（本指南 2.2 节） |
| **输出层** | 响应生成 | 本地生成 + 云端兜底 |

---

## 四、启动命令（照做）

```bash
# 1. 环境变量
export PY="D:/ai/xiaomeng_brain/py312/tools/python.exe"

# 2. 文本对话
"$PY" D:/ai/xiaomeng_brain/brain_text.py

# 3. 视觉理解（单次测试）
"$PY" -c "
import sys; sys.path.insert(0, r'D:\ai\xiaomeng_brain')
from brain_vision import make_vlm, ask_image
vlm = make_vlm()
print(ask_image(vlm, r'D:\ai\xiaomeng_brain\test_img.png', '描述这张图片里有什么？'))
"

# 4. 全量自检（验证环境）
"$PY" D:/ai/xiaomeng_brain/bench_final.py
```

---

## 五、性能基线（验收参考）

| 场景 | 指标 | 实测值 | 可接受性 |
|------|------|--------|---------|
| 0.5B 文本生成 | tok/s | 81.2 | ✅ 流畅 |
| 1.5B 文本生成 | tok/s | 33.7 | ✅ 可接受 |
| 1.5B prompt eval | tok/s | 148.0 | ✅ 快 |
| VLM 加载 | 秒 | 2.5s / 6.2GB | ✅ |
| VLM 单图编码 | 秒 | 2.2s（encode+decode） | ✅ |
| VLM 单轮问答 | 秒 | 11~16s（CPU 全量） | ⚠️ 可用偏慢，GPU 加速可 <3s |
| 推理内存峰值 | GB | 8.8（7B VLM） | ✅ 32GB 内存充裕 |

---

## 六、验收标准（QA 依据）

1. **P0 文本**：1.5B 中文问答输出正确，无乱码，速度 ≥20 tok/s
2. **P0 视觉**：7B VLM 对测试图（红底 HELLO）描述准确包含"红色/HELLO"，单轮 ≤60s
3. **P0 路由**：云端未配置时本地正常兜底；配置后本地失败自动切云端
4. **P1 稳定**：连续 30min 推理无崩溃（MSVC 构建已保证不崩）
5. **P1 记忆**：对话历史正确持久化并可回填上下文

---

## 七、下一步建议（依优先级）

1. **GPU 加速**（最大收益）：获取/构建 Vulkan 版 llama-cpp-python wheel，`n_gpu_layers=99` 全量 offload 到 RX 6800XT（16GB 可容 7B），VLM 单轮预计 <3s
2. **E5 控制台集成**：将 brain_text/brain_vision 封装为可调用服务（llama-server 或 FastAPI）
3. **云端双轨配置**：填 OpenAI 兼容 API（base_url/api_key/model），视觉可接多模态 API 兜底
4. **记忆层落地**：JSONL/SQLite 记忆库 + 上下文拼装
5. **长期**：对齐终极目标"超级数字生命"，逐步扩展感知（音频→语音交互）与行动（工具调用）

---

## 八、风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| CPU wheel 无 GPU | VLM 偏慢 | 换 Vulkan wheel；或 3B VLM 快速路径 |
| mmproj 需 mtmd 格式 | 新模型可能不兼容 | 确认下载 mtmd 兼容 mmproj（当前已用） |
| 环境级疑云（gvinput.sys 等） | 未完全排除 | 不影响 MSVC 路径；后续专项排查 |
| 云端 API 依赖 | 断网不可用 | 本地兜底已验证（本地优先策略） |
