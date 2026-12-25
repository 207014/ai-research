# 报告 13：小梦 Phase5 本地推理验证报告（llama.cpp 崩溃根因 + MSVC 判别 + 基准 + VLM）

- **报告人**：专家团1（软件开发团队）主理人 齐活林 · 交付总监
- **日期**：2026-08-06
- **状态**：✅ 验证闭环完成
- **关联**：报告 12（B-M1 任务分解）→ 本报告为 Phase5 大脑"本地推理层"的技术可行性验证

---

## 一、TL;DR

本机（i5-13600K / 32GB / RX 6800XT 16GB）llama.cpp 全线崩溃的根因**实锤为 Clang 20.1.8 构建链与本机环境不兼容**。判别实验证明：**MSVC 构建（llama-cpp-python 0.3.34 wheel）在同一台机器、同一模型、同一 CPU 路径完全正常**，且完成了 **0.5B / 1.5B 文本推理 + 7B VLM 本地视觉理解** 的完整验证。用户核心诉求"本地视觉理解（不接 API 多模态）"**已验证可行**。

---

## 二、崩溃根因判别（最终结论）

### 2.1 结论

> **本机 llama.cpp 崩溃（0xC0000374 STATUS_HEAP_CORRUPTION）根因 = Clang 20.1.8 构建链与本机环境不兼容。**
> **解决路径 = 使用 MSVC 构建（llama-cpp-python 0.3.34 wheel），Clang 构建全线弃用。**

### 2.2 证据链

| # | 证据 | 结果 |
|---|------|------|
| 1 | 官方 GitHub release b10286（Clang 20.1.8） | ❌ 崩溃 |
| 2 | 老版本 b5534（Clang） | ❌ 崩溃 |
| 3 | 保守 CPU 变体 x64 / ivybridge / sse42 | ❌ 全部崩溃 |
| 4 | 单线程 `-t 1`（排除竞争） | ❌ 崩溃 |
| 5 | 无 warmup / 无 mmap | ❌ 崩溃 |
| 6 | 崩溃转储手动栈回溯（1.16GB minidump） | 堆损坏检测序列实锤 |
| 7 | **llama-cpp-python 0.3.34（MSVC 构建）** | ✅ **完全正常** |

### 2.3 崩溃转储栈回溯（关键实锤）

```
ntdll+0x10D5F9  ← 堆损坏检测（80000003 BREAKPOINT → C0000374 标准序列）
  ↓
libomp140（OpenMP 运行时，12+ 帧）
  ↓
ggml-cpu-alderlake → ggml-base
  ↓
llama.dll → llama-server-impl.dll → mtmd.dll → llama-cli-impl
```

- 崩溃点统一在 `warming up the model with an empty run` 之后
- WER 事件日志 37 条实锤，0xC0000374 为主
- 结论：Clang 的 libomp（OpenMP 库）与本机环境不兼容，堆被写坏

### 2.4 判别实验（决定性证据）

同一台机器、同一模型（0.5B Q4_K_M）、同一 CPU 路径：

| 构建 | 结果 |
|------|------|
| Clang 20.1.8（官方/自建/变体） | ❌ 全部崩溃 |
| **MSVC（llama-cpp-python 0.3.34 wheel）** | ✅ 0.5B 推理正常（78→81 tok/s） |

> ⚠️ 注意：此前 vlm_test2 中"VLM 加载成功并描述图片"为**假阳性**——`Llama()` 构造函数的 `mmproj` 参数被 `**kwargs` 静默吸收，图片从未真正注入。本报告 v4 验证已修正此问题（见 4.3）。

---

## 三、MSVC 构建使用方式

```bash
# 环境：nuget 便携 Python 3.12.10（完整版含 pip）
# 路径：D:\ai\xiaomeng_brain\py312\tools\python.exe

# 安装 llama-cpp-python 0.3.34 CPU wheel（MSVC 构建）
pip install D:\ai\xiaomeng_brain\llama_cpp_python-0.3.34-py3-none-win_amd64.whl

# 可选：openai（标准 OpenAI 接口需要）、psutil（内存观测）
pip install openai psutil
```

---

## 四、验证结果

### 4.1 文本推理（CPU，n_threads=8）

| 模型 | prompt eval | 生成速度 | 加载 | 状态 |
|------|------------|---------|------|------|
| 0.5B Q4_K_M | 186.8 tok/s | **81.2 tok/s** | 0.4s | ✅ 中文输出正常 |
| 1.5B Q4_K_M | 148.0 tok/s | **33.7 tok/s** | 1.0s | ✅ 中文输出正常 |

### 4.2 VLM 视觉理解（7B，CPU）

| 指标 | 数值 |
|------|------|
| 模型 | Qwen2.5-VL-7B-Instruct-Q4_K_M（4.7GB）+ mmproj-F16（1.4GB） |
| 加载耗时 | 2.5s |
| 加载内存 | ~6.2 GB（进程 RSS 基线 43MB → 6169MB） |
| 视觉编码（encode） | ~1.2s / 图（224×224，embedding [3584, 64, 1]） |
| 视觉解码（decode） | ~1.0s / 图 |
| 文本生成 | 3.9~5.7 tok/s |
| 单轮视觉问答 | 11~16s |
| 推理内存 | ~8.8 GB |

### 4.3 VLM 正确用法（关键修正）

```python
import llama_cpp
from llama_cpp.llama_chat_format import Llava15ChatHandler

handler = Llava15ChatHandler(clip_model_path=MMPROJ, verbose=False)
vl = llama_cpp.Llama(
    model_path=MODEL_VL,
    chat_handler=handler,   # ✅ 正确：mmproj 通过 chat_handler 传入
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=0,
    verbose=False,
)

out = vl.create_chat_completion_openai_v1(
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "描述这张图片里有什么？"},
            {"type": "image_url", "image_url": {"url": "file:///D:/.../test_img.png"}},
        ],
    }],
    max_tokens=64,
)
text = out.choices[0].message.content  # pydantic 对象，属性访问
```

**三大坑**（均已绕过）：
1. ❌ `chat_format="qwen2-vl"` 不存在于 0.3.34（valid formats 无此项）→ ✅ 用 `chat_handler=Llava15ChatHandler`
2. ❌ `Llama(mmproj=...)` 参数被 `**kwargs` 静默吞掉（假阳性根源）→ ✅ 必须走 chat_handler
3. ❌ 本地图片路径 `D:\...` 被 urllib 解析失败 → ✅ 用 `file:///D:/...` 或 `data:` base64

### 4.4 视觉识别实测输出

测试图：红色背景 + 白色 HELLO

> Q: 描述这张图片里有什么？
> A: **"图片中显示的是一个纯红色的背景，背景中央用白色字体写着'HELLO'。这是一个简单的文字图片，没有其他元素。"** ✅ 完全正确

> Q: 图片背景是什么颜色？上面写了什么字？
> A: **"图片背景是红色的，上面写着'HELLO'。"** ✅ 完全正确

---

## 五、排除假设清单（20+ 项）

| 类别 | 假设 | 结果 |
|------|------|------|
| 模型 | 模型文件损坏 | ❌ 排除（MSVC 构建同模型正常） |
| 模型 | 0.5B 模型特定问题 | ❌ 排除（1.5B/7B 同崩同好） |
| 内存 | 内存条故障 | ❌ 排除（memtest 通过，其他程序正常） |
| 驱动 | 显卡驱动 | ❌ 排除（纯 CPU 路径也崩） |
| 驱动 | GameViewer gvinput.sys | ⚠️ 环境级疑云，未完全排除 |
| 系统 | Defender 干扰 | ⚠️ 环境级疑云 |
| python | 系统 python 14 次历史崩溃 | ⚠️ 环境级疑云 |
| 并发 | OpenMP 线程竞争 | ❌ 排除（-t 1 单线程也崩） |
| 预热 | warmup 空运行 | ❌ 排除（--no-warmup 也崩） |
| mmap | 内存映射 | ❌ 排除（无 mmap 也崩） |
| SIMD | AVX2/AVX512 | ❌ 排除（x64/ivybridge/sse42 全崩） |
| 版本 | 新版本引入的 bug | ❌ 排除（b5534 老版也崩） |
| 分派 | llama-cli 执行 server-impl 代码 | ❌ 排除（llama-server 直跑也崩） |
| **编译器** | **Clang 20.1.8 构建链** | ✅ **实锤为根因** |

---

## 六、对 Phase5 大脑的意义

1. **本地推理层选型确定**：llama-cpp-python（MSVC wheel）作为运行时底座
2. **本地视觉理解已验证**：7B VLM 真实视觉链路走通，可衔接"感知→理解"通路
3. **性能画像清晰**：
   - 日常对话（思考）：1.5B 33.7 tok/s 可接受；0.5B 81 tok/s 适合快速响应
   - 视觉理解：7B 单图 11~16s（CPU 全量），可用但偏慢
4. **GPU 加速为下一步**：RX 6800XT 16GB 可容纳 7B 全量层，需要 Vulkan 版 wheel（当前 CPU wheel 不支持 GPU offload，`llama_supports_gpu_offload()=False`）
5. **本地+云端双轨**：本地 1.5B/7B 兜底，云端 API 补足（复杂推理/长上下文）

---

## 七、遗留问题与下一步

| 项 | 说明 | 建议 |
|----|------|------|
| GPU 加速 | CPU wheel 无 GPU offload | 换 Vulkan/ROCm 版 wheel 或自编 MSVC+Vulkan |
| VLM 延迟 | 7B CPU 单图 11~16s | GPU 加速后预计 <3s；或换 3B VLM 快速路径 |
| 环境级疑云 | gvinput.sys / Defender / python 历史崩溃 | 建议后续专项排查（不影响当前方案） |
| 长时间稳定性 | 未做长时运行测试 | QA 阶段补 30min+ 连续推理 |
| 多模态接口 | 已用 Llava15ChatHandler | 确认 mmproj 需为 mtmd 兼容格式 |

---

## 八、交付文件

| 文件 | 说明 |
|------|------|
| `D:\ai\xiaomeng_brain\msvc_python_test.py` | MSVC 判别测试（0.5B） |
| `D:\ai\xiaomeng_brain\msvc_extended_test.py` | 扩展验证（1.5B + VLM 加载） |
| `D:\ai\xiaomeng_brain\vlm_v4.py` | **VLM 正式验证（正确用法，全通）** |
| `D:\ai\xiaomeng_brain\vlm_official.py` | VLM 标准接口测试（记录修正过程） |
| `D:\ai\xiaomeng_brain\bench_final.py` | 0.5B/1.5B 基准测试 |
| `D:\ai\xiaomeng_brain\dump_analyze.py` | 崩溃转储栈回溯分析 |
| `D:\ai\xiaomeng_brain\py312\` | nuget 便携 Python 3.12.10（含 llama_cpp 0.3.34） |
