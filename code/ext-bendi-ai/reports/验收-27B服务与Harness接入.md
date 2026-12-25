# 验收：27B 服务与 Harness 接入（D1 阶段 a 首个里程碑）

日期：2026-09-30 · 端口 **18080** · 构建：D:/models/llama.cpp/bin（2026-08-05 新版）

## 1. 启动配置（已实测）

    llama-server.exe
      -m C:/aimodels/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf
      -ngl 41 -t 4 -c 32768 --no-kv-offload
      --host 127.0.0.1 --port 18080 --parallel 1

资源实测：**llama 工作集 20.14 GB ｜ 可用内存 0.5 GB ｜ 显存 14.25 GB**
（用户已知情并批准"短用一次，用完关"；内存安全根治 = S2 层分页执行器）

## 2. 三项验收（全部通过）

| # | 项目 | 结果 |
|---|---|---|
| ① | /v1/models | ✅ 返回已加载模型 |
| ② | 普通聊天 | ✅ 内容正常返回；思考走 reasoning_content 字段 |
| ③ | **工具调用** | ✅ finish_reason=tool_calls，参数正确 {"city":"北京"}（**开思考条件下**） |

## 3. 速度与采样实测

| 项 | 实测 |
|---|---|
| 生成速度 | **约 2 token/秒** |
| 短回答（关思考，15 token） | 9.0 秒 |
| 一句话（关思考，51 token） | 25.3 秒 |
| 开了思考（153 token） | 75.5 秒 |

**采样对比（重要）**：
| 采样 | 输出质量 |
|---|---|
| temp 0.6 | ❌ 出现重复字："是一种是一种"、"递归递归递归"、"基准基准" |
| **temp 1.25 / top_k 100 / top_p 0.95 / min_p 0.05 / repeat_penalty 1.05** | ✅ 干净通顺 |

**⇒ 思考模式必须开（agent/工具场景）：关思考时 12 次工具调用全部残缺，见 §6。采样仍用上面这组。**

## 4. Harness 接入配置

| 字段 | 值 |
|---|---|
| Provider | OpenAI 兼容 |
| Base URL | http://127.0.0.1:18080/v1 |
| API Key | sk-local（本地不校验） |
| Model | local（或 /v1/models 返回的 id） |

## 5. 遗留

1. 工具调用返回里**第一个 tool_call 正确，但后面多了一段畸形重复**（模板/量化常见），Harness 一般只看首个 —— 待观察
2. 代码快测（is_prime）只输出 11 token 就停了 —— 待复查（可能采样或停止符问题）
3. 内存 21 GB 是硬伤 → 主线 S2

## 6. 思考开关实测结论（新增，2026-09-30 Harness 联调）

| 条件 | 结果 |
|---|---|
| 开思考（默认） | 工具调用 JSON 正确；代价是慢（75 秒+/轮） |
| 关思考 | 12 次工具调用**全部残缺**：15~95 字符截断、字符串未闭合、XML 标签（parameter）泄漏、Python 混入 TS、空输出 |

**判定：agent 场景思考必须开。brains.yaml 默认已改回 true。**
附带：--chat-template-kwargs 经 pwsh 传参两次失败（exit 1，JSON 引号被 PowerShell/llama 参数解析剥离）；env 变量方案未验证，不采用。
