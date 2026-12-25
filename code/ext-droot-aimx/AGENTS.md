# C:\aimx 本地 Nex-N2.5 工作 Agent

## 工作目录

本项目根目录是 `C:\aimx`。本地模型服务地址是 `http://127.0.0.1:8083/v1`，OpenCode 的直连模型 ID 是 `local/nex-n2.5-mini`；启用 SSD/RAM 记忆网关时使用 `local-memory/nex-n2.5-mini`（8082）。

## 启动顺序

1. 默认可运行 `powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-auto.ps1 -Mode auto`；追求速度用 `start-nex.ps1`，追求显存余量用 `start-nex-mixed.ps1`。
2. 确认服务在 8083 端口监听后，在本目录运行 `opencode`。
3. OpenCode 会读取本目录的 `opencode.json`，使用本地 APEX-I-Nano 模型。

## 硬件边界

- 当前目标是 RX 6800 XT 的 Vulkan0。
- 文本档默认上下文为 65536，单并发；模型配置上限为 262144，可通过启动脚本的 `-Context 131072` 或 `-Context 262144` 开启长任务档。若显存或响应时间不稳，使用 `-Context 32768`，再退回 16384/8192。
- 初始模型是 APEX-I-Nano 低比特 GGUF；不得把它的输出质量当成原始 BF16 评测。
- 当前 CPU 是 AVX2，不能假设有 AVX-512。
- 视觉模式必须单独启动 `scripts\start-nex-vision.ps1`，视觉投影默认留在 CPU。
- `start-nex-mixed.ps1` 使用 `--cpu-moe + mmap + lazy`，是已在本机实测的显存换 CPU/RAM/SSD 档；它不是默认质量等价档，应记录速度和显存后再选。
- `start-nex-memory-gateway.ps1` 使用 SQLite/FTS5/WAL/mmap 保存长期上下文；网关只做外部记忆和预算压缩，不修改模型权重。

## Agent 行为

- 优先读取和修改 `C:\aimx` 内的文件。
- 需要访问外部目录、发送网络请求、删除文件或执行有副作用命令时，先向用户说明并请求确认。
- 任务不明确时先检查仓库和现有文件，再给出最小可执行方案。
- 代码、工具调用、JSON 输出要做基本自检；不要把模型生成结果当作已经执行成功。
- 记录启动和异常日志到 `C:\aimx\logs`。
