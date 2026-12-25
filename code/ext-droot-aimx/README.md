# C:\aimx 本地 Nex-N2.5 工作 Agent

当前目录已经包含：

- `src\llama.cpp`：源码
- `build\llama-vulkan\bin\Release\llama-server.exe`：Vulkan 推理服务
- `models\nex`：Nex-N2.5-mini GGUF 权重
- `scripts\start-nex.ps1`：文本服务
- `scripts\start-nex-vision.ps1`：视觉服务
- `scripts\start-nex-mixed.ps1`：CPU/RAM + mmap SSD 实验服务
- `scripts\start-nex-auto.ps1`：按当前专用显存占用自动选择全 GPU 或混推档
- `runtime\nex_memory_gateway.py`：SQLite/FTS5 SSD 长期记忆与上下文压缩网关
- `scripts\start-nex-memory-gateway.ps1`：记忆网关（8082）
- `opencode.json`：项目级 OpenCode 本地模型配置
- `AGENTS.md`：工作 Agent 约束

## 启动文本 Agent

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex.ps1
```

另开一个终端：

```powershell
Set-Location C:\aimx
opencode
```

OpenCode 会使用：

```text
local/nex-n2.5-mini
```

API 地址：

```text
http://127.0.0.1:8083/v1
```

## 当前限制

第一版使用 APEX-I-Nano 低比特量化，只作为本地工作 Agent 的起点。文本服务默认上下文 32768；已实测 RX 6800 XT 全 GPU 约 11GB 专用显存，`--cpu-moe + mmap/lazy` 混推约 1.2–1.4GB 专用显存、速度约 20 token/s。视觉投影已下载但视觉服务需要单独启动。真正的质量、速度、工具调用和视觉能力必须在本机实测后再调整。

## SSD/RAM 记忆档

先保持 8083 模型服务运行，再开第三个终端：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-memory-gateway.ps1
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\run-agent.ps1 -MemoryGateway "检查当前项目并列出三个优先问题，不要修改文件"
```

网关把完整历史放在 `runtime\memory.sqlite3`（WAL + FTS5 + mmap，默认最多 100000 条记录），只在上下文超预算时召回相关片段。省显存主要来自 `start-nex-mixed.ps1` 的 CPU 专家 offload；记忆网关负责控制上下文增长，两者可以叠加。

混推服务默认用 SSD mmap：需要把专家权重常驻 RAM 时，把参数改成 `-StorageMode ram`；实测约多占 8GB 主存，decode 略快约 24 token/s，显存仍约 1.4GB。

也可以让启动器按当前专用显存自动选择：`powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-auto.ps1 -Mode auto`。其他 GPU 程序占用约 4GB 以上时会保守选择 CPU-MoE mmap 档。
# 本地 Agent 快速启动

## 终端 1：启动模型服务

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex.ps1
```

## 终端 2：启动工作 Agent

交互模式：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\run-agent.ps1
```

一次性任务：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\run-agent.ps1 "检查当前项目并列出可以修复的最高优先级问题"
```

健康检查：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\agent-health.ps1
```

## 模型说明

极限本地部署、显存/上下文预算、小梦融合和动态 adapter 路线见：[docs/extreme-local-deployment-plan.md](docs/extreme-local-deployment-plan.md)。

- APEX-I-Nano 是 Nex-N2.5-mini 的低比特 GGUF，使用 APEX 的专家感知混合量化。
- 当前 GGUF 没有 MTP head，因此不会假装拥有 MTP/DFlash 加速。
- `--jinja` 和嵌入的官方 chat template 用于 reasoning 与工具调用格式；工具调用是否可靠仍需本机验证。
- `mmproj-Nex-N2.5-mini-Q8_0.gguf` 只在视觉模式需要，文本模式不要加载。
