# 小梦成品项目对 Nex-N2.5 的可用优化整合

## 结论

`C:\AI\xiaomeng成品` 里最适合当前 Nex GGUF 的不是重新训练或重新量化，而是把模型运行时拆成三层：

1. **权重层**：Nex 已经是 APEX 感知混合量化 GGUF。成品的 `实现\int4_quant.py` 面向自研 PyTorch `state_dict`，不能直接对 GGUF 做二次 int4；二次打包会破坏 GGUF 的量化布局和 MoE 张量映射，所以没有套用。
2. **设备层**：成品的动态显存预算、GPU 串行和 CPU 回退原则对应到 llama.cpp 的 `--cpu-moe`、Vulkan0、单 slot、mmap/lazy。
3. **记忆层**：成品的 L1/L2/L3 设计对应到 `runtime\nex_memory_gateway.py`：完整历史进 SQLite/FTS5/WAL/mmap，超过上下文预算才召回相关片段，模型只保留短工作窗。

## 本机实测

测试硬件：RX 6800 XT 16GB、32GB DDR4、i5-13600K、Vulkan0。

| 档位 | llama.cpp 关键参数 | 专用显存 | 主存工作集 | 小请求 decode |
|---|---|---:|---:|---:|
| 全 GPU | `-ngl 99 -fa on -ctk q4_0 -ctv q4_0` | 约 11.03GB | 约 1.5GB | 约 83 token/s（短样本） |
| CPU 专家 + SSD | `--cpu-moe --load-mode mmap --lazy-mode on` | 约 1.23–1.37GB | 约 2.0GB | 约 20.8 token/s（短样本） |
| CPU 专家 + RAM | `--cpu-moe --load-mode none --lazy-mode off` | 约 1.41GB | 约 10.1GB | 约 24.0 token/s（短样本） |

三档使用的是同一个 `Nex-N2.5-mini-APEX-I-Nano.gguf`，没有修改权重。混推档把 MoE 专家留在 CPU/RAM；mmap 档允许从 SSD 按需取页，RAM 档把权重常驻主存。它们都用速度换显存，适合后台、长时间运行或需要给其他 GPU 任务留空间的场景。

RAM 档把约 10GB 权重常驻主存，冷启动更慢但 decode 略快；SSD mmap 档只保留约 2GB 主存工作集，更适合长期运行和给其他程序留 RAM。两者显存都约 1.4GB。

## 已落地文件

- `scripts\start-nex.ps1`：全 GPU 速度档，默认上下文 32768。
- `scripts\start-nex-mixed.ps1`：CPU 专家 + mmap/lazy 省显存档，默认上下文 32768。
- `scripts\start-nex-auto.ps1`：根据当前专用显存占用自动选全 GPU 或混推。
- `runtime\nex_memory_gateway.py`：标准库 HTTP 代理、SQLite/FTS5、LRU 检索、上下文预算、流式转发和 100000 条硬上限。
- `scripts\start-nex-memory-gateway.ps1`：在 8082 启动记忆网关，上游 8083。
- `opencode.json`：增加 `local-memory/nex-n2.5-mini` provider。
- `scripts\run-agent.ps1 -MemoryGateway`：通过 8082 运行带外部记忆的 Agent。

## 启动省显存 Agent

```powershell
# 终端 1：省显存模型服务
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-mixed.ps1 `
  -ModelPath C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf

# 终端 2：SSD/RAM 记忆网关
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-memory-gateway.ps1

# 终端 3：OpenCode 工作 Agent（网关档）
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\run-agent.ps1 `
  -MemoryGateway "读取当前目录并列出三个最高优先级问题，不要修改文件"
```

不需要长期记忆时，省略 `-MemoryGateway`，直接走 `local/nex-n2.5-mini` → 8083。

如果不想手动选速度/显存档，可以运行 `start-nex-auto.ps1 -Mode auto`；它只读取 Windows GPU 专用显存计数，其他程序占用约 4GB 以上就选择混推 mmap。

## 为什么没有直接移植成品里的其他模块

- `实现\lm_model.py` 是另一个从零训练的字符级小 Transformer，不是 Nex 的兼容架构，不能拿来替换 Nex 的 MoE 层。
- `实现\memory_persist\infini_memory.py` 的 Infini 状态机可以作为研究方案，但把它插进 Nex 的 Gated Delta Net 需要改模型图、训练/校准和 GGUF 转换；当前硬件部署阶段先用无损外部记忆，避免未经验证的质量变化。
- 成品记录过 DML 的 KV fp8 算子不可用；当前 Vulkan 服务使用已实测可用的 `q4_0` K/V，不启用没有证据的 fp8 或 MTP/DFlash。
- OpenCL 视觉流水线能降低视觉前处理 CPU 占用，但不会减少 Nex 文本权重显存；视觉服务仍单独运行，避免和文本 slot 争用 8083。

## 下一步可做的实验

1. 在全 GPU 与混推档分别测同一组长 prompt 的首 token、prefill、decode 和稳定性。
2. 继续校准 `-StorageMode ram` 与 mmap SSD 档的冷启动和 decode，在不同后台负载下选择档位。
3. 用外部记忆网关跑长会话，记录上下文 token、召回命中率、SQLite 大小和 GPU 专用显存。
4. 若要上更大的 Nex GGUF，先复制模型到 `models\nex\experiments`，只在混推脚本上试，不覆盖已验证的 11.8GB 主模型。
