# DSH Desktop 本地 Nex 接入

## 当前配置

DSH Desktop 使用的本地配置文件是 `C:\Users\<user>\.dsh\settings.yaml`，其中默认模型已设为：

- provider：`nex-local`
- model：`nex-n2.5-mini`
- base URL：`http://127.0.0.1:8082/v1`
- API key：本机凭据中的 `local`

8082 是 AIMX 记忆/上下文网关，会上游转发到 8083 的 llama-server。模型服务保留全部专家权重，默认把 20 层 MoE 专家放 RAM、其余计算和 Q4 KV 放 Vulkan，显存约 7.9 GiB；长期记忆写入 `C:\aimx\runtime\memory.sqlite3`。网关默认保持 60K token 热工作集，完整记录仍在 SSD；需要把原始历史全部放入窗口时再用 `-TargetTokens 220000`。

## 使用

1. 确认 8083 模型服务和 8082 记忆网关正在运行。
2. 打开桌面的 **DSH Desktop**。
3. 新建会话；模型选择器中选择 `AIMX Nex N2.5 (Memory Gateway)`（默认已经选中）。
4. 如果模型列表为空，重启 DSH Desktop，或先执行 `C:\aimx\scripts\agent-health.ps1` 检查两个端口。

## 已验证

使用同一份 DSH 配置执行：

```text
dsh --profile headless "只回复：AIMX连接成功"
```

进程退出码为 0，并返回 `AIMX连接成功`；请求经过 8082 → 8083 完成。

## 备份与回滚

接入前的配置备份保存在：

```text
C:\Users\<user>\.dsh\settings.yaml.before-aimx-original.bak
```

恢复时先关闭 DSH Desktop，再把该备份复制回 `C:\Users\<user>\.dsh\settings.yaml`，然后重新打开 DSH Desktop。

## 性能说明

DSH 会发送较大的系统提示和工具目录。第一次新会话仍要预填充固定前缀；原生 DSH compaction 和 tool-result pruner 已重新打开，网关还会把旧记录放 SSD，避免会话越做越慢。模型服务默认 262K 上限、Q4 KV 和 7.9 GiB 左右的 GPU 工作集；相同前缀被 llama.cpp 缓存后，后续请求只处理新增 token。需要极限省 RAM 时可加 `-NoKvOffload`，把 KV 分页到主机内存，但输出会慢一些。
