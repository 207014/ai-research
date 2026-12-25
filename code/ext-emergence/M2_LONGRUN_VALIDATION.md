# M2 长期运行基础设施验收

日期：2026-10-31  
前置版本：`stage1-gpu-validated`（commit `ff36448`）  
范围：只增加工程设施，不增加任何生命机制。

## 1. M2 解决什么

M2 只解决“数字世界能否长期无人值守运行”：

- GPU 世界原子 checkpoint；
- checkpoint SHA256 完整性校验；
- 新进程精确续跑；
- 进程/驱动 crash 后从最近完整 checkpoint 恢复；
- 分段 JSONL 日志；
- checkpoint 保留数量控制；
- 生物灭绝永久终止，不从旧档复活；
- 多世界独立 seed / 独立目录 / 独立 checkpoint。

M2 **没有**增加新的遗传参数、行为、内部状态、奖励、适应度或智能模块。

## 2. checkpoint 精确续跑

自动测试：

```text
连续运行：0 → 80
分段运行：0 → 31 → checkpoint → 新 EngineGPU → 80
```

最终 `persistent_state` SHA256 完全一致，并额外逐数组比较 `alive`、`energy`。

在 M2 的该验收配置上，这意味着恢复不是“统计上接近”，而是从保存点逐字节继续同一个 GPU 世界。

> **M3 后续补充发现（2026-10-31）**：在更小、更高繁殖密度的控制世界里，即使关闭开放 genome，原 M2/M1 的 Vulkan f32 `atomic_add` 路径也会出现约 `1e-8 ~ 1e-6` 的浮点末位调度差异。也就是说，“所有参数区间都逐字节确定”这个表述过强；M2 当时的测试通过只证明了已测配置。M3 开放模式已经改用按粒子槽位固定顺序的确定性归约，并重新通过同 seed / checkpoint 逐字节一致测试。旧 M1/M2 冻结路径不重写，保留为历史基线。

checkpoint 保存顺序：

```text
写 checkpoint_<step>.npz.tmp
→ fsync
→ 原子 rename 为 .npz
→ SHA256
→ 写 checkpoint_<step>.json.tmp
→ fsync
→ 原子 rename
→ 最后原子更新 latest.json
```

因此写入途中进程死亡时，旧 `latest.json` 仍指向上一个完整 checkpoint。

## 3. checkpoint 损坏检测

测试会人为修改 `.npz` 文件。恢复前重新计算 SHA256；不匹配直接拒绝加载。

结果：PASS。

## 4. 灭绝与程序故障严格分离

已有死亡规则下构造一个会快速灭绝的世界：第一次运行记录 `state=extinct` 后，再次要求继续到更远步数，运行器直接返回原灭绝状态，不加载旧 checkpoint 复活生命。

结果：PASS。

规则：

```text
程序 crash → 可从最近完整 checkpoint 恢复
生命 extinct → 世界终止，禁止恢复旧生命
```

## 5. 真实进程强杀恢复

不是 Python 异常模拟，而是启动独立 GPU worker 后由外部 PowerShell `Stop-Process -Force` 强制杀进程。

实测：

- seed：31
- grid：64
- n_init：120
- n_max：512
- checkpoint interval：50
- 强杀前 `latest.json.step = 150`
- worker 被强制终止
- supervisor 启动新进程
- 新进程报告 `start_step_this_invocation = 150`
- 最终跑到 step 600
- `state = completed`

结果：PASS。证明新进程真正从已有 checkpoint 继续，而不是从 0 重跑。

## 6. 多世界隔离

真实多进程冒烟：

- world_000：seed 41，跑到 step 250，completed
- world_001：seed 42，跑到 step 250，completed
- 两个世界使用独立 worker、目录、日志和 checkpoint
- return code 均为 0

结果：PASS。

单 GPU 默认串行调度，避免两个大型 Vulkan 世界同时抢显存。以后如有多 GPU 再扩展并行调度；这属于工程优化，不改变生命规则。

## 7. Windows BOM 实测修复

真实恢复测试中发现 PowerShell 生成的 JSON 可能带 UTF-8 BOM；CLI 原先用 `encoding="utf-8"` 会触发 `JSONDecodeError`。

已改为 `utf-8-sig` 读取外部 config/calibration，兼容有/无 BOM 两种文件。

这是 M2 实测抓到并修复的工程 bug，不涉及动力学。

## 8. 测试结果

M2 加入后：

```text
GPU suite: 8 passed
main suite: 25 passed, 5 skipped
```

其中 GPU suite 覆盖：

- 场 parity；
- 粒子读场；
- 死亡；
- checkpoint 精确恢复；
- checkpoint 损坏拒绝；
- longrun 续跑；
- 灭绝不可复活。

## 9. M2 结论

**M2 PASS。**

现在数字世界已经具备“长时间运行所需的工程连续性”：程序或机器故障可以恢复，生物学灭绝不会作弊恢复，多世界可以彼此隔离运行。

下一主线是 **M3 开放遗传**：解除当前固定 5 个可遗传连续量的复杂度天花板。M3 的原则仍然是“给底层表达能力，不编码神经元/记忆/语言/智能答案”。
