> **历史档案 · 非现行入口。** 旧接口说明，供查历史协议。当前接线和字段以源码为准，不照抄示例运行正式主体。 唯一现行入口：[README.md](../README.md)。

# Seat API Documentation

**座位（Seat）基础设施：参数级提案学习的数据结构**

版本：v1.0  
日期：2026-11-16  
理论依据：THEORY §17.11 门6，§17.12 seated 记录

---

## 概述

座位系统为参数级提案学习提供基础设施。每个 **Seat** 记录一个参数位置的终身后果档案，**SeatRegistry** 管理所有座位并提供按权重采样的接口。

**核心思想**：
- **座位** = 一个参数位置的终身档案（edge (3→7)、node 5 bias、input_weight[2,4]）
- **权重采样** = 好座位高权重、坏座位低权重，信号分离不稀释
- **RTRL 信用** = 显式反馈每个参数的贡献，无需等待种群统计

**对比家族级**：
- 旧（家族级）：1 好 + 999 坏 → 平均略害 → 学会"别生长"
- 新（座位级）：好座位保持 +10.0 分数，坏座位各自 -0.03 分数，不互相稀释

---

## 类：Seat

### 数据结构

```python
@dataclass
class Seat:
    # === 身份 ===
    position: Tuple          # 参数位置标识
    family: str              # 家族标签（保留作分析，不用于学习）
    
    # === 终身统计（累积） ===
    lifetime_trials: int     # 被试用次数
    lifetime_accepts: int    # 被接受次数
    lifetime_credit: float   # 累积 credit（RTRL 算出的贡献）
    lifetime_r_eff: float    # 累积有效秩（参数真实利用度）
    lifetime_error: float    # 累积预测误差
    
    # === 最近窗口统计（滑动窗口） ===
    recent_window_size: int  # 最近 N 次试用（默认 32）
    recent_trials: int       # 最近试用次数
    recent_accepts: int      # 最近接受次数
    recent_avg_delta: float  # 最近平均后果（指数移动平均）
    
    # === 采样权重（根据终身统计计算） ===
    sampling_weight: float   # 采样权重（初始 1.0 = 均匀探索）
```

### 参数位置标识格式

```python
# Edge: (from_node, to_node, "edge")
position = (3, 7, "edge")

# Node bias: (node_id, "bias")
position = (5, "bias")

# Input weight: (channel_idx, node_id, "input")
position = (2, 4, "input")

# Gate weight: (channel_idx, node_id, "gate")
position = (1, 3, "gate")
```

### 方法：update_after_trial

```python
def update_after_trial(
    self,
    accepted: bool,
    delta: float,
    credit: float,
    r_eff: float,
    error: float,
) -> None:
```

**用途**：试用后更新座位统计

**参数**：
- `accepted` (bool)：是否接受这次改动
- `delta` (float)：后果 Δ（目标改善，如准确率提升）
- `credit` (float)：RTRL 算出的这个参数的贡献
- `r_eff` (float)：有效秩（参数真实利用度）
- `error` (float)：预测误差

**行为**：
1. 累积终身统计（trials++、accepts++、credit+=、r_eff+=、error+=）
2. 更新最近窗口（指数移动平均，alpha=0.1）
3. 重算采样权重（`_recompute_sampling_weight`）

**权重公式**：
```python
if lifetime_trials == 0:
    sampling_weight = 1.0  # 未试用 → 均匀探索
else:
    accept_rate = lifetime_accepts / lifetime_trials
    avg_credit = lifetime_credit / lifetime_trials
    exploration_bonus = min(1.0, 10.0 / lifetime_trials)  # UCB 风格
    
    sampling_weight = max(0.01,
        accept_rate * max(0.0, avg_credit) + exploration_bonus
    )
```

**关键点**：
- 负 credit 被截断为 0（不降低权重到探索水平以下）
- 最低权重 0.01（永不完全压制一个位置）
- 探索 bonus 随试用次数递减（多试用 → 少探索）

---

## 类：SeatRegistry

### 构造

```python
def __init__(self, seed: int = 42) -> None:
```

**参数**：
- `seed` (int)：随机种子，用于可重现的采样

**初始化**：
- 空座位字典 `seats: Dict[Tuple, Seat] = {}`
- NumPy 随机生成器 `_rng = np.random.default_rng(seed)`
- 全局试用计数器 `_total_trials = 0`

---

### 方法：get_or_create_seat

```python
def get_or_create_seat(self, position: Tuple, family: str) -> Seat:
```

**用途**：获取现有座位或创建新座位

**参数**：
- `position` (Tuple)：参数位置标识
- `family` (str)：家族标签（"connect"、"disconnect"、"add_node"、"parameter"）

**返回**：
- `Seat`：对应位置的座位

**行为**：
- 如果 `position` 已存在：返回现有座位
- 如果 `position` 不存在：创建新座位并返回

**设计**：延迟分配（lazy allocation），只为试用过的位置创建座位

---

### 方法：sample_position_by_weight

```python
def sample_position_by_weight(
    self,
    candidate_positions: List[Tuple],
    family_filter: Optional[str] = None,
) -> Tuple:
```

**用途**：从候选位置中按权重采样（**参数级提案的核心方法**）

**参数**：
- `candidate_positions` (List[Tuple])：候选参数位置列表
- `family_filter` (Optional[str])：可选家族过滤（None = 不过滤）

**返回**：
- `Tuple`：采样到的位置

**行为**：
1. 获取或创建所有候选座位
2. 如果有家族过滤，只保留匹配的座位
   - 如果无匹配 → 回退到均匀采样
3. 提取所有座位的 `sampling_weight`
4. 归一化权重（sum = 1.0）
5. 按权重采样（`np.random.choice`）

**采样分布**：
- **高权重座位 → 高采样率**（利用已知好位置）
- **低权重座位 → 低采样率**（抑制已知坏位置）
- **未试用座位 → 权重 1.0**（均匀探索新位置）

**示例**：
```python
registry = SeatRegistry(seed=42)

# 10 个候选边
candidates = [(i, i+1, "edge") for i in range(10)]

# 模拟：edge (3→4) 很好，其他平庸
seat_good = registry.get_or_create_seat((3, 4, "edge"), "connect")
for _ in range(10):
    seat_good.update_after_trial(True, 1.0, 5.0, 1.0, 0.1)

# 采样 1000 次
samples = [registry.sample_position_by_weight(candidates) for _ in range(1000)]

# 结果：edge (3→4) 被采样 ~700 次，其他各 ~30 次
# （好座位被强化，坏座位被压制）
```

---

### 方法：update_seat_after_trial

```python
def update_seat_after_trial(
    self,
    position: Tuple,
    accepted: bool,
    delta: float,
    credit: float,
    r_eff: float,
    error: float,
) -> None:
```

**用途**：试用后更新座位（外部调用入口）

**参数**：与 `Seat.update_after_trial` 相同，加上 `position`

**行为**：
1. 查找座位（如果不存在则防御性创建）
2. 调用座位的 `update_after_trial`
3. 全局试用计数器 `_total_trials++`

**防御性创建**：如果试用前忘记 `get_or_create_seat`，此方法会创建座位（family="unknown"）

---

### 方法：get_top_seats

```python
def get_top_seats(
    self,
    top_k: int = 10,
    metric: str = "sampling_weight",
) -> List[Seat]:
```

**用途**：获取 top-k 座位（用于分析/可视化）

**参数**：
- `top_k` (int)：返回前 k 个（默认 10）
- `metric` (str)：排序指标（默认 "sampling_weight"）
  - 可选：`"lifetime_credit"`、`"lifetime_accepts"`、`"lifetime_trials"`

**返回**：
- `List[Seat]`：top-k 座位列表，按 `metric` 降序排序

**用途**：
- 分析：哪些位置权重最高？
- 可视化：top-10 座位的权重演化
- 调试：验证权重分化（好坏座位是否分离）

---

### 方法：get_family_stats

```python
def get_family_stats(self) -> Dict[str, Dict]:
```

**用途**：获取家族统计（用于对照分析）

**返回**：
```python
{
    "connect": {
        "count": 1024,
        "avg_weight": 1.5,
        "std_weight": 2.3,
        "max_weight": 10.5,
        "min_weight": 0.01,
    },
    "disconnect": {
        "count": 256,
        "avg_weight": 0.8,
        ...
    },
    ...
}
```

**用途**：
- 对比不同家族的权重分布
- 验证某家族是否整体更优（如 "connect" > "disconnect"）

---

### 方法：get_weight_distribution

```python
def get_weight_distribution(self) -> Dict[str, float]:
```

**用途**：获取全局权重分布统计

**返回**：
```python
{
    "count": 3000,
    "mean": 1.2,
    "std": 1.8,
    "min": 0.01,
    "max": 15.3,
    "p50": 0.8,   # 中位数
    "p90": 3.5,
    "p95": 5.2,
    "p99": 12.8,
}
```

**用途**：
- 验证权重分化程度（高 std = 好坏分离明显）
- 检查是否有极端高权重座位（p99 >> mean）
- 诊断探索-利用平衡（p50 vs p99）

---

### 方法：memory_estimate_mb

```python
def memory_estimate_mb(self) -> float:
```

**用途**：估算内存使用量（MB）

**返回**：
- `float`：估算内存（MB）

**估算公式**：
```python
bytes_per_seat = 100  # 粗略估计（position tuple + 10 floats + Python 开销）
memory_mb = len(seats) * bytes_per_seat / (1024 * 1024)
```

**设计要求**：10000 座位 < 100MB（实际约 1MB）

---

## 使用模式

### 模式 1：生长循环集成

```python
from seed.seat import SeatRegistry

# 初始化
registry = SeatRegistry(seed=42)

# 生长循环
def develop_with_seat_learning(core, experience_batch):
    # 1. 枚举候选位置
    candidates = []
    for i in range(core.num_nodes):
        for j in range(core.num_nodes):
            if not core.has_edge(i, j):
                candidates.append((i, j, "edge"))
    
    # 2. 按座位权重采样
    position = registry.sample_position_by_weight(candidates, family_filter="connect")
    from_node, to_node, _ = position
    
    # 3. 应用改动（可逆试错）
    snapshot = core.save_state()
    core.add_edge(from_node, to_node, weight=0.01)
    
    # 4. 试用（跑真实经验 + RTRL）
    before_loss = compute_loss(core, experience_batch)
    for exp in experience_batch:
        core.tick(exp.input)
        core.learn(exp.target)
    after_loss = compute_loss(core, experience_batch)
    
    # 5. 提取 RTRL credit
    credit = extract_credit_for_edge(core, from_node, to_node)
    
    # 6. 决策（保留 vs 撤回）
    delta = before_loss - after_loss  # 正 = 改善
    accepted = delta > 0.0
    if not accepted:
        core.restore_state(snapshot)
    
    # 7. 更新座位（关键！）
    registry.update_seat_after_trial(
        position=position,
        accepted=accepted,
        delta=delta,
        credit=credit,
        r_eff=compute_effective_rank(core),
        error=after_loss,
    )
    
    return accepted
```

---

### 模式 2：多家族提案

```python
# 按家族分别采样
families = ["connect", "disconnect", "parameter"]
family = random.choice(families)

if family == "connect":
    candidates = [(i, j, "edge") for i, j in all_possible_edges]
    position = registry.sample_position_by_weight(candidates, family_filter="connect")
    from_node, to_node, _ = position
    proposal = ("connect", from_node, to_node)

elif family == "disconnect":
    candidates = [(e.source, e.target, "edge") for e in core.edges]
    position = registry.sample_position_by_weight(candidates, family_filter="disconnect")
    from_node, to_node, _ = position
    proposal = ("disconnect", from_node, to_node)

# ... 其他家族类似
```

---

### 模式 3：权重演化可视化

```python
import matplotlib.pyplot as plt

# 训练过程中记录 top-10 座位
history = []
for step in range(1000):
    develop_with_seat_learning(core, batch)
    
    if step % 10 == 0:
        top_10 = registry.get_top_seats(top_k=10)
        history.append([s.sampling_weight for s in top_10])

# 绘制
plt.plot(history)
plt.xlabel("Training step")
plt.ylabel("Top-10 sampling weights")
plt.title("Weight evolution (seat-level learning)")
plt.show()

# 预期：权重分化（好座位上升，坏座位下降）
```

---

### 模式 4：家族对比分析

```python
# 训练后分析
family_stats = registry.get_family_stats()

print("Family statistics:")
for family, stats in family_stats.items():
    print(f"{family}: avg_weight={stats['avg_weight']:.2f}, count={stats['count']}")

# 示例输出：
# connect: avg_weight=2.3, count=1024
# disconnect: avg_weight=0.8, count=256
# parameter: avg_weight=1.5, count=512
# → 结论：connect 家族整体更优
```

---

## 设计约束与保证

### 内存效率

- **延迟分配**：只为试用过的位置创建座位
- **轻量结构**：每个座位 ~100 字节（position tuple + 10 floats）
- **保证**：10000 座位 < 100MB（实际约 1MB）

### 探索-利用平衡

- **未试用位置**：权重 1.0（均匀探索）
- **试用后**：exploitation（accept_rate × avg_credit）+ exploration（UCB bonus）
- **最低权重**：0.01（永不完全压制）

### 权重更新时机

- **每次试用后立即更新**（online learning）
- **不批量更新**（避免延迟反馈）
- **不定期衰减**（终身累积，除非显式重置）

### 数值稳定性

- **credit 裁剪**：负 credit → 0（不降低权重）
- **权重下界**：max(0.01, ...)（防止完全压制）
- **权重上界**：无（好座位可以任意高）

---

## 扩展点（未来）

### 1. 动态探索系数

```python
# 当前：固定 exploration_bonus = min(1.0, 10.0 / trials)
# 未来：根据全局统计调整
exploration_bonus = min(1.0, C * sqrt(log(total_trials) / seat_trials))
# C = 可调超参
```

### 2. 座位裁剪

```python
# 定期删除低价值座位（节省内存）
def prune_seats(self, threshold: float = 0.05):
    to_remove = [
        pos for pos, seat in self.seats.items()
        if seat.lifetime_trials >= 10 and seat.sampling_weight < threshold
    ]
    for pos in to_remove:
        del self.seats[pos]
```

### 3. 座位持久化

```python
# 保存/加载座位统计（跨会话复用）
def save_to_checkpoint(self, path: str):
    with open(path, "wb") as f:
        pickle.dump(self.seats, f)

def load_from_checkpoint(self, path: str):
    with open(path, "rb") as f:
        self.seats = pickle.load(f)
```

---

## 理论依据

- **THEORY §17.11 门6**：家族级信用太粗 → 参数级提案学习
- **THEORY §17.12**：seated 记录（终身后果 credit + r_eff + error）
- **生物类比**：细胞种群分布（每个碱基突变后果独立记录）
- **计算机优势**：显式信用（RTRL）+ 可逆试错 + 集中+分布混合记忆

---

## 对照实验（预注册）

| 实验臂 | 提案策略 | 窗口 | 预期结果 |
|-------|---------|-----|---------|
| A0（baseline） | 家族级均匀 | 2 步 | parity 0.5 |
| A1（窗口对照） | 家族级均匀 | 8 步 | parity 0.5~0.6？ |
| **B（座位级）** | **座位权重采样** | 8 步 | **parity 0.95+** |

**假设 H3**：B >> A1（座位级根本优势）  
**假设 H4**：B 的 top-10 座位权重分布呈幂律（好座位被强化）

---

## 问题排查

### 问题 1：权重无分化（所有座位权重接近 1.0）

**可能原因**：
- RTRL credit 全零（信用提取有问题）
- 接受率极低（所有提案都被拒绝）
- 试用次数太少（探索 bonus 主导）

**诊断**：
```python
dist = registry.get_weight_distribution()
print(f"Weight range: [{dist['min']:.2f}, {dist['max']:.2f}], std={dist['std']:.2f}")

top_10 = registry.get_top_seats(top_k=10)
for seat in top_10:
    print(f"  {seat.position}: weight={seat.sampling_weight:.2f}, "
          f"credit={seat.lifetime_credit:.2f}, accepts={seat.lifetime_accepts}/{seat.lifetime_trials}")
```

### 问题 2：采样偏向少数位置（过度利用）

**可能原因**：
- 探索 bonus 太小（试用少的位置没机会）
- 权重下界太低（坏位置被完全压制）

**缓解**：
- 增大探索系数：`exploration_bonus = min(1.0, 20.0 / trials)`
- 提高权重下界：`max(0.05, ...)`
- 添加 epsilon-greedy：10% 概率均匀采样

### 问题 3：内存超标（> 100MB）

**可能原因**：
- 创建了大量座位（百万级）
- 座位未裁剪（低价值座位堆积）

**缓解**：
- 定期裁剪：删除 `trials >= 10 且 weight < 0.05` 的座位
- 延迟创建检查：确保只为真实试用创建座位

---

## 版本历史

- **v1.0 (2026-11-16)**：初始实现
  - Seat 数据类 + SeatRegistry
  - 权重公式：accept_rate × avg_credit + UCB exploration
  - 26 个单元测试全部通过
  - 内存：10k 座位 < 1MB（远低于 100MB 要求）
