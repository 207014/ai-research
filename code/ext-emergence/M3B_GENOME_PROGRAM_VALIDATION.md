# M3B 开放 genome 最低层反应语义验收

日期：2026-10-31  
分支：`m3-open-genome`  
前置冻结点：`m3a-open-genome-carrier` (`6a308b1`)

## 1. M3B 做了什么

M3A 只让遗传描述可以变长/变短，但 word 还是不透明数据。M3B 给每个 32-bit word 一个**最低层、无记忆的局部反应语义**：

```text
destination += gain * tanh(source + bias)
```

word 编码：

```text
bits  0..4   source channel
bits  5..9   destination channel
bits 10..17  signed gain / 8
bits 18..25  signed bias / 32
bits 26..31  保留；当前无语义
```

没有 `NEURON`、`MEMORY`、`ATTENTION`、`PLAN`、`LANGUAGE`、`COOPERATE`、`SLEEP` 等高级 opcode。

## 2. 当前允许读取什么

只读**当前一步**能局部得到的物理量：

```text
0   常数 1
1   当前格资源
2   当前格损伤
3   当前格自身 marker 浓度
4   自身当前能量
5   资源 x 梯度
6   资源 y 梯度
7   自身 marker x 梯度
8   自身 marker y 梯度
16..23  本步 scratch[0..7]
24..27  本步已经累计的动作输出
```

其他 source id 当前读 0。

## 3. 当前允许写什么

只写：

```text
16..23  本步 scratch[0..7]
24      move_x 增量
25      move_y 增量
26      uptake 的 log multiplier
27      emit 的 log multiplier
```

其他 destination id 是 no-op。

这意味着 genome 可以用任意长的 word 顺序重复利用 8 个 scratch 槽进行组合计算，但不能凭空调用“记忆”“规划”等模块。

## 4. 为什么 scratch 不是记忆

`program_scratch`、`program_move_*`、`program_u_log`、`program_emit_log` 在**每一步 eval 开头全部清零**，而且不进入 checkpoint。

专项测试：

1. 第一步 genome = `CONST -> scratch0 -> move_y`，输出非零；
2. 第二步把 genome 改成只剩 `scratch0 -> move_y`；
3. 第二步 `move_y == 0` 且 `scratch0 == 0`。

因此过去一步的 scratch 不会进入未来。跨时间内部状态严格留给 M4。

## 5. 动作仍受原物理约束

### 移动

程序输出加到已有趋化速度后，最终仍受 `v_max` 限制。

### 摄取

程序输出只生成正值倍率：

```text
uptake_scale = exp(clamp(output, -4, 4))
```

最终需求仍受 `absorb_cap` 限制。

### 分泌

程序输出同样只生成正值倍率：

```text
emit_scale = exp(clamp(output, -4, 4))
```

实际分泌成本按同一倍率增加，所以“多分泌”不是免费能力。

### 计算

已有接口：

```text
genome_exec_cost_per_word * genome_len
```

每步对有效 genome word 收计算成本。当前默认值仍为 0；正式长期进化值在 M3C 用预先写明的尺度扫描确定，不在 M3B 拍脑袋固定。

## 6. 专项验收

`tests/gpu/test_genome_program.py`：**11/11 PASS**。

覆盖：

1. `genome_program_enabled` 必须依赖开放 genome；
2. word encode/decode 精确；
3. 长度 0 程序动作输出全零；
4. `CONST -> move_x` 真正改变位置；
5. `CONST -> scratch -> move` 可以顺序组合，反序结果不同；
6. scratch 下一步清零，不是记忆；
7. genome 能调制 uptake，但不能越过 `absorb_cap`；
8. genome 能调制 marker emission，且更多分泌支付更多成本；
9. 执行成本与有效 genome 长度成正比；
10. 同 seed 程序世界逐位确定；
11. 带程序 checkpoint 恢复后与连续运行逐字节一致。

## 7. 全量回归

```text
M3B specialized: 11 passed
GPU suite:        29 passed
CPU/main suite:   25 passed, 7 skipped
```

默认关闭 M3B 时，旧 CPU/M1/M2/M3A 路径没有回归失败。

## 8. M3B 能说明什么

现在不同的可遗传 word 序列已经能够产生不同的**即时局部行为**，而且这些序列可以插入、删除、重复、增长。

所以项目已经从：

```text
固定 5 个旋钮只能调数值
```

推进到：

```text
可变长遗传描述
→ 顺序组合局部计算
→ 调节真实物理行为
```

但它仍然没有跨时间内部状态，因此还不能形成真正的历史依赖计算/记忆。那是 M4。

## 9. 下一步：M3C

M3C 不增加新 opcode。它只做两件事：

1. 用透明、预先声明的尺度扫描确定非零的 genome 复制成本与执行成本；
2. 确定结构突变频率，使遗传描述既能探索更长/更短结构，又不会因为突变风暴失去可遗传连续性。

M3C 通过后，M3 才正式收官，然后进入 M4：开放的跨时间内部状态 + 可构造的持久外部世界。
