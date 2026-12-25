# M3A 开放遗传载体验收

日期：2026-10-31  
分支：`m3-open-genome`  
前置冻结点：`m2-longrun-validated` (`7fd976c`)

## 1. 这一步做了什么

M3A 没有给遗传信息任何“神经、记忆、语言、计划”语义，只增加一个不透明、可变长的 32-bit word 序列：

```text
genome_words[0 : genome_len]
```

每个生命可以有不同长度。复制时支持：

- 原样复制；
- 单 bit 点突变；
- 插入一个 word；
- 删除一个 word；
- 复制一个连续片段；
- 信息复制成本 `genome_copy_cost_per_word * genome_len`。

工程上用 `genome_max_words` 预留显存；它是机器容量，不是“生命最多只能有多少基因”的世界规则。

M3A 默认关闭。`open_genome_enabled=False` 时继续走原 M1/M2 路径。

## 2. 专项验收

`tests/gpu/test_open_genome.py` 最初 10 项通过；在 M3C 正式出结果前又补了 1 项完整 32-bit 插入熵回归，现共 11 项：

1. 默认关闭时 `genome_len=0`；
2. 无结构突变时子代逐 word 精确复制父代；
3. point mutation 恰好翻转一个 bit；
4. insertion 让长度 +1；
5. deletion 让长度 -1；
6. segment duplication 增长长度，且新增内容来自父代连续片段；
7. genome 复制成本可以阻止付不起复制成本的分裂，不产生负能量；
8. 同 seed 的开放 genome 世界逐位确定；
9. 结构突变实际产生了比初始长度更短和更长的后代；
10. checkpoint → 新引擎恢复 → 继续运行后持久状态逐字节一致，包括 genome；
11. insertion 的随机 word 使用完整 uint32 整数 hash，低 8 bit 不会被 f32 精度系统性抹零。

结果：

```text
11 passed
```

### M3C 前修正：随机插入 word 的低位熵

M3C 协议冻结后、任何 M3C 结果运行前，发现第一版 insertion 用：

```text
f32_hash01 * (2^32 - 1) -> uint32
```

生成随机 word。由于 f32 只有约 24 bit 有效精度，这会让 32-bit 整数的低约 8 bit 系统性丢失；而 M3B 恰好把最低 10 bit 用作 source/destination，因此会人为缩小可进化反应空间。

已改成纯整数 `_hash_u32_full(seed, step, child_slot, channel)` 直接生成完整 uint32，不再经过浮点。新增回归用 16 个独立 insertion 样本检查低 byte 以及 source/destination 多样性。这个修复发生在 M3C screen **之前**，所以没有根据实验结果调参或事后修结果。

## 3. 过程中发现并修掉的底层问题：Vulkan 浮点 atomic 非严格确定

最初专项验收出现 8/10：遗传序列本身逐位一致，但完整物理状态有极小差异，例如：

```text
energy max |Δ|   = 1.49e-8
position max |Δ| ≈ 1.9e-6
resource max |Δ| = 5.96e-8 ~ 1.19e-7
```

控制实验把 `open_genome_enabled=False`，同样的小型高繁殖世界仍出现同数量级差异。因此原因不是 M3 遗传变异，而是原 GPU 路径里的 f32 `atomic_add` 累加顺序由 Vulkan 调度决定。

为了不让长期进化在 crash/restart 后因为最后几位浮点差异逐渐分叉，M3 开放模式改用确定性归约：

```text
marker 分泌：按粒子槽位升序
每格吸收需求：按粒子槽位升序
资源→粒子能量转移：按粒子槽位升序
```

旧 M1/M2 默认路径不改，因此冻结结果不被重写；M3 开放模式使用确定性路径。

修复后：同 seed 完整 M3 测试逐位一致；checkpoint 恢复完整持久状态逐字节一致。

## 4. 回归

M3A 加入后：

```text
GPU suite: 18 passed
main suite: 25 passed, 6 skipped
```

说明默认关闭 M3A 时，现有 CPU/M1/M2 测试没有被破坏。

## 5. 性能探针

192 网格、1200 初始粒子、6000 槽位，warm-up 30 + 测量 200 步的一次短探针：

```text
M2 原 atomic 路径       ≈ 493 steps/s
M3 确定性归约路径       ≈ 540 steps/s
```

这是短测，不据此宣称确定性路径更快；只能说明当前规模下没有观察到灾难性性能损失。正式长期性能要在 M3B 接入后重新基准。

## 6. M3A 能说明什么、不能说明什么

已经解除的是：

> 遗传描述长度和结构必须永远固定为 5 个参数的限制。

现在生命可以继承并改变一串可增长/缩短的遗传信息。

但 M3A 的 word 仍然是**不透明数据**，暂时不会改变生命行为。因此它还不是完整 M3。

下一步 M3B：只给这些 word 最底层的局部物理语义，使更长/不同的遗传描述能够组合出新的局部响应方式；仍禁止 `NEURON/MEMORY/PLAN/LANGUAGE` 等高级答案。跨时间持久内部状态继续留到 M4。
