# M5 理论冻结后的实现前勘误

日期：2026-10-31  
基准：tag `m5-theory-frozen` / commit `df2f378`  
性质：**任何 M5 运行结果产生以前的自洽性修正，不由实验结果驱动。**

## 1. nascent 必须进入物质和能量账本

冻结文档 P1 早期文字写成：

```text
M_total = free matter + active matter
E_total = resource + active stored energy
```

但同一冻结设计已经规定：construction start 时先占用一个物质量子并把 seed energy 放入 nascent unit。

因此账本必须是：

```text
M_total = sum free_matter + m0*(N_active + N_nascent)
E_stored = sum_active e_i + sum_nascent e_i
```

否则 construction start 会在账面上凭空丢失物质/能量。这是代数自洽性问题，不需要实验才能发现。

## 2. bond 不存在“端口”状态

总门禁曾把 bond 写成：

```text
(存在, 强度, 静止长度, 两端局部端口)
```

reaction-v2 的冻结设计并没有定义 port 状态；bond 只通过 unit-level `surface_signal / affinity / energy_potential` 耦合。

因此删除“端口”一词，bond 的持久物理状态保持：

```text
(存在, 强度, 静止长度)
```

不能为了文档中一个多余名词再引入新的端口机制。

## 3. 结构复制误差概率必须形成合法分布

M5 第一版每次 construction 最多选择一种结构复制误差：insert / delete / duplicate / none。

所以必须有：

```text
p_insert + p_delete + p_duplicate <= 1
```

剩余概率是 none。point error 仍按每条真实复制 instruction 独立发生，不属于这个互斥分布。

以上三项从本勘误起属于 M5 正式实现门禁；`m5-theory-frozen` tag 保留不移动，用于保留审计历史。
