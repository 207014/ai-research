# S4 首阶段裁决：lookup 草稿 L≈1（2026-09-30）

## 0. 裁决

**ngram-simple（n=4/m=32）在代码任务上 L≈1.04，零加速。lookup 路线对 40 t/s 目标无贡献，停止。**

## 1. 数据（磁盘为准）

| 条件 | 解码速度 |
|---|---|
| 无 draft（ngl24，通用 prompt，2 runs） | 1.70 / 1.52 t/s（均 finish=length） |
| 有 draft（ngram-simple，代码 prompt ×2） | 1.69 / 1.65 t/s（均 finish=length） |
| **L = 1.67/1.61 ≈ 1.04** | 与 1 无显著差异 |

decode 速度与内容基本无关（同模型同配置，权重带宽决定），prompt 不一致引入误差约 ±15%，不影响方向性结论（要的是 20，不是 1.2）。

原始数据：reports/s4-ngram-mini.json（draft 开）+ reports/s2-baseline.json（ngl24 无 draft 基线）。

## 2. 推理链

1. ngram-simple 是统计 lookup，无模型理解力；在短代码 prompt 上命中即少，verify 开销（本机 prefill 仅约 4 t/s）吃掉全部收益。
2. ngram-mod 未测（本机 OOM，见 S4 行注记）；即使能跑，同属 lookup 家族，上限同量级，不值得再烧一次 21GB。
3. 要 L≈20 只能靠 **draft 模型**（S5：小模型提案 + 27B 验证），手里没有 draft 模型。

## 3. 转向（需用户拍板，见 §4）

| 选项 | 内容 | 代价 |
|---|---|---|
| A | 批下载小 draft 模型（如 Qwen 4B 级，约 2-3GB） | 要网络批准；S5 按计划走 |
| B | 接受约 2 t/s，先用起来 | 外壳 S8/S9/S12 先行，速度以后提；40 t/s 目标冻结 |
| C | 继续 A1 提 base（不确定大） | base 从 2.0 提到 3-4 仍不够 L，治标不治本 |

## 4. 待决（升级条件，当面问）

1. 速度目标：坚持 40 t/s（→ 选 A，需批网络）还是先接受约 2 t/s（→ 选 B）？
2. 若选 A：批哪个 draft 模型下载（要网络）？
3. A1 内存工作：继续（后台）还是暂停？
