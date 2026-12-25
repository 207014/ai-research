# S5-MTP 裁决：机制健康，硬件不答应（2026-10-01）

## 0. 裁决

**draft-mtp 已啮合（图里有 mtp 节点，13 轮 draft，接受率 0.35），但净速度 1.48 < 1.61。MTP 路线对速度无贡献，停止。**

## 1. 数据（磁盘为准）

| 条件（ngl24，同 prompt） | 解码速度 |
|---|---|
| 无草稿（非 MTP 版） | 1.70 / 1.52（均值 1.61） |
| draft-mtp（n-max=8） | 1.43 / 1.53（均值 1.48） |
| **L** | **约 0.9** |

日志铁证（verbose）：draft acceptance = 0.35052（34/97），mean len = 3.62，
13 轮里 11 轮接受了点东西——草稿在干活，但每轮 verify+draft 生成的开销（约 5–6 个 token 成本）
超过了接受的 3.6 个 token。净亏。

原始数据：reports/s4-mtp.json + llama-mtp.log.err（$env:TEMP，已归档关键行于此）。

## 2. 结构性结论（整个推测家族）

本机 prefill 约 4 t/s、decode 约 2 t/s（只差 2–3 倍；快卡上差 50–100 倍）。
推测解码赚钱的前提是 verify 近乎免费——这里 verify 是全上下文前向（CPU 层 + 内存 KV），
贵到吃掉全部收益。**该结论对 ngram/4B/MTP/EAGLE/Lookahead 一视同仁**
（都要付 verify-per-round；EAGLE 例外可能：draft 成本极低，若接受率极高或可抹平，
但需训练，未测）。

## 3. 转向

| 路线 | 状态 |
|---|---|
| ngram（V-S9） | 死（已测） |
| 4B 草稿（V-S2） | 死（已测，文件已删） |
| MTP（V-S8） | 死（已测，机制健康但硬件墙） |
| Lookahead（V-S5） | 活（无模型成本，以后顺手一测） |
| REST（V-S6） | 活（需实现） |
| EAGLE（V-S7） | 活（需训练，大工程，需拍板） |
| MTP 版 GGUF（24GB） | 当主模型与现版 parity（同权重+白送头，略慢略大）；留删待用户一句话 |
