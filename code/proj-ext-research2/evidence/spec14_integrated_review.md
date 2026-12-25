# spec/14 集成实测独立核验（2026-11-27）

> 核验对象：主会话 `verify_semantic_candidate_integrated.js` 与 `semantic_candidate_integrated_final.log`。
> **最终结论（修正后）**：A/B/Prediction/MDL/Leakage 全门 PASS（合成最小可识别任务）；B 门 off-by-one 已按主规格修正并重跑确认。不证真实语义/组合/G2/G7。

## 1. 三方身份核验

- 源码 SHA256 `4a9ab22b85e9f1a263c5e7597ba40dafab3a9022081c590e619cfcf8aa7c6644`，与回执一致。
- 预注册 SHA256 `9a6b355aefa538156ca2504e2e04005bb603c602ccb5d7c4c3e58dfff1d7fc20`，与回执一致。
- 原始日志 SHA256 `bfd3d7aa11349aed81b83353d21def7dd1595795c984bc09c1c57a2f5a205e7f`（本核验计算，回执未给日志 hash）。

## 2. 通过的构造检查

- 数据可识别性：s1/s2×z1/z2 四格每 seed 非空；s3=[.5,.5] 训练/历史未见，surface span rank=2；query context 原型+噪声提供 z 信息，不是 one-hot z-ID。符合 spec/14 §4.1-4.2。
- 候选生成：history=train only；按预测 latent 选 top1/conformal set，再按 latent 倒排桶取事件；calibration/test 不入 history。无未来泄漏。
- A 门：mean latent/event recall/precision=.945，literal s3 recall=0；全集 precision=.500122，top1 gain=.444878，非平凡候选。
- B 门（测量装置部分）：mean coverage=.8956、min=.87、singleton=.9204、empty=.0796、mean size=.9204；非全集平凡覆盖。
- Prediction：部署 z 隐藏，semanticOutcome=Σ_z p(z|u)p(y|z)；mean NLL gain=.151716705，5/5 正。
- MDL：同一 16bit/参数+32bit 共享开销；semantic 240bit vs literal 96bit，mean net gain=.051903511，5/5 正。
- Leakage：calibration/test surface s3 不在 train/history；A/value 仅 train；校准标签仅定阈值；测试标签仅评测；设计秩5/5。

## 3. B 门实现偏差（已修正并重跑）

主规格 §10.2.5:4293 要求分位数水平：
`q_level = ceil((n+1)(1−α))/n`。

当前实现 `verify_semantic_candidate_integrated.js:229` 调用 `quantile(scores, 1−ALPHA)`，其 :173-175 索引为 `ceil(probability*n)−1`。

n=200、α=.1 时：
- 规格：`ceil(201×0.9)/200 = 181/200 = .905` → 0-based 索引 **180**
- 实现：`ceil(.9×200)−1 = 179` → 0-based 索引 **179**

首轮实现少取一个顺序统计量，阈值更保守、覆盖偏低；不会造成假 PASS，但 B 门数值不是主规格公式的精确结果。

**修正后核验（最终）**：
- 新源码 SHA `bb8a94d2db2d20bda38e0fcd8a6f93c1e65d8b3433ebd495f81939489023fa06`；新预注册 SHA `a115698d82809add05f45cf9a7241262541fcc6b0654bb6ee9e2300345cd9a35`。
- 源码 :229 已改为 `ceil((CAL_N+1)*(1−ALPHA))/CAL_N`，与 §10.2.5:4293 一致。
- 最终日志 `semantic_candidate_integrated_final2.log` SHA `7334170a1818987c680ea43ed0de60449fe17d1d4f6ed12ae78f61bcadfe361e`；旧 final.log 作废，仅保留过程证据。
- B 更新：mean coverage/recall/precision **.8994**、min **.874**、singleton **.926**、empty **.074**、mean|C| **.926**；全集 precision .500122、top1 gain .444878。

## 4. 最终判定

- A / B / Prediction / MDL / Leakage：**全门 PASS（合成最小可识别任务）**。
- A=.945/literal0；Prediction gain=.151716705（5/5）；MDL gain=.051903511（5/5）；设计秩5/5。
- 主规格 v2.21/#219 已同步，明确"合成机制 PASS，不是真实语义 A/B 能力 PASS"。
- 边界：不证涌现语义、真实语言候选、组合、G2/G7、生命或 通用智能。
