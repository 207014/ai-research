# T1-G6 独立复算报告（第三方复核，不复用 `cno_runtime.t1` 判定逻辑）

- 复核对象：`receipts/t1_calibration.json`（提交 `511e54f`，实现提交 `c8fe4bd`）、`manifests/T1_manifest.json`（revision 11）
- 判定权：全部数字由 `work/verify/t1-g6/` 下我方脚本算出，只 import 标准库，不 import `cno_runtime.*`
- 被测文件只读；本报告由 `independent-verifier` 写，Lead 授权落在 `receipts/`

## 一、逐条判定

| # | 条目 | 判定 | 我的数字 |
|---|---|---|---|
| 1a | `implementation_hashes` 与实际 sha256 | **一致（8/8）** | 8 个文件在 `c8fe4bd` 下用 `git show` 取字节，逐字节等于 manifest 预注册哈希；无多余、无缺失 |
| 1b | `spec_digest` 可复算 | **一致（但需选对子键）** | `23d5d5b1…f6f0` 复算成功，唯一可行配方：`{world, evaluation_mode, thresholds, statistics, arms=arms.arm_ids, visibility}` + `sort_keys=True, separators=(",",":"), ensure_ascii=False, 无结尾换行`；2400+32 变体中只有这一种命中 |
| 2 | 四 floor 与 gap | **一致** | learning `0.567623910014152`、no_next/frozen `0.6931471805599453`、perfect `0.5004024235381879`、gap `0.12552327054579`、`weight_sum=1.0`、`cells=128`；w=1..5 全序列亦逐位复现 |
| 3 | 四臂 Δ / 半宽 / C0 / C4b | **一致（半宽无法判定）** | 自跑 3 seed×2048 episode×96 步；`tail_ce` 与 receipt 最大偏差 `9.6e-5`（容差 ±0.002）；Δ_no_next `0.125280`、Δ_frozen `0.125087`；C0 四臂全在 ±0.005 内；C4b TV `0.0070`、`mean|Δe|=0.00095~0.00163`，两项均 PASS。**半宽**：只有 3 seed，sd `3.0e-5/4.7e-5`，报不了 25-seed cluster bootstrap 的 `0.000023` |
| 4 | 平凡构造必须 FAIL | **一致（5/5 FAIL）** | 正对照批准确率 `1.0000`；`fixed_lookup 0.496`、`first_order_echo 0.500`、`memory_online_lookup 0.504`（全历史键）、`prewritten_parity_accumulator` acc `1.0` 但经验依赖 `0/256`、冻结读数不变、`extra_field_negative_control` 触发白名单异常 |
| 5① | 仪器 PASS 但没学到动作信息 | **存在反例（已定位边界）** | 预写 `r(cell)` 的查表臂：`e_cond=0.5676239100`（与 floor 逐位相等）⇒ C0/C4/C6/C4b **全部 PASS**，但它一步也没学。见下节 |
| 5② | receipt 与原始数据是否相符 | **未发现不符** | 3 seed × 4 臂 × 2 世界共 24 个 `tail_ce` 点，最大偏差 `9.64e-5` |

## 二、与 receipt 的对照表

| 量 | receipt | 我方独立值 | 差 |
|---|---|---|---|
| known_positive Δ(no_next) | 0.125323 | 0.125280 | −4.3e-5 |
| known_positive Δ(frozen) | 0.125144 | 0.125087 | −5.7e-5 |
| null |Δ(no_next)| | 0.000180 | 0.000174 | −6e-6 |
| C4b max TV | 0.008090 | 0.007003 | −1.1e-3（都 ≪ 0.05） |
| C4b mean\|e_cond(rand)−e_cond(learn)\| | 0.000415 | 0.000954 ~ 0.001633 | 偏大 2–4 倍（都 ≪ 0.01，且 receipt 是 25 seed 均值） |
| 半宽 | 0.000023 | 3-seed 参考 ~5e-5 | 口径不同，不比较 |
| 预注册 floor / ln2 / gap | 0.5676239100 / ln2 / 0.1255232705 | 逐位相同 | 0 |
| `tail_ce` 24 点最大偏差 | — | 9.64e-5 | ≤0.002 ✔ |

## 三、两条补充结论

### ① `positive_control_valid: false` 已查明 —— 是 (a)，我自己的 bug

原因：我的正对照 `observe()` 忘了把 `x` 追加进 `window`，于是 `len(window)>=8` 永不成立，读出表从未写入，`act()` 全靠默认 0 ⇒ 批准确率 `0.5000`。修正（`observe` 末尾 append）后正对照批准确率 **`1.0000`**。

**结论：不是 (b)。**K10 任务在我的派生下完全可学：`h=parity(8)`，噪奇偶流 `P(x_{t+1}=parity)=0.9`，以 `h` 为键学出的读出表把两类都判对，批准确率 1.0。先前那个 0.5 只反映我的测量缺陷，不代表协议有问题。

顺带一个真发现：`memory_online_lookup` 的 FAIL **依赖键粒度**。按"全部历史"建键（规范读法）批准确率 `0.504`；若只按 8 位窗口建键，则到 `0.8516`，超过 0.6/0.75 阈值 ⇒ **会漏检**。即"平凡构造必 FAIL"并非该构造族的稳健性质，而是键粒度选择的产物；建议把键粒度写进冻结文本。

### ② 反例：C0 挡得住"用错特征"，挡不住"预写答案"

用同一个 128 格评价网格，把三个"假学习臂"塞进 C0（|e_cond − learning floor| ≤ 0.005）：

| 假学习臂 | e_cond | C0 | C4 |
|---|---|---|---|
| 预写 `r(cell)` 查表（零学习） | 0.5676239100 | **PASS**（gap 0.0） | PASS（+0.1257） |
| 泄漏臂（预测前偷看 `o_{t+1}`） | 0.0000000000 | **FAIL**（−0.5676） | PASS |
| 只用观测模式（无 `a_{t+1}`，= no_next 信息集） | 0.6933612402 | **FAIL**（+0.1257） | FAIL（0.0） |

- "学习臂只用观测模式、没用到 `a_{t+1}`" **被 C0 明确挡住**：那个信息集的读数只能是 `ln2`，与 learning floor 差 0.1255 ≫ 0.005。
- 泄漏（偷看下一步）也被 C0 挡住（双向门）。
- **但 C0 挡不住预写正确答案**：`e_cond` 恰好等于 floor，C0/C4/C6/C4b 全过。所以"是否真的学到动作信息"不能由 C0/C4 这一组证明，只能由 K5（两组经验使动作不同）/ K6（冻结回退）与 `prewritten_parity_accumulator` 这类负控来排除 —— 我实测该构造经验依赖 `0/256`、冻结读数不变，确实必被 K5/K6 检出。**这是仪器能力的边界，不是 receipt 的错误**，但冻结文本里应显式写明"PASS 只证明条件熵达到 floor，不证明学到了动作信息"。

## 四、manifest / docs 内部矛盾（不影响本 receipt 的数值，但需修）

1. `world.training_action_streams` 说 learning/no_next/frozen 共用 `P=0.5`、`random_action` 用 `P=0.7`；`arms.arm_notes` 却写 learning `P=0.7`、random_action `P=0.5`（旧 v7 文本）。
2. `world.exact_converged_entropies_nats.gap_over_threshold = 12.55` 与 `thresholds.C4_threshold_nats = 0.08` 冲突；按 0.08 应为 **1.57×**（12.55 = gap/0.01，是旧阈值残留）。
3. `docs/T1理论关卡.md:267` 仍写 learning `P=0.7`；`docs/T1-G4.1口径修订.md:36` 的 v7 表同。
4. `receipts/t1_calibration.json` 的 `implementation_hashes` 是**路径清单**（无哈希值），因此"与 receipt 比对哈希"在口径上不成立；我改用 manifest 的预注册哈希表比对（8/8 一致）。建议 receipt 里直接带上哈希表。

## 五、我未覆盖的部分

- 只跑 3 seed（0/1/2）；**25 seed 的 cluster bootstrap、C7 半宽、5% 分位未复算**。
- 动作流 / 环境 RNG 的 `(seed, step)` 派生算法 manifest 未逐字绑定，我用自有 RNG（shared `P=0.5`、random `P=0.7`）。floor 与训练流无关，只有 O(1/N) 的 Laplace 罚项受影响，实测偏差 ≤1e-4，但我**没有逐位复现你们的流**。
- 未跑 K1–K4、K7–K10 连续性/回放/子块/digest 全套；未跑 checkpoint/REPLAY=0。
- 未复算 C1/C2/C5/C8，未跑 K10 选择任务（`w=8 ⇒ conf=0`、`w=3 ⇒ conf>0`）。
- `criteria[].detail` 是自报字符串，我只核对了其中的数字，无法核对它是否由原始文件重算。
- 未核 `511e54f` 的提交图/时间戳与 `c8fe4bd` 的先后关系（只核了内容哈希）。

## 六、复跑方式

```
cd D:\嵌合\work\verify\t1-g6
python recompute_hashes.py      # -> hashes.json（哈希 8/8 + 六段存在性）
python spec_digest_search.py    # -> spec_digest_search.json（2400 变体，0 命中）
python spec_digest_confirm.py   # -> spec_digest_confirm.json（arms.arm_ids 口径命中）
python recompute_floors.py      # -> floors.json（四 floor + w 序列）
python recompute_arms.py        # -> arms.json（4 臂 × 3 seed × 2048×96）
python trivial.py               # -> trivial.json（5 类平凡构造）
python counterexample.py        # -> counterexample.json（假学习臂 + per_seed 对账）
```
