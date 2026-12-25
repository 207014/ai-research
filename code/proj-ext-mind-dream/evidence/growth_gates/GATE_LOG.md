# 生长效力信号门记录（落盘证据清单）

目的：把每一次信号门运行**原始输出**落盘，禁止只存在于聊天里的数字（总纲：独立复核只认落盘证据）。
每个 .txt 是当次运行的原始 stdout（Python -u，逐点输出），未经编辑。

## 器具（预注册，跑前固定）

- 脚本：`scripts/ab_curriculum.py`（与 `work/strip_seed/evidence/ab_curriculum.py` 同份）
- 课程：单遍 novel ASCII 流（seed/experience.py，每字节只见一次，背答案不可能赢）
- 三臂：frozen(lr=0) / no_growth / growth；同种子同步数同预算
- 主指标：留出 next-byte 逐位 9 通道符号准确率；次指标：整字节全对率
- **预注册门（跑前写死，不得事后改）**：
  - V 可行性：`no_growth_final >= frozen_final + 0.03`
  - G 非害：`growth_final >= no_growth_final - 0.02`
  - G+ 增益：`growth_final > no_growth_final + 0.02`（只有过 G+ 才允许声称"生长有益"）

## 运行记录

| 版本 | 日期 | 命令 | 原始输出 | 判定 |
|---|---|---|---|---|
| v3 | 2026-11-16 | `PYTHONPATH=. python -u scripts/ab_curriculum.py 0,1,2 1600 384` | v3_curriculum_1600x3.txt | V 3/3 PASS；G 3/3 PASS；G+ 0/3 |
| v4 | 2026-11-16 | 同上（+宽期限回收：到期即剪版本） | v4_reaping_1600x3.txt | V 3/3 PASS；G 2/3（seed1 −2.2pp FAIL）；G+ 0/3 |
| v5 | 2026-11-16 | 同上（+带数值提案） | v5_valueproposals_1600x3.txt | V 3/3 PASS；G 3/3 PASS（seed1 +0.3pp）；G+ 0/3 |
| v6 | 2026-11-16 | 同上（局部异步生长：局部上岗+在岗考勤+压力门控淘汰+探索地板） | v6_local_async_1600x3.txt | V 3/3 PASS；G 3/3 PASS（growth −0.5/−0.4/−0.8pp 均在非害界内）；G+ 0/3 |
| v7 | 2026-11-16 | 同上（C10 一体成型闭环：uid 局部 undo＋异步并发试用＋后果反事实裁决＋traceless 克隆提速） | v7_c10_async_1600x3.txt | V 3/3 PASS；**G 0/3（growth 三种子均塌到 bit=0.5762/byte=0.0，ng≈0.79/0.24）**；G+ 0/3 |

**v7 判读（C10 机制 vs 效力，分开记）**：
- **机制成立**：闭环真转（long_train 12000 步 EXIT=0，benef/neut/revert 真发生，prog_nodes 0→3，rules 涌现）；崩溃根治（uid 局部 undo 修 IndexError）；能续（probation 账本 JSON 安全，reload-settle 闸绿）；提速（后果反事实 traceless 克隆 2×，A 逐位不变）。175 新种子测试绿＋16 complete_model 闸（含 6 新 C10 闸）。
- **效力阴性（不硬凑）**：growth 臂三种子齐刷刷塌到 **bit=0.5762 / byte-full=0.0**（退化预测器），no_growth 学到 bit≈0.79 / byte≈0.24。**G FAIL＝生长帮倒忙**，非 G+ 0/3 的中性常态。
- **根因（遥测证据）**：long_train `revert=1 / benef=2 / neut=63`——后果信号（**单条经历 buf[-1]，eps=1e-3**）几乎把一切判成中性（A≈0），有害机制改动藏在"中性自由容量"里累积，选择律形同"全留"（12000 步仅 1 次撤回）。单经历信号太弱/太噪，分不出有害与中性；program/rule 机制改动非免费容量，中性累积即摧毁预测。
- **下一步（待 owner 拍板路线）**：强化后果信号（多经历平均／机制改动须有益才留／出生时基线避共适应混淆），非砍生长。

| v8 | 2026-11-16 | 同上（裁决改终身信用 window_credit＋机制多经历反事实＋机制须有益才留） | v8_lifetime_signal_1600x3.txt | V 3/3；G 0/3（growth 仍 0.5762，与 v7 **逐位相同**）；G+ 0/3 |
| v9 | 2026-11-16 | 同上（+RTRL 地板恒开 default_learning=True，护能力下限） | v9_floor_protected_1600x3.txt | V 3/3；G 0/3（growth 仍 0.5762）；G+ 0/3 |
| v10 | 2026-11-16 | 同上（+parameter 值改动也须有益才留，防中性漂移） | v10_strict_value_1600x3.txt | V 3/3；G 0/3（growth 仍 0.5762）；G+ 0/3 |

**v8–v10 判读（四代裁决规则 growth 臂逐位相同 ⇒ 塌缩与参数/机制留撤决策无关）＋决定性消融：**
- **消融（scripts/ablate_learning_program.py，去掉 learning_program 腿）**：growth-no-LP 留出 bit＝**0.7189/0.7946/0.7189**（seed0/1/2），vs 带 LP 0.5762、no_growth 0.794/0.793/0.781。**去掉 learning_program 腿学习即恢复到≈no_growth（seed1 过 G）** ⇒ **learning_program 腿是塌缩主因**。
- **机制铁证**：保留的自改学习程序首行 `learn.default=0` 关 RTRL，且 `set.0..set.17` 每步用错误梯度（sigmoid delta）覆写 18 个 prediction_bias 槽，与 RTRL 对抗 ⇒ 比特位学习被摧毁（塌缩不动点 bit≈0.5762＝present 通道学会＋比特≈随机）。
- **为何选择律拦不住（根本）**：后果信号基于**训练误差**（单经历/多经历/学习滚动皆然），粗糙学习程序**过拟合训练缓冲**（降回放训练误差）却毁泛化 ⇒ 后果判它有益/中性而保留。**这是选择层的"误差降≠学会"**：后果奖励记忆（训练拟合）而非学习（泛化）；单遍训练无留出数据可区分。
- **已修真实缺陷**：RTRL 地板恒开（learn.default 不可关，test_learning_program_cannot_disable_floor 守护）；参数/机制须有益才留；学习滚动反事实。但**泛化对齐的后果信号**未解（需留出/未来数据或限制 learning_program 破坏性覆写）。
- **待 owner 拍板**：A 泛化后果（留一段流做验证／未来字节误差）；B 护参数完整性（learning_program 的 set.{slot} 不可破坏性覆写已学参数，能力下限延伸）；C 组织级长跑观察涌现。证据 v8/v9/v10 + 消融。

## 版本与账目说明（回应 2026-11-16 核查）

1. `58c0745` 提交信息里的 "135 passed / G 2/3 / seed1 −2.2pp" 记录的是 **v4 时代**的状态（提交发生在 v5 运行之前）。v5 的数字来自当次运行输出（本目录 v5 文件），此前未落盘导致无法独立复核——本次已归档。
2. "137 passed" 是**局部异步改造后**的当前测试数；135 是 v5 时代的测试数。两者都真，但版本不同，报告时必须带版本。
3. 此前对话中引用的"60/60 次试验 Δ 全部低于阈值"来自当时诊断脚本的 stdout（未落盘）；核查方在 `SEAT_LEARNING_IMPLEMENTATION_REPORT.md` 里找到的 "60/60" 是当时的测试通过数，纯属撞名。该诊断结论（24 条经历窗口下短窗 Δ 统计功效不足）仍成立，但作为证据必须在落盘后引用——后续诊断输出同样归档到本目录。
4. 日期笔误：本日 = **2026-11-16**；代码注释/提交信息里误写 2026-11-17 已就地更正（历史提交信息不改写，此处存照）。

## 纪律

- 跑期间/跑后改码作废：每份输出对应其启动时的代码版本。
- 阴性不硬凑：G+ 未过就写"未证"，不写"有益"。
- 误杀率（预注册，待组织级长跑）：被回收结构里，在"不回收"平行臂中到运行结束终身信用>0 的比例。不做主观"事后追认"。
