> **历史档案 · 非现行入口。** 旧剥离评审合同；不作为本轮运行或能力放行条件。 唯一现行入口：[README.md](../README.md)。

# Strip 施工审查判据（批评 89eac663 制定，主落档）

来源：批评 Phase0/1 备审清单（2026-11-16）。依据 STRIP_TO_SEED_ORGAN_PLAN §3/§4、MINIMAL_SEED_PLAN §3/§4、AGENTS.md:16/59-66/70、INCIDENT_2026-11-16 §5。每 Phase 交付后主送批评按此正式审。**读码推理优先；数值对拍/oracle 是读码无法确定的事实才跑；对拍走真实调用路径；失败名以 pytest 汇总为准；独立核码不照单全收。**

## A. Phase0 学习有效性 oracle 怎样算绿（硬闸）

**A1 任务必含两类（防回声/防假阳）**：
- ① **合取/parity**（远端信用下限，纯局部学不出）：n-bit parity（建议 3-bit，8 模式，训练 6 留出 2；或 2-bit 学会后测 3-bit 泛化）。从零训练后留出全对率≥预注册阈（建议 100%）；不学习对照≈50% 随机。**禁止 train=test 无留出。**
- ② **序列预测**（下一真实输入非回声）：喂确定性序列（算术 a+b 或字符序列），靶=下一 token。**禁止"预测当前字节"回声任务。**

**A2 绿判据（三条同时满足，缺一即红）**：
- (a) **不学习对照**：同任务同输入、冻结参数（lr=0）的种子，留出全对率=基线；学习种子须显著高于对照（预注册阈，如 parity 学习≥95% vs 对照≈50%）。对照必须真冻结参数，不是换架构。
- (b) **留出零污染＋全对率**：训练/留出不重叠；报留出逐题/逐字节**全对率**，不是 MSE/loss（误差降≠学会，伙伴实测 0.544 误差但全对 16.9%）。
- (c) **学习曲线**：留出全对率随步数上升（预注册收敛），非单点。

**A3 统计诚实**：≥3 seeds 报胜数/均值/方差；判据跑前预注册＋sha 封存，跑后不改阈/不换任务；阴性保留。

**A4 停止**：oracle 红（学习不显著>对照 或 parity 学不会）＝学习/远端信用坏→停、读码修、不硬推不放宽凑绿。

## B. Phase1 种子核提取后哪些律必须等价（逐条对拍）

- **B1 RTRL 迹递推（最易悄悄弄坏）**：数学逐字等价 E_row[k](t)=phi'_k*(direct_k(t)+Σ_j J_kj*E_row[j](t-1))，J_kj=(kappa+gate_k)*δ_kj+w_{j→k}。四族 direct：edge=x_s(t-1)@target；input=o_c(t)@target；gate=o_c(t)*x_i(t-1)@target；bias=1@target。phi'=default(1-state²)/VM 程序 0。kappa=state_decay。**验证**：提取后 seed 核 vs 旧 mind_seed 核，同种子同输入同参数同步数，四族迹数组**逐元素对拍**（wide 路径逐位相同；plain 快路径带内逐位相同）。layout 错时能跑、误差也降、只是降得不对——必须数值对拍＋oracle 双闸。**wide 量程**：构造 E 到 2^200/2^1100，wide 不 inf 不丢位（f64 会 inf）；不能换 plain f64。迹对拍不一致→停、查 layout/递推顺序。
- **B2 state_step 前向**：activation=bias+decay*prev+Σw*prev_src+drive+gate*prev；tanh；VM 节点跑程序；一次 Clock 一次前向。验证：同输入同参数提取后 vs 旧核 node states 逐位相同。
- **B3 远程信用权重更新**：Δw=lr*迹*误差（credit_clip 有界）；读出直接相加/按局部误差不按置信度加权。验证：同反馈提取后 vs 旧核参数增量逐位相同。
- **B4 探索地板**：_choose_actions 含探索（exploration 基因可改写）非纯 argmax。验证：贪心冻死任务对照——有探索学会、纯 argmax 冻死。
- **B5 离散身份保真**：符号/码点不过 tanh 饱和。验证：不同码点输入身份可区分不塌缩。
- **B6 生长语法＋选择/保留律＋耦合生长律四机制**：next_rewrite 全族；选择/保留律在种子内（自监督 A=预测误差差，不靠教师合同）。四机制显式落：①后果即信用（Δ 塑造提案计算本身）②选择≠分化（中性出生不占串行 trial 槽、自由容量并行）③压力门控诚实遗忘（宽裕留中性/硬压力剪最低终身贡献/护 r_eff>1 记忆载体）④终身后果差异（credit+r_eff+error 非即时）。验证：生长 A/B（同经历同预算允许 vs 禁止）留出集比，**生长净不有害**（rewrite 后 oracle 不退化或改善非 churn）；r_eff>1 双稳节点不被即时低 credit 误剪。
- **B7 最小身份＋参数槽**：node/edge 单调 id＋有序参数槽。验证：add_node/connect 后迹迁移正确或按协议零初始化；学习程序 set.i 寻址正确。

## C. 可移除验证（事故§5 硬标准，贯穿）

- Phase1 种子核**无 runtime 无持久化**跑 oracle 绿＝学习自包含证明（拿掉壳仍学得会合取）。
- 续得上：存盘→重启→续 N 步 vs 不中断对照一致（Phase3 硬门；Phase1 存档须含 nodes/edges/params/迹/step/RNG）。
- 长得出：生长 A/B 净有益（无壳编排，种子自决）。
- 停止：拿掉壳种子学不会＝依赖倒置未修→停。

## D. 红线（每 Phase 必查）

- 唯一实现：seed/ 新包，旧 mind_seed/ 只读参考，不并存两套活跃实现；import 图检查 seed/ 不 import gate/checkpoint/credit/history/ledger/future/cow/合同。
- 壳不编排：生长决策在种子内（growth_inputs/next_rewrite 自决），壳只给经历+心跳+存盘。
- 能力下限不被砍（远端信用/探索/继承/离散身份/统一可关联/结构化信用泛化）。
- 薄边界非脚手架（真实效应薄边界可移除，被动直通）。
- 完全体：全生长族运行，不跑受限模式验收。

## E. 提前提醒（非阻塞）

① oracle 的 parity 任务必须有真留出集（n-bit split 或跨 n 泛化），别 train=test；② B1 迹对拍是 Phase1 最易悄悄弄坏处，务必数值逐元素对拍＋oracle 双闸，不能只看误差降。
