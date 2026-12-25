# 知识库总目录（INDEX.md）

> 本文件由 `python tools\kb.py build` 生成，**手改无效**；真源是同目录下的 Markdown 节点。
> 契约版本：v1.1 ｜ 生成时间：2026-12-25T22:33:48+08:00
> 节点 120 ｜ 边 197 ｜ 反向索引 197 ｜ 孤立节点 6 ｜ 断开边 0 ｜ 解析错误 0

## 全库统计

| 目录 | type | 节点数 | 出边数 | 入边数 | 孤立节点数 |
|---|---|---|---|---|---|
| `projects/` | `project` | 46 | 76 | 106 | 2 |
| `knowledge/` | `knowledge` | 35 | 60 | 34 | 1 |
| `experience/` | `experience` | 19 | 32 | 33 | 1 |
| `achievements/` | `achievement` | 10 | 13 | 6 | 0 |
| `decisions/` | `decision` | 10 | 16 | 18 | 2 |
| `archive/` | `archive` | 0 | 0 | 0 | 0 |
| `inbox/` | `inbox` | 0 | 0 | 0 | 0 |
| **合计** | — | 120 | 197 | 197 | 6 |

- 未读（`unread: true`）：1 ｜ 清理候选（`cleanup_candidate: true`）：6 ｜ 节点文件体量：1400160 字节
- 原料型卡（`material_only: true`，原料本体不进库、只存做法）：12 张：`ach-ws-droot-multimodal-sensor-training`、`ach-ws-dsh-upgrades-acceptance`、`know-ws-model-card-reading`、`proj-ext-corpus`、`proj-ext-droot-tmp`、`proj-ext-language-corpus`、`proj-ext-local-ai`、`proj-ext-mimo-mxfp4-vulkan`、`proj-ext-root-autodl`、`proj-ext-scratch-cni`、`proj-ext-weight-research-dump`、`proj-ws-zh-corpus`
  > `material_only` 与 `deletion_readiness` 回答**两个独立问题**（SCHEMA §8.6）：前者只管「要不要存原料」，后者管「能不能删原料」——不要合起来读，更不许因为「资料不进库」就判 `ready`。
- 边类型分布：`caused_by` 16、`contradicts` 10、`depends_on` 21、`derived_from` 42、`evidence_for` 47、`led_to` 30、`part_of` 1、`reused_in` 28、`superseded_by` 1、`supersedes` 1

### 删除就绪度（`deletion_readiness`，v1.1）

> 用户批删除时看这里（主口径 = `type: project`；其他类型只作补充）。**字段缺失时的默认语义是 `not-ready`**（保守优先，SCHEMA §9.1）；「未标注」单列，不并入 ready。

| 档位 | 含义 | 项目数（卡片声明） | 项目数（含缺省语义） | 占全部项目 |
|---|---|---|---|---|
| `ready` | 卡片自足，原项目可以删 | 3 | 3 | 6.5% |
| `partial` | 核心已留，但仍有东西只存在于原项目 | 31 | 31 | 67.4% |
| `not-ready` | 尚未提取，不能删 | 3 | 3 | 6.5% |
| `keep` | 不该删（仍在用 / 是唯一副本） | 9 | 9 | 19.6% |
| **未标注** | 未写 deletion_readiness，默认不能当作可删 | 0 | —（已计入 not-ready） | — |

- 项目节点 46 个；其他类型节点 74 个（补充口径，含缺省语义：ready 13 / partial 53 / not-ready 0 / keep 2，未标注 6）
- 高危路径（标 ready 即阻断级误判，§9.3）：C:/data/unique-corpus

## projects/ — `project`（46 条）

> 本节统计：节点 46 ｜ 出边 76 ｜ 入边 106 ｜ 孤立节点 2

- `proj-ext-alife` [ready] **D:\alife——只有 1 个文件的 M6 观测缓冲片段（与智能涌现的同名副本不同）** — 这个根只有 gpu/m6_observer.py 一个文件（3,938 B，sha256 70A43FC5…），已读完：M6 的只观测 GPU 打包缓冲，把已提交状态聚成少数连续数组以减少每帧传输；类注释明写"派生显示草稿、从不 checkpoint、从不被动力学读取"。注意 D:\智能涌现 下有同名但内容不同的副本（6,046 B）。（出 1 / 入 0）
- `proj-ext-bayesian-brain` [keep] **贝叶斯大脑（Brain3）——一个模型、一个 checkpoint、一条连续思想时间线** — Brain3（小梦）：唯一 Brain3BlockLM、唯一 checkpoints/brain3.pt、一条 ThoughtState 连续时间线；深度=内部 tick，事实在外部记忆，规则在权重。统一课程 BLOCKED（缺真实硬件回执）；6.40 GB checkpoint 是唯一模型本体、不能由卡重建 ⇒ keep。（出 2 / 入 3）
- `proj-ext-bendi-ai` [keep] **bendiAI —— 本地开发助手（外壳 + 可换脑子）** — 只做"买不到的外壳"（记忆/独立验证/治理/身份/上下文），把可替换的"脑子"（本地 Qwen3-4B Q6_K）插在上面；用 D/S/G/C/T/X 编号把设计与施工纪律钉死。3542 个源文件、78 份实验读数、真 git 历史。（出 3 / 入 2）
- `proj-ext-c-ai` [partial] **C:\c\AI——OpenClaw 克隆、小梦2 reports 快照、xiaomeng 成品 checkpoint** — C:/c/AI 2.7GB 三块：longxia=OpenClaw（github openclaw/openclaw）干净克隆 2.6GB（可重下）；小梦2/reports 199 文件 7.23MB 源码快照（已入 code）；xiaomeng成品/checkpoints/lm_ckpt_best.pt 19.9MB（已入 assets）。核心已入库。（出 2 / 入 0）
- `proj-ext-cft-test` [partial] **D:\cft_test——幻梦 的复制体续训验收目录（2026-11-05，20 文件 7.91 MB）** — D:\cft_test 是 D:\幻梦 验收复制体（20 文件 / 7,914,081 B）：receipt 记 selection_rule 因 machine_fuel=64 < 需 116 指令失败，phase1_stop=error、phase2 跳过、main_subject_unchanged=True；20 文件已全量入 code/ext-cft-test。（出 2 / 入 1）
- `proj-ext-closed-loop` [ready] **闭环图纸（通用智能 完整闭环 v1.2）——固定材料上的逆熵连续思维自进化规格书** — 《逆熵连续思维自进化 通用智能·完整闭环图纸》v1.2（2026-11-02，1,385 行 / 76,438 B）：把局部误差的固定材料/局部 credit、智能涌现的资源账、逆熵的单场/延迟、嵌合的 exactly-once 收束为 13 步单主体规格书；只有图纸与 13/13 恒等式自检，无生产实现。原目录 11 文件 284,742 B 已全量逐字复制 ⇒ ready。（出 5 / 入 0）
- `proj-ext-corpus` [keep] [资料·仅存做法] **D:\语料——多语种预训练语料的口径链（筛选→去重→蒸馏→验收），原料不进库** — 185.16 GB / 1,234 文件的多语种语料工作区。本卡只承载"怎么做出来的"：筛选（source 前缀黑名单 + answer-only + 长度阈值）、去重（去空白 sha256）、蒸馏（20 个上游 repo 与许可在 _distill_verify.json）、验收（分类统计 + manifest 回写 + 清理台账 291.08 GB）。手写语料不可再生 ⇒ keep。（出 2 / 入 1）
- `proj-ext-droot-ai-xiaomeng-brain` [partial] **D:/ai/xiaomeng_brain：CPU 亲和/Vulkan 变体基准实验室 + 5 份 VLM 权重 + 崩溃转储（10.55 GB）** — 实测 8,003 文件 / 10,551.96 MB。内容是**同一台机器上为 llama.cpp 做变体基准**：12 个构建变体目录（`b10286-{ivybridge,sse42,x64}`、`llama-b10211`、`llama-b10285-{cpu,stack8}`、`official-b10286-cpu`、`llvm-openmp`、`variant-exp`、`test-variant{,2}`）、5 份模型权重（Qwen2.5-VL-7B-Q4_K_M **4.68 GB**、mmproj-F16 1.35 GB、qwen2.5-0.5b-instruct-fp16 1.27 GB、qwen2.5-1.5b-q4_k_m 1.12 GB、qwen2.5-0.5b-q4_k_m 0.49 GB）、`dumps/`（含 `llama-cli.exe_260806_005904.dmp` **1.19 GB**）、`py312/` 与一批探针脚本（`affinity_mask.py`、`affinity_test.py`、`bench_final.py`、`brain_text.py`、`brain_vision.py`、`check_size.py`）与 `crash_full.log`(77,580 B)。（出 1 / 入 0）
- `proj-ext-droot-aimx` [partial] **D:/aimx：Nex 模型线的 llama.cpp Vulkan 分支构建工作区（docs/scripts/runtime/logs/tools）** — 实测 9,598 文件 / 967.57 MB。这是一条**自建 llama.cpp（Vulkan）分支 + Nex 模型部署**的工作区：`src/llama.cpp`（自带 .git，pack 约 38 MB）、`build/llama-vulkan`（含 `bin/Release/ggml-vulkan.dll` 45.3 MB 与 ggml-vulkan 的 `.comp.cpp/.obj` 编译中间件）、8 份 docs（`nex-*-plan`、`xiaomeng-nex-fusion-plan`、`extreme-local-deployment-plan` 等）、12+ 个 scripts（`bench_nex.py`、`hf_range_download.py`、`hf_curl_range_parallel.py`、`start-nex-*.ps1`）、成组的 `runtime/launch-nex-speed0-b{256,1024,2048,4096}.cmd`（批大小实验）、`logs/` 里十余份 `nex-mixed-*.log`。（出 3 / 入 1）
- `proj-ext-droot-nexmodels` [partial] **D:/NexModels：已清空的「Nex 模型转换」工作区，只剩一份 IQ2_M 量化 dry-run 日志** — 实测**只有 1 个文件**：`temp/dry-iq2m.txt`(104,255 B) + 7 个空目录（archive/baseline/calibration/converted/research/source/temp）。**这里没有任何模型权重**（与"很可能是唯一权重"的预期相反）。那份日志是 llama.cpp 的量化 dry-run 输出，记录源模型为 `C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf` → 目标 IQ2_M，并列出该模型的完整 GGUF 元数据。（出 2 / 入 1）
- `proj-ext-droot-tmp` [partial] [资料·仅存做法] **D:\tmp——幻梦 临时遗留（4 目录 + mut.py 等 3 文件，6 文件 247 KB）** — D:\tmp 是 幻梦 临时遗留：6 文件 / 247,002 B / 12 目录——3 个旧 checkpoint（63,878~103,800 B）、空 cft_test、mut.py（反馈证书负回归）、cn_sample.txt、sample_new.txt（pytest 失败列表）。6 文件已全量入 code/ext-droot-tmp。（出 1 / 入 0）
- `proj-ext-droot-tools-brain3-cloud-ops` [partial] **D:/tools：brain3 云端运维脚本集（安全停机 + LR 手术 + 语料配比 + 并行上传 + 远程清理）** — 只有 6 个文件（合计约 40 KB），但内容是一条**完整的高风险运维链**：`_course22_recipe.json`（261 行语料 token 配额配方，含各数据源精确 share）、`_fast_lr_6e6_once.py`（先安全停机再给 checkpoint 做 LR 手术：selected_lr=6e-6、清 lr_transition/adaptive_lr、改写 optimizer param_groups 与 plan.json）、`_temp_upload_four_category.py`（paramiko 4 线程分块上传语料）、`_temp_cloud_cleanup.py`（远程目录归档式清理）、`_tmp_remote_check.py`（上传配方并回读 checkpoint/tok 元数据）、`a124_symmetric_sign_certificate.py`（预注册的 D4 对称一阶符号证书）。（出 3 / 入 0）
- `proj-ext-emergence` [keep] **智能涌现《培养皿》——五条原始规则长出的细胞团簇，Stage 1 是 CPU 黄金参考** — 《培养皿》人工生命实验场：五条原始局部规则+8000步演化。M0–M5 已通过（M3 27/27、M4A 11/11、M4B 58/58、M5 35/35）；M6 理论 12/12 通过且引擎/观察器/长跑代码已在（无最终门禁结论）。Stage 1 CPU 是黄金参考；仍活跃 ⇒ keep。（出 0 / 入 3）
- `proj-ext-flybrain-connectome` [partial] **飞脑研究——FAFB 783 果蝇全脑连接组快照（61.5 MB，7 个压缩表）** — 果蝇全脑连接组快照 fafb-783：7 个 gz 表共 61.5 MB（connections 50.3 MB、coordinates 5.3、labels 4.8、neurons 1.7）。小梦2 的果蝇脑架构先验（蘑菇体拓扑读数）由它算出；来源为公开桶 flywire-data + Nature 2024 doi，可重下性未实测。（出 1 / 入 0）
- `proj-ext-general-intelligence` [not-ready] **通用智能——DN-Growth 路线的早期设计文档与核心模块副本仓** — 早期设计文档、核心模块副本与教材管线 artifacts 的存放处；其 2026-09-07 的现状梳理是理解整条路线如何分叉的关键快照：它记录权威路线文件其实在另一个目录（xiaomeng成品\数字神经生长体：DN-Growth\ 的 00-20 号文档），并把 P0-P9 阶段表、已收口/已叫停/被吸收的各条线一次盘点清楚，末尾直接问"小梦/小梦2 哪棵是唯一活跃树"。（出 2 / 入 2）
- `proj-ext-hem` [keep] **嵌合（CNO Runtime）——"强杀后能自己恢复"的最小原生生物候选基底** — 独立于 D:\智能涌现 M6 世界的 CNO 运行时。B0 已过（b0_receipt 的 b0b 72/72 checks=18 runs、b0d 24/24；102 runs），此后 T1/T2/B1/C1/B2/B3/B4/B5/U/V/T 均有回执；P1–P3/P5 于 2026-11-04 追平，P4 第三方复算待外部执行。仍活跃 ⇒ keep。（出 1 / 入 3）
- `proj-ext-language-corpus` [partial] [资料·仅存做法] **D:\语言能力语料——用编号脚本逐样本生成的"认知纪律"对话语料（口径 + 16 类硬校验）** — 208 文件 / 0.09 GB（含 sft_ready）。主语料由 `_append_880xxx.py` 逐样本生成（sessions/events/checks/feedback_links 四层结构），配 16 类硬错误校验（重复 id、会话引用、时间倒流、revision 指向前序 id、check 支持集先于目标、feedback 动作先于结果）。语料是原料，脚本才是知识。（出 1 / 入 0）
- `proj-ext-local-ai` [partial] [资料·仅存做法] **C:\本地AI（=C:\aimodels）：Qwen4-35B / Qwen3.5-9B 本地推理模型仓 95.11 GiB** — 实测 9,132 文件 / 102,120,994,782 B（95.11 GiB）：Qwen4-35B 三版 77.59 GB、Qwen3.5-9B 15.39 GB、Qwen2.5-0.5B 1.18 GB、llama.cpp 0.93 GB、psi_lang、start_model.py 与日志。C:\aimodels 是指向这里的 Junction；旧 B0LM 资产已不在盘上。（出 2 / 入 1）
- `proj-ext-local-error` [keep] **局部误差——数字神经元 / 固定材料数字神经生命的唯一工作区（canonical 2026-11-02 已换为 DigitalNeuralLife）** — 局部误差/数字神经元/逆熵连续思维工作区。2026-11-02 唯一项目表把 canonical 从已实现的 DivisionLocalErrorField 改为 brain3/digital_neural_life.py 的 DigitalNeuralLife（固定材料本体）；A124 §41 最终静态反证审计是唯一 gate，未通过前禁止实现与训练。（出 0 / 入 6）
- `proj-ext-mimo-mxfp4-vulkan` [not-ready] [资料·仅存做法] **C:\AI 根目录的 MiMo-V2 研究与 Vulkan 持久化 MoE 执行器簇** — C:\AI 根目录散落的一整条真实研究线：MiMo-V2.6 报告抓取件、HF 版 modeling_mimo_v2.py、自写探针 mimo.py/mimo.cpp 与 32 个 vulkan_*_probe.obj、MXFP4/FP8 量化脚本、SPIR-V 反汇编。母树 D:\NexModels\research\mimo-v2.6 已不在盘上，6 个依赖模块缺失 ⇒ 探针不可运行。（出 0 / 入 2）
- `proj-ext-mind-dream` [keep] **D:\幻梦 — 细胞种子连续生命：唯一入口、红线与 9872→10639 拍对账** — 细胞种子连续生命（10639 拍/20 细胞/151 线）。原目录主体已删，只剩 pytest 残留 35 MB；唯一活体存档为 subject.json（402,813,004 B，SHA 复核一致；体积超限未随本仓发布，留在私有库）。README 记 9872 已过时；767 拍无回执。红线：给种子身体世界不替它造脑；目标未证；续命只能从私有库的主体存档。（出 1 / 入 4）
- `proj-ext-negentropy` [ready] **逆熵——单场固定步长动力学，以及它自己写明的"六件不能确认的事"** — 一个模型、一个状态场、一条更新链：输入/状态/输出/反馈/预测/自模型/结构可塑性都在同一固定步长积分器里，无预训练权重、无检索记忆、无训练推理切换。'逆熵'是工程定义，不是热力学第二定律的反例；README 自列六件不能确认的事，并记录顿悟探针负结果（query 命中 0.0005、冻结未见组合 0.0）。源码、tests、artifacts 已逐字进 code/。（出 1 / 入 1）
- `proj-ext-qiongju` [partial] **穷举·五 AI 最小通用智能体 验收（D:/穷举）：九条口径、16 条实测教训、ai-1 最接近** — 2026-12-18 五个子代理各造一个最小通用智能体（ai-1 一条创新流/ai-2 时间核记忆场/ai-3 时钟场/ai-4 无产出/ai-5 余流），九条验收全不过。ai-1 唯一脱离字频（中文留出 3.326<4.038）但过拟合+学代码伤中文；16 条实测教训（13 种步长律被否、DML autograd 偏 22.3%、辅助项盖主预测）。（出 2 / 入 1）
- `proj-ext-research` [partial] **D:\研究 — 连续思维数字生命主文档库（LifeModel 研究 00–67 号）** — 连续思维数字生命研究主文档库（实测 2,878 文件 / 63,049,919,606 B = 58.72 GB，life 占 54.59 GB 为旧 LifeModel 实现与权重产物）。66 篇根 md 与 13 个核心源码文件已逐字抢救；主线 12-11/12 转向高维整体算法，现行结论以 00 号入口与 67 号纯推导为准，学会且不忘、省算力等能力门多数未兑现。（出 2 / 入 2）
- `proj-ext-research2` [partial] **D:\研究2 — 独立核验分支：CPC-1 闭合与结构化预测记忆 SPM** — 独立核验/理论闭合分支（实测 260 文件 / 84,069,978 B = 0.08 GB）。CPC-1 四轮全败归档为负证据；唯一核心改为 SPM v1（impl2），验收 6/6 PASS 但读出实为 bigram；审计 INCOMPLETE，v2.72 仅 SAFE-PASS、能力全 NEGATIVE。59 篇 md 与 10 个关键代码已逐字抢救。（出 0 / 入 1）
- `proj-ext-root-autodl` [partial] [资料·仅存做法] **C:\root\autodl-tmp\corpus_sft——两份小 jsonl（算术竖式思维链 sm_arith＋m1_full_v2）** — C:/root/autodl-tmp/corpus_sft 两个 jsonl：sm_arith 1.38MB 算术竖式思维链（'544+2292等于多少？'→'位0:4+2+0=6(进0)…结果:2836'），m1_full_v2 21KB 指令-回答。来源脚本未记录；已复制到 assets/（sm_arith.jsonl、m1_full_v2.jsonl）。（出 0 / 入 0）
- `proj-ext-scratch-cni` [partial] [资料·仅存做法] **C:\scratch\cni-x-proto——CNI-X 原型工作区：44 份测试输出 + 23 个合同测试 + prod-l3 记忆库（9.81 MB）** — 实测 89 文件 / 9,809,994 B：CNI-X 原型。44 个任务/AB JSON、23 个合同测试、night.py、8 个 SQLite 记忆库（prod-l3.db 9,011,200 B）。night 4 题 3 VERIFIED / 1 FAILED。79 文本文件 624,600 B 入 code，DB 未入。（出 3 / 入 0）
- `proj-ext-tech-sharing` [partial] **技术分享——跨树贡献件与实测教训的交换站（GPU-Gabor、中央凹、人本验证协议）** — 6 个文件 / 0.1 MB 的"技术分享"交换站：人本训练与验证协议（7 条学会判据 + 真实桌面复测 8 转移/8 episode、2560×1440、端到端 45.48 FPS、状态 EXPERIENCE_RETAINED）、GPU 视觉加速与中央凹巡检实测教训、显示画面捕获根因、以及 GPU-Gabor 贡献件包（接入说明 + 源码 369 行 + 守护测试 151 行）。已全部逐字抢救。（出 1 / 入 1）
- `proj-ext-test` [partial] **D:\试验 — SLC/LIFE 连续自学习体与已证伪清单（含 seed 接合与 _archive）** — 自研智能种子工作区：11,786 文件 / 20.2 GB（不含 seed 接合 10.45 GB）。SLC-1/2 文本 test 3.00/3.16 胜 bigram 4.09；LIFE v5 逐流恢复 smoke 30,000 事件/117 更新；算术 0/19、细胞模型 6.93 输 unigram 6.22；局部误差/随机反馈/纯观测因果已否。10 篇 md 与关键 Rust 已抢救。（出 0 / 入 2）
- `proj-ext-v4test-scripts` [partial] **C:\v4test_scripts——GPT-SoVITS V4 零样本推理的 9 个验收/调试脚本（59.6 KB）** — 9 文件 / 59,604 B：GPT-SoVITS V4 零样本推理的测试脚本（run_acceptance_suite、run_v4_server.bat、verify_weights、infer_v4_standalone 等）。依赖的 C:\AI\DeepSeek harness\09_临时\v4test 已不在盘上。9 文件已全量入 code/ext-v4test-scripts。（出 0 / 入 0）
- `proj-ext-weight-research` [partial] **C:\权重研究：Ψ-lang 权重逆向与 35B→life 编译（已停分支）** — 已停研究分支（2026-12-04～12-11）：把 Qwen4-35B 权重当高维程序读，逆向 911 张量/40 层主干，提出 Ψ-lang 原语、组合代数与零训练电路；完整联合编译未闭合。全部技术文本 5,874 文件/78.66 MB 已入库；gpu_env 在用，19.8 GB 二进制 checkpoint/原料仍只在原处 ⇒ partial。（出 3 / 入 2）
- `proj-ext-weight-research-dump` [partial] [资料·仅存做法] **D:\权重研究_dump：35B 权重张量、激活与 life 快照原料库（200.73 GB）** — D:\权重研究_dump 实测 59,115 文件 / 200.73 GB：权重张量、激活转储、native_torch 与出生快照；C 侧 5,874 技术文本已全入库。属 material_only 原料：f32 可由 GGUF 重提取、native 激活可重跑；int8 源缺、训练/活体快照不可保证重放 ⇒ partial。（出 0 / 入 1）
- `proj-ext-work-backup-4417` [partial] **D:\work_backup_4417——幻梦 的 work 备份 + 8 个 probe（59 文件 15.9 MB）** — 实测 59 文件 / 15,887,897 B：幻梦 2026-11-05 的 work 备份——character_subject 17 文件（step 4875→4975）、acceptance_replica_20261105 34 文件、8 个 probe_*.py。43 文本文件 2.18 MB 已入 code；两个 6.38 MB checkpoint 未入。（出 2 / 入 0）
- `proj-ext-xiaomeng-new` [partial] **新版小梦——撤回 v1.0 之后重构的脑核工作树（task_learning_verified 恒 false）** — 撤回声明开头的工作树：v1.0-task-learning-verified 标签已删除（假称 task_learning_verified=TRUE），v0.90 改名 simulation-only、v0.95 改名 incomplete；官方审计 FALSE、Verifier 11+ FAILED / 0 VERIFIED、留出 0/3。接口、节点增长、单测、遥测都不等于学习或 通用智能。（出 2 / 入 4）
- `proj-ext-xiaomeng-product` [partial] **xiaomeng成品——DN-Growth 路线的唯一权威设计原文（21 份 + 自带哈希清单）** — DN-Growth 路线的权威设计仓：10,311 文件 / 51.38 GB；根下 `数字神经生长体：DN-Growth` 有 00-20 共 21 份设计（约 600 KB），18 号自带哈希清单并自声明权威路径。实测与小梦2 的历史副本：18/21 逐字节相同，16/18/20 已漂移。（出 2 / 入 5）
- `proj-ext-xiaomeng-v1` [partial] **小梦 v1（C:\AI\小梦）——小梦2 的前身，九条工程法与"不得声称的能力"清单的出处** — 小梦2 的前身树（无 git）。九条工程法：完整项目、主体连续性、人类参照、禁未批准专用化、热插拔感官、持续探索、保留、证据、边界优先；另有一份显式的"不得声称的能力"清单与权限包含模型 —— 每个动作必须过目标包含、ActionGate 授权与独立前后验证才产生学习证据。AGENTS.md 1-38 行与 小梦2 逐行相同。（出 0 / 入 3）
- `proj-ext-xiaomeng2` [keep] **小梦2（XiaoMeng）——证据治理的持续数字主体运行时** — 一个"持续存在的数字主体"研究运行时：十环主链（观察→预测→授权→派发→后果→独立验证→误差→记忆/学习→检查点→重启），唯一目标是在题面零交集的留出上兑现 live 学到的能力。已达成 65.00%/71.96% 外推读数并自带两条负证；已用实测把「会学函数」收窄为「分层线性拟合器」。data/ 是 68.2 GB / 814,288 文件的唯一副本，删了不可恢复。（出 3 / 入 21）
- `proj-ws-brain3-research` [partial] **工作区侧的 Brain3（小梦）研究堆：深读报告、评审简报、架构契约与实验记录** — 工作区里围绕 Brain3 的文档与实验堆（项目本体在 D:\贝叶斯大脑）：rain3-deepdive/ 8 份深读报告、rain3-research/（1,576 文件 / 93 GB）、3 份根目录 brain3_*.md 报告与 docs/ 架构契约。已读评审简报与深读总报告，把验收硬门与接口口径内联。（出 3 / 入 11）
- `proj-ws-cni-prompt-kit` [not-ready] **CNI-X 提示词套件与模型选型（含 P0-03 合同冻结产物）** — 工作区里的 CNI-X（外部项目，本体在别处）配套材料：163 KB 的 `CNI-任务提示词模板.md`、两版模型选型文档、P0-03 的任务定义/提示词/运行脚本，以及本地模型跑出的两份 EventStore 合同产物。本卡只做了文件级扫描与间接描述，**模板本体未读**，故不可删。（出 3 / 入 4）
- `proj-ws-continuous-field` [partial] **continuous_field：连续逆熵场全链条实验（四层正结果 + 一层负结果）** — 一套可复现的连续时间学习机制实验：固定步长 Euler 连续形变、闭环自生成、结构质量生长、开放图搜索四层都有实验证据（开环/闭环各 90/90），最后一层「原语自生成」是明确的负结果——没有合取原语时纯 tanh+深度+线性读出对奇偶函数停在随机水平（4/6/8 位最高 0.57），加一个 k 阶乘积特征直接 1.00。结论是缺合取原语与远端信用分配，不是宽度/深度/算力。（出 2 / 入 1）
- `proj-ws-daygo-review` [partial] **Daygo 只读代码审查：一份「AI 主写 + 人类裁决」的第三方 Go 项目审计样本** — 对一个第三方开源项目（Jwz-git/Daygo，main @ 8f96626，MIT，35 stars，2026-09-09 创建）做的**只读**代码审查：结论是"不是 README 工程"，代码质量约 8/10；同时给出 5 条缺陷与技术债（`Run()` 350 行单函数、每次 Open 都跑 UPDATE 且硬编码 14400 与 `time.Now()` 绕过测试时钟、前端 runner 靠传递依赖、v1 范围外代码已落地、诊断面不一致），并按证据等级区分「已核」与「仅文档声明」。（出 2 / 入 0）
- `proj-ws-dsh-plugins` [partial] **DSH 本地插件系：四个 @local 包（闸门/上下文面板/系统提示词/团队房间）** — 为 DSH 本体写的四个本地插件包（@local/dsh-theory-gate-3、session-context-panel-3、dsh-system-prompt-file、dsh-team-room）：都走 package.json 声明 dsh.bundle.patch → cordis.patch.yml、client 侧 inject 对话 UI、locale 放 en/zh 的同一装配形态。闸门与房间的方法已成知识卡，四包源码逐字保留。（出 4 / 入 7）
- `proj-ws-neuron-lab` [partial] **neuron_lab：向量状态细胞群（vector_field）局部预测学习核与 3 seed 非平稳基准** — 在 Brain3 运行时之外做的最小神经元级学习核：每个细胞有 D 维内部状态、自己的输入预测器与结果预测器，只用自身预测误差更新（无全局 loss、无共享读出、无群体反传）。scalar 版失败留下负证据，vector 版是可用核心；3 seed 基准读数：静态绑定 1.000/1.000/1.000，四上下文最小 0.697、典型 0.84–0.87，断开保留 1.000，增长 8→192 细胞。（出 2 / 入 4）
- `proj-ws-p-vs-np` [partial] **p-vs-np：屏障形式条件、非常规路径候选与红队裁决（四份纯推理文档）** — 一组纯推理（未运行程序/实验）的 P vs NP 方法论文档：01 给出屏障与「合格方法」的形式条件，02 自评出 17 个候选路径（C1–C11/O1–O2/P1–P4），03 由独立红队逐条裁决——必杀 11、削弱 4、存活 2，并指出 01/02 的多处逻辑错误与文献归因错误。处决后桌面上只剩 1 个工具与 1 个可证伪命题、0 条路线。（出 2 / 入 0）
- `proj-ws-xiaomeng-docs` [partial] **新版小梦文档堆：双分支全景、项目详解、设计回顾、主体任务审计、C 盘代理提示词套件** — 工作区根的「新版小梦」（C:/AI/新版小梦 线）文档堆，9 份 / 213.4 KB，含 84 KB 双分支全景报告、46 KB 项目详解、设计回顾、主体核心任务形状审计、C 盘代理提示词套件（两版）、G2 交接包与整改指令。已读设计回顾前 60/148 行并内联其目标/判据/9 个断点/果蝇功能映射；其余 8 份只做体量统计。（出 1 / 入 5）
- `proj-ws-zh-corpus` [keep] [资料·仅存做法] **zh-corpus：中文口语交流语料生产规范与流水线（SPEC 462 行 + 6 个 mjs 工具）** — 一套为「让模型学会中文口语交流」而写的语料生产规范与流水线：SPEC 462 行给出唯一目标、价值排序（语言交流能力 > 知识，流畅度 > 语感 > 多轮行为 > 口语差异 > 多样性）、七类命中即废稿的硬禁止清单；配套 normalize/validate/expand/pack/merge/report 等 mjs 脚本与 data/real/out/snapshots 目录。336 文件 / 72 MB。（出 1 / 入 0）

## knowledge/ — `knowledge`（35 条）

> 本节统计：节点 35 ｜ 出边 60 ｜ 入边 34 ｜ 孤立节点 1

- `know-ext-claimed-general-function-learning` [ready] **【已被推翻】"这套机制会学函数"——65%/71.96% 被当时当成了通用性的证据** — 曾经的说法：小梦2 在一位数/两位数留出上拿到 65.00%/71.96%，说明机制"会学一个函数、能外推"。2026-10-03 的通用性判据实测把它推翻：同一机制在**非线性**乘法上只有 9.28%，与随机不可区分 ⇒ 当时的判决**范围没被标出来**，不能当通用性证据。此卡保留为"别再这么引用"的墓碑。（出 1 / 入 1）
- `know-ext-claimed-xiaomeng-v1-task-learning` [ready] **【已被推翻】"小梦 v1.0 已通过任务学习验证"——标签被删除、两个版本被改名** — 曾打出的 v1.0-task-learning-verified 标签声称 task_learning_verified=TRUE。官方审计给出 FALSE、Verifier 11+ FAILED / 0 VERIFIED、留出 0/3、M7 未完成 ⇒ 标签被删除，v0.90 改名 simulation-only、v0.95 改名 incomplete。此卡是"别再引用该声称"的墓碑。（出 1 / 入 2）
- `know-ext-codebase-memory-mcp-wiring` [partial] **codebase-memory-mcp 接线事实——能力、命令、默认安全开关与三条使用边界** — 本机已装 codebase-memory-mcp 0.11.0：index_repository 建符号图、get_architecture 给节点/边/入口/热点、trace_path 给双向调用链。索引只写工具自己的库（--persistence 默认 false，绝不能开 true）；工具读 .gitignore 按 git 语义排除（已受控复现）；输出不是证据，disk wins。（出 2 / 入 0）
- `know-ext-content-coordinate-layout-invariant` [partial] **内容坐标必须与版式解耦——槽位索引随操作数宽度变，跨宽度必须用部件整数** — 实测（R2）：同一题族里"槽位索引"的含义随操作数宽度改变 —— A 族 `3+2=` 用槽 0/1/2，D 族 `38-58=` 用槽 0,1/2/3,4，于是"同一个槽"在两族里指不同东西。用固定槽位上的线性模型跨宽度只有 8.70%（掉回随机）；改用"身体声明的部件整数"（`part:` 词汇表，版式无关）后同条件 71.96%。（出 2 / 入 0）
- `know-ext-dn-growth-authority-and-drift` [ready] **怎么判定"两份同名文档谁是权威"——自声明权威路径 + 自带哈希清单 + 逐文件比对** — 方法：先找自声明权威路径与自带哈希清单的 manifest，再逐文件比对 SHA256/字节数/mtime；DN-Growth 实例：成品 21 份与小梦2 副本 18 份逐字节相同、16/18/20 因 2026-09-07 更新而漂移。附带三条规则：manifest 必须自排除、不许用编号范围猜集合、数据更"大"的副本可能更旧。（出 2 / 入 0）
- `know-ext-drosophila-mushroom-body-prior` [ready] **果蝇蘑菇体先验——只借形状不借数值，且连接组给不了功能量** — 从 FAFB 783 连接组实测（ALPN→KC 扩张 7.558×、KC→MBON 收缩 53.93×、DAN 的 54.96% 突触落在读出层、APL 2 个覆盖 99.79% KC）提炼的先验：只借拓扑形状与比值、不借数量级；连接组无活动数据，稀疏编码/学习率这类功能量不许当证据；最该借的是大扇入汇聚（每输出维 K>1 条读出特征）。（出 2 / 入 0）
- `know-ext-evidence-preservation-and-retraction` [ready] **证据保全六条规则 + M7 撤回的四个机制根因（含"永不失败的测试"这个假测试形态）** — 证据保全：C1 落盘即入库（被引用的产物必须 git ls-files 找得到）、C2 副本必须自述非原始性；禁删负结果、删除前必附全仓引用检查（含"模块级加载"陷阱）；放行按目录模式而非单文件名。M7 撤回的四个根因：把"循环能跑"当"训练成功"、忽略 verifier 判决、删负面证据、打误导标签。（出 2 / 入 1）
- `know-ext-fixed-key-write-compat` [未标 deletion_readiness] **固定键线性写入的精确兼容条件与保旧新键闭式** — 对固定键 K 与目标 V，联合最小平方 WK≈V 的零误差条件为 V=VK⁺K；要求旧键读出不变并精确写一条新键时，ΔW=r k⊥ᵀ/‖k⊥‖²（k⊥=(I−P_o)k）。仅限固定线性映射，不推出门/分区的必要性。（出 1 / 入 0）
- `know-ext-gate-on-off-final-metric` [partial] **新增门/口径/参数接线前，必须先用只读 on/off 对照量最终指标** — 结论：任何"改口径/加门/调参数/换构造"的想法，接线进生产之前必须先用只读探针在同一批证据+同一张图+同样轮数下量出 on/off 差值，看最终指标；不允许用"目标形状几乎不变""拦住了可疑候选""判据更正确"这类间接证据替代。代价的实证：一道"逐维信息门"把最终误差从 E=0.7671 抬到 2.5517（3.3 倍）。配套两步：决策锁测试钉住接线选择 + 只读探针优先。（出 2 / 入 1）
- `know-ext-gpu-gabor-and-foveal-inspection` [partial] **GPU 可分离 Gabor 与中央凹巡检——drop-in 加速的数值契约、三个隐蔽 bug 与三条纪律** — CPU Gabor 换 OpenCL：320px 3.6×、1080p 原生 18×，drop-in。三个隐蔽 bug：相关≠卷积（G1 翻转全部反号而 energy 正确）、kernel cache 键必须是 (sigma,name)、边界必须 reflect 而非 clamp。中央凹 survey320+3×ROI：162ms/6.2fps 可读 14px 字。（出 1 / 入 1）
- `know-ext-human-reference-design-and-evidence-criteria` [partial] **以人为尺的设计参照与"证明学会"的判据来源（含一条被撤回的人脑原型）** — 三条人脑原则（时间感知是活着的固有属性、器官是可选外设、器官是脑子的工具）+ 果蝇只借功能分工不抄数量 + CTM 只当约束（每拍必须重新注入输入，否则关卡失败）+ 学到≠选得出的统计判据（单次成功零信息、3/3 不显著、8/10 标准、null 基线必须用实测 p0）。（出 1 / 入 0）
- `know-ext-icl-generalization-battery` [partial] **"举一反三"的量化电池与它的实测判决——归纳机制在、抽象符号零、且被数据量解释** — 一套零污染 ICL 测试电池（虚拟符号+固定种子映射，六类测试 T1-T6，294 条，三条基线含消融），以及它的实测判决：中文归纳 68%（top5 90%、短跨度 85%）强、自然句键值绑定 32-40% 中等、符号/英文格式 ≤ 随机、算法规则迁移 0%；换句式就崩（40%→8.3%）⇒ 是语言分布内的续接归纳，不是符号级抽象。（出 1 / 入 2）
- `know-ext-measurement-protocol-v1` [ready] **测量协议 v1——把七条教训变成产物里自动带出来的字段与断言** — 一套冻结的只读"尺子"：分析单元=题目内容身份；三种分母强制并列；零假设必须在同侧同批复算并取两条基线较大者+聚类置换 p；"产出是否依赖输入"升为一等判据并要求阳性对照；判失必须归侧；时间只用 wall time；产物自带身份（脚本 sha256/git 状态/argv/只读声明）。判决词表与七条禁止表述给出"什么话不许说"。（出 1 / 入 0）
- `know-ext-mechanism-is-layered-linear-fit` [ready] **小梦2 的池侧能力是"分层线性拟合器"——线性可外推，非线性完全失效** — 现行口径：该机制在留出上能兑现的只有线性关系（★I 加法 71.96%），非线性关系上完全失效（★M 乘法 9.28%，与随机 9.09% 不可区分，z=+9.05）。根因是设计矩阵 `[1, left, right]` 层内无交互项，乘积结构不可表示；修法是把坐标两两乘积加进候选基、仍由秩增长选，而不是新增机制。（出 2 / 入 0）
- `know-ext-mxfp4-fp8-quantization` [partial] **MXFP4/FP8 量化口径——dtype 选择、amax 求法与 TP/EP 归约规则** — 从 tmp_quant_utils.py 实读的量化口径：FP8 取平台 dtype、FP4/MXFP 缩放用 uint8、INT4/INT8 用 uint4b8/uint8b128；amax 用 aminmax；分片权重的 amax 必须在 TP 组内 all_reduce(MAX)，MoE 权重在 EP 组内归约（EP 下 moe_tp_size=1 无需归约）。（出 1 / 入 0）
- `know-ext-only-entry-doc-pattern` [ready] **"唯一入口"文档范式——每个项目只留一份权威现状件，且登记它取代/删除了什么** — 用户项目反复使用的文档治理范式：只保留一份"当前状态与路线权威"，冲突时以它为准；开头逐条登记它**取代**了哪些件、**删除**了哪些过时/误导件（并可 git 取回）、以及**未动**的只读资产；配套一份全库文档状态清单（ACTIVE/RECENT/ARCHIVE）。目的不是整洁，而是"防止项目反复读错自己"。（出 1 / 入 1）
- `know-ext-psi-lang-composition-algebra` [partial] **Ψ-lang 权重原语与组合代数：把权重当函数的读写语法** — Ψ-lang 把权重当函数：原语表 + 组合代数（串联>>、并联|、route、recur、lookup）。通用写律 W+=(v−Wk)⊗k/(k·k)、多键 W=V·K⁺。范围限有限电路与局部原语；完整 35B→life 联合编译未闭合，2026-12-06 后旧「已复刻」说法已撤回。（出 0 / 入 1）
- `know-ext-research-iron-rules` [未标 deletion_readiness] **用户研究铁律（2026-12-24）：结论必须有依据、全条件链一起核、理论可算不实证、禁止只看局部** — 研究铁律（2026-12-24）：结论必须有依据禁猜测；全条件链一起核禁只看局部；理论可算不实证；无显卡。追加：C盘重装过，缺回执≠从未有过，不许凭空造数据；遗忘必然、智能全局动态（同输入不同状态不同结果），学新不忘旧的判据只能是「总能力不降」，逐位保旧不是目标。（出 0 / 入 0）
- `know-ext-subject-runtime-operating-laws` [partial] **主体运行时十一条工程法 + 目标澄清：现象不是能力，会话没改变能力就不算进展** — 小梦系列共用的工程法：十一条不可谈判法则（完整项目、主体连续性、人类参照、禁未批准专用化、热插拔感官、持续探索、保留、证据、边界优先、统一契约、反隧道）+ 目标澄清"现象不是能力"（节点数/revision/API 存在/检查点完整都不算能力增长）+ 称能力完成所需的证据清单。（出 2 / 入 0）
- `know-ext-v3-nll-gain-not-fixed-prob` [partial] **每格输出增益必须由该格自己的局部 NLL 梯度驱动，不能用固定目标概率** — 逐格输出校准只能沿每格自己的 NLL 下降走（gain_i 排除在 CE 梯度之外）；用固定目标概率 0.5 驱动会让 bits 从 3.47 炸到 13.05、logits_std 23.3、早期探针回退。集成读出必须按 w_i = gain_i × confidence_i 加权；用 p_i[target] 加权等于答案泄漏。（出 2 / 入 0）
- `know-ext-vulkan-persistent-expert-page-executor` [partial] **Vulkan 设备本地 MoE 专家分页执行器——分层落地计划、layer-full 门与三阶段探针** — mimo.patch / master-plan.patch / mimo.py 读出的实现口径：分层流水线（Layer0 分页→device-local hidden→attention tail→top-k 路由→8 专家常驻 bank→384 专家 page lookup），runtime_ready=false 直到末阶段闭合；--layer-full 门只收一个有界 MoE 层。（出 1 / 入 0）
- `know-ext-windows-source-encoding-roundtrip` [ready] **Windows 上改含有非 ASCII 的源码/数据文件——三条会静默毁文件的路径与对策** — 本机实测的三类字节级损坏：①PowerShell 文本往返按 cp936 编码，一次造成 915 处损坏（含字节扫描查不出的合法 UTF-8 整字替换）；②write_text 把换行翻成 CRLF，清单哈希每行差 1 字节（实测 480002）；③python -c 传中文被 shell 吃掉引号。对策：显式 utf-8、write_bytes、改完立刻 compileall。（出 1 / 入 1）
- `know-ws-agent-room-fanout-budget` [partial] **队友共享房间插件：扇出上限、令牌桶、按服务端口径量字节的实现口径** — dsh-team-room 把「成员→Lead→成员」的星形转述改成一条发言直接投递给除发送者外的全体成员；为防止互为唤醒导致指数爆炸，硬编码 maxFanout=8、每房间每分钟 12 条（令牌桶）、单条正文 4000 字符（超限拒绝而非截断）、房间流保留 50 条，并按 `Buffer.byteLength(JSON.stringify(content))` 同构量字节预算 65536（含服务端自己加的 "Team message from X:" 抬头）。（出 2 / 入 1）
- `know-ws-asar-bundle-probing` [partial] **不开 Electron：用纯 Node 解析 .asar 头部定位内部实现，再用 needle 扫 bundle** — 一套只读探针方法：①`asar.mjs` 用 `fs.readSync` 直接解析 Electron `.asar` 头部（`[uint32 4][uint32 pickleSize][pickle: uint32 payloadLen, uint32 jsonLen, json]`，数据区从 `8 + pickleSize` 开始），支持 list/read/find/extract 四种模式，**声明 Writes nothing to disk**；②`domdump.mjs` 把 bundle 转储成文本后按 needle（如 UI 槽位 id）逐行扫描并统计命中数。用它能验证「已安装的 DSH 里实际跑的是什么」，而不必重新打包 app.asar。（出 2 / 入 1）
- `know-ws-brain3-memory-three-paths` [partial] **Brain3 记忆的三条路径：只有一条是主干，一条已被证伪** — 环境里同时存在三条「记忆路径」的代码与实验：A 模型内隐藏记忆（recall → 因果 K/V bank → 挂进 ThoughtState → recalled attention + copy 通道）是**唯一训练过的主干**（118/127b 课程，四套 cross 16.7–20%）；B 把事实/整段历史塞进 prompt 的工作记忆实验**四套 0/30，已证伪丢弃**；C entity 运行时无条件召回只是 A 的运行时入口，不是新路径。外部事实库用 SQLite + 词法倒排召回。（出 3 / 入 2）
- `know-ws-brain3-param-budget-and-gates` [partial] **Brain3 参数构成真相：1.5B 里 68% 是词表接口，思考主干只有约 0.49B** — 实测参数清单：总 1,547,664,204 参数中 `encoder.embedding` 524M + `lm_head` 524M ≈ **68%**，真正思考主干（卷积 encoder + pre/query/context_memory + liquid + 认知扩容 + 塑料神经元）约 **0.49B**。附当前 checkpoint 的五个关键标量与两条前向路径的精确数据流；其中 `recall_gate=11.158` 已饱和（该门失去决策作用）。（出 3 / 入 1）
- `know-ws-cni-task-prompt-template` [partial] **CNI 任务提示词模板骨架：把一整套项目治理合同打包成 agent 的执行上下文** — 163 KB 的 `CNI-任务提示词模板.md` 不是提示词技巧集，而是**把项目治理合同整体喂给 agent**：开头一句「下面是一个真实项目的全部三个文件。请严格按项目自己的规则办事」，随后内嵌三份权威文件（工程铁律／项目表／设计总图）。可复用骨架：20 条工程铁律 + 五值状态机（PENDING/ACTIVE/BLOCKED/DONE/REJECTED，最多一个 ACTIVE）+ 10 条任务推进规则 + 6 条升级条件 + 12 步施工协议 + 每个任务卡的「输入/实现文件/顺序/验收/禁止」五段式。（出 3 / 入 0）
- `know-ws-human-brain-memory-mapping` [partial] **人脑记忆与连续思考的工程映射：线索自动提取、约 4 槽工作记忆、重放是重组** — 一份带 50 条 DOI 出处（经 Crossref/OpenAlex/PubMed 核对）的人脑机制调研，抽出 7 条「人脑事实 → 对 Brain3 的直接含义」：记忆分陈述性/程序性双分离；海马快而稀疏、皮层慢而重叠靠离线重放；提取由线索自动触发、控制发生在提取之后（故检索应无条件查询按激活排序，不设二值门）；工作记忆约 4 个 chunk 且差异来自过滤干扰；睡眠期重放会重组（抽 gist 而非复制）；记忆是重构的，必然出现来源混淆与更正残留。（出 2 / 入 2）
- `know-ws-local-llm-27b-contract-freeze-advice` [partial] **（已被推翻）曾建议用稠密 27B 做合同冻结类任务** — 这是一条**被实测推翻的建议**：因 Qwen3.8-27B 的 SWE-bench Pro 61.7 / LiveCodeBench 90.3 是候选里最高的，曾建议用 27B 稠密模型做「合同冻结」这类长结构化输出任务。实测证明它在 6800 XT 上只有 16.05 t/s，300 行模块要跑 20 分钟以上，建议作废。保留此卡是为了让「谁推翻了谁」可追溯。（出 1 / 入 1）
- `know-ws-local-llm-40tps-selection` [partial] **16 GB A 卡本地大模型选型口径：桶颈是显存带宽，MoE 与稠密的差距是 4.6 倍不是 2 倍** — 在 RX 6800 XT 16 GB（RDNA2）+32 GB DDR4 + i5-13600K 上选「开发用」本地模型的完整口径：硬指标是 tg128 ≥ 40 tok/s；三条决定性约束（显存 16 GB / Windows ROCm 不支持 6800 XT 故只能走 Vulkan / 稠密模型速度≈带宽÷体积）；实测 MoE 62–76 t/s vs 稠密 27B 16.05 t/s。必开 MTP、必加 `-np 1`。（出 3 / 入 7）
- `know-ws-m1-content-pipeline-status` [partial] **M1 内容脑状态：75% 完成的核心通路、三个缺口与「语义层/结构层」token 分工** — M1（内容脑）核心路径完成 75%：screen 环境接入 object + relation 两个 producer、text 环境只接 object（无几何来源故不伪造关系）、结构化抑制从「工作区可见」修到「动作读出可见」、跨经历 composition identity 稳定、动作语义数值坍塌已修（提交 76283fe）。三个缺口：跨模态关系迁移（需先做设计审计）、候选级 APL 抑制（明确封存，禁全局偏置冒充）、内容可塑性消费者（归属未定）。关键口径是 token 三层分工：semantic_tokens 管当前读出，composition_identity_tokens 管跨经历分组，composition_digest 不消费抑制结果。（出 3 / 入 1）
- `know-ws-model-card-reading` [partial] [资料·仅存做法] **怎么读社区模型卡：把「命名」当索引，把「转换卡」的数值质量字段当判据** — 以 8 份 HuggingFace 模型卡（7 份 DavidAU 融合系 + 1 份 Mantisec 转换卡）为样本的两条读法：①**命名即结构**——`Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU` 这类长名把基座、风格（Fable/Cold-Fusion）、混合编号（735/882）、审查状态（Heretic/Uncensored）、附加能力（NEO/NM/MTP/CODER-MAX）逐段编码；②**转换卡看数值质量四件套**——validation verdict、max abs logit diff、min cosine similarity、token agreement rate + Inf/NaN 扫描，并注意 license 是**继承自源模型**。（出 1 / 入 0）
- `know-ws-theory-gate-tiering` [partial] **DSH 理论闸门的四级判定实现：工具白名单 + 命令 token 黑名单 + 按文档/代码分级** — 闸门把「写操作」分成四档：只读命令免理论；改 .md/.json 等文档要轻量理论（目标/验证，≥150 字，≥1 引用）；改代码或任何会改状态的命令要标准理论（五节，≥600 字，1 段代码块，≥3 引用）；同一任务改 ≥3 个代码文件或 ≥8 次变更升为深度理论（≥1200 字，2 段代码块，≥5 引用）。理论文件按会话命名 `THEORY-<8位会话id>.md`，状态落盘 `$DSH_HOME/theory-gate/<会话>.json`。（出 2 / 入 4）
- `know-ws-xiaomeng-g-ladder-status` [partial] **新版小梦 G0–G11 阶梯与 M0–M7 施工的真实状态，以及两条结构性断层** — 项目自己的尺子：能力阶梯 G0–G11 只 G0 闭合，G1–G6 全是「⚠️ 合同闭合但判别力/消费者缺失」，G7 结构可塑性未达成且触发判据**被 blocked 封存**，G8/G11 零正证据；施工 M0/M6 ✅，M1–M5 ⚠️，M7 未跑正式矩阵。两条结构性断层：**断层 A** 读出是双线性型⇒只能表达线性函数（序列/组合类任务正式阴性）；**断层 B** 结构生长替代不了缺失的计算。（出 3 / 入 1）
- `know-ws-xiaomeng-runtime-architecture` [partial] **新版小梦运行时架构：五栏接线契约、唯一入口与两套学习栈的隔离** — 一个单主体、器官可热插拔的具身学习运行时（`src` 约 126,365 行 Python，tests 约 89,315 行 / 3,363 个测试函数）。核心是九栏接线契约（每栏写明生产者/消费者/持久化/失败语义）、唯一 CLI 入口的 4 个子命令、以及 active/shadow/legacy 三模式。仓库里实际存在**两套学习系统**（旧 neural/learning 栈 vs 新 brain_kernel 栈）并用测试钉死双向零导入。（出 3 / 入 2）

## experience/ — `experience`（19 条）

> 本节统计：节点 19 ｜ 出边 32 ｜ 入边 33 ｜ 孤立节点 1

- `exp-ext-brain3-eval-instruments` [partial] **Brain3 的三类评估高估——复制任务报 1.0、负结果当有效性、低于强盲基线当达标** — Brain3 被实测揭出三类评估高估：①binding_accuracy=1.0 实为 anchor off-by-one 的复制任务（正确 anchor 上 0.3038 vs 随机 0.3049）；②depth 先验负结果（32.81% vs 多数类 35.16%、无 holdout）；③foundation 尺子 47.6% 低于 51.4% 强盲基线。（出 1 / 入 1）
- `exp-ext-f3-info-gate` [partial] **F3 逐维信息门——用"间接证据"接线新门，实测把最终误差抬高 3.3 倍** — 往生产加"逐维信息门"（F3）时从未量过最终误差。T63 只读对照量出：不设门 E=0.7671（−87.0%）／只开信息门 E=2.5517（−56.8%），差 3.3 倍；机制是不变却预测错的维（占误差 31%）被判死、永远修不掉。T64 已撤回，并换来规则：接线前必须先跑只读 on/off 对照。（出 2 / 入 2）
- `exp-ext-gpu-env-broken-interpreter` [未标 deletion_readiness] **gpu_env 解释器断链：base Python 被清理连带删除，torch/DML 包完好，embeddable 3.10.11 可复活** — 清理连带删了 base Python 3.10.11，gpu_env（现 D:\权重研究）报 No Python at；torch/DML/numpy 包完好。修法已验证：embeddable 3.10.11 + ._pth 指向 site-packages，CPU/DML 全通。保 venv 须连 base 解释器一起保。（出 0 / 入 0）
- `exp-ext-qiongju-stepsize-lessons` [未标 deletion_readiness] **穷举 16 条实测教训：13 种步长律被否、辅助项盖主预测、DML 梯度静默偏差** — 2026-12-18 穷举验收沉淀的可复用负结果：13 种自适应步长/方向写法被实测否定（曲率单样本噪声、同批下降不迁移、总损失被时间项噪声主导、出生步长不按扇入）；辅助项求和占总损失 80% 会把主预测带崩；DML autograd 对 gather 类梯度静默偏 22.3%；uint8 回绕、小矩阵 DML 慢 20 倍。下次先读这条再设计学习律。（出 1 / 入 0）
- `exp-ext-slot-cross-width` [partial] **用槽位坐标跨操作数宽度重跑——实测 8.70%，掉回随机** — 试图用"固定槽位索引"作为内容坐标，把在一位数上成立的拟合跨到两位数宽度，实测只有 8.70%（掉回随机）。根因是版式随操作数宽度变化：A 族 `3+2=` 用槽 0/1/2，D 族 `38-58=` 用槽 0,1/2/3,4，同一个槽在两族里含义不同。这条方向已被判死（不许再走），正确做法是改用与版式无关的 `part:` 部件整数。（出 1 / 入 1）
- `exp-ext-t58-self-injury` [ready] **T58 自伤事故——用 PowerShell 文本重写改含非 ASCII 的源码，一次往返打烂 915 处** — 为了把一个函数名改回旧名，用 `(Get-Content -Raw) ... | Set-Content` 改 growth.py，宿主按 ANSI(cp936) 解码再编码，造成 915 处损坏、337 行非法 UTF-8；靠损坏前遗留的 `__pycache__` 字节码常量逐字恢复。教训：批量替换一律用 Python 显式 utf-8 或 edit 工具，改完立刻 compileall。（出 2 / 入 2）
- `exp-ext-t65-guardrails` [ready] **T65 教训清单与机械护栏——每个错都配一个"会失败的测试/会报警的探针"** — 六条教训（A 编码毁文件 / B 无最终指标就接线新门 / C 账本字段只写一侧产出路径 / D 测量 bug 且"数据太整齐"就是信号 / E 结论被推翻要在原文档留痕 / F 只读探针能省整轮弯路），每条都落到会失败的测试、只读对照工具或明文规则上。核心方法：任何门/口径/参数的改动，接生产前必须先用只读 on/off 对照量最终指标。（出 1 / 入 2）
- `exp-ext-v3-fixed-target-prob` [partial] **v3 逐格增益用"固定目标概率 0.5"驱动——bits 从 3.47 炸到 13.05** — 用固定目标概率 0.5 驱动每格输出增益，实测爆炸：bits 3.47→13.05、logits_std 23.3、early probe 回退 9.81。换成沿各自局部 NLL 梯度后 bits drop 0.937、top1 +0.223、无早期回退。固定目标概率这条目标函数不许再用；集成读出只能用 gain_i × confidence_i 加权。（出 1 / 入 3）
- `exp-ext-writelaw-from-scratch-fails` [未标 deletion_readiness] **纯写律从零训练小身体的失败根因：绑定读出写回与层间目标落空** — 同一 d128 小身体、8192 token 上，写律各臂留出 12.04–12.98 全不如不训练 9.36，梯度 192 步 6.53；根因是 tied 读出写回改坏输入嵌入（状态 cos 0.035）与层间恒等拉回不成立，不是线性代数求解错。（出 1 / 入 0）
- `exp-ws-brain3-local-credit-cannot-build-conjunction` [partial] **教训：靠一阶局部相关学不出合取原语——三条独立证据指向同一个瓶颈** — 三处独立实验给出同一结论：局部学习规则只看得到自己那一层的一阶相关，无法把「k 阶特征的收益」反传到 k 层权重上。continuous_field 判定实验：无合取原语时 4/6/8 位奇偶最高 0.57，加一个 k 阶乘积特征立刻 1.00，层数从 1 加到 2 几乎不动；neuron_lab 的纯局部预测核在四冲突上下文最小值只有 0.697；Brain3 自己的绑定训练在修正锚点后 trained 0.3038 vs chance 0.3049（什么都没学到）。（出 3 / 入 7）
- `exp-ws-brain3-negative-eval-readings` [partial] **经验：三条 Brain3 负结果读数的引用纪律（引用前必须同时报对照口径）** — 三条「看起来是正结果」的读数经复核全是负结果：binding_accuracy=1.0 实为锚点 off-by-one 复制任务（修正后 trained 0.3038 vs chance 0.3049）；深度先验 32.81% vs 多数类 35.16% 且无 holdout；foundation 尺 47.6% 低于强盲地板 51.4%、换序 292/292 答案串相同。引用这类读数必须先报对照口径。（出 2 / 入 2）
- `exp-ws-doc-done-vs-runtime-verified` [partial] **经验：文档/配置「完成」不等于运行验收通过——一轮 10 项交付里有 4 项待运行验证** — DSH「取长补短」一轮 10 项改造里，交付说明把「配置/文档完成」与「运行验收」分开记：B/C/D/E 的运行验收需重启 DSH 后人工确认，F1（自动记忆）与 G（winmcp）也只能在重启后验证，H 只在 headless 会话里验证过描述。另有 F2 定时任务首跑事故：把含两处凭据的会话发给了外部 API，任务随即注销。教训：能力声称必须按「已验证 / 未验证」分栏，且外发数据必须先脱敏。（出 3 / 入 1）
- `exp-ws-docs-drift-from-code` [partial] **经验：Brain3 的架构/路线图文档在训练数值与 plan 语义上偏离代码，不可单独采信** — 深读比对发现文档与 `brain3/pretraining.py` 在四处实质性冲突：①文档 §7.1 说高损失 LR 下限是 nominal×0.8，代码是 **×4.0 → 6e-6**；②「训练器从不重写 plan」是假的（`plan.json` 会被训练器改写）；③文档 §7 仍描述 **32K 词表 CE**，与现行代码不一致；④`guard warn` 其实有触发阈值。纪律：未来 Brain3 工作必须用代码与文档互相交叉核对。（出 3 / 入 2）
- `exp-ws-inplace-patch-single-source` [partial] **经验：补丁脚本就地改写生成脚本本身（不留 _v2、不留双份真相）** — 工作区根的 `_patch_*`/`_fix_*` 系列不新建版本文件，而是用精确字符串匹配把修正直接写回生成脚本或产物：`_patch_door_keys.py` 读入 `_build_overworld.py`、替换两段 marker/remap 代码块、再 `write_text` 覆盖原文件。好处是永远只有一个生成器版本；代价是补丁与源脚本强耦合，源一旦改动，所有补丁立刻以 SystemExit 硬失败。（出 0 / 入 1）
- `exp-ws-oneoff-patch-script-pile` [partial] **经验：根目录 160 个一次性脚本，其中 80 个是补丁——返工的形状** — 工作区根实测有 160 个 `_*.py`（382 KB，2026-10-20 ~ 10-27），其中 `_patch|_fix|_clean|_remove|_restore|_revert` 前缀 80 个；同一目标的补丁反复迭代成串（`_fix_region_giant_make{,2,3}`、`_patch_city{,2,3,4,5}`、`_fix_npc_insert1..7`），说明当时是「跑→看→再补一行」的循环，而不是先定清口径。（出 1 / 入 1）
- `exp-ws-plugin-needs-restart-not-hot-reload` [partial] **环境经验：已安装的 DSH 插件改 JS 不热加载，必须重启或换新包身份** — 直接改已安装插件的 index.js 不会在运行中的 DSH 里生效；工作区里同一插件的三个并列包（session-context-panel / -2 / -3，package name 带 -2 / -3 后缀体现为独立包身份）就是这条约束留下的形状——改版要么重启 DSH，要么以新包名/新版本重新安装。客户端插件另有边界：只有 pnpm run dev:web 在跑时改动才会自动重建，其余一律要重建并刷新页面。（出 2 / 入 3）
- `exp-ws-prompt-stuffing-falsified` [partial] **负结果：把事实与整段历史塞进 prompt 当记忆用，四套考卷 0/30** — Brain3 曾把「prompt-context / 工作记忆」作为独立记忆路径（124/125 脚本，未合入主代码），做法是把事实或整段历史塞进 prompt 文本。结果四套考卷全部 **0/30**，且 125 号实验被磁盘守卫中止。结论：该路径已证伪并丢弃；它不是记忆方案，因为没有任何「写进权重」的通道。（出 3 / 入 1）
- `exp-ws-tanh-numeric-collapse` [partial] **经验：tanh 饱和把离散整数坍缩——所有数字符号的动作 embedding 变成同一个** — 动作语义编码把整数参数走连续 tanh 通道，结果 `tanh(45)…tanh(57)` 全部求值为 1.0，导致 0–9 与减号的 `emit_symbol` 动作 embedding **完全相同**、在读出中不可区分。修法是对 `parameter.codepoint` 在 ASCII 可打印范围 [32,126] 改用**离散 token**（`codepoint:<n>`），其他整数（dx/dy）仍保持连续编码。代价明确：embedding 身份改变 ⇒ 旧 checkpoint 失效、必须重训。（出 2 / 入 1）
- `exp-ws-xiaomeng-doc-loud-evidence-thin` [partial] **经验：「精彩标题 + 不可失败的验证 + 修复未执行」在一天里重复了 6 次** — C 分支在 2026-10-04 一天内出现 6 次同一模式：标题宣称"COMPLETE/彻底解决/真实神经训练成功"，而同一批产物里 src/ 改动为 0、验证脚本不可失败（0 assert 或用 return 代替断言）、或留出评估根本没加载训练后的 checkpoint。典型证据：`task_learning_verified=TRUE` 来自规则知识库模拟且训练判定写死 VERIFIED；留出集 0/3 的结果文件在宣布完成前被删除；"配置缺失"诊断只解释了手搓 adapter 的测试路径。该模式必须靠外部实测才能发现。（出 3 / 入 3）

## achievements/ — `achievement`（10 条）

> 本节统计：节点 10 ｜ 出边 13 ｜ 入边 6 ｜ 孤立节点 0

- `ach-ext-dn-growth-bounded-production-chain` [partial] **DN-Growth P1-v2 成果——受限真实文件闭环（两独立进程 write/read 经验、memory 选真 action、ledger seq 6）** — P1-v2 受限真实文件闭环：p1-ledger-v8 + 严格 RUNTIME_VERIFIED + 五项全绑定；memory 从候选中选出真实 read action，结算到 ledger sequence 6；重复 request 篡改 fail closed；507 passed。登记 CANDIDATE/BOUNDED_PRODUCTION_CHAIN。（出 1 / 入 0）
- `ach-ext-hem-b0-crash-recovery` [keep] **嵌合 B0 成果——强杀恢复 18/18、状态损坏回滚 24/24，且 exactly-once 被窗口证据证实** — B0 三 seed 全过：b0_receipt 的 b0b 72/72 checks（18 runs：6 kill pos×3 seed）、B0d 24/24、pytest 60 passed、duplicate/missing 0；18 个强杀 run 都命中 output 已 fsync、state 未提交窗口（每 run 有 REPLAY）⇒ exactly-once 被真正验证。（出 1 / 入 1）
- `ach-ext-psi-lang-zero-training-circuits` [partial] **Ψ-lang 零训练电路读数：mod-add 1012 权重 100%、智能骨架 17/17+30/30×6、答案层位** — 已停的权重研究分支留下的可复算读数：Fourier mod-add p=23,K=11 acc=1.0/1012 权重（trained 52608→0.687）；智能骨架知识 17/17、归纳 30/30、1–5 步传递各 30/30；答案首次 top1 在 L32–33/39。均为指定构造，不等于完整通用能力。（出 0 / 入 1）
- `ach-ext-v3-sparse-readout` [partial] **局部误差 v3 成果——蘑菇体式稀疏读出把一阶拷贝从 3/7 拉到 7/7 并冻结** — v3 一阶拷贝验收通过：7 seed 全过 42/42（bits drop 中位 1.680），top-32 稀疏码未退化（使用熵 ~8.48/9、约 497/512 维被用）。4,890,269 B 冻结产物已移入 archive/legacy_brain3_system_2026-10-30/artifacts/；未装回 Brain3。（出 2 / 入 0）
- `ach-ext-v5-acceptance` [partial] **局部误差 v5 成果——连续时间核心、跨 turn 状态、绑定迹解码三项验收通过（各 3/3 seed）** — 三份 v5 验收 JSON 直读：跨 turn 状态 3/3（seen/heldout=1.0、reset 0.25、checkpoint diff=0）；连续时间 3/3（斜率 1.026/1.042/1.022、freeze/resume 精确）；绑定迹 3/3（on_top1 ≈1.0、off_top1 全 0.03125，根因 mass 漂移、冻结 mass_lr=0 修复）。（出 1 / 入 0）
- `ach-ext-xiaomeng2-holdout-readings` [keep] **小梦2 成果——题面零交集留出上的 65.00% / 71.96% 外推读数（含两条负证）** — 题面零交集留出上的可复算读数：一位数 65.00%（78/120，z=+20.98）、两位数 71.96%（77/107，z=+22.30），各带独立负证（D 6.93%/E 10.91%、D2 9.20%/E2 9.26%）。R1 修复把留出从 9.09% 抬到 65.00%；适用范围已被收窄为"仅线性关系"。（出 2 / 入 0）
- `ach-ext-xiaomeng2-live-pilot-13` [partial] **小梦2 成果——live-pilot-13 上第一次拿到独立 VERIFIED 的动作后果与 4 个被接受的生长代** — live-pilot-13（真实窗口+真实输入）实测：146 次派发中 40 个独立 VERIFIED 后果、4 个被接受的 DN 生长代（目标维留出误差 646→401 与 156→71）、behavior_improved_on_held_out=True、6 次延迟回访、经验跨重启恢复；task_learning_verified 仍 false。（出 1 / 入 0）
- `ach-ws-cni-p0-03-local-model-acceptance` [partial] **成果：本地 Ornith-1.5-35B-A3B 端到端跑通 CNI-X 的 P0-03 合同冻结任务** — 本地 Ornith-1.5-35B-A3B 跑通 CNI-X 的 P0-03 合同冻结：completion 7983 token（finish=stop，未截断）、4896 字符 / 188 行、333.1 秒、23.97 tok/s，五条验收条件全过，还自主发现 causation_id 漏列的设计缺口；产出是候选，4 个设计决策点待人工拍板。（出 2 / 入 3）
- `ach-ws-droot-multimodal-sensor-training` [partial] [资料·仅存做法] **D:/TRAINING_MULTIMODAL_LOG.jsonl：只训传感器参数的多模态训练（第 5 次 accepted=true，形状是硬骨头）** — 54 行训练日志记录 7 次尝试：前 4 次 `accepted=false`，第 5 次（950 步）**accepted=true**，末次读数 color n=20 **1.0** / shape n=20 **0.75** / audio n=30 **1.0**，seen_color **1.0** / seen_shape **1.0**；每次 note 都写 "Only sensor parameters trained; original 160D F parameters kept fixed"。即：在冻结 160 维主干的前提下，只训约 25 万参数的新传感器适配器，就能把 color/audio 拉满、shape 只到 0.75。（出 1 / 入 0）
- `ach-ws-dsh-upgrades-acceptance` [partial] [资料·仅存做法] **成果：DSH「取长补短」九项改造逐项验收（含三条被拒/部分通过）** — 一轮把 DSH 改造成「能看屏幕、能持久登录、有技能、会自动记忆、有危险操作确认」的改造，交付后逐项验收：9 项里 7 项通过、1 项部分通过（PTC run_code 可用但 3 步实操待做）、1 项未测（Office 渲染）。验收每项都给了可复核证据（工具清单、Cookie 库字段、被拒错误串、request/header 快照）。（出 2 / 入 1）

## decisions/ — `decision`（10 条）

> 本节统计：节点 10 ｜ 出边 16 ｜ 入边 18 ｜ 孤立节点 2

- `dec-ext-code-index-optional-clue` [partial] **决策：把 code_index 当可选线索，绝不把工具输出当证据** — 本知识库接收 codebase-memory-mcp 的方式定为：只在卡片里留 repo/project_id/indexed_at 三元的**线索**，并显式写明"取用前先用 list_projects 核验、过期即不可信"；任何结论仍必须回到工作树取文件:行。代价是放弃了"代码符号级关系"这一层的直接可用性。（出 1 / 入 0）
- `dec-ext-local-error-single-implementation` [partial] **决策：局部误差统一到一个 DivisionLocalErrorField，旧稀疏/资格迹/树突证据须重验或标 non-canonical** — 把 v1/v2/v3、sparse/dense、dendritic、conductance 多套变体统一成唯一实现 DivisionLocalErrorField 加一份 canonical config：连续 ThinkState 跨 turn 优先、电导经异质 W_c 驱动 H 保持 d 维、读出用逐格 G/Q 局部预测。代价：旧证据须重验或标 non-canonical。（出 2 / 入 0）
- `dec-ext-xiaomeng2-single-next-step` [partial] **决策：小梦2 的唯一一条下一步是"让产出的值成为下一次运算的输入"** — 定下"不许分叉"的唯一一条下一步：让产出的值成为下一次运算的输入（组合性的唯一缺口）。理由：没有组合，结构里再多能力也只是互不相干的函数；图→决策直连读数虽已到手（图侧 7.23% vs 池侧 71.96%），仍被降到第 3。红线：不碰 math_verifier 的 canonical_answer/judge。（出 1 / 入 0）
- `dec-kb-content-first-over-index` [未标 deletion_readiness] **把本知识库定为「删源自足的内容本体」，而不是索引** — 因为用户计划删除全部老项目，本库从"索引卡系统"改为"内容本体"：卡片必须删源后自足，新增 code/ 逐字抢救源码，新增 deletion_readiness 作为批删除的唯一依据。代价是提取成本大幅上升，且大量项目只能停在 partial/not-ready。（出 0 / 入 1）
- `dec-ws-brain3-single-checkpoint` [partial] **决策：Brain3 只允许一个认知体、一个 checkpoint、一个入口、一个版本** — Brain3 把「同一个意识体持续成长」写成五条硬约束：一个认知体（禁 MoE/第二答案网络/并列 runtime）、一个 checkpoint（原地推进）、一个入口、版本只由 Git 管（禁 _old/_new/v2/latest 后缀）、WIP=1（施工表 20 条永久规则）。代价是没有回滚点。（出 3 / 入 1）
- `dec-ws-deletion-ledger-csv` [partial] **决策：批量删除前先导出 CSV 台账（id / 场景 / 资源包），删除动作与台账分离** — 清理成批内容时，本项目把「删了什么」先写成 CSV 台账再执行删除：`deleted_removed_maps.csv`(9.1 KB, 表头 id,scene,spawn,world_version) 与 `deleted_removed_assets.csv`(659 B, 表头 id,asset_type,manifest) 留在工作区的 cleanup-review 目录，而删除脚本本身只负责过滤与 unlink。代价是删除不可逆（台账只保信息不保内容）。（出 0 / 入 0）
- `dec-ws-evidence-preservation-policy` [partial] **决策：证据保全规则——data/ 可以不入库，但清单与 manifest 摘要必须入库、负结果禁止删除** — 一天内原始证据被删两次（`data/` 从未入库 ⇒ 不可恢复）后定下的规则：①每次运行必须提交**证据清单 + manifest 摘要**（commit + 源 sha256 + 留出声明 + VERIFIED/FAILED/INCONCLUSIVE 计数）；②**禁止删除负结果**；③恢复件必须标注「[恢复件]/注记版」并与原件逐字节比对；④证据文件要真的进 git 跟踪（本例通过 `.gitignore` 放行 `reports/m7_*.json` 实现）。核心是把「data/ 不入库」与「证据可复核」这两件事拆开处理。（出 3 / 入 1）
- `dec-ws-keep-negative-evidence` [ready] **决策：不承诺零错误，只承诺「可发现/可回滚/可追溯/不可静默」四性质 + 七道闸** — 在一天内发生 6 次真实事故后，项目（C:/AI/新版小梦）定下不承诺「永远不出错」，只承诺四条性质：可发现（能力声称附可复算命令）、可回滚（身份 digest 升版 + previous-best）、可追溯（证据绑 commit + 源 sha256、负结果永久保留）、不可静默（未经独立验证的结论不得进文档/标签/状态表）；并固化成七道闸、每轮固定动作与四条红线。（出 3 / 入 14）
- `dec-ws-sw-first-hardware-later` [ready] **决策：本机故障先软件排查到底，硬件层疑点交给用户物理处理** — 远程画面卡顿排查出 8 个根因后，决定「软件可修的先全部修完并用读数验证，硬件层的疑点（BIOS 仍是 2024-08、8 次非正常关机、5 次 WHEA 未更正错误、4 次 PCIe 根端口已更正错误）不硬扛，列出物理处理清单交用户」。理由是软件层有确定收益与可回滚路径，硬件层需要物理接触且不可由 agent 执行。（出 0 / 入 0）
- `dec-ws-xiaomeng-two-branches-only-borrow` [partial] **决策：C/D 两分支「只相互借鉴、禁止合并」及其可借/不可借清单** — 用户 2026-10-04 指令：C 盘与 D 盘是两个独立分支，**只允许相互借鉴，禁止合并**——两条线并行存在的意义就是保留对照与两条不同的探索路径，合并会抹掉对照。由此定出「可借知识、不可借证据与代码」清单：可借预注册模板/判据设计/失败结案方式/评审清单/被证伪的假设/合同思路；不可借对方的 data 证据根、tag 与验收结论、整段实现、状态文档；借用必须在各自 docs/ 留痕。（出 3 / 入 1）

## archive/ — `archive`（0 条）

> 本节统计：节点 0 ｜ 出边 0 ｜ 入边 0 ｜ 孤立节点 0

- （空）

## inbox/ — `inbox`（0 条）

> 本节统计：节点 0 ｜ 出边 0 ｜ 入边 0 ｜ 孤立节点 0

- （空）

## 孤立节点（既无出边也无入边）

- `dec-ws-deletion-ledger-csv` 决策：批量删除前先导出 CSV 台账（id / 场景 / 资源包），删除动作与台账分离
- `dec-ws-sw-first-hardware-later` 决策：本机故障先软件排查到底，硬件层疑点交给用户物理处理
- `exp-ext-gpu-env-broken-interpreter` gpu_env 解释器断链：base Python 被清理连带删除，torch/DML 包完好，embeddable 3.10.11 可复活
- `know-ext-research-iron-rules` 用户研究铁律（2026-12-24）：结论必须有依据、全条件链一起核、理论可算不实证、禁止只看局部
- `proj-ext-root-autodl` C:\root\autodl-tmp\corpus_sft——两份小 jsonl（算术竖式思维链 sm_arith＋m1_full_v2）
- `proj-ext-v4test-scripts` C:\v4test_scripts——GPT-SoVITS V4 零样本推理的 9 个验收/调试脚本（59.6 KB）

## 断开的边（target 指向尚未存在的节点）

- （无）
