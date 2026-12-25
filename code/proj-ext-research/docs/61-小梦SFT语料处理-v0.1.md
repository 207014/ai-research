# 61 小梦SFT语料处理 v0.1（盘点/清洗/转换器/适配检查/交织池）

> 2026-12-10 建。任务＝把 D:\语言能力语料\ 的"小梦"事件流语料处理成自研模型 SFT 可直接吃的格式，**只备料不训练**。
> 小梦＝我们模型的名字，语料原文不改名，哪个模型出来都用小梦（负责人令）。
> 纪律执行情况：未编辑 life 源码（转换器独立，只读 import `life.model.vocab`）；未跑 35B、未加载任何模型权重；
> 全程 CPU 单进程轻量脚本（json/tokenizers，无 torch 前向）；所有数字对出处（原始回执在 `D:\语言能力语料\sft_ready\*.json`）。

## 〇、产物一览

| 文件 | 内容 |
|---|---|
| `D:\语言能力语料\convert_to_sft.py` | 转换器（inventory/clean/convert/pool/verify/all 六个子命令，可重跑复现） |
| `D:\语言能力语料\sft_ready\sft_tokens.jsonl` | **SFT 主数据**：4681 段，{tokens, target_mask, sample_id, segment_id, meta} |
| `D:\语言能力语料\sft_ready\old_interleave_pool.jsonl` | **旧语料交织池**：2000 句（clean_c 真实句，与 SFT 零重叠） |
| `D:\语言能力语料\sft_ready\clean_all.jsonl` | 清洗后原始层 4601 条（保留 checks/feedback_links/时间戳，后续重切用） |
| `D:\语言能力语料\sft_ready\rejects.jsonl` | 剔除 1134 条（含原文与理由，可追溯） |
| `D:\语言能力语料\sft_ready\inventory.json` | 盘点原始回执（8 文件逐项统计） |
| `D:\语言能力语料\sft_ready\clean_stats.json` | 清洗统计＋1426 条改名逐条记录 |
| `D:\语言能力语料\sft_ready\convert_stats.json` | 转换统计（长度/目标占比/id 范围/往返验证） |
| `D:\语言能力语料\sft_ready\verify.json` | 独立复核回执（0 失败） |
| `D:\语言能力语料\sft_ready\perceive_sim.json` | perceive 256 分块 mask 对齐模拟（0 错） |
| `D:\语言能力语料\sft_ready\tokenizer_coverage.json` | 分词器全量往返检查（51519/51519 无损） |
| `D:\语言能力语料\sft_ready\pool_stats.json` / `per_file_segments.json` | 池统计 / 每文件段数 |

原始 8 个 jsonl **未动过一个字节**（清洗产物全部另存 sft_ready\）。

## 一、盘点（inventory.json）

8 个 jsonl 共 **5735 行**，可解析 5731 条，坏 JSON 4 行。全部 language=zh-CN，training_purpose=memory_dialogue_sft。
格式统一为事件流 {sample_id, stream_id, language, training_purpose, primary_type, scene, sessions, events[], checks, feedback_links}，
events 按模型接收顺序排列（时间戳单调不减，抽查主语料 1315 条全部单调）。无格式差异（同一规范 §99 交付格式）。

| 文件 | 角色 | 行数 | 事件数 p50/max | session p50/max | 备注 |
|---|---|---:|---|---|---|
| 小梦中文自然对话SFT_主语料.jsonl | **主语料（权威）** | 1315 | 6 / 226 | 2 / 18 | xm_chat_000001..001315 |
| 小梦中文语言能力高质量语料.jsonl | 语言能力批 | 1420（坏2） | 4 / 28 | 2 / 4 | xm_lang_*；stream_id 撞主语料命名空间（见清洗2） |
| 小梦中文语言能力超长主语料.jsonl | **超长批** | 173 | 140 / 326 | 8 / 24 | 含 880001..040 与 manual_20261017/18 手写；8 条撞主语料 id（见清洗3） |
| 小梦中文自然对话SFT_独立手写_A.jsonl | 手写批 A | 700（坏1） | 6 / 12 | 2 / 4 | xma_* |
| 小梦中文自然对话SFT_独立手写_B.jsonl | 手写批 B | 924 | 4 / 110 | 2 / 11 | xmb_* |
| 小梦中文自然对话SFT_独立手写_C_1000批.jsonl | 手写批 C | 60 | 4 / 5 | 1 / 3 | xmc_000041..000100 |
| 小梦中文自然对话SFT_超长事件_连续手写_C.jsonl | 超长手写 C | 12 | 14 / 128 | 2 / 10 | xmc_000001..000012（与 1000 批不撞号） |
| 小梦中文自然对话SFT.jsonl | **旧一代生成稿** | 1131（坏1） | 6 / 16 | 2 / 3 | 1130 条 id 与主语料全撞、内容全不同（抽查确认是不同对话，非修订同文） |

- **重复**：sample_id 撞号 1138（旧批 1130＋超长 8）；content 哈希（role+content 序列 SHA-256）重复 **0**；归一化空白后重复 **0**；
  句级近似重复（≥6 字句 Jaccard≥0.5）**0 对**；同开场白 2 对（xm_lang_000234/000474、001094/001274）只共享 1 句、其余不同，保留记账。
- **质量分布**（assistant 回复字数）：主语料 p50=62/max 218；高质量 p50=75/max 441；超长 p50=35/max 189；手写 A/B/C p50=58/84/31。
  七类 primary_type 配额符合规范 §102；另有 2 条非标准类型 `experience_transfer`（xm_chat_001283/001284，保留记警告）。
  tool 事件 0；train_target=false 的 assistant 共 3 条（手写 A 1 条＋旧批 2 条，旧批整体剔除后剩 1 条受控错误示范）。
  checks 盘点全量 5893 条、feedback_links 非空 859 条（清洗后保留层为 4762 / 734）——**全部保留**在原始层与 meta（负责人令：SFT 不用但不删）。
- 异常记账（不剔除）：xm_chat_001306 e058 的 revision_of="e16" 应为 "e016"（该样本事件号三位补零，引用漏零）；
  1 处 content 含字面 `\r`（xmb_000518 e2，正文在讲 CRLF，是真实内容非损坏）。
- 隐藏暂存 `.pending_sft_1131_1200`（8 文件 70 条）：sample_id 全部已并入主语料，**不重复处理**。
- 注入风险扫描：content 含 life 特殊 token 字面量（<外> 等）**0**；含 Qwen added token 字面量（<|im_start|> 等）**0**。

## 二、清洗（clean_stats.json / rejects.jsonl）

**输入 5735 行 → 保留 4601 条，剔除 1134 条**。全部剔除有原文回执：

| 剔除原因 | 条数 | 说明 |
|---|---:|---|
| json_error（损坏行） | 4 | 高质量 508/806、手写A 281、旧批 666。均为作者笔误（LaTeX/正则/Windows 路径的反斜杠未转义、内嵌引号未转义），已验证可确定性修复（`D:\研究\tmp\sft61_work\test_repair.py`），按负责人令先剔除留痕，是否修复补回由负责人定 |
| dup_sample_id＋stream_id_conflict（旧批） | 1130 | 小梦中文自然对话SFT.jsonl 整批为旧一代生成稿，与主语料同 id 不同内容，主语料为权威版，按 sample_id 去重保先（主语料在前） |
| 空 content / 非 zh-CN / content 哈希重复 | 0 | 规则照设防，盘点无此类 |

**改名 1426 条**（内容不动，只改标识，逐条记录在 clean_stats.json.renames）：
1. 超长主语料 8 条撞号 `xm_chat_001214..001221` → `xm_long_*`（stream 同步 → `xm_long_stream_*`）。它们与主语料同号样本内容完全不同（如 001214：超长＝旧物交换小程序项目 100 事件，主语料＝历史小论文 44 事件），是撞号不是重复，改名保留。
2. 高质量语料 1418 条 stream_id `xm_stream_*` → `xm_lang_stream_*`。它与主语料 1313 个 stream 同号但互不相关（xm_stream_000001：主语料＝改表格，高质量＝米饭夹生），违反规范 §100"不能把互不相关的情景混成一个流"，按文件命名空间隔离。sample_id（xm_lang_*）本就不撞，未改。

改名后 sample_id、stream_id、content 哈希三者全局唯一（4601/4601/4601），同 stream 不再跨文件混流。

## 三、转换规则（convert_to_sft.py，全部对源码不猜）

**分词器**：`C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json`（248044 基础 BPE＋26 added）。
**id 空间**：输出 life 空间——特殊 0..29（`life/model/vocab.py` SPECIALS），内容 id＝Qwen id＋30，上限 248100。
与现行 `QwenLifeVocab` 完全同构（`D:\研究\tmp\alive60_work\alive_core.py` L121-152、`C:\权重研究\tmp_psi\native_torch.py` L698-730）；
运行引擎内部把 life 特殊换算到 qwen 248070..248099（NT.forward L665-676），转换器不越权做引擎侧换算。

**每事件编码**（＝life 现行对话流格式，`life/train/data.py make_dialogue_stream` L157-178）：

```
user 事件      → [<外>] content_ids [<止>]           mask 全 False（上下文）
assistant 事件 → [<自>] [<说>] content_ids [<止>]     content_ids＋末尾<止> mask=True；<自><说> False
  train_target=false 的 assistant（受控错误示范，规范§98）→ 同格式但 mask 全 False
tool 事件      → [<果>] content_ids [<止>]           mask 全 False（本批无 tool）
```

- 角色标记只用 life 现有特殊 token，未发明新 token。<外>＝外界输入口（perceive/tick 的世界格），<自><说>＝自己发声格。
- **<止> 计入 CE 目标**：语料规范 §103.9"只对合格 assistant 目标及对话协议需要的结束标记计算主要 SFT loss"；
  tick 的生成循环靠 <止> 停（life.py L383-389），不学停就不会闭嘴。模式标记 <自><说> 本身 mask=False（负责人令口径：content 作目标；
  是否加模式监督是后续 SFT 阶段的决定，数据里 token 都在，改 mask 即可，不用重转）。
- **target_mask 语义与 perceive 对齐**：mask 与 tokens 等长，True＝该位置 token 本身要被预测。
  `life.perceive`（life.py L233-245）内部 y=toks[1:]、mask=target_mask[1:]，即 mask[i]=True 表示"预测 toks[i]"。
  已按 256 分块逐位模拟核对（perceive_sim.json：8575 块、8315 块有损失、875561 个监督位全部落在 assistant 目标 content/<止> 上，0 错位）。
- **多 session**：按 events 数组顺序拼一条连续序列（规范 §100 events 即接收顺序，不按 source_event_time 重排），
  同 stream 保持连续思维；session 边界、observed_time 逐事件放 meta.event_spans（规范 §91/§103.4：时间由训练程序走 <时> 时间路径送入，
  不混进正文 token；本转换器不发明时间正文）。
- **超长切片**（规范 §29-31、§103.10）：原始对话 >4096 token（window＝compile_35b.make_cfg window_max）时按**事件边界**切重叠连续窗：
  每段 ≤4096；从贪心装满处向前回退 ≤1024 token 找 user 事件作下一段窗首（实测 80 个衔接处全部回退到 user，重叠 18..67 事件）；
  **每个 assistant 目标只在首次覆盖段被监督一次**，重叠段里降为上下文（防重复监督同一答案，规范 §103.10）；
  无新监督目标的尾段不输出（本次 0 段被丢）。79 个超长样本 → 159 段；4601 样本共 **4681 段**。
- **unit_cap=64 是库切句参数不是数据约束**：`LifeModel._scan`（model.py L170-201）在 end_ids 或满 64 token 处切句入库，
  编译身体 end_ids=set()（compile_35b.py L191）故纯按 64 切。超长事件由运行时自己切句，转换器**不预切事件**；
  事件长度 p50=26 / p90=54 / max=250 token，2338/51519（4.5%）事件超 64，属正常运行范围。
- **meta 保留**：stream_id、sessions、event_spans（event_id/role/train_target/session_id/observed_time/token 区间/本段是否监督）、
  **checks、feedback_links 原样**、source_file/source_line/content_hash、改名前原 id、段号/总段数。行与行＝独立事件流，
  SFT 程序按规范 §103.6 跨流隔离状态，行内连续。

**输出行格式**（`sft_tokens.jsonl`，供 life.perceive/learn_step 直接用）：

```json
{"tokens":[2,95902,...], "target_mask":[false,...,true,...],
 "sample_id":"xm_chat_000001", "segment_id":"xm_chat_000001",
 "meta":{"stream_id":"xm_stream_000001","event_spans":[...],"checks":[...],"feedback_links":[...],...}}
```

调用方式（后续 SFT 用，本任务不跑）：`life.perceive(row["tokens"], row["target_mask"])`；
多段样本按 segment_index 顺序在同一主体上连续送入（同 stream 状态接力），跨样本隔离由 SFT 程序负责。

## 四、适配检查（convert_stats.json / verify.json / perceive_sim.json / tokenizer_coverage.json）

| 项 | 结果 |
|---|---|
| 段长分布（token） | n=4681，min 30 / p50 147 / p90 403 / p99 4081 / **max 4096**；超窗段 **0** |
| 原始样本长 | p50 145 / p99 4666 / max 8455；>4096 共 79 条（超长主语料 54＋主语料 18＋手写B 2＋超长手写C 5） |
| assistant 目标占比 | 全量 **54.31%**（875561/1612021 token）；按段 p50 0.5818 / min 0.0059 / max 0.8171 |
| 可监督 assistant 事件 | 25312 个，**每个恰好被监督一次**（缺失 0、重复 0） |
| id 范围 | 实测 [2, 248066] ⊂ [0, 248100)，**无越界** |
| 词表覆盖 | Qwen byte-level BPE 对全部 51519 个事件 content **逐条 encode→decode 往返无损 51519/51519**；无 <unk> 吞字风险（byte-level 全覆盖）。生僻字符（℃→≈₂√≥ 等 42 种）都在词表内正常编码 |
| life 空间往返 | 4681 段全量 decode＝标记＋原文逐字符一致（verify.json roundtrip 0 fail） |
| perceive 分块模拟 | 按 life.py L233-245 的 256 切块逐位核对 mask：8575 块 0 错位；每段末尾 assistant <止> 均进 y 且被监督 |
| 段首上下文 | 4681 段全部以 user 事件开头（目标必有前置上下文） |
| mask 形状 | 全部段 mask[0]=False；上下文事件（user/tool/受控错误）上 True 计 0 |

**已知边界（如实报，不隐瞒）**：
- 转换只做"格式适配＋结构验证"，**没有**做规范 §61/§82 的语义级人工质检（事实一致性/自然度），那属于语料生成方的验收，原始 checks 字段已保留供后续机器/人工核。
- 切片重叠以"事件"为单位回退（≤1024 token 预算内），不是固定 256 token 重叠（规范 §103.10 明确不固定 256）。
- 长对话切片的跨段状态：规范 §29 的"必要历史必须在窗口内"由重叠窗保证近期上下文；**更早的依赖**（如 300 事件前提到 200 事件后引用）按规范 §94 走后续正式长期记忆路径，本批数据 meta.event_spans 保留了完整定位信息，不伪造隐藏摘要。
- 时间信息在 meta 不在正文 token：接 <时> 通道是后续 SFT 程序的活（规范 §103.4），本次按负责人令只备 token 序列。

## 五、旧语料交织池（pool_stats.json）

- 来源：`D:\语料\zh_clean\clean_c.jsonl` 前 3000 行真实文章（37.5GB 文件只读头部，不霍霍磁盘），
  切句过滤与现行 `alive_core.load_old_corpus`（L1187-1216）同口径：6..36 字＋句号、含 CJK、3..32 token、去重。
- 候选 86834 句，seed=7 洗牌，取 **2000 句**；剔除：重复 1、token 长度不合 2、**与 SFT content 重叠 0**
  （逐句检查句体是否出现在任何清洗后 SFT 正文里；verify 再独立复核一遍：2000 句 0 重叠、0 坏行、decode 往返一致）。
- 输出格式与主数据同构：{tokens, target_mask 全 True, sample_id:"oldpool_*", meta:{source_line, text, purpose:"sft_interleave_retention"}}。
  全 True＝世界来源文本整句作学习目标，与 alive60 学会且不忘实验的旧语料交织完全同口径（run_alive.py L295：`life.perceive(ids,[True]*len(ids))`）。
- 用法（后续 SFT）：52 调制开＋每轮 SFT 样本间插旧句（44 号配方＝9 新＋4 旧打散），池句直接 perceive＋lib_append(SRC_WORLD)。
  池长分布 p50 13 / max 31 token，2000 句一轮抽 4 句可支撑 500 轮不重复。不够可 `--n` 加大重跑（clean_c 还有海量未读行）。

## 六、复现与后续

```
python -I D:\语言能力语料\convert_to_sft.py all      # 盘点+清洗+转换+池+验证 全链
python -I D:\语言能力语料\convert_to_sft.py verify   # 只复核
```

后续 SFT（另行任务，未跑）：加载 compiled_35b_self ＋ 52 调制，逐行 perceive(tokens, target_mask)，
同 stream 多段按序连续，跨流隔离，间插 oldpool 句保旧；模式标记监督、<时> 时间通道、长期记忆路径按规范 §103 接入时定。
4 条可修复坏行是否补回、xm_chat_001306 的 revision_of 笔误是否修，留负责人定夺（原文都在 rejects.jsonl / clean_all.jsonl）。