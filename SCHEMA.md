# SCHEMA — 知识库字段与关系契约 v1

> 本文件是**字段与关系的唯一权威**。任何节点、工具、消费方与本文件冲突，以本文件为准。
> 修改契约必须同时改 `tools/kb.py` 的校验实现，并让 `python tools\kb.py validate` 通过。
> 契约版本：**v1.1**（2026-11-01）。v1.1 相对 v1 是**纯增量**（新增可选字段、新增一个非索引目录 `code/`、新增自足性要求），不破坏已按 v1 写好的节点。
> 破坏性变更必须升 `v2` 并在 `decisions/` 留一条决策记录。
>
> **v1.1 的首要原则（用户 2026-11-01 明确指示）：原项目迟早会被删除，本库不是"指向原文件的索引"。**
> 卡片必须**自足**：把 `source_paths` 里的文件全部删掉之后，这张卡仍然要能让人（或 agent）复现出当时的经验、方法和代码。
> 因此 `unread: true` 对于"将被删除"的项目是**不合格产物**——它看着像知识，删掉源文件后什么都不剩。详见 §8。

---

## 0. 一句话

**每个知识点是一个 Markdown 文件，头部是 YAML frontmatter（机器读），正文是给人和 agent 读的解释；文件之间的关系写成带类型的边，工具据此生成双向可遍历的图谱。**

真源是 Markdown。`index.json` / `graph.json` / `INDEX.md` 是**生成的投影**，删除后可完整重建，手改无效。

---

## 1. 目录与类型

| 目录 | `type` | 放什么 |
|---|---|---|
| `inbox/` | `inbox` | 快速捕获。尚未分类、尚未验证的东西。**唯一允许 `status: raw` 的目录。** |
| `projects/` | `project` | 项目档案卡：它是什么、到哪一步、结论、留下的资产、坑。老项目迁移卡在这里。 |
| `knowledge/` | `knowledge` | 可复用的技术知识：原理、机制、API 事实、方法、判定口径。**与具体项目解耦。** |
| `experience/` | `experience` | 项目经验与教训：踩过的坑、误判、返工原因、如何避免。含负结果。 |
| `achievements/` | `achievement` | 技术成果：交付物、可复算读数、通过验收的机制、里程碑。 |
| `decisions/` | `decision` | 决策记录（ADR 风格）：选了什么、为什么、代价、何时被取代。 |
| `archive/` | `archive` | 已停用/已清理/已作废项目的**处置台账**：处置动作、可回退路径、证据。 |
| `code/` | — | **从老项目抢救出来的真实源码**，逐字复制、不改编、不美化。**不是节点**，不被索引。每个包一个子目录 `code/<节点id>/`，由卡片的 `salvaged_code` 指向。原项目删除后，这里是它唯一还活着的那部分。 |
| `assets/` | — | 二进制附件（图、模型、压缩包）。**不是节点**，不被索引。按内容寻址命名。 |
| `tools/` | — | `kb.py` 与测试。不是节点。 |
| `_templates/` | — | 模板。不是节点。以下划线开头的目录一律不索引。 |

**约束**：`type` 必须与所在目录一致。`validate` 会硬报错。

---

## 2. 节点 ID

```
<prefix>-<slug>
```

| 前缀 | 用于 type |
|---|---|
| `proj-` | project |
| `know-` | knowledge |
| `exp-` | experience |
| `ach-` | achievement |
| `dec-` | decision |
| `arc-` | archive |
| `inb-` | inbox |

- `slug` 只允许 `[a-z0-9]` 与 `-`，长度 1–64，不得以 `-` 结尾、不得出现连续 `--`。
- **全局唯一**。改 id 会打断所有指向它的边，属于破坏性变更。
- 迁移来的老项目：workspace 堆用 `proj-ws-<slug>`，其他盘的项目根用 `proj-ext-<slug>`。
- 文件名**不必**等于 id，但推荐 `projects/<id 去掉前缀>.md` 这种可读命名；工具按 frontmatter 的 `id` 索引，不按文件名。

---

## 3. frontmatter 字段

### 3.1 必填

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 见 §2，全局唯一 |
| `title` | string | 人读标题，中文为主，≤80 字 |
| `type` | enum | 见 §1，须与目录一致 |
| `status` | enum | `raw` \| `active` \| `paused` \| `done` \| `archived` \| `falsified` \| `superseded` |
| `created` | date | `YYYY-MM-DD` |
| `updated` | date | `YYYY-MM-DD`，手改内容时必须同步更新 |
| `summary` | string | 一句话，≤200 字。**这是 agent 检索时第一眼看到的东西，必须能独立读懂。** |

### 3.2 强烈推荐

| 字段 | 类型 | 说明 |
|---|---|---|
| `tags` | string[] | 自由标签，小写英文或中文，用于分组。例：`[godot, 地图, 逆向]` |
| `source_paths` | string[] | **事实来源**。本卡片的结论出自哪些磁盘路径。可复核的锚。 |
| `confidence` | enum | `high` \| `medium` \| `low`。默认 `medium`。 |
| `unread` | bool | `true` = 语义层尚未真正读过原文，只有自动扫描的事实层。**默认 `true`。** |

### 3.3 可选

| 字段 | 类型 | 说明 |
|---|---|---|
| `aliases` | string[] | 别名/旧名，便于检索命中 |
| `code_index` | object | 接 `codebase-memory-mcp`：`{repo, project_id, indexed_at}` |
| `extraction` | object | `{read_level: full\|partial\|scan-only\|not-applicable, files_read: <int>, notes: <str>}`。**它回答"这张卡到底读过多少原文"。** 四档的含义与后果见 §8.2。 |
| `deletion_readiness` | enum | `ready` \| `partial` \| `not-ready` \| `keep`。见 §9。**项目类节点的头号字段。** |
| `what_would_be_lost` | string | **若现在删掉原项目，会永久失去什么。**必须具体（哪个读数、哪个口径、哪个脚本）。给用户批删除时看的。 |
| `salvaged_code` | (string \| object)[] | 已逐字复制进 `code/` 的真实文件。简写为路径字符串（`code/proj-demo/_build_map.py`）；全写为 `{path, source_path, source_sha256, copied_at}`（**推荐**，理由见 §8.4）。**`path` 必须真实存在**，否则校验报硬错误 `salvaged_code_missing`。 |
| `reproduce` | string | **照着这张卡，怎么把东西重新做出来 / 重新拿回来。**必须是**可执行步骤**（动作 + 参数 + 判据），不是"见某文档"。**原料型对象（`material_only: true`）必填。** 见 §8.5。 |
| `material_only` | bool | 本卡只承载**过程与口径**，**原料本体不进库**（语料、素材、日志、模型卡、批量原始数据）。判档规则见 §8.5——**它只管"要不要存原料"，不管"能不能删原料"。** |
| `references` | string[] | **参考了什么**——实现所依据的论文 / 上游仓库 / 文档 / 抓取件（写 URL，或写 `文件:行`）。**与 `source_paths` 区分**：`source_paths` 是本卡「事实出自哪」，`references` 是「被实现的那个东西当年参考了什么」。见 §8.7。 |
| `cleanup_candidate` | bool | 建议清理。**仅建议，工具与本库不执行任何删除。** |
| `cleanup_reason` | string | 为什么建议清理 |
| `superseded_by` | string | 便捷字段，等价于一条 `superseded_by` 边 |
| `relations` | object[] | 见 §4 |

### 3.4 完整示例

```markdown
---
id: proj-demo-asset-extract
title: 示例客户端源码与地图资源提取
type: project
status: archived
created: 2026-10-24
updated: 2026-11-01
summary: 从示例客户端包里提取精灵与地图资源，产出可导入 Godot 的资产，结论是客户端本身不含区域地图，只能拿素材。
tags: [godot, 逆向, 资产提取]
source_paths:
  - C:/work/project-a/client_src
  - C:/work/project-a/client_resources.zip
confidence: medium
unread: false
cleanup_candidate: true
cleanup_reason: 一次性解包产物，原始 zip 可重放
relations:
  - type: derived_from
    target: proj-demo-upstream-src
    evidence: "两处都从同一系客户端包解资源，同一套 Godot 导入脚本 _build_assets.py 复用"
  - type: contradicts
    target: know-demo-client-has-region-maps
    evidence: "实测客户端包内无区域地图容器；见 MEMORY.md 对应负结论"
  - type: led_to
    target: ach-demo-tilemap-import
    evidence: "client_src/_build_map.py 产出的 tscn 已被 Godot 工程加载"
---

## 是什么

## 到哪一步

## 结论与资产

## 坑
```

---

## 4. 关系（边）— 本库的一等公民

### 4.1 为什么必须有类型

「图书馆」只有**包含关系**（书架 → 书）。「世界模型」需要**因果、时序、张力**。没有类型的链接只是一堆 `[[...]]`，agent 无法回答「为什么会变成这样」和「这个结论被谁推翻了」。

### 4.2 边类型表（v1 封闭集，共 10 种）

| `type` | 方向语义 | 读作 | 反向边 |
|---|---|---|---|
| `caused_by` | 果 → 因 | 「本节点之所以如此，是因为 target」 | `led_to` |
| `led_to` | 因 → 果 | 「本节点导致了 target」 | `caused_by` |
| `depends_on` | 依赖 → 被依赖 | 「没有 target 就没有本节点」 | `reused_in` |
| `reused_in` | 被依赖 → 依赖 | 「本节点被 target 复用了」 | `depends_on` |
| `derived_from` | 衍生 → 母本 | 「本节点是从 target 衍生/拆分出来的」 | `led_to` |
| `supersedes` | 新 → 旧 | 「本节点取代了 target」 | `superseded_by` |
| `superseded_by` | 旧 → 新 | 「本节点已被 target 取代，不要再用」 | `supersedes` |
| `contradicts` | 张力 | 「本节点与 target 结论相反」 | `contradicts`（自反） |
| `evidence_for` | 证据 → 结论 | 「本节点是 target 的证据」 | `derived_from` |
| `part_of` | 部分 → 整体 | 「本节点是 target 的一部分」 | `led_to` |

反向边由 `kb.py build` **自动计算**，不要手写反向边（会造成双份真相）。

### 4.3 边的写法

```yaml
relations:
  - type: caused_by
    target: exp-ws-t58-self-injury
    evidence: "T58 事故后新增了护栏，见 xiaomeng2 docs/architecture/T65-教训清单与机械护栏-20260909.md"
  - type: superseded_by
    target: dec-kb-edge-model-v2
    evidence: "本卡 v1 口径被 v2 取代"
    inferred: false
  - type: contradicts
    target: know-some-claim
    evidence: null
    inferred: true          # ← 没证据就必须显式标 inferred
    note: "读起来像矛盾，但尚未复核原文"
```

### 4.4 边的硬规则（`validate` 强制）

1. `type` 必须在 §4.2 的封闭集内。
2. `target` 必须解析到**已存在的节点**；解析不到即 **broken edge**，`validate` 报错并退出码非 0。
3. **每条边必须有 `evidence`（非空字符串）或 `inferred: true`。** 二者皆无 → 硬错误。
   - 这是硬规则「结论必须来自真实推理」在数据层的落地：**禁止编造因果关系**。
4. `inferred: true` 的边必须在 `note` 里写清「为什么还没证据」，并且 `confidence` 不得高于 `low`。
5. 不得写自指边（`target == id`），除非 `type` 是 `contradicts` 之外的用途且在 `note` 里说明。
6. **`evidence` 引用文档时，按「小节标题 / § 编号」锚定，不要只写行号。**
   行号会随目标文件被编辑而**静默腐烂**，而且腐烂后**不报任何错**。库里已经真实发生过一次：`decisions/kb-content-first-over-index.md` 的 `evidence` 写着「落在 `SCHEMA.md:245` 起的 §8」，但 `SCHEMA.md` 增补后 §8 已移到第 264 行，`:245` 变成了"文件编码 UTF-8 无 BOM"那一条。
   - **推荐**：`SCHEMA.md §9.1「缺失时的默认语义是 not-ready（保守优先），不得默认 ready」` —— 小节锚点 + 引文摘句。
   - **允许**：把行号附在括号里作辅助（`… （该节当时在 :362）`），但**不得作为唯一定位手段**。
   - **为什么这条重要**：`evidence` 是本库唯一区分"真边"与"编造边"的东西。它的定位手段烂掉之后，复核者会落到无关章节，**进而按本库自己的规则误判"这条边是编造的"**——照库的规则复核反而得出"库在造假"，这是最坏的一种失效。

### 4.5 因果链怎么用

```
proj → caused_by → exp        # 项目为什么踩坑
exp  → led_to   → dec        # 坑促成了什么决策
dec  → led_to   → ach        # 决策产出了什么成果
ach  → reused_in→ proj'      # 成果被哪个新项目复用
know → contradicts → know'   # 哪个结论推翻了哪个结论
```

`python tools\kb.py trace --id <id>` 沿 `caused_by` / `led_to` / `superseded_by` 双向走这条链。

---

## 5. 生成的投影

| 文件 | 内容 | 生成命令 |
|---|---|---|
| `index.json` | `{schema_version, generated_at, counts, nodes:[…]}`，每个节点一条精简记录 | `kb.py build` |
| `graph.json` | `{nodes, out_edges, backlinks, stats}`，边为有向，`backlinks` 是反向索引 | `kb.py build` |
| `INDEX.md` | 人读总目录，按 type 分组，每条一行：id + title + summary + 出入边数 | `kb.py build` |

**这三份文件不得手工编辑**；任何手工改动会在下次 `build` 时丢失。

### 5.1 `backlinks` 载荷语义（消费方必读）

`backlinks[X]` 里的一条记录**同时**带两个方向类型：

| 字段 | 含义 |
|---|---|
| `type` | **正向**边类型（原始声明的那条边） |
| `forward_type` | 与 `type` **同值**，显式表达正向语义（v1.1 增量新增，便于消费方读代码时不自欺） |
| `reverse_type` | 按 §4.2 映射表算出的**反向**类型 |
| `from` / `to` | 与 `out_edges` **同向**，没有翻转 |

⚠️ **`backlinks` 是"按 `to` 建的反向索引"，但条目本身仍是正向边。** 实测 247 条边里有 **194 条** `type != reverse_type`。
要表达"X 是怎么被指向的"，**必须读 `reverse_type`**；直接读 `type` 会拿到**相反方向**，而且不会报错——这是一处**静默的错误**。审计方第一次对拍就因此产生了 68 条假不一致。

（没有把 `type` 改名成 `forward_type`，是为了不动已在用的字段名；`forward_type` 是**新增的别名**，两者同值，消费方按本节的语义读即可。）

---

## 6. 写入纪律（对任何 agent 生效）

1. **先读 `AGENTS.md`，再读 `SCHEMA.md`（本文件），然后才写。**
2. 写新节点：复制 `_templates/<type>.md`，不要从零手打字段。
3. 写完必须跑 `python tools\kb.py validate`，0 错误才算写完。
4. **不删任何文件。** 需要作废时把 `status` 改为 `superseded`/`falsified`，并补一条 `superseded_by`/`contradicts` 边。历史是资产。
5. **不编造边。** 每条边要么给出 `evidence`，要么标 `inferred: true` + `note`。
6. 日期一律 `YYYY-MM-DD`；时间戳由 `build` 生成，不要手写进节点。
7. 文件编码 **UTF-8 无 BOM**，行尾 `\n`。中文内容照常写，不要转义。

---

## 7. 与 codebase-memory-mcp 的关系

`codebase-memory-mcp`（v0.11.0，`%LOCALAPPDATA%\Programs\codebase-memory-mcp\`）提供**代码符号级**关系：`trace_path` 调用链、`search_graph`、`get_architecture`、`get_file_outline`。它支持把 MCP 接入 45 种 agent 客户端。

定位：**可选深挖层，不是骨架。**

- 节点用 `code_index: {repo, project_id, indexed_at}` 指向被索引的仓库。
- **`code_index` 是线索，不是事实。** `project_id` 是**索引之后才存在**的运行时产物：daemon 重启或未重新索引时它就不存在了。取用前先用 `list_projects` 核验该 id 是否仍在；`indexed_at` 是有效期，过期即不可信。**绝不要把 `project_id` 当作恒真事实写进卡片当结论**（已实测：某项目文档声称 id 为 `C-DEMO-e5b08fe6a2a62`，而 `list_projects` 返回 0 个项目）。
- **`cli index_repository` 默认 `--persistence false`**，索引落在工具自己的库中，不写被索引的仓库（已实测：对示例仓库索引后该目录内无 `.codebase-memory/`）。**绝不要开 `--persistence true`**——那会在他人仓库里写 `.codebase-memory/graph.db.zst`。
- 实测已知行为：工具**读 `.gitignore` 并按 git 语义排除**（受控样本验证：`.gitignore` 写 `data/*` 时，`data/` 下文件报 `reason: gitignore` 且搜不到）。这影响"索引这个仓库要花多久"，不影响本库的正确性。
- 装了它的 agent 可以顺着深挖代码结构；**没装它的 agent 读完全部语义信息不受影响**。
- 它的输出**不是证据**（其自身纪律：disk wins）。所有结论回到工作树复核。检索它得到的结论写进卡片时，`evidence` 必须写**文件:行**，而不是写「MCP 说的」。

---

## 8. 自足性：把原项目删掉之后，这张卡还剩下什么（v1.1 首要原则）

### 8.1 合格线：照着知识库，能不能把东西还原出来

用户 2026-11-01：**老项目迟早会被删除，本知识库是留存经验、实现方法与代码的地方，不是指向原文件的索引。**

用户 2026-11-02 把标准说得更准，原话：**「训练语料这种东西只是资料，我们要把技术经验过程都搞到知识库里，具体资料不用，知识库只要够详细就可以照着知识库把内容还原出来。」**

⇒ 合格线是**可还原**，不是"存了一份"：

> **只给这张卡（加上库里 `code/` 里它指向的东西），一个不知道背景的人能不能把当时的东西重新做出来 / 重新拿回来？**
> 能 → 合格。不能 → `deletion_readiness` 不得写 `ready`。

**两个方向相反的要求，别搞混：**

| 对象 | 要不要进库 | 合格线 |
|---|---|---|
| **过程 / 经验 / 技术**（怎么做、参数、口径、坑） | **必须进库**，详细到可执行 | 照卡能把东西做出来 |
| **原料 / 资料**（语料、素材、日志、模型卡、批量数据） | **不进库**（标 `material_only: true`） | 卡要写清**怎么重新生成 / 怎么重新拿到**（`reproduce`） |

`code/` 是库的一部分，算"留下"。若连 `code/` 也拿走、只剩正文还能不能复现？那是**诊断用的更严自检**，做不到**并不必然**判 `not-ready`，但正文应写清"方法在 `code/<节点id>/` 的哪个文件里"。

### 8.2 三档提取深度

| `extraction.read_level` | 含义 | 后果 |
|---|---|---|
| `full` | 读过关键实现与文档，方法、代码、口径都已落进正文 | 可以判 `ready` |
| `partial` | 读了骨架/主文档，但关键实现或读数仍在原项目里 | 只能判 `partial` |
| `scan-only` | 只扫了目录、文件数、mtime 等元数据 | **只能判 `not-ready`** |
| `not-applicable` | **该对象本身不含需要留存的自产知识**（纯缓存、构建产物、可重新下载的资产、空目录） | 可以判 `ready` |

**`not-applicable` 的三道闸（防滥用）**——三者缺一即判题错误，不得使用该值：

1. 对象必须是**可再生产物**：删除后能由工具/客户端/构建流程重新生成。卡片正文必须写明**重建方式**。
2. `cleanup_reason` 必须非空，并说明"为什么它可重建"。
3. `what_would_be_lost` 必须显式写明，且只能写**重建成本**（如"重新下载时间"），不得用它来掩盖真实损失。

**真实案例（促成这个值的理由）**：`D:\app_cache` 是某应用的播放器缓存，实测 2231 文件 / 96.58 GB（其中 `Cache-WindowsPlayer` 单目录 96.34 GB）。它没有任何自产内容，若不设 `not-applicable`，按 §8.2 只能判 `scan-only` → `not-ready`，于是 `readiness` 视图会告诉用户"这个 96 GB 不能删"——而它对用户"清理老东西"的目标恰恰是最该先删的一个。**在不可逆动作上偏保守是对的，但把"无可提取"误判成"尚未提取"会把用户推离正确决策。**

### 8.3 正文必须承接内容，而不是指针

**不合格（索引式）**：

```
## 结论
该项目用 Godot 做了地图导入，脚本在 _build_map.py 里。
```

**合格（自足式）**：

```
## 方法：tmx 瓦片坐标 → Godot 世界坐标
Tiled 的 tile 以左上角为原点、单位是像素；Godot 的 TileMap 以格子为单位。
转换口径是 grid = floor(pixel / tile_size)，且 y 轴方向相反，所以
world_y = map_height_in_tiles - grid_y - 1。door 的 spawn 点取 tile 中心。

```python
def tile_to_world(px, py, tile=16, map_h=40):
    return px // tile * tile, (map_h - py // tile - 1) * tile
```

坑：直接把 tmx 的 gid 当索引会让第一行错位一格，因为 gid 0 是空。
```

### 8.4 代码的两层留存

1. **正文内联**：关键算法、公式、口径、配置片段直接写进卡片正文的代码块。**保证单文件自足**。
2. **整文件抢救**：小而可复用的真实源码**逐字复制**进 `code/<节点id>/`，由 `salvaged_code` 指向。**保证可运行、可粘贴**。
   - 逐字复制 = 不改、不美化、不重构。校验会用原件比对一致性。
   - 只搬有方法价值的文件，不要把整个工程搬进来。
   - 路径解析：**相对路径一律相对库根（本仓库根目录）**（例如 `code/proj-demo/_build_map.py`）；也允许写绝对路径。解析不到真实文件即为硬错误。
   - **两种写法都合法**：

     ```yaml
     salvaged_code:                       # 简写：只有路径
       - code/proj-demo/_build_map.py

     salvaged_code:                       # 全写：推荐（能区分"篡改"与"源变了"）
       - path: code/proj-demo/_build_map.py
         source_path: C:/work/project-a/_build_map.py
         source_sha256: 09f9cdbf0ca625c8944163f69b2967502eda94ff00719b0628f57e2b514fdc15
         copied_at: 2026-11-01
     ```

     **为什么推荐全写**：审计按 sha256 比对副本与原件时，若**原件在复制之后又被改过**，简写会把它误判成"篡改"。而"篡改"与"源变了"性质完全不同——前者是诚信问题，后者是活项目正常演进，两者不该给同一个判决。写下 `source_sha256` + `copied_at` 才能区分。真实案例：`code/ws-dsh-team-room/index.js` 副本 41139 字节（`786d9d95…`），原件在复制后增长到 53185 字节（`0c93e278…`，mtime 2026-11-02 00:22，而副本 mtime 2026-11-01 23:56），一个**完全忠实的副本**因此被判成"不一致"。若该卡当初写了 `source_sha256`，这次比对就能直接判定"副本忠实于复制时刻的原件，原件此后有更新"，而不是留下一个可疑结论。

### 8.5 禁止事项

- **禁止**用一张没读过的卡冒充完整知识。用户会据此执行**不可逆删除**。
- **禁止**把 `source_paths` 当作内容载体（"详见 xxx.py" 在 xxx 删掉后就是空话）。
- **禁止**为了凑数把 `deletion_readiness` 写成 `ready`。

### 8.6 原料（资料）不进库 —— 但「不必存」不等于「可以删」

**规则**：语料、素材、日志、模型卡、批量原始数据这类**原料**，**不搬进 `code/`、不要求存一份**。要提炼的是**产生它的过程**：筛选标准、去重口径、蒸馏来源与教师、清洗规则、参数与阈值、验收判据、踩过的坑。

- 这类卡片标 `material_only: true`，并**必须**写 `reproduce:` ——**照着它怎么把这份资料重新生成 / 重新拿到**。要**可执行步骤**（动作 + 参数 + 判据），不是"见某文档"。
- `salvaged_code` **不用于**原料本体；只用于**产生它的脚本与回执**（例如 `_coig_and_zh_audit.py`、`_distill_audit.json`、`_已清理清单_*.txt`）。
- 已抢救的**代码与文档**不受影响（`code/` 里 18.57 MB / 1,987 个文件都是代码与文档，不是原料）。
- ⚠️ **"不搬进 `code/`"是默认，不是禁令；顺序绝对不能反。** 若原料**已经**在库里（例如旧规则下的抢救产物），**那份副本本身就是一条（可能唯一的）还原路径**，必须写进 `reproduce` 并据此判档。**不得一边留着副本、一边声称"库内副本不构成合格依据"**——那等于把唯一被验证过的路自己注销掉，下次按"原料不进库"清理时它就会被删。**真实案例（独立审计实测）**：`projects/ws-demo-data.md` 曾把合格依据完全押在"上游 `git clone` / `git checkout`"上，而该本地仓库实测 **0 个对象、`HEAD` 指向非法 refname、`git ls-tree -r HEAD` 为空、`git fsck` 报 badReferentName** ⇒ `checkout` 这条路**已被证伪**，上游可达性又无法离线验证；**唯一验证过的路径恰恰是库内那 1,215 个文件 + `_MANIFEST-sha256.tsv`（逐字一致 + 1,215 条 sha256）**。
- **执法强度**：本节写"必须"，但 `kb.py` 当前只发**警告**（`material_only_without_reproduce` / `reproduce_looks_like_pointer`），**不阻断**——为避免与其他类型卡的缺省冲突。**凡看到这两个警告，按"必须"对待**，不要因为不阻断就忽略。

⚠️ **判档必须分开问两个问题，答案互不代替：**

| 问题 | 决定 |
|---|---|
| ① 过程与口径留全了没有？ | `extraction.read_level` / `reproduce` 是否可执行 |
| ② **原料本身还能不能拿回来？** | `deletion_readiness` |

**"资料不用存"只回答 ①，不回答 ②。** 一份语料完全可能"过程留全了，但原料**不可再生**"——**手写语料、唯一原始测量属于资产、不属于资料**，必须判 `keep` 或 `partial`。**绝不允许因为"资料不进库"就把它标成 `ready`。**

判 `ready` 的前提是：`reproduce` 里写清了**怎么把原料重新拿到**（例如"从上游 X 重新下载""用脚本 Y 从 Z 重新生成"），且该路径**可信**（不是"应该能下到"）。

**真实案例（促成这节的卡）**：一张语料项目卡其实早就写出了正确的道理——「语料的价值一半在**口径**（怎么去重、怎么判质量、蒸馏自谁）；口径是可复用知识，**语料本身是原料**」——但它的判档是 `scan-only` / `not-ready`，即**团队认识对了、规则没跟上**：它在等"把 185.16 GB 语料存进来"，而那件事既昂贵、用户又明确不要。规则错误会让正确的认识卡在原地。

### 8.7 项目卡必须回答的五个面（用户逐字点名）

用户 2026-11-02 原话点名了要存的东西（「知识方法经验怎么实现原理参考的什么怎么实现完成了什么」），落到项目卡上就是**五个面必须都在**：

| # | 面 | 写在哪 | 缺了怎么办 |
|---|---|---|---|
| 1 | **是什么** | `summary` + 「是什么」节 | 必填，不许空 |
| 2 | **原理**（它为什么这么做 / 机制是什么） | 「原理」节 | 没读明白就写「未读／未明」——**不许用"大概是"填空** |
| 3 | **怎么实现**（方法、命令、参数、阈值） | 「怎么实现」节 | 同上；能内联代码就内联 |
| 4 | **参考了什么** | `references` 字段 + 「参考了什么」节 | 没记录就写「参考来源未记录」——**不许编** |
| 5 | **完成了什么**（状态 + 可复算读数） | 「完成了什么」节（必要时另建 `ach-` 卡） | 没读数就写「无读数」，**不许只写"已完成"** |

**为什么"参考了什么"是必答项**：不知道实现基于什么，就无法判断它为什么长成这样；而"照库可还原"要求重建者走通同一条路——**他得知道自己该去看哪篇论文、哪个上游仓库、哪份抓取件**。用户点名"参考的什么"，正是这条。

⚠️ **第 2–5 面都可以写「未读 / 未记录 / 无读数」，但必须显式写出来。** 留空白等于声称"没有这一面"，那是编造——与 §8.5「不许用没读过的卡冒充完整知识」是同一条纪律。

`_templates/project.md` 已把五个面带 `★` 排在正文最前。

### 8.8 已知的三类"不必覆盖"（写死口径，免得每次核对都差一批）

机械核对"指定项目根是否全部被覆盖"时，下面三类**永远会对不上**，它们**不是缺口**：

1. **系统 / OS 目录不进库**：`Windows`、`Program Files`、`Program Files (x86)`、`ProgramData`、`Users`、`System Volume Information`、`$RECYCLE.BIN`、`Recovery`、`EFI`、`BOOT`、`PerfLogs`、`WinGet`、`SteamLibrary`、`WXPE`、`Documents`。**它们是操作系统或第三方软件的，不是用户的项目。**（基线核对实测：某盘根有 8 个 uncovered + 7 个 mentioned-only，全部落在这一组。）
2. **库自己的目录不算被扫描对象**：本库根目录。做零写入验证时必须**显式排除**它，否则会把本库的正常写入误判成"动了项目"。
3. **根级散落产物可由"整目录 claim"覆盖**：某项目根有 84 个文件级产物（`tmp_*`、`patch_*`、`vulkan_*.obj`、`*.log`）没有被逐个列进 `source_paths`，但它们**都在已被聚合卡 claim 的根之下**（如某聚合卡的 `source_paths: [C:/AI]`）。⇒ 机器核对时，**根目录被 claim 即视为其下根级产物已覆盖**；逐个列 152 个文件没有信息增量。

⚠️ 这三条是**口径**，不是"可以不管"。第 3 条的前提是：**该根下的产物确实被那张聚合卡读过或显式声明未读**——不是靠"父目录被 claim"就自动免检。

---

## 9. 删除就绪度：给用户批删除用的判断

### 9.1 四个取值

| 值 | 含义 | 用户能不能删 |
|---|---|---|
| `ready` | 卡已自足，方法/代码/读数都在库里 | **可以删原项目** |
| `partial` | 核心已留，仍有东西只存在于原项目 | 删了会丢东西，先补 |
| `not-ready` | 尚未真正提取 | **不能删** |
| `keep` | 不该删：仍在用、是唯一副本、或删除不可恢复 | 不要删 |

`deletion_readiness` 缺失时的默认语义是 **`not-ready`**（保守优先），不得默认 `ready`。

### 9.1.1 粒度：以 `type: project` 的卡为准

一个项目可能对应多张卡（`proj-` / `exp-` / `know-` / `ach-` / `dec-`）。若每张卡各标一个值，就会出现「这个项目到底能不能删」没有唯一答案。

规则：

- **`deletion_readiness` 的唯一权威是该项目 `type: project` 的那张卡。**
- 其余类型的卡可以带这个字段，但只作**补充说明**，不参与汇总。
- 没有 `type: project` 卡的资料（纯文档、纯语料），以最相关的卡为准，并在正文里写明以哪张为准。

### 9.2 `what_would_be_lost` 必须具体

**不合格**：`"一些资料"`

**合格**：
```
"若现在删掉该项目，会永久失去：
 (1) T58 事故的具体现场与恢复步骤（只在该项目 docs/architecture/T58-*.md）;
 (2) 测量协议 361 行的完整口径表；
 (3) 8 个可复算的验收读数（reports/ 下，未复制进库）。"
```

### 9.3 已知的高危对象

`C:\data\unique-corpus`（示例；**独立实测 814,288 文件 / 73,260,743,076 B / 68.23 GB**；其自身 `AGENTS.md:88` 与 `docs/00-唯一入口:23` 记的是 64.8 GB / 811,374 —— 两者差异是**时点增长 +2,914 文件**，不是"隐藏文件"口径差，**引用时请标明哪个是实测、哪个是文档自述**）属于 **`keep`**。任何把它标成 `ready` 的行为都是**阻断级误判**。

### 9.4 视图

- `kb.py readiness` —— 按分布与损失列出，**用户批删除时看这个**。
- `INDEX.md` 每个项目条目显示 `[ready]` / `[partial]` / `[not-ready]` / `[keep]`。
- `kb.py readiness` 与 `kb.py cleanup` **都只读**，永不执行删除。