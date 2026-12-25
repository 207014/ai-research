---
id: know-ext-codebase-memory-mcp-wiring
title: codebase-memory-mcp 接线事实——能力、命令、默认安全开关与三条使用边界
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 本机已装 codebase-memory-mcp 0.11.0：index_repository 建符号图、get_architecture 给节点/边/入口/热点、trace_path 给双向调用链。索引只写工具自己的库（--persistence 默认 false，绝不能开 true）；工具读 .gitignore 按 git 语义排除（已受控复现）；输出不是证据，disk wins。
tags: [工具, 代码索引, MCP, 调用链, 接线事实]
source_paths:
  - C:/Users/<user>/AppData/Local/Programs/codebase-memory-mcp/codebase-memory-mcp.exe
  - C:/AI/小梦2/AGENTS.md
  - D:/知识库/_audit/_tmp/cbm-sample
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "本卡的每条读数都是本机实跑：--version / cli list_projects / cli index_repository（样本与 D:\\嵌合）/ cli get_architecture / cli trace_path / config list / cli index_repository --help；并读 小梦2 AGENTS.md:40-72 的使用边界"
deletion_readiness: partial
what_would_be_lost: "若删掉 小梦2 与 D:\\嵌合：失去 `AGENTS.md:40-72` 的接线约定原文与 `D:\\嵌合` 的符号图（可重建，重跑 index_repository 即可）。工具二进制在 %LOCALAPPDATA%，不属任何项目。**索引本身可重建 ⇒ 不是删除的高危对象**；本卡标 partial 只因为工具版本升级后命令面可能变，需重新实测。"
salvaged_code:
  - code/ext-hem/verify/B0_独立复核报告.md
relations:
  - type: part_of
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/AGENTS.md:40-45 —— 该工具在本项目被定位为「Code navigation (developer tooling — NOT part of the subject)」，是给 agent 的导航辅助，不是主体能力"
  - type: reused_in
    target: proj-ext-hem
    evidence: "D:/嵌合 实测：cli index_repository → status indexed（nodes 691/edges 1407，2026-11-01）；cli trace_path --function-name save_checkpoint → callees_total 29 / callers_total 0；这些读数写进 proj-ext-hem 卡"
---

## 结论

**本机接线事实（全部为 2026-11-01 实跑）**：

| 项 | 值 |
|---|---|
| 二进制 | `C:\Users\<user>\AppData\Local\Programs\codebase-memory-mcp\codebase-memory-mcp.exe`，**301,530,624 字节**，mtime **2026-09-24** |
| 版本 | `codebase-memory-mcp 0.11.0` |
| 安全开关 | `cli index_repository --persistence <boolean> [default: false]` —— 说明文字 `Write .codebase-memory/graph.db.zst.` |
| `--mode` | `<full\|moderate\|fast\|cross-repo-intelligence>`，默认 `full`（full: all+semantic） |
| 配置 | `config list` 实测：`auto_index=false`、`auto_index_limit=50000`、`auto_watch=true`、`watcher_enabled=true`、`ui_enabled=true`、`ui_port=9749`（**有 HTTP 图谱可视化**） |

**能力面（命令 → 拿到什么）**：

- `cli index_repository --repo_path <dir>` → 建索引，返回 `{project, nodes, edges, excluded, not_indexed_files, status}`。**`project_id` 是索引产物**：`D:\嵌合` 的 id 是 `D-e5b58ce59088`。
- `cli get_architecture --project <id> --aspects overview` → `total_nodes / total_edges / node_labels / edge_types / entry_points / hotspots / clusters(cohesion)`。
- `cli trace_path --project <id> --function-name <name> --direction both --depth N` → 双向调用链，`hop=1` 是直接调用者、`hop=2` 是二级；一次查询回答"谁调用我、我又被谁调用"。
- `cli search_code` / `search_graph` / `get_code_snippet` → 按 regex 找文件内容 / 按名字找符号 / 取片段。
- 退出码与 `list_projects` 用于核验索引是否还在。

## 成立条件与边界

1. **`cli index_repository` 默认 `--persistence false`**：索引落在工具自己的库中，**不写被索引的仓库**（实测 `D:\嵌合` 索引后该目录内没有 `.codebase-memory/`）。**绝不要开 `--persistence true`** —— 那会在**别人的仓库里写** `.codebase-memory/graph.db.zst`，属于写盘行为，违反"只读"红线。
2. **工具读 `.gitignore` 并按 git 语义排除**（本卡受控复现，样本 = `D:\知识库\_audit\_tmp\cbm-sample`，其 `.gitignore` = `data/*` + `!data/.gitkeep`）：
   ```
   cli index_repository --repo_path <sample>
     → {"not_indexed_files":{"files":[{"path":"data/hidden_marker.py","reason":"gitignore"}]},"status":"indexed"}   nodes 18 / edges 17
   cli search_code --project <sample> --pattern VISIBLE_MARKER_FN   → results: 1  (total_grep_matches: 1)
   cli search_code --project <sample> --pattern DATADIR_SECRET_FN  → results: 0  (total_grep_matches: 0)
   ```
   **这条影响的是"索引一个仓库要花多久"，不是我们知识库的正确性。**
3. **`code_index` 是线索，不是事实。** `project_id` 是**索引之后才存在**的运行时产物：daemon 重启或未重新索引时它就不存在。取用前先用 `cli list_projects` 核验该 id 是否仍在；`indexed_at` 是有效期，过期即不可信。**绝不要把 `project_id` 当作恒真事实写进卡片当结论。**（实测反例：`C:\AI\小梦2\AGENTS.md:49` 写死 `C-AI-e5b08fe6a2a62`，而 `list_projects` 初始返回 `projects: 0 / total: 0`。）
4. **索引读数会漂移**：同一个 `D:\嵌合`，同一天两次索引得到 `686 nodes/1402 edges` → `691 nodes/1407 edges` ⇒ 引用必须带日期与命令，不能当仓库的事实层。
5. **它的输出不是证据（disk wins）**：工具与工作树冲突时以工作树为准；用检索结果写结论时，`evidence` 必须写**文件:行**，不能写"MCP 说的"（`C:/AI/小梦2/AGENTS.md:60-65`，并已进入 `D:/知识库/SCHEMA.md:244`）。
6. **三条项目级边界（照抄小梦2 的原文）**（`C:/AI/小梦2/AGENTS.md:60-69`）：
   - **Never evidence** —— 任何声明仍必须从文件与记录的读数重新推导（`reports/*/numbers.txt`、`docs/architecture/*`）。
   - **Never in the subject** —— 主体的记忆来自它自己的经历；这是开发者工具，**不得从运行时可达**。
   - **Disk wins** —— 工具与工作树冲突时，工作树是对的。
   - 附：**符号搜索要 scope 到 `src/`** —— 该仓有探针副本（`debug-run/q_prefix_growth_module.py`、`debug-run/w_sensitivity.py` 复制了 `DNErrorDrivenGrowth`），不设范围会改错实现；**安装/更新只能用 `--skip-config`**（不得改写 agent 配置、hooks、skills）。

## 证据

- `D:\嵌合` 实测（2026-11-01）：`get_architecture --aspects overview` → 12 种 node_labels（Variable 327 / Section 149 / Function 122 / File 20 / Module 20 / Method 19 / Class 18 / Folder 4 / Decorator 3 / EnvVar 2 / Branch 1 / Project 1）、19 种 edge_types（DEFINES 739、CALLS 264、USAGE 189、WRITES 58、SEMANTICALLY_RELATED 24 …）、entry_points 2（`cno_runtime/organism.py: main`、`cno_runtime/runner.py: main`）、clusters 9（最大 29 成员，cohesion 0.7231）；`trace_path save_checkpoint` → `callees_total 29 / callers_total 0`。
- 排除规则实测：`excluded.dirs = [".git", ".pytest_cache", "work/runs", "work/verify", "tests/__pycache__"]`，`count 6, truncated true`；与该仓 `.gitignore`（`.pytest_cache/`、`work/runs/`、`work/verify/` …）一致。
- 使用边界原文：`C:/AI/小梦2/AGENTS.md:40-72`（含 2026-09-24 对三个已知答案查询的验证、`--skip-config` 要求）。
- 本库定位：`D:/知识库/SCHEMA.md:239-244`（`code_index` 是线索不是事实 + 绝不 `--persistence true` + 读 `.gitignore` 的已知行为）。

## 反例 / 已被证伪的相关说法

- **"文档里写了 project id，所以它一直可用"** —— 实测否：`C-AI-e5b08fe6a2a62` 在 `list_projects` 里不存在（见 `exp-ext-code-memory-index-id-stale`（见 kb-framework 仓））。
- **"索引是仓库的事实层"** —— 实测否：同仓同日两次索引读数不同（686/1402 → 691/1407）。
- **"开了持久化只是多存一份索引"** —— 否：`--persistence true` 会**往被索引的仓库里写文件**，对用户项目是写操作，属于越界。