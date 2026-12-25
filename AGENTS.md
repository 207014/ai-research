# AGENTS.md — 本库入口（研究合集）

> 你是任何 AI agent。能读文本、能跑命令就能完整使用本库。
> 本仓是「ai-research」研究合集，知识库框架与完整方法论文档在姊妹仓 **kb-framework**；本文件的精简版纪律与 `SCHEMA.md` 契约与该仓同源。

## 读的顺序

1. `README.md` — 研究主线地图与发布口径
2. `SCHEMA.md` — 字段与边的权威契约（写入前必读）
3. `INDEX.md` — 全库目录（`python tools/kb.py build` 可重建）
4. 感兴趣的项目卡 → 它指向的 `code/` 文件

## 核心纪律（摘自 kb-framework）

- **存配方，不生存档**：卡片记「怎么做出来的」（参数、阈值、判据、坑）；原料（语料/日志/权重）不进库，卡里写清怎么再生成。
- **负结果不删**：已证伪的主张保留原卡并标注推翻证据。
- **实测与自述分开**：引用读数必须带口径（数据→评估→架构→优化→硬件的条件链）。
- **边要带证据**：relations 每条边必须有 evidence 字段指向文件:行。
- **本仓是公开子集**：正文「（未公开项目卡）」与「未随本仓发布」标注指私有库内容；不要试图凭空补全。

## 常用命令

```bash
python tools/kb.py validate
python tools/kb.py search --query "<关键词>" --json
python tools/kb.py show --id <id> --json
python tools/kb.py trace --id <id> --json
```
