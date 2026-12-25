---
id: proj-CHANGEME
title: 项目标题
type: project
status: archived
created: YYYY-MM-DD
updated: YYYY-MM-DD
summary: 一句话说清这是什么、到哪一步、结论是什么。必须能独立读懂。
tags: []
source_paths: []
confidence: medium
unread: true
extraction:
  read_level: scan-only        # full | partial | scan-only | not-applicable（含义与后果见 SCHEMA §8.2）
  files_read: 0
  notes: "尚未读原文"
deletion_readiness: not-ready  # ready | partial | not-ready | keep（唯一权威=本 project 卡，见 SCHEMA §9）
what_would_be_lost: "若现在删掉本原项目，会永久失去：……（必须具体；拿不准就写清楚还差什么）"
# material_only: true          # ← 若这里的「东西」是原料（语料/素材/日志/模型卡/批量数据），打开它，并必填 reproduce
# reproduce: "照着本卡怎么把东西重新做出来 / 重新拿回来：第 1 步… 第 2 步…（动作 + 参数 + 判据，不是『见某文档』）"
salvaged_code: []              # 推荐全写形态 {path, source_path, source_sha256, copied_at}；见 SCHEMA §8.4
# cleanup_candidate: true      # 只在确有此建议时打开——必须写在 frontmatter 里，写在正文注释里工具读不到
# cleanup_reason: ""
relations: []
---

<!-- 以上字段都是 frontmatter，工具只读 frontmatter。写在正文里的字段等于没写。 -->

## 是什么

## ★ 原理（它为什么这么做 / 机制是什么）

<!-- SCHEMA §8.7 第 2 面。没读明白就写「未读／未明」——不许用"大概是"填空。 -->

## ★ 怎么实现（方法、命令、参数、阈值）

<!-- SCHEMA §8.7 第 3 面。能内联代码就内联；参数与阈值要写清「为什么是这个值」。 -->

## ★ 参考了什么（对应 frontmatter 的 `references`）

<!--
SCHEMA §8.7 第 4 面。当时参考了哪篇论文 / 哪个上游仓库 / 哪份文档 / 哪个抓取件？
写 URL，或写 `文件:行`。没记录就写「参考来源未记录」——**不许编**。
重建者需要知道该去看什么，这一面缺了，"照库可还原"就走不通。
-->

## ★ 完成了什么（状态 + 可复算读数）

<!--
SCHEMA §8.7 第 5 面。读数必须带命令与真实输出；没有读数就写「无读数」，
**不许只写"已完成"**。成果较大时另建 `ach-` 卡并在 `relations` 里连过去。
-->

## 到哪一步（事实层）

<!-- 可自动扫描得到的事实：路径、体量、语言、最后修改、git 远端、README 首段 -->

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

<!--
合格线是「照着这张卡能不能把东西重新做出来」。
写可执行的东西：具体命令与参数、判据的阈值**以及为什么是这个阈值**、
输入从哪来、输出到哪去、中间格式是什么、失败时什么表现、怎么排查。
写得不够细就判不了 ready。原料型对象还要在 frontmatter 里写 reproduce。
-->

## 关键代码（自足性要求，SCHEMA §8）

<!-- 把实现口径、公式、配置、关键代码**内联在这里**。删掉原项目之后，只看本节也要能复现方法。 -->

## 坑与教训

## 待办 / 可清理项

<!-- 只写建议，不执行删除。要建议清理就**在 frontmatter 里**设 cleanup_candidate: true + cleanup_reason -->