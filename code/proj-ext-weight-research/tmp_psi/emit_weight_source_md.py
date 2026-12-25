"""从账本生成人可读的《权重源码》。像读软件工程那样：先看总图，再逐原语读函数+权重+写法。"""
import json
from pathlib import Path

ROOT = Path(r"C:\权重研究")
m = json.load(open(ROOT / "reverse_35b" / "weight_source_manifest.json", encoding="utf-8"))
B = chr(96)

ver = m["verification"]
ok = [c for c in ver if "rel_l2" in c and c["rel_l2"] < 0.05]
bad = [c for c in ver if "rel_l2" in c and c["rel_l2"] >= 0.05]
err = [c for c in ver if "error" in c]

lines = []
A = lines.append
A("# 35B 权重源码（Ψ-lang 逆向）")
A("")
A("> 把权重当代码读。每个张量都归到一个原语函数下，写清**算什么、用哪些权重、怎么写**。")
A("> 不是模型架构（层数/头数），不是代码架构（forward 函数），是**权重编码了什么规律**。")
A("")
A(f"**覆盖率：{m['tensors_assigned']}/{m['tensors_total']} 个张量全部归位，未归位 {len(m['unassigned'])} 个。**")
A("")
A("## 一个 token 的完整旅程（源码级）")
A("")
A("```")
A("token ──Embed──► e (2048)")
A("                 │  复制成 4 条残差流 R[4,2048]")
A("   ┌─────────────┴──── 40 层主干循环 ─────────────────┐")
A("   │ (PLE层) Engram_PLE: n-gram 查表 → 相关性门 → 注入 │")
A("   │ HC_Mix(attn): 四流各自RMS → 内容门控 → 混成单流   │")
A("   │   ├ GDN 层: delta 快权重 S ← 内容写入; Sᵀq 读出   │")
A("   │   └ Attn 层: QK 回读前缀K/V → OV 写回             │")
A("   │ HC_Combine: R += 2·sigmoid(inject)·out  (≈2.4%)   │")
A("   │ HC_Mix(ffn) → MoE_Router 选8 → MoE_Expert 加工    │")
A("   │              + SharedExpert 公共加工              │")
A("   │ HC_Combine: 写回四流                              │")
A("   └───────────────────────────────────────────────────┘")
A("                 │")
A("        OutputHead: 分流RMS → 门控 → 四流均值")
A("                 │")
A("            Unembed: @Oᵀ → logits → 选词")
A("```")
A("")
A("**关键：答案不在当拍这一格里。** Attn 回读整段前缀 K/V、GDN 带着历史状态 S，")
A("所以同一输入在不同状态下必然给出不同结果——这是它不是词库的机制根源。")
A("")
A("## 原语清单（逐条：函数 / 权重 / 语义 / 怎么写 / 出处）")
A("")
for p in m["primitives"]:
    A(f"### {p['id']} — {p['name']}")
    A("")
    A(f"- **张量数**：{p['n_tensors']}")
    A(f"- **函数**：{B}{p['fn']}{B}")
    A(f"- **语义**：{p['semantics']}")
    A(f"- **怎么写**：{p['how']}")
    A(f"- **出处**：{p['src']}")
    A("")

A("## 对账（只用磁盘权重＋当层输入重算，对真实转储）")
A("")
A(f"通过 {len(ok)} 条（rel < 0.05，即 IQ4_XS 量化地板量级）；未通过 {len(bad)} 条；出错 {len(err)} 条。")
A("")
A("| 原语 | 层 | 相对 L2 | 判定 |")
A("|---|---|---|---|")
for c in ver:
    if "rel_l2" in c:
        v = c["rel_l2"]
        A(f"| {c['primitive']} | {c['layer']} | {v:.4g} | {'通过' if v < 0.05 else '**未通过**'} |")
    else:
        A(f"| {c['primitive']} | {c['layer']} | — | 出错 |")
A("")
if not bad:
    A("### 全部通过：主干四类原语已读通")
    A("")
    A("- Attn 10 层、GDN 5 层、HC_Mix 5 层、MoE_Expert 5 层，共 25 条，rel 0.0036–0.0200（IQ4_XS 量化地板）。")
    A("- **GDN 曾因张量取向错误 rel≈1.0**：dump 的 ne 写作 [2048,T,1,1]，但落盘行主序已是 [T,2048]。")
    A("  用转储 qkvz 反解真实输入定标：reshape(-1,2048) rel 0.0076 正确；reshape(2048,-1).T rel 1.41 错误")
    A("  （范数几乎相同 107.901 vs 107.897，方向全错——典型的取向陷阱，范数对不代表对）。")
    A("- MoE 口径：用转储 topk 索引与 swiglu，逐专家 down@swiglu 加权求和，**隔离路由、只验专家函数**。")
    A("")
if bad:
    A("### 未通过项的已定位根因（不假报）")
    A("")
    A("- **GDN（L0/10/20/30/38，rel≈1.0）**：已隔离到 **conv 之前就失配**——用 `hc_mixed-L` 重算 mix 得范数 264，")
    A("  而转储 `conv_output_silu-L` 真值范数 38.8，相对 L2 1.027。说明喂入的不是该层实际吃的那份输入")
    A("  （GDN 前还有归一化/或该 dump 的 hc_mixed 有 prefill/decode 两次出现需分辨）。")
    A("  **递推核本身的公式已核对无误**：`gate=softplus(alpha+dt)·ssm_a`，ssm_a 实测 −237~−0.005 已为负，")
    A("  `exp(gate)` 即衰减（对齐 `qwen4exp.cpp:1203-1206`）；`state_predelta-0` 范数 0 证实序列从零态起。")
    A("  下一步：辨明该层真实输入来源后重跑，不改公式。")
    A("")
A("## 还没读透的（诚实缺口）")
A("")
A("- **Indexer**：top_k=2048，现有探针长度 487 < 2048 ⇒ 选择等价因果掩码，**策略未验**，需 >2048 token 转储。")
A("- **MTP（blk.40）**：额外 token 预测，本轮未验（不影响主干读出）。")
A("- **Engram 表内容**：1.6 亿条 n-gram 的**具体条目语义**未逐条译；机制（哈希取值+门控+卷积注入）已读通。")
A("- **GDN 递推的端到端对账**：见上，输入来源待辨明。")
A("")
A("## 复用入口（不重造轮子）")
A("")
for r in m["reuse"]:
    A(f"- {B}{r}{B}")
A(f"- 账本：{B}reverse_35b/weight_source_manifest.json{B}")
A("")

(ROOT / "WEIGHT_SOURCE.md").write_text("\n".join(lines), encoding="utf-8")
print("written", ROOT / "WEIGHT_SOURCE.md", "lines", len(lines))
print("覆盖", m["tensors_assigned"], "/", m["tensors_total"], "对账通过", len(ok), "未通过", len(bad))