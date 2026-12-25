"""把 35B 的 911 个张量拼成一份「权重源码」：每个张量归到某个原语函数下，
写清形状/语义/怎么写，并用现成验证器对真实转储逐条对账。

复用（不重造）：
  tmp_psi/mech_weight_forward.py  的 load_dump / rel / attn_forward / gdn_forward
  tools/psi_lang_program.py       的 PsiProgram（分层读权重）
输出：
  reverse_35b/weight_source_manifest.json  机器可读账本（含覆盖率与验证数）
  WEIGHT_SOURCE.md                          人可读源码（像读代码那样从头读到尾）
"""
import json, re, sys, collections
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究")
sys.path.insert(0, str(ROOT / "tmp_psi"))
sys.path.insert(0, str(ROOT / "tools"))
from mech_weight_forward import load_dump, rel, attn_forward, gdn_forward, W

OUT_JSON = ROOT / "reverse_35b" / "weight_source_manifest.json"
OUT_MD = ROOT / "WEIGHT_SOURCE.md"

# ---------- 1. 原语定义：函数语义 + 权重 + 怎么写 + 出处 ----------
# 每条 primitives 的 tensors 是「张量名模式」，用于把 911 个文件全部归位。
PRIMITIVES = [
    dict(id="Embed", name="词 → 语义向量",
         tensors=["token_embd_weight"],
         fn="e = E[token]",
         semantics="查表得语义坐标；近义/跨语言同概念方向相近。注意：输入 emb 与输出 unembed 不绑定。",
         how="设计几何（同概念共享方向）或写关联；read 透镜用它。",
         src="qwen4exp.cpp 输入路径"),
    dict(id="Unembed", name="向量 → 选词",
         tensors=["output_weight"],
         fn="logits = h @ Oᵀ",
         semantics="语义在 output.weight（与 token_embd 不同！）。write 透镜必须用它，用错全是噪声假象。",
         how="写目标词方向；秩一 W+=(v−Wk)⊗k/(k·k)。",
         src="qwen4exp.cpp 输出路径"),
    dict(id="HC_Mix", name="四流 → 单流（读门）",
         tensors=["blk_L_hc_attn_norm_weight", "blk_L_hc_attn_down_inject_weight", "blk_L_hc_attn_up_weight",
                  "blk_L_hc_ffn_norm_weight", "blk_L_hc_ffn_down_inject_weight", "blk_L_hc_ffn_up_weight"],
         fn="xn=RMSNorm(R_c)·γ; lo=SiLU(down@xn/4); gate=up@lo; mixed=mean_c(xn·sigmoid(gate))",
         semantics="四条残差流各自归一化后按内容门控混成一条，供时序/FFN 分支读。down 的 260 维=256 共享枢纽+4 流特异。",
         how="compile_hc_control_modes：均值+三差分坐标；分流增益乘进控制矩阵。",
         src="qwen4exp.cpp:416-483 build_hc_mix"),
    dict(id="HC_Combine", name="块输出 → 写回四流",
         tensors=["blk_L_hc_attn_down_inject_weight", "blk_L_hc_ffn_down_inject_weight"],
         fn="R' = R + 2·sigmoid(inject)·block_out（同一 out 广播四流）",
         semantics="inject 实测 −41.7~−2.64 ⇒ 2sigmoid 均值 0.024：块贡献只占 2.4%。这是整前向集成不能大注入的原因。",
         how="compile_pkm_hc_scatter：四门边缘概率+差分写回，值槽 ±成对。",
         src="qwen4exp.cpp:485-513 build_hc_combine"),
    dict(id="Attn", name="按内容回读前文（关键：答案来自前缀 K/V）",
         tensors=["blk_L_attn_q_weight", "blk_L_attn_k_weight", "blk_L_attn_v_weight",
                  "blk_L_attn_output_weight", "blk_L_attn_q_norm_weight", "blk_L_attn_k_norm_weight"],
         fn="q,g=wq@cur 交错; q=RMSNorm(q)·γq; IMRoPE 前64维(base 1e7); a=softmax(qkᵀ/√256); out=wo@(a·v)·sigmoid(g)",
         semantics="16 q 头 GQA8 过 2 kv 头。**这是「同输入不同结果」的来源**：读的是整段前文缓存，不是当拍残差。",
         how="QK 决定读谁（内容匹配≈单位阵=归纳头）；OV 决定写什么。partial RoPE：非旋转维保内容匹配，旋转维给位置偏置。",
         src="qwen4exp.cpp:1078-1153 build_layer_attn"),
    dict(id="GDN", name="序列快权重（状态即记忆）",
         tensors=["blk_L_attn_qkv_gate_weight", "blk_L_ssm_conv1d_weight", "blk_L_ssm_a",
                  "blk_L_ssm_dt_bias", "blk_L_ssm_beta_alpha_weight", "blk_L_ssm_norm_weight",
                  "blk_L_ssm_out_weight"],
         fn="S←S·exp(g)+k⊗β(v−Sᵀk); out=Sᵀq/√128; final=RMSNorm(out)·γ·sigmoid(z); y=ssm_out@final",
         semantics="32 v 头/16 k 头（v 头 h 用 k 头 h%16），head_dim128，conv 核4。**delta 律=生成律本身**：内容决定写什么、怎么忘。",
         how="激活匹配写律拟 q/k/v/gate/beta/z；beta=sigmoid(wb)、g=−exp(A_log)·softplus(wa+dt)。写读须错开一拍否则自喂答案。",
         src="qwen4exp.cpp:1155-1285; ops.cpp:11295-11490（scale 11373/11481, h%16 11379）"),
    dict(id="MoE_Router", name="按内容选函数",
         tensors=["blk_L_ffn_gate_inp_weight"],
         fn="scores = W_r @ x; top8 of 256; weights = softmax(top8)",
         semantics="路由行**并非近正交**（实测行间 cos 均值 0.464/max 0.992）；近正交的是专家 gate（0.004）。两者别混。",
         how="保 gate_inp 全行空间即可保 top8 选择（实测 352/352 一致）。",
         src="qwen4exp.cpp:1287-1341 build_layer_ffn"),
    dict(id="MoE_Expert", name="知识加工（动态切换码）",
         tensors=["blk_L_ffn_gate_exps_weight", "blk_L_ffn_up_exps_weight", "blk_L_ffn_down_exps_weight"],
         fn="y = down @ (SiLU(gate@x) * (up@x))",
         semantics="全局满秩 512，但每输入只 firing ~100-200 通道 ⇒ 单输入低秩，per-input 重构 cos 1.0。静态截断丢切换（0.694）。",
         how="通道分块恒等重排（compile_expert_channel_tiles）；输入侧专属基 Pin_e，发射侧可精确折叠 ≤80 维。",
         src="qwen4exp.cpp:1287-1341"),
    dict(id="SharedExpert", name="所有输入都过的公共加工",
         tensors=["blk_L_ffn_gate_shexp_weight", "blk_L_ffn_up_shexp_weight",
                  "blk_L_ffn_down_shexp_weight", "blk_L_ffn_gate_inp_shexp_weight"],
         fn="y_sh = down_sh@(SiLU(gate_sh@x)*(up_sh@x)) · sigmoid(gate_inp_sh@x)",
         semantics="与路由专家并行相加；承担格式/语法 glue（如专家148/141 那类高频枢纽的功能）。",
         how="同 SwiGLU 写律；门由内容决定。",
         src="qwen4exp.cpp:1287-1341"),
    dict(id="Indexer", name="长上下文里挑关键位置",
         tensors=["blk_L_indexer_q_proj_weight", "blk_L_indexer_k_proj_weight",
                  "blk_L_indexer_q_norm_weight", "blk_L_indexer_k_norm_weight"],
         fn="score 历史位置 → top_k 选择",
         semantics="top_k=2048；本次探针长度 487<2048 ⇒ 选择等价因果掩码，看不出策略（须长上下文才验得到）。",
         how="未验证：需要 >2048 token 的转储。",
         src="qwen4exp.cpp indexer 路径"),
    dict(id="Engram_PLE", name="n-gram 模式记忆注入",
         tensors=["blk_L_ple_key_weight", "blk_L_ple_value_weight", "blk_L_ple_conv1d_weight",
                  "blk_L_ple_norm_key_weight", "blk_L_ple_norm_query_weight", "blk_L_ple_norm_conv_weight"],
         fn="查 160M 表得 emb; key/value 投影; gate=sigmoid(sign(s)√|s|), s=key·query; out=h+gated+SiLU(conv(gated))",
         semantics="内容寻址的统计模式记忆（1.6 亿条）。短事实查询时门几乎全关（0.00~0.11）⇒ 与 MoE 事实知识互补。",
         how="哈希取值+相关性门控+带历史卷积注入；norm_conv 是分组 norm（每流 2048，不是 8192）。",
         src="qwen4exp.cpp build_ple / build_inp_ple"),
    dict(id="OutputHead", name="末态 → 词表打分",
         tensors=["output_hc_norm_weight", "output_hc_down_weight", "output_hc_up_weight"],
         fn="分流 RMSNorm → down/4 → SiLU → up → sigmoid 门 → 四流均值 → @Oᵀ",
         semantics="已本地重建并对拍：rel L2 5.8e-8 / 1.08e-7、top5 一致。**只在末层 L39 验证过**，拿 L38 过头只是透镜代理。",
         how="确定性函数，可直接复算；用它把残差换成 logits 做行为级判据。",
         src="qwen4exp.cpp:416-482,636-647"),
    dict(id="MTP", name="额外预测下下个 token（投机加速）",
         tensors=["blk_L_nextn_eh_proj_weight", "blk_L_nextn_enorm_weight", "blk_L_nextn_hnorm_weight",
                  "blk_L_nextn_hc_head_down_weight", "blk_L_nextn_hc_head_norm_weight",
                  "blk_L_nextn_hc_head_up_weight"],
         fn="嵌入+隐状态 → 额外 token 预测",
         semantics="blk.40 不算主干；正常词表输出走独立读出。",
         how="未验证（本轮不涉及生成加速）。",
         src="qwen4exp.cpp nextn 路径"),
]

# ---------- 2. 把 911 个文件全部归位 ----------
files = sorted(p.stem for p in W.glob("*.npy"))
assign = {}
for p in PRIMITIVES:
    p["matched"] = []
for name in files:
    norm = re.sub(r"^blk_\d+_", "blk_L_", name)
    hits = [p["id"] for p in PRIMITIVES if norm in p["tensors"]]
    assign[name] = hits
    for p in PRIMITIVES:
        if norm in p["tensors"]:
            p["matched"].append(name)
unassigned = [n for n, h in assign.items() if not h]
print("张量总数", len(files), "未归位", len(unassigned), flush=True)
if unassigned:
    print("未归位样例:", unassigned[:10], flush=True)

# ---------- 3. 对真实转储逐条对账（复用现成验证器）----------
checks = []
for d, tag in ((ROOT / "reverse_35b" / "attn_long2", "held-out 问题(15token)"),
               (ROOT / "reverse_35b" / "activations", "推理(9token)")):
    if not (d / "manifest.jsonl").exists():
        continue
    get, rows = load_dump(d)
    names = {r["name"] for r in rows}
    # 注意力层
    for L in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        if f"l_last-{L-1}" not in names or f"attn_output-{L}" not in names:
            continue
        try:
            hc = get(f"hc_mixed-{L}") if f"hc_mixed-{L}" in names else None
            if hc is None:
                continue
            out, _ = attn_forward(L, hc.reshape(-1, hc.shape[-1]))
            truth = get(f"attn_output-{L}").reshape(-1, 2048)
            checks.append(dict(primitive="Attn", layer=L, dump=tag, rel_l2=rel(out, truth)))
        except Exception as e:
            checks.append(dict(primitive="Attn", layer=L, dump=tag, error=str(e)[:120]))
    # GDN 层
    for L in (0, 10, 20, 30, 38):
        if f"hc_mixed-{L}" not in names or f"linear_attn_out-{L}" not in names:
            continue
        try:
            # 落盘行主序已是 [T,2048]；反解 qkvz 验证过：reshape(-1,2048) rel 0.0076，
            # 而 reshape(2048,-1).T 是错的（rel 1.41，范数同但方向错）。
            hc = get(f"hc_mixed-{L}").reshape(-1, 2048)
            out = gdn_forward(L, hc)[0]   # 返回 (linear_out, final, S)
            truth = get(f"linear_attn_out-{L}").reshape(-1, 2048)
            checks.append(dict(primitive="GDN", layer=L, dump=tag, rel_l2=rel(out, truth)))
        except Exception as e:
            checks.append(dict(primitive="GDN", layer=L, dump=tag, error=str(e)[:120]))

# 合并 HC_Mix / MoE_Expert 的对账（同 dump，另脚本产出）
extra = ROOT / "reverse_35b" / "verify_hc_ffn.json"
if extra.exists():
    for c in json.load(open(extra, encoding="utf-8")):
        c["dump"] = "推理(9token)"
        checks.append(c)

ok = [c for c in checks if "rel_l2" in c]
print("对账条数", len(checks), "成功", len(ok), flush=True)
for c in ok[:12]:
    print(f"  {c['primitive']:6s} L{c['layer']:<3d} {c['dump']:24s} rel={c['rel_l2']:.4g}", flush=True)

manifest = dict(
    question="把 35B 全部权重拼成可读源码：每个张量归到原语函数，写清语义/写法，并对真实转储对账",
    tensors_total=len(files), tensors_assigned=len(files) - len(unassigned),
    unassigned=unassigned,
    primitives=[{k: v for k, v in p.items() if k != "matched"} | {"n_tensors": len(p["matched"])}
                for p in PRIMITIVES],
    verification=checks,
    reuse=["tmp_psi/mech_weight_forward.py", "tools/psi_lang_program.py", "tools/psi_lang_compiler.py"],
)
with OUT_JSON.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)
print("saved", OUT_JSON, flush=True)