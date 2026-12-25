"""宽松补丁：生成 v1.2 权威版（多写者并发下的合并器）。

- 精确替换：命中则替换；未命中则记录（可能已被并发写者修好）
- 正则兜底：无论前面是否命中，最后统一修正 6 个语义点
- 输出 D:\\闭环\\CLOSED_LOOP_BLUEPRINT_v1.2.md
"""
import pathlib
import re
import sys

SRC = pathlib.Path(r"D:\闭环\CLOSED_LOOP_BLUEPRINT.md")
DST = pathlib.Path(r"D:\闭环\CLOSED_LOOP_BLUEPRINT_v1.2.md")
text = SRC.read_text(encoding="utf-8")
applied, skipped = [], []


def rep(old, new, tag, required=True):
    global text
    n = text.count(old)
    if n == 1:
        text = text.replace(old, new, 1)
        applied.append(tag)
    else:
        skipped.append((tag, n, required))
        if required:
            pass


def rx(pattern, new, tag):
    global text
    text, n = re.subn(pattern, new, text)
    applied.append(f"{tag}({n})")
    return n


# ---- 精确替换（并发下可能已被他人修好）----
rep(
"""e_dot = - P_think - P_move - P_store - P_repair - P_copy + P_source
D_dot = + P_think + P_move + P_store + P_repair + P_copy""",
"""e_dot = - P_think - P_move - P_store - P_repair - P_copy - P_plast + P_source
D_dot = + P_think + P_move + P_plast + P_diss""",
"R1a ledger e/D")

rep(
"""P_store  = kappa_s * mu * phi(e) * v_s        （新增组织材料的本金占用）
P_plast  = kappa_s * mu * phi(e) * |v_a|      （有符号重排的不可逆功，同时记 D）
P_move   = drag * ||v_i||^2                    （过阻尼移动）
P_copy   = kappa_s * c_i * T_h                 （程序复制）""",
"""P_store   = kappa_s * mu * phi(e) * v_s       （→ 进入 κ_s·s，不记 D）
P_repair  = kappa_s * lambda_org * phi(e) * s_tot   （e 的 repair 借记；耗散端在 P_diss）
P_copy    = kappa_s * c_i * T_h               （→ 进入 κ_s·h，不记 D）
P_plast   = kappa_s * mu * phi(e) * |v_a|     （有符号重排不可逆功，e 与 D 各记一笔）
P_diss    = kappa_s * lambda_org * s_tot      （全周转被动耗散，D 的唯一 turnover 项）
P_move    = drag * ||v_i||^2
s_tot     = tr(S) + polar_m + h + Σ_所有 (s,a) 的 s""",
"R1b ledger terms")

rep(
"""u_i^-[r] = A0_i H_i
         + Σ_{j≠i} k_ij AN_ij H_j
         + AC_i : (H_i ⊗ c_i)
         + b_i""",
"""N_i = Σ_{j≠i} k_ij H_j          （邻域和，无 self）
u_i^-[r] = A0_i H_i
         + AN_i N_i
         + AC_i : (H_i ⊗ c_i)
         + b_i""",
"R2 u formula")

rep(
"""u_i^post = A0_i H_i^- + Σ_j k_ij AN_ij H_j^- + AC_i:(H_i^- ⊗ c_i) + B0 o_i^+""",
"""N_i^- = Σ_j k_ij H_j^-
u_i^post = A0_i H_i^- + AN_i N_i^- + AC_i:(H_i^- ⊗ c_i) + B0 o_i^+""",
"R3 posterior")

rep(
"""g_AN[i,j,r,s]= - delta_i[r] * k_ij * H_j[s]""",
"""g_AN[i,r,s]  = - delta_i[r] * N_i[s]                （N_i=Σ_j k_ij H_j）""",
"R5 g_AN")

rep(
"""T_h = h_i + Σ_j k_ij h_j
T_z = z_i + Σ_j k_ij z_j
c_i = phi(e_i)(1-h_i)
h_dot = c_i T_h - lambda_org h_i
z_dot = c_i T_z - lambda_org z_i""",
"""T_h = Σ_{j≠i} k_ij h_j            （template 不含 self）
T_z = Σ_{j≠i} k_ij z_j
c_i = nu_g phi(e_i)(1-h_i)
h_dot = c_i T_h - lambda_org[1-phi(e_i)] h_i
z_dot = c_i T_z - lambda_org[1-phi(e_i)] z_i""",
"R7 heredity text")

rep(
""" 7  力学          t = φ(e)·p_eff；v = (t + 凝聚合力)/drag；x += v·dt；付 drag||v||²
 8  资源输运      邻域浓度差交易 + 有限 source/outflow（§1.5；账本逐笔）""",
""" 7  资源输运      源/流失 + 邻域浓度差交易（§1.5；账本逐笔）——必须先于力学
 8  力学          t = φ(e)·p_eff + F_coh + F_nem；v = 合力/drag；x += v·dt；付 drag||v||²""",
"R8 order swap")

rep(
"""资源输运放在力学之后，是因为同一 tick 内的机械功率必须用同一份 `e` 结算，避免"先交易后用力"造成跨步借贷。""",
"""资源输运放在力学**之前**：力学 `t=φ(e)·p_eff` 必须读本 tick 已落账的 `e`，否则会用过期资源做功（与 CNO §14 的 transport→movement 同向）。本世界没有多物种化学转换，故不设独立 conversion 步；源/流失即外部泵。""",
"R8b order note")

rep(
"""### 8.4 合取项（补上"一阶视野"缺口）`[图纸定义-扩展]`""",
"""### 8.4 合取项（补上"一阶视野"缺口）`[图纸定义-扩展]`

> **v1.1 修正（以本条为准）**：`Q:(H⊗H)` 的信用 `g_Q∝|H|²` 会随 `H~5e-3` 塌掉（与线性信用差 200:1，见 §11.1），因此 `Q` **降级为诊断项**，canonical 合取基改为 `τ⊗o`：`τ ← τ + (dt/τ_obs)(o−τ)`，`B=τ⊗o`（16 列），`P` 输入为 `[H^-; B]`，`g_conj=-r·(τ_k o_l)`，`|g_conj|≤|r|`。以下 Q 推导只解释"为什么一阶视野不够"，不再作为学习通道。""",
"R11 conj note")

# 插入 §8.9（若尚未存在）
if "### 8.9 物理层与进化层" not in text:
    SEC89 = pathlib.Path(r"D:\闭环\_verify\section_8_9.md").read_text(encoding="utf-8")
    text = text.replace("---\n\n## 9. 验收判据与失败模式",
                        "---\n" + SEC89 + "\n---\n\n## 9. 验收判据与失败模式", 1)
    applied.append("R18 §8.9")

# ---- 正则兜底 ----
rx(r"e_debits = \(think \+ move \+ repair \+ e_store \+ plast\) \* cfg\.dt - e_copy",
   "e_debits = ((think + move + repair + e_store + plast) * cfg.dt\n                    - e_copy * cfg.dt)",
   "RX1 e_copy dt")
rx(r"d_inc = \(think \+ move \+ repair \+ plast\) \* cfg\.dt \+ lost_org - e_copy",
   "d_inc = (think + move + repair + plast) * cfg.dt + lost_org",
   "RX2 d_inc copy")
rx(r"return L\.mean\(\)", "return L", "RX3 return L")
rx(r"dh = copy \* Th - cfg\.lambda_org \* \(1\.0 - ph\) \* h", "dh = copy * Th", "RX4a heredity dh")
rx(r"dz = copy\[:, None\] \* Tz - cfg\.lambda_org \* \(1\.0 - ph\)\[:, None\] \* z",
   "dz = copy[:, None] * Tz", "RX4b heredity dz")
rx(r"self\.h \*= decay; self\.z \*= decay\[:, None\]",
   "self.h *= decay; self.z *= decay[:, None]\n        fams = (self.A0, self.AN, self.AC, self.P, self.M)\n"
   "        for fam in fams:\n"
   "            fam[0][:] = fam[0] * decay.reshape((-1,) + (1,) * (fam[0].ndim - 1))\n"
   "            fam[1][:] = fam[1] * decay.reshape((-1,) + (1,) * (fam[1].ndim - 1))",
   "RX5 families decay")
rx(r"s_org = self\.S\.sum\(axis=\(1, 2\)\) \+ self\.polar_m \+ self\.h \+ self\.A0\[0\]\.sum\(axis=\(1, 2\)\)",
   "s_org = (self.S.sum(axis=(1, 2)) + self.polar_m + self.h\n"
   "                 + sum(f[0].sum(axis=tuple(range(1, f[0].ndim))) for f in fams))",
   "RX6a s_org")
rx(r"s_org_after = \(self\.S\.sum\(axis=\(1, 2\)\) \+ self\.polar_m \+ self\.h\n\s+\+ self\.A0\[0\]\.sum\(axis=\(1, 2\)\)\)",
   "s_org_after = (self.S.sum(axis=(1, 2)) + self.polar_m + self.h\n"
   "                       + sum(f[0].sum(axis=tuple(range(1, f[0].ndim))) for f in fams))",
   "RX6b s_org_after")
rx(r"assert np\.all\(self\.polar_m \+ 1e-12 >= np\.linalg\.norm\(self\.polar_p, axis=1\)\)",
   "assert np.all(self.polar_m + 1e-12 >= np.linalg.norm(self.polar_p, axis=1))\n"
   "        assert np.all(np.linalg.eigvalsh(self.S) >= -1e-9)\n"
   "        for fam in (self.A0, self.AN, self.AC, self.P, self.M):\n"
   "            assert np.all(fam[0] + 1e-9 >= np.abs(fam[1]))",
   "RX7 cone asserts")
rx(r"np\.einsum\(\"nrsq,nq->nr\", ACa, self\.c\)",
   "np.einsum(\"nrsq,ns,nq->nr\", ACa, self.H, self.c)",
   "RX8 AC forward")
rx(r"birth = \(self\.rng\.random\(cfg\.n_mat\) < cfg\.probe_attempt_rate \* cfg\.dt\)",
   "birth = (self.rng.random(cfg.n_mat) < cfg.probe_attempt_rate * ph * cfg.dt)",
   "RX9 probe phi")

DST.write_text(text, encoding="utf-8")
print("APPLIED:", len(applied))
for a in applied:
    print("  +", a)
print("SKIPPED:")
for s in skipped:
    print("  -", s)
print("WROTE:", DST)
