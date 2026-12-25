"""47号施工步骤3：原生编译。d2048×40层×源词表，emb直拷零投影，逐层写律+非线性逆拟合。

架构参数全部从源权重形状读出（不拍脑袋）：
- token_embd [248320,2048]；output [248320,2048]（**不 tied**！源语义在 output，WEIGHT_SOURCE:44）
- GDN 30层：qkv_gate [12288,2048]（q2048+k2048+v4096+z4096），beta_alpha [64,2048]，
  conv1d [8192,4]，ssm_out [2048,4096]，A_log/dt [32]，norm [128]
  32 v头/16 k头（h%16），head_dim 128，scale 1/√128
- 纯attn 10层（3,7,...,39）+ blk40 MTP（编译主干时跳过，MTP 是预测头非主干）
- MoE：gate_inp [256,2048] 路由，exps gate/up [256,512,2048] down [256,2048,512]，shexp 共享专家
- HC：读门 down [260,8192] up [8192,256]，写回广播（步骤1已证可折叠单流）

本文件=编译器骨架+逐层写律+逆拟合。转储到位后逐层拟合。
判据（47号§十）：每层对拍 rel ≤ 量化地板 0.02；GDN 动力学 ≥0.999。
"""
import sys, json, time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究")
W = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
sys.path.insert(0, str(ROOT / "tmp_psi"))

GDN_LAYERS = [0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38]
ATTN_LAYERS = [3,7,11,15,19,23,27,31,35,39]
D = 2048
VOCAB = 248320


def load(n):
    return np.load(W / (n + ".npy")).astype(np.float64)


def joint_write(K, V):
    """W=V·K⁺（联合伪逆，最优叠加）。K [n,d_in], V [n,d_out] → W [d_out,d_in]。"""
    return V.T @ np.linalg.pinv(K.T)


def fit_linear(X, Y, name=""):
    """从 (输入,输出) 对解 W：Y=X@W.T。返回 W 与 rel。"""
    Wt = joint_write(X, Y)
    pred = X @ Wt.T
    rel = float(np.linalg.norm(pred - Y) / (np.linalg.norm(Y) + 1e-12))
    return Wt, rel


def inv_sigmoid(b):
    b = np.clip(b, 1e-6, 1 - 1e-6)
    return np.log(b / (1 - b))


def inv_softplus(y):
    y = np.maximum(y, 1e-6)
    return np.log(np.expm1(y))


def compile_gdn_nonlinear(L, X, beta_src, g_src):
    """闭式逆拟合：wb·x=logit(β)；wa·x+dt=softplus⁻¹(g/(−e^{A_log}))。
    X [n,2048] 层输入（hc_mixed 后），beta_src [n,32]，g_src [n,32]。"""
    A_log = load(f"blk_{L}_ssm_a")            # [32]（源存 A 还是 A_log 须核量级）
    dt = load(f"blk_{L}_ssm_dt_bias")        # [32]
    # 源 ssm_a 语义：若全负则是 A_log；若正则是 A=exp(A_log)。用量级判：
    A_log_v = A_log if (A_log < 0).all() else np.log(np.maximum(A_log, 1e-9))
    wb, rel_b = fit_linear(X, inv_sigmoid(beta_src))
    y = g_src / (-np.exp(A_log_v)[None, :])
    wa_target = inv_softplus(y) - dt[None, :]
    wa, rel_a = fit_linear(X, wa_target)
    return dict(wb=wb, wa=wa, A_log=A_log_v, dt=dt, rel_beta=rel_b, rel_g=rel_a)


def main():
    print("原生编译器骨架就绪。架构参数（从源形状读出）：")
    print(f"  d={D} vocab={VOCAB} GDN {len(GDN_LAYERS)}层 attn {len(ATTN_LAYERS)}层 (blk40=MTP跳过)")
    print(f"  emb {load('token_embd_weight').shape} 直拷；output 直拷（不tied）")
    # 自检：写律与逆拟合的数学正确性（合成数据，非实验循环）
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 64)); W0 = rng.standard_normal((32, 64))
    Y = X @ W0.T
    W1, rel = fit_linear(X, Y)
    assert rel < 1e-10, rel
    b = 1 / (1 + np.exp(-np.clip(Y[:, :8], -8, 8)))  # 真实β量级
    assert np.abs(1/(1+np.exp(-inv_sigmoid(b))) - b).max() < 1e-9
    sp = np.log1p(np.exp(np.clip(Y[:, :8], -8, 8)))
    assert np.abs(np.log1p(np.exp(inv_softplus(sp))) - sp).max() < 1e-8
    print("  写律/逆sigmoid/逆softplus 自检全过（合成数学，非能力验证）")
    print("等转储到位（子代理步骤2），逐层拟合入口=compile_gdn_nonlinear/fit_linear。")


if __name__ == "__main__":
    main()