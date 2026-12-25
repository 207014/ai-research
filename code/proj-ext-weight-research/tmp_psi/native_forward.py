"""47号步骤3：原生 GDN 层实现＋对拍转储（最硬原语先验）。
公式从转储核实：g = ssm_a * softplus(wa·x+dt)；beta=sigmoid(wb·x)；
q,k,v=silu(conv(qkv))；q,k 逐头 L2 归一；q*=1/√128；S←S·exp(g)+k⊗β(v−Sᵀk)；
out=Sᵀq；final=RMSNorm(out,γ)·sigmoid(z)；y=final@ssm_out.T。
32 v头/16 k头(h%16)，head_dim128，conv核4因果。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(18)
ROOT = Path(r"C:\权重研究")
W = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
DUMP = Path(r"D:\权重研究_dump\activations_native_20261208")


def load(n):
    return torch.tensor(np.load(W / (n + ".npy")).astype(np.float32))


def get(d, n):
    rows = [json.loads(l) for l in (d / "manifest.jsonl").open(encoding="utf-8")]
    r = [x for x in rows if x["name"] == n][0]
    a = np.fromfile(d / r["file"], dtype=np.float32).reshape(tuple(reversed(r["ne"])))
    return torch.tensor(a.squeeze().astype(np.float32))


def gdn_layer(L, x, conv_state=None):
    """x [T,2048]。返回 y [T,2048] 与中间量。"""
    T = x.shape[0]
    qkv_gate = load(f"blk_{L}_attn_qkv_gate_weight")   # [12288,2048]
    ba = load(f"blk_{L}_ssm_beta_alpha_weight")        # [64,2048]
    conv = load(f"blk_{L}_ssm_conv1d_weight")          # [8192,4]
    A = load(f"blk_{L}_ssm_a")                          # [32]
    dt = load(f"blk_{L}_ssm_dt_bias")                   # [32]
    gamma = load(f"blk_{L}_ssm_norm_weight")            # [128]
    ssm_out = load(f"blk_{L}_ssm_out_weight")           # [2048,4096]
    qkvz = x @ qkv_gate.T
    q, k, v, z = qkvz.split([2048, 2048, 4096, 4096], -1)
    qkv = torch.cat([q, k, v], -1)                      # [T,8192]
    # 因果 conv 核4 groups=8192
    if conv_state is None:
        conv_state = torch.zeros(3, 8192)
    cin = torch.cat([conv_state, qkv], 0)               # [T+3,8192]
    cout = torch.zeros(T, 8192)
    for t in range(T):
        cout[t] = (cin[t:t+4] * conv.T).sum(0)
    qkv = F.silu(cout)
    q, k, v = qkv.split([2048, 2048, 4096], -1)
    q = F.normalize(q.view(T, 16, 128), dim=-1, eps=1e-6).view(T, 2048)
    k = F.normalize(k.view(T, 16, 128), dim=-1, eps=1e-6).view(T, 2048)
    v = v.view(T, 32, 128)
    beta = torch.sigmoid(x @ ba[:32].T)                 # [T,32]
    a = F.softplus(x @ ba[32:].T + dt)                  # [T,32]
    g = A[None, :] * a                                  # [T,32]
    S = torch.zeros(32, 128, 128)
    out = torch.zeros(T, 32, 128)
    qh = q.view(T, 16, 128)
    kh = k.view(T, 16, 128)
    for t in range(T):
        for h in range(32):
            kk = kh[t, h % 16]
            S[h] = S[h] * torch.exp(g[t, h])
            kv = S[h].T @ kk                      # 已验：转置
            delta = (v[t, h] - kv) * beta[t, h]
            S[h] = S[h] + torch.outer(kk, delta)
            out[t, h] = S[h].T @ qh[t, h % 16] / (128 ** 0.5)   # 读在写后＋转置＋scale
    out = out.reshape(T, 4096)
    # RMSNorm per head 128
    oh = out.view(T, 32, 128)
    rms = oh.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    final = (oh * rms * gamma).reshape(T, 4096) * torch.sigmoid(z)
    y = final @ ssm_out.T
    return y, dict(beta=beta, g=g, a=a)


def main():
    d = DUMP / "prompt_001_dialogue_01"
    x = get(d, "hc_mixed-0")
    ref = get(d, "linear_attn_out-0")
    y, mid = gdn_layer(0, x)
    rel = float((y - ref).norm() / ref.norm())
    print(f"GDN层0 对拍 rel={rel:.5f}  (判据≤0.02)")
    # β/g 对拍
    bref = get(d, "beta_sigmoid-0")
    gref = get(d, "gate-0")
    print("beta rel", float((mid['beta']-bref).norm()/bref.norm()))
    print("g rel", float((mid['g']-gref).norm()/gref.norm()))


if __name__ == "__main__":
    main()