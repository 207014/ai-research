import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
for name in ["ssm_conv1d_weight","ssm_a","ssm_beta_alpha_weight","ssm_dt_bias","ssm_out_weight","attn_qkv_gate_weight","ssm_norm_weight"]:
    a=np.load(f"{W}/blk_0_{name}.npy")
    print(f"{name}: shape{a.shape} dtype{a.dtype} norm{np.linalg.norm(a):.2f} min{a.min():.3f} max{a.max():.3f}")
conv=np.load(f"{W}/blk_0_ssm_conv1d_weight.npy").astype(np.float64)
print(f"conv1d形状{conv.shape}")
if conv.ndim==3:
    # (dim,1,kernel) depthwise conv
    kern=conv[:,0,:] if conv.shape[1]==1 else conv.mean(1)
    print(f"conv核每位置平均能量(看回几token): {np.round(np.mean(np.abs(kern),axis=0),3)}")
elif conv.ndim==2:
    print(f"conv2D核平均能量按列: {np.round(np.mean(np.abs(conv),axis=0),3)}")