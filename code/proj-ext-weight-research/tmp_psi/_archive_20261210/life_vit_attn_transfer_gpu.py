# ViT attention函数转移:blk0 attn_qkv/out(1152)→life SWA(512)Procrustes. 转移保真测试
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
M=r"C:\权重研究\mmproj_tensors"
qkv=np.load(f"{M}/v.blk.0.attn_qkv.weight.npy").astype(np.float64)  # (1152,3456)
out=np.load(f"{M}/v.blk.0.attn_out.weight.npy").astype(np.float64)  # (1152,1152)
print("qkv",qkv.shape,"out",out.shape,flush=True)
# GGUF朝向:weight[out,in]? qkv(1152,3456)=in1152→out3456? 实际qkv weight通常[out,in]=(3456,1152).这里(1152,3456)需转置
qkv=qkv.T  # (3456,1152) out3456,in1152
out=out.T  # (1152,1152)
q,k,v=np.split(qkv,3,axis=0)  # each(1152,1152)
# Procrustes 1152→512随机正交(真需配对)
rng=np.random.RandomState(0)
Q,_=np.linalg.qr(rng.randn(1152,512)); P=Q[:,:512].T  # (512,1152)
# life SWA权重=P@ViT@P.T (函数转移)
Wq=P@q@P.T; Wk=P@k@P.T; Wv=P@v@P.T; Wo=P@out@P.T  # (512,512)
# 测试保真:随机输入x(1152),ViT attention out vs life attention out(P投影)
x=rng.randn(1152)
# ViT单头attention简化:q=x@q.T,k=x@k.T,v=x@v.T, score=q·k/√d, out=softmax(score)@v@out.T
# 单token自 attention退化,用多token序列测
X=rng.randn(8,1152)  # 8 tokens
Qv=X@q.T; Kv=X@k.T; Vv=X@v.T
sc=Qv@Kv.T/np.sqrt(1152); sm=np.exp(sc-sc.max(1,keepdims=True)); sm/=sm.sum(1,keepdims=True)
vit_out=(sm@Vv)@out.T  # (8,1152)
# life: Xl=X@P.T(8,512)
Xl=X@P.T
Ql=Xl@Wq.T; Kl=Xl@Wk.T; Vl=Xl@Wv.T
scl=Ql@Kl.T/np.sqrt(512); sml=np.exp(scl-scl.max(1,keepdims=True)); sml/=sml.sum(1,keepdims=True)
life_out=(sml@Vl)@Wo.T  # (8,512)
# 保真:P@vit_out vs life_out
proj=P@vit_out.T  # (512,8)
cos=np.sum(proj.T*life_out)/(np.linalg.norm(proj.T)*np.linalg.norm(life_out)+1e-9)
print(f"[ViT attention→life SWA转移] cos保真{cos:.4f}",flush=True)
print("（随机Procrustes演示机制;真保真需ViT-life配对emb训练P）",flush=True)
np.save(r"C:\权重研究\transfer_35b_9b\vit_blk0_life_wq.npy",Wq)
print("保存vit_blk0_life_wq.npy",flush=True)