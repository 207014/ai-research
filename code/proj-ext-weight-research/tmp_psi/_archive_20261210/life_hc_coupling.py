# hc耦合律权重编译:从l_last 4流残差复现hc_mixed(门控均值),懂透耦合律→编life残差耦合
import numpy as np, json
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; D=r"C:\权重研究\reverse_35b\activations_long"
mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
def get(name,L=0):
    for e in mf:
        if e["name"]==f"{name}-{L}":
            a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
    return None
L=0
# l_last-0 ne[2048,4,27,1]=4流残差; hc_mixed-0 ne[2048,27]
ll=get("l_last",L)  # (1,27,4,2048)
hcm=get("hc_mixed",L)[0,0]  # (27,2048)
print("l_last",ll.shape,"hc_mixed",hcm.shape)
norm=np.load(f"{W}/blk_{L}_hc_attn_norm_weight.npy").astype(np.float64)  # (8192,)
up=np.load(f"{W}/blk_{L}_hc_attn_up_weight.npy").astype(np.float64)  # (8192,256)
di=np.load(f"{W}/blk_{L}_hc_attn_down_inject_weight.npy").astype(np.float64)  # (260,8192)
hc=4; ne=2048
T=ll.shape[1]
x=ll[0].transpose(1,0,2).reshape(T,hc*ne)  # (27,8192) 4流拼接? 须按stream布局
# l_last (1,27,4,2048): x[t,stream*2048:(stream+1)*2048]=ll[0,t,stream]
x=np.zeros((T,hc*ne))
for s in range(hc): x[:,s*ne:(s+1)*ne]=ll[0,:,s,:]
# hc_norm: grouped RMSNorm over one stream(2048), scale all streams gamma
xn=np.zeros_like(x)
for s in range(hc):
    xs=x[:,s*ne:(s+1)*ne]; rms=xs/np.sqrt((xs**2).mean(-1,keepdims=True)+1e-6)
    xn[:,s*ne:(s+1)*ne]=rms*norm[s*ne:(s+1)*ne]
# down_inject: lo_inject=di@xn/hc → lo(256)+inject(4)
lo_inject=(xn@di.T)/hc
lo=lo_inject[:,:256]; inject=lo_inject[:,256:256+hc]
lo_silu=lo/(1+np.exp(-lo))
gate=lo_silu@up.T  # (27,8192)
# mixed=mean streams of xn*sigmoid(gate)
gated=xn*(1/(1+np.exp(-gate)))
mixed=np.zeros((T,ne))
for s in range(hc): mixed+=gated[:,s*ne:(s+1)*ne]
mixed/=hc
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"hc耦合律复现hc_mixed cos{cos(mixed,hcm):.4f} (懂透耦合律)",flush=True)
print(f"inject范围{inject.min():.3f}~{inject.max():.3f} 2sigmoid(inject)均值{(2/(1+np.exp(-inject))).mean():.3f} (块输出贡献比例)",flush=True)
np.savez(f"{D}/hc_coupling_L0.npz",norm=norm,up=up,di=di,inject=inject,hc=hc)
print("已存 hc_coupling_L0.npz (hc耦合律权重)",flush=True)