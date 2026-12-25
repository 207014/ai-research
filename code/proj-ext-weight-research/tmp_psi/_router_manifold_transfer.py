import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; A=(r"C:\权重研究\reverse_35b\activations" if __import__("os").path.exists(r"C:\权重研究\reverse_35b\activations\manifest.jsonl") else r"D:\权重研究_dump\old_activations_archive\activations")
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)  # (256,2048)路由器
print("gate_inp L39",gi.shape,"norm",round(float(np.linalg.norm(gi)),2))
real=[]
for f in sorted(glob.glob(f"{A}/*_l_last_39.f32")):
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real)
_,_,Vr=np.linalg.svd(real,full_matrices=False); rb=Vr[:8]
gi_orth=gi-(gi@rb.T)@rb; _,_,Vgo=np.linalg.svd(gi_orth,full_matrices=False)
Pin=np.vstack([rb,Vgo[:504]])  # (512,2048)流形对齐
router_life=gi@Pin.T  # (256,512)
top8_match=0; cos=[]
for x in real:
    xl=Pin@x; sl=router_life@xl; st=gi@x
    top8_match+=(set(np.argsort(-sl)[:8])==set(np.argsort(-st)[:8]))
    cos.append(float(sl@st/(np.linalg.norm(sl)*np.linalg.norm(st)+1e-9)))
print(f"[路由律流形投影转移] 真实残差{len(real)}个 top8专家选择匹配{top8_match}/{len(real)}={top8_match/len(real)*100:.0f}% 路由分数cos均值{np.mean(cos):.4f}")
# 对照P_str
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
rl0=gi@Pstr.T; m0=0; c0=[]
for x in real:
    xl=Pstr@x; sl=rl0@xl; st=gi@x
    m0+=(set(np.argsort(-sl)[:8])==set(np.argsort(-st)[:8]))
    c0.append(float(sl@st/(np.linalg.norm(sl)*np.linalg.norm(st)+1e-9)))
print(f"[对照P_str] top8匹配{m0}/{len(real)}={m0/len(real)*100:.0f}% 分数cos{np.mean(c0):.4f}")