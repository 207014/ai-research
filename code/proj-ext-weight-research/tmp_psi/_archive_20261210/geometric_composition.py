# 几何组合分析：跨层write/read方向cosine对齐（残差空间，非token标签）
import sys, json, time
import numpy as np, torch, torch_directml
DEV=torch_directml.device()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; OUT=r"C:\权重研究\reverse_35b"
def top_dirs(mat, k=2):
    # mat (256,out,in) -> 主方向 (256,out,k) via eigh Gram
    G=(mat.transpose(1,2)@mat).cpu().numpy() if mat.shape[1]>mat.shape[2] else (mat@mat.transpose(1,2)).cpu().numpy()
    ev,ec=np.linalg.eigh(G)
    V=ec[:,:,-k:][:,:,::-1]; S=np.sqrt(ev[:,-k:][:,::-1].clip(1e-9))
    Vt=torch.from_numpy(np.ascontiguousarray(V)).to(DEV); St=torch.from_numpy(np.ascontiguousarray(S)).to(DEV)
    if mat.shape[1]>mat.shape[2]:  # down (256,2048,512): U=mat@V/S
        D=(mat@Vt)/St[:,None,:]
    else:                          # gate (256,512,2048): Vh=mat.T@U/S
        D=(mat.transpose(1,2)@Vt)/St[:,None,:]
    return D  # (256,2048,k)
t0=time.time()
Wdirs=[]; Rdirs=[]
for L in range(40):
    down=torch.from_numpy(np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy").astype(np.float32)).to(DEV)
    gate=torch.from_numpy(np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy").astype(np.float32)).to(DEV)
    Wd=top_dirs(down,2)   # (256,2048,2) 写方向
    Rd=top_dirs(gate,2)   # (256,2048,2) 读方向
    Wdirs.append(Wd[:,:,0]/Wd[:,:,0].norm(dim=1,keepdim=True))  # (256,2048)主写
    Rdirs.append(Rd[:,:,0]/Rd[:,:,0].norm(dim=1,keepdim=True))
    del down,gate,Wd,Rd
    if L%10==0: print("dirs L",L,round(time.time()-t0),"s",flush=True)
# 跨层几何对齐：L写 vs L+1读 cosine
print("=== 跨层几何组合（方向cosine）===")
edges_total=0; strong=[]
for L in range(39):
    cos=Wdirs[L]@Rdirs[L+1].T   # (256写,256读)
    mask=cos>0.5
    n=int(mask.sum().cpu()); edges_total+=n
    if L in [0,19,38]:
        idx=torch.nonzero(cos>0.7).cpu().numpy()
        for a,b in idx[:5]: strong.append((L,int(a),int(b),round(float(cos[a,b]),3)))
    if L%5==0: print(f"  L{L}→L{L+1}: cosine>0.5 {n}边, max{float(cos.max()):.3f}")
print(f"总几何边(>0.5): {edges_total}, 平均每层{edges_total/39:.0f}")
print("强连接样本(>0.7):",strong[:10])
json.dump({"total_edges":edges_total,"strong":strong},open(f"{OUT}/geometric_composition.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved geometric_composition.json",round(time.time()-t0),"s")