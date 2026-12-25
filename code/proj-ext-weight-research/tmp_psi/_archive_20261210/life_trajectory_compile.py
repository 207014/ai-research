# 整前向轨迹编译地基:提取41层l_last轨迹→P@均值→8组增量(41→8映射),分析轨迹结构
import numpy as np, json
D=r"C:\权重研究\reverse_35b\activations_long"; T=r"C:\权重研究\transfer_35b_9b"
mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
def get(name,L):
    for e in mf:
        if e["name"]==f"{name}-{L}":
            a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
    return None
P=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)  # (512,2048)
# 41层l_last均值残差轨迹
traj=[]
for L in range(41):
    ll=get("l_last",L)
    if ll is None: break
    a=ll[0]
    if a.ndim==3 and a.shape[1]==4: mean=a.mean(1)  # (27,4,2048)4流均值
    elif a.ndim==3 and a.shape[0]==1: mean=a[0]  # (1,27,2048)
    else: mean=a.reshape(27,2048)
    traj.append(mean@P.T)  # (27,512)life空间
    if L<3 or L>38: print(f"  层{L} ll{ll.shape} mean{mean.shape}",flush=True)
traj=[t for t in traj if t.shape==(27,512)]
traj=np.stack(traj)  # (41,27,512)
print(f"41层残差轨迹 {traj.shape} (life空间P@均值)",flush=True)
# 轨迹秩演化
for L in [0,5,10,20,30,40]:
    if L<len(traj): print(f"  层{L} 轨迹秩{np.linalg.matrix_rank(traj[L])} norm{np.linalg.norm(traj[L]):.1f}",flush=True)
# 8组增量(41→8映射,每组~5层)
groups=np.array_split(np.arange(len(traj)),8)
inc=[]
for g in groups:
    delta=traj[g[-1]]-traj[g[0]]  # 组净增量
    inc.append(delta)
inc=np.stack(inc)  # (8,27,512)
print(f"8组净增量 {inc.shape}",flush=True)
for j in range(8):
    print(f"  life层{j}←35B层{groups[j][0]}-{groups[j][-1]} 增量norm{np.linalg.norm(inc[j]):.1f} 秩{np.linalg.matrix_rank(inc[j])}",flush=True)
np.savez(f"{T}/trajectory_35b.npz",traj=traj,inc=inc,P=P)
print("已存 trajectory_35b.npz (41层轨迹+8组增量,整前向轨迹编译地基)",flush=True)