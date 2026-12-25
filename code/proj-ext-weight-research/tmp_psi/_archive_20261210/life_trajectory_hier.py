# 分层路由轨迹泛化(复用hierarchical_routing正法):残差几何聚类G组+组内joint pinv+路由,解高秩轨迹函数泛化
import numpy as np, json
T=r"C:\权重研究\transfer_35b_9b"
P=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
def extract(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    traj=[]
    for L in range(41):
        ll=get("l_last",L)
        if ll is None: break
        a=ll[0]
        if a.ndim==3 and a.shape[1]==4: mean=a.mean(1)
        elif a.ndim==3 and a.shape[0]==1: mean=a[0]
        else: mean=a.reshape(a.shape[-2],2048)
        traj.append(mean@P.T)
    traj=[t for t in traj if t.shape[1]==512]; Tmax=max(t.shape[0] for t in traj)
    return np.stack([t for t in traj if t.shape[0]==Tmax])
traj3=extract(r"C:\权重研究\reverse_35b\traj_long3"); traj4=extract(r"C:\权重研究\reverse_35b\traj_long4")
traj2=extract(r"C:\权重研究\reverse_35b\traj_long2")
g3=np.array_split(np.arange(len(traj3)),8); g4=np.array_split(np.arange(len(traj4)),8)
def cos(a,b): return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
G=40
# 每life块j:batch残差聚类G组,组内joint pinv增量,路由long2
hh=traj2[0].copy()
for j in range(8):
    rin=np.vstack([traj3[g3[j][0]],traj4[g4[j][0]]])
    delta=np.vstack([traj3[g3[j][-1]]-traj3[g3[j][0]],traj4[g4[j][-1]]-traj4[g4[j][0]]])
    rn=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    cent=rn[np.random.choice(len(rn),G,replace=False)].copy()
    for _ in range(30):
        lab=(rn@cent.T).argmax(1)
        for g in range(G):
            mm=lab==g
            if mm.sum(): cent[g]=rn[mm].mean(0)
        cent/=np.linalg.norm(cent,axis=1,keepdims=True)+1e-9
    Ws=[]
    for g in range(G):
        idx=np.where(lab==g)[0]
        if len(idx)==0: Ws.append(np.zeros((512,512))); continue
        Ws.append(delta[idx].T@np.linalg.pinv(rin[idx].T))
    # 路由long2当前残差→组→增量
    hn=hh/(np.linalg.norm(hh,axis=1,keepdims=True)+1e-9)
    pred=(hn@cent.T).argmax(1)
    inc=np.stack([Ws[pred[t]]@hh[t] for t in range(len(hh))])
    hh=hh+inc
tf=traj2[-1]
print(f"[分层路由轨迹泛化 G{G}] long2 cos{cos(hh,tf):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(tf):.3f} (FFN-only0.5934)",flush=True)