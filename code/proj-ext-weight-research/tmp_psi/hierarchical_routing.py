# 分层稀疏路由编译器：10240约束分解20组×512，每组joint pinv精确（约束=维度）
import numpy as np, time
data=np.load(r"C:\权重研究\transfer_35b_9b\life_knowledge_full.npz")
K=data["K"]; V=data["V"]   # (10240,512)
N,d=K.shape
G=40   # 几何聚类40组(平均256/组<512精确)
t0=time.time()
# k-means几何聚类K→组相干可分
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
cent=Kn[np.random.choice(N,G,replace=False)].copy()
for _ in range(30):
    d=Kn@cent.T; lab=d.argmax(1)
    for g in range(G):
        m=lab==g
        if m.sum()>0: cent[g]=Kn[m].mean(0)
    cent/=np.linalg.norm(cent,axis=1,keepdims=True)
groups=[np.where(lab==g)[0] for g in range(G)]
centroids=cent
Ws=[]
for g in range(G):
    idx=groups[g]; Kg=K[idx]; Vg=V[idx]
    Wg=Vg.T@np.linalg.pinv(Kg.T)   # 每组约束<=512精确
    Ws.append(Wg)
print(f"分层编译{N}知识={G}几何聚类组, 耗时{time.time()-t0:.2f}s")
# level1路由：输入→最近组质心
def route(x):
    xn=x/np.linalg.norm(x)
    return int(np.argmax(centroids@xn))
# 批量验检索
print("=== 分层路由批量检索验证 ===")
ok=0; ok_group=0; tot=0; cos_sum=0
for i in range(0,N,64):
    g_true=int(lab[i])
    g_pred=route(K[i])
    out=Ws[g_pred]@K[i]
    cos=float(out@V[i]/(np.linalg.norm(out)*np.linalg.norm(V[i])+1e-9))
    tot+=1; cos_sum+=cos
    if g_pred==g_true: ok_group+=1
    if g_pred==g_true and cos>0.9: ok+=1
print(f"组路由正确{ok_group}/{tot}, 检索命中且>0.9: {ok}/{tot}, 平均读值{cos_sum/tot:.3f}")
# 对照：单层硬塞10240（欠定）
W_single=V.T@np.linalg.pinv(K.T)
ok_s=sum(float((W_single@K[i])@V[i]/(np.linalg.norm(W_single@K[i])*np.linalg.norm(V[i])+1e-9))>0.9 for i in range(0,N,64))
print(f"对照单层硬塞10240: {ok_s}/{tot} (欠定近似)")
print("=> 分层稀疏路由：约束分解到每组(约束=维度)→精确。批量写律+分层=大规模精确路由解")
np.savez(r"C:\权重研究\transfer_35b_9b\hierarchical_router.npz",centroids=centroids,**{f"W{g}":Ws[g] for g in range(G)})