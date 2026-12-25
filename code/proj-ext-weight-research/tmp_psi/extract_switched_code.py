# 切换码权重原语提取(漏提取2正路):每专家gate切换+top-k firing down方向,忠实紧凑程序替rank-2噪声
import numpy as np, json, time
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; L=39
down=np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy").astype(np.float64)  # (256,2048,512)
gate=np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy").astype(np.float64)  # (256,512,2048)
up=np.load(f"{W}/blk_{L}_ffn_up_exps_weight.npy").astype(np.float64)
rng=np.random.RandomState(0); K=200
X=rng.randn(40,2048); X=X/np.linalg.norm(X,axis=1,keepdims=True)*146.0  # 残差尺度输入
Xt=X[:30]; Xv=X[30:]
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
prog={}; cos_sw=[]; cos_r2=[]; cos_dyn=[]; t0=time.time()
for e in range(256):
    d=down[e]; g=gate[e]; u=up[e]
    imp=np.zeros(512)
    for x in Xt:
        act=silu(g@x)*(u@x); imp+=np.abs(act)
    neurons=np.argsort(-imp)[:K]
    # 验证held-out重构
    cs=[]; c2s=[]; csd=[]
    Gd=d.T@d; ev,ec=np.linalg.eigh(Gd); V2=ec[:,-2:][:,::-1]
    for x in Xv:
        act=silu(g@x)*(u@x); full=d@act
        ap=d[:,neurons]@act[neurons]
        cs.append(float(full@ap/(np.linalg.norm(full)*np.linalg.norm(ap)+1e-9)))
        dyn=np.argsort(-np.abs(act))[:K]; apd=d[:,dyn]@act[dyn]
        csd.append(float(full@apd/(np.linalg.norm(full)*np.linalg.norm(apd)+1e-9)))
        ap2=d@V2@(V2.T@act)
        c2s.append(float(full@ap2/(np.linalg.norm(full)*np.linalg.norm(ap2)+1e-9)))
    cos_sw.append(np.mean(cs)); cos_r2.append(np.mean(c2s)); cos_dyn.append(np.mean(csd))
    outs=np.array([d@(silu(g@x)*(u@x)) for x in Xv]); mod=outs.mean(0); mod=mod/(np.linalg.norm(mod)+1e-9)
    prog[str(e)]={"neurons":neurons.tolist(),"importance":imp[neurons].round(3).tolist(),
                  "mean_out_dir":mod.round(4).tolist(),"recon_cos":round(float(np.mean(cs)),4)}
    if e%64==0: print(f"专家{e} 切换码cos{np.mean(cs):.3f} rank2cos{np.mean(c2s):.3f} {round(time.time()-t0)}s",flush=True)
json.dump(prog,open(r"C:\权重研究\reverse_35b\switched_code_L39.json","w",encoding="utf-8"))
print(f"[L39全256专家] 固定top{K}cos={np.mean(cos_sw):.3f} 动态per-input-top{K}cos={np.mean(cos_dyn):.3f} rank2cos={np.mean(cos_r2):.3f}",flush=True)
print(f"动态cos>0.95专家数={sum(c>0.95 for c in cos_dyn)}/256 固定cos>0.95={sum(c>0.95 for c in cos_sw)}/256",flush=True)
print(f"artifact: reverse_35b/switched_code_L39.json {round(time.time()-t0)}s",flush=True)