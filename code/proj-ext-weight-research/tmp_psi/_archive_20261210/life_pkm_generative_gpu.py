# 纯权重PKM生成式(无patch,标准前向):序列转移关联(残差t→token t+1)+生成循环. 对话/干活/推理/续写
# GPU float32 DirectML. PKM乘积键sub128高精度+gain压残差. 破GDN inject_recall patch合规缺口
import sys, os, numpy as np, torch, random
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
torch.manual_seed(0); random.seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=emb.copy()
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,),pkm_sub=128,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
pkm=m.blocks[2].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=DT).to(DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
corpus=[
 "你好呀很高兴见到你。","早上好今天天气不错。","谢谢你的帮助。","不客气应该的。",
 "再见下次再聊。","请问你叫什么名字。","我是Ψ模型很高兴认识你。",
 "先打开文件然后读取内容。","第一步分析需求第二步设计方案。","先检查错误再修复问题。",
 "因为下雨所以带伞。","如果努力就能成功。","先学习再实践最后总结。",
 "中国的首都是北京。","法国的首都是巴黎。","日本的首都是东京。","土耳其的首都是安卡拉。",
 "伊朗的首都是德黑兰。","阿根廷的首都是布宜诺斯艾利斯。","波兰的首都是华沙。","伊拉克的首都是巴格达。","沙特的首都是利雅得。","德国的首都是柏林。","英国的首都是伦敦。",
]
# 捕获序列转移:每位置残差→下一token emb
QQ=[]; VAL=[]
with torch.no_grad():
    for sent in corpus:
        ids=lv.encode(sent)
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([ids],device=DEV),ctx,window=128)
        q=cap['q'].cpu().numpy().astype(np.float64)  # [T,H,2,dq2]
        for t in range(len(ids)-1):
            QQ.append(q[t]); VAL.append(emb[ids[t+1]])
QQ=np.stack(QQ); VAL=np.stack(VAL); N=len(QQ); pkm.forward=_pf
print(f"[纯权重PKM生成式] {len(corpus)}句 {N}转移 GPU",flush=True)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for cidx in range(k):
            mm=lab==cidx
            if mm.sum(): cc[cidx]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
occ=int((cnt>0).sum()); cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=DT).to(DEV)*20/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
print(f"[编译] {N}转移→{n*n}格 实占{occ}",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def generate(prompt,n=14):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h/(np.linalg.norm(h)+1e-9)
            t=int(np.argmax(en@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
print("=== 对话 ===",flush=True)
for p in ["你好呀","谢谢你的","请问你叫","再见"]: print(f"  [{p}]→{generate(p)}",flush=True)
print("=== 干活 ===",flush=True)
for p in ["先打开文件","第一步分析","先检查错误"]: print(f"  [{p}]→{generate(p)}",flush=True)
print("=== 推理 ===",flush=True)
for p in ["因为下雨","如果努力","先学习"]: print(f"  [{p}]→{generate(p)}",flush=True)
print("=== 首都续写 ===",flush=True)
for p in ["中国的首都是","土耳其的首都是","阿根廷的首都是","波兰的首都是","伊拉克的首都是","沙特的首都是"]: print(f"  [{p}]→{generate(p)}",flush=True)
torch.save({"state_dict":{k:v.cpu() for k,v in m.state_dict().items()},"cfg":cfg},r"C:/权重研究/transfer_35b_9b/life_pkm_generative.pt")
print("[交付] life_pkm_generative.pt (纯权重无patch生成式)",flush=True)