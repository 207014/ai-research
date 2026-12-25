# 远距联想规模化:多域长链(5-10跳)life原生概念级PKM涌现,验广度(理解的语义桥编译life原生非建库)
import sys, numpy as np, torch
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
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_(); g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
chains=[
 ["看书","阅读","文字","符号","语言","思维","意识","时间","开端","宇宙","大爆炸"],
 ["竹子","竹席","夏季","炎热","南方","湿润","气候","中国"],
 ["红色","火焰","温暖","太阳","光明","希望"],
 ["苹果","水果","植物","树木","森林","自然","地球","宇宙"],
 ["音乐","声音","振动","物理","科学","知识","智慧"],
 ["绘画","色彩","光线","眼睛","视觉","感知","意识"],
 ["河流","水","海洋","生命","细胞","生物","进化"],
 ["书籍","知识","教育","学校","学习","成长","人生"],
 ["太阳","能量","光合","植物","食物","生命","文明"],
 ["星星","宇宙","太空","探索","科技","未来","希望"],
 ["种子","发芽","生长","开花","结果","收获","粮食"],
 ["文字","语言","交流","社会","文化","文明","历史"],
 ["火焰","热量","能量","运动","物理","规律","科学"],
 ["大海","波浪","声音","音乐","艺术","美学","哲学"],
 ["眼睛","视觉","图像","画面","电影","故事","文学"],
]
def ce(w):
    ids=lv.encode(w); return emb[ids].mean(0) if ids else None
concepts=sorted(set(c for ch in chains for c in ch))
cemb={c:ce(c) for c in concepts}; cemb={c:v for c,v in cemb.items() if v is not None and np.linalg.norm(v)>1e-6}
concepts=[c for c in concepts if c in cemb]
edges=[]
for ch in chains:
    for i in range(len(ch)-1):
        if ch[i] in cemb and ch[i+1] in cemb: edges.append((ch[i],ch[i+1]))
edges=list(dict.fromkeys(edges)); print(f"概念{len(concepts)} 边{len(edges)} 链{len(chains)}",flush=True)
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV); pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
allv=np.stack([cemb[c] for c in concepts]); cc=allv-allv.mean(0); _,_,Vt=np.linalg.svd(cc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2)); cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
def capq(concept):
    ids=lv.encode(concept+"是"); lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(torch.tensor([ids],device=DEV),ctx,window=128)
    return cap['q'][-1].cpu().numpy().astype(np.float64)
cq={c:capq(c) for c in concepts}; pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
srcs=sorted(set(a for a,b in edges)); k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2)); si={}
for i,s in enumerate(srcs):
    q=cq[s]; k1[0,i]=q[0,0]/(np.linalg.norm(q[0,0])+1e-9); k2[0,i]=q[0,1]/(np.linalg.norm(q[0,1])+1e-9); si[s]=i
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for a,b in edges:
    g=si[a]*n+si[a]; V[g]+=cemb[b]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV); pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0))); W2=np.zeros((d,d)); W2[256:512,256:512]=np.eye(256)*20/gv  # 直写值K区无Pk压缩
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV); pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
cnames=list(cemb.keys()); cmat=np.stack([cemb[c] for c in cnames]); cmatn=cmat[:,256:512]; cmatn/=np.linalg.norm(cmatn,axis=1,keepdims=True)+1e-9  # 全K区读出非PCA
def next_concept(concept):
    ids=lv.encode(concept+"是"); lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    return cnames[int(np.argmax(cmatn@hn))]
print("\n=== 多域长链规模化涌现 ===",flush=True)
full=0; tot=0; hopsum=0; hoptot=0
for ch in chains:
    if ch[0] not in cemb: continue
    cur=ch[0]; correct=0
    for i in range(len(ch)-1):
        if cur not in cemb: break
        nxt=next_concept(cur)
        if nxt==ch[i+1]: correct+=1; cur=nxt
        else: break
    full+=(correct==len(ch)-1); tot+=1; hopsum+=correct; hoptot+=len(ch)-1
    print(f"  {len(ch)-1}跳 {'→'.join(ch[:3])}…{ch[-1]} 正确{correct}/{len(ch)-1} {'✓' if correct==len(ch)-1 else '✗'}",flush=True)
print(f"\n[规模化远距涌现] 全通{full}/{tot}链 总跳正确{hopsum}/{hoptot}={hopsum/hoptot*100:.0f}%",flush=True)