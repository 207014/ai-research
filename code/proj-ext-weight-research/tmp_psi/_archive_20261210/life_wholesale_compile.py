# 快路:提取的35B完整程序(10240专家read→write关联)→写律整体灌life(非逐条编语料)
# surface匹配life emb + 非线性编码 + 3层路由(已证mega机制). 跳过训练=编译
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
# surface→life emb映射
surf2emb={t:emb[i] for i,t in enumerate(lv.tokens)}
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
def tok_emb(t):
    t=t.strip()
    if t in surf2emb: return surf2emb[t]
    return None
# 提取专家关联:read概念→write概念 (去重,过滤PAD/噪声)
K=[]; V=[]; meta=[]; READIDS=[]
for layer,experts in prog.items():
    for eid,e in experts.items():
        rd=[tok_emb(t) for t in e.get('read',[]) if tok_emb(t) is not None and not t.startswith('[PAD')]
        wr=[tok_emb(t) for t in e.get('write',[]) if tok_emb(t) is not None and not t.startswith('[PAD')]
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if len(rd)>=1 and len(wr)>=1 and rids:
            k=np.mean(rd,axis=0); v=np.mean(wr,axis=0)
            kn=np.linalg.norm(k); vn=np.linalg.norm(v)
            if kn>1e-6 and vn>1e-6:
                K.append(k/kn); V.append(v/vn); meta.append((layer,eid,e.get('sv',1.0))); READIDS.append(rids[:8])
K=np.stack(K); V=np.stack(V); N=len(K)
print(f"提取专家关联 {N}条 (from 10240专家, 去噪去PAD)",flush=True)
# 去重:相同key方向合并(cos>0.99)
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
keep=[]; seen=[]
for i in range(N):
    if seen and np.max(Kn[seen]@Kn[i])>0.99: continue
    seen.append(i); keep.append(i)
K=K[keep]; V=V[keep]; READIDS=[READIDS[i] for i in keep]; N=len(K)
print(f"去重后 {N}条独立关联",flush=True)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,chunk=8,window_max=128,
           card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,min_gap=3,fan=4,
           hl_base=2.0,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
def setup_g(g,wo_scale):
    g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
    g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
    g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_()
    g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*wo_scale
    g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
    g.onorm.weight.data=torch.ones(dv,dtype=torch.float64)
for li in [4,5,6]: setup_g(m.blocks[li].mix,0.0)
for li in [0,1,2]:
    g=m.blocks[li].mix; setup_g(g,0.15)
    g.wb.bias=torch.nn.Parameter(torch.full((H,),0.0,dtype=torch.float64))
    g.A_log.data=torch.full((H,),-2.0,dtype=torch.float64)
swa=m.blocks[3].mix
swa.wq.weight.data.zero_(); swa.wk.weight.data.zero_()
swa.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
swa.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*0.5
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 用提取程序read token驱动捕获残差作键(快路:提取程序驱动,非手编语料)
g4=m.blocks[4].mix; _o4=g4.forward; cap={}
def cap4(x,st=None,impl="auto"): cap['x']=x.detach().clone(); return _o4(x,st,impl)
g4.forward=cap4
R=[]
with torch.no_grad():
    for rids in READIDS:
        lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([rids]),ctx,window=128); R.append(cap['x'][0,-1].numpy())
R=np.stack(R); g4.forward=_o4
print(f"捕获read残差键 {R.shape} rank{np.linalg.matrix_rank(R)}",flush=True)
# 3层PCA均衡路由
Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
Rc=Rn-Rn.mean(0); _,_,Vt=np.linalg.svd(Rc,full_matrices=False)
scores=Rn@Vt[0]; order=np.argsort(scores); lab=np.zeros(N,dtype=int)
for i,idx in enumerate(order): lab[idx]=i*3//N
print(f"3层路由分布{[int((lab==g).sum()) for g in range(3)]}",flush=True)
S_dict={}
for gi,li in enumerate([4,5,6]):
    idx=np.where(lab==gi)[0]; ng=len(idx)
    g=m.blocks[li].mix
    codes=np.random.randn(ng,H,dk)
    for h in range(H):
        if ng<=dk:
            Q,_=np.linalg.qr(codes[:,h,:].T); codes[:,h,:]=Q[:,:ng].T
        else:
            codes[:,h,:]/=np.linalg.norm(codes[:,h,:],axis=1,keepdims=True)
    Rg=R[idx]
    Wq=np.zeros((H*dk,d))
    for h in range(H): Wq[h*dk:(h+1)*dk]=codes[:,h,:].T@np.linalg.pinv(Rg.T)
    g.wq.weight.data=torch.tensor(Wq,dtype=torch.float64); g.wk.weight.data=torch.tensor(Wq,dtype=torch.float64)
    g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
    S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
    for j,i in enumerate(idx):
        val=V[i][:H*dv].reshape(H,dv)
        for h in range(H): S[0,h]+=torch.outer(torch.tensor(codes[j,h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
    S_dict[li]=S.clone()
    _o=g.forward
    def mkp(g,S,_o):
        def pf(x,st=None,impl="auto"):
            return _o(x,{"S":S.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g.C,dtype=x.dtype)},impl)
        g.forward=pf
    mkp(g,S,_o)
print(f"整体编译完成 {N}专家关联→life 3层",flush=True)
# 验证:输入专家read概念→life应生成write概念
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
def recall(rids):
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    for li,S in S_dict.items(): ctx.gdn[li]={"S":S.clone(),"conv":torch.zeros(1,cfg.conv_k-1,m.blocks[li].mix.C,dtype=torch.float64)}
    with torch.no_grad(): o=m(torch.tensor([rids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
ok=0; test_idx=np.random.choice(N,min(20,N),replace=False)
for i in test_idx:
    top=recall(READIDS[i]); cos=float(en[top]@V[i])
    good=cos>0.5; ok+=good
    if good: print(f"  专家{meta[keep[i]][0]}/{meta[keep[i]][1]} read→{lv.decode([top])} cos写{cos:.2f}✓",flush=True)
print(f"专家功能复现 {ok}/{len(test_idx)} (cos>0.5)",flush=True)
torch.save({"state_dict":m.state_dict(),"S_dict":S_dict,"cfg":cfg,"K":K,"V":V},r"C:/权重研究/transfer_35b_9b/life_wholesale_program.pt")
print("保存整体编译权重 life_wholesale_program.pt",flush=True)