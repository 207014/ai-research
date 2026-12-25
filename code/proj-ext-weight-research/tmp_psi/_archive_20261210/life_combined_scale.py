# 规模化整团组合:30首都+英文+归纳,G4键捕获残差(subject均值). 知识+归纳+多语言
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import life.model.attn as attn
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=256; H=2
A=slice(0,128); B=slice(128,256); K=slice(256,384); Ps=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
attn.rope=lambda x,pos,base=10000.0: x
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
pairs=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
 ("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),
 ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),
 ("泰国","曼谷"),("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),
 ("瑞典","斯德哥尔摩"),("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),
 ("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯")]
prompts=[f"{a}的首都是" for a,b in pairs]+["The capital of China is","The capital of France is","Hello nice to meet"]
answers=[b for a,b in pairs]+["Beijing","Paris","you"]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
swa3=m.blocks[3].mix
WQ=np.zeros((H*HD,d)); WK=np.zeros((H*HD,d)); WV=np.zeros((H*HD,d)); WO=np.zeros((d,H*HD))
WQ[0:128, Ps]=np.eye(128)
for s in range(127): WK[s+1, 384+s]=1.0
WV[0:128, A]=np.eye(128); WO[B, 0:128]=np.eye(128)
WV[256:256+128, A]=np.eye(128); WO[A, 256:256+128]=np.eye(128)*0.5
swa3.wq.weight.data=torch.tensor(WQ,dtype=torch.float64); swa3.wk.weight.data=torch.tensor(WK,dtype=torch.float64)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[384:512]=10.0; m.blocks[3].n1.weight.data[0:128]=3.0
swa7=m.blocks[7].mix
WQ7=np.zeros((H*HD,d)); WK7=np.zeros((H*HD,d)); WV7=np.zeros((H*HD,d)); WO7=np.zeros((d,H*HD))
WQ7[0:128, A]=np.eye(128); WK7[0:128, B]=np.eye(128); WV7[0:128, A]=np.eye(128); WO7[A,0:128]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
_orig_emb=m.emb.forward
def emb_pos(ids):
    x=_orig_emb(ids); T=ids.shape[1]
    posoh=torch.zeros(ids.shape[0],T,128,dtype=x.dtype)
    for t in range(min(T,128)): posoh[:,t,t]=1.0
    x[...,Ps]=x[...,Ps]+posoh*3.0
    return x
m.emb.forward=emb_pos
_o=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))*50.0
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    return torch.softmax(sc,-1)@vv
torch.nn.functional.scaled_dot_product_attention=cs
P.nonlinear_encoder(m,(0,1,2),wo=0.15,A_log=-2.0)  # 增秩破相似帧干涉
# G4键捕获残差(subject均值后)
seqs=[lv.encode(p) for p in prompts]
R=P.capture_residual(m,4,seqs,lv)
Rk=R  # 全残差512维(非线性编码高秩)
Vk=np.stack([emb[tid(a)][:128] for a in answers])
N=len(prompts)
codes=np.random.randn(N,HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:N].T
g4=m.blocks[4].mix
Wq4=np.zeros((H*HD,d)); Wq4[0:HD, :]=codes.T@np.linalg.pinv(Rk.T)
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(H*HD,d,dtype=torch.float64)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
WO4=np.zeros((d,H*HD)); WO4[K,0:128]=np.eye(128)*3.0
g4.wo.weight.data=torch.tensor(WO4,dtype=torch.float64)
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i in range(N):
    val=np.zeros(HD); val[:128]=Vk[i]
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(val,dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
enK=emb[:lv.size,:128]/np.linalg.norm(emb[:lv.size,:128],axis=1,keepdims=True)+1e-9
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def gen_k(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hk=h[K]
    return int(np.argmax(enK@(hk/(np.linalg.norm(hk)+1e-9))))
ok=0
for i,(p,a) in enumerate(zip(prompts,answers)):
    pred=gen_k(seqs[i]); good=lv.decode([pred])==a or a in lv.decode([pred]); ok+=good
    if i<6 or i>=30: print(f"  [{p}]→{lv.decode([pred])} {'✓' if good else '✗(应'+a+')'}",flush=True)
print(f"[知识规模化] {ok}/{N} (30首都+英文)",flush=True)
gok=0
for seq in [["学习","鱼","猫","学习"],["春天","巴黎","骨头","春天"],["太阳","月亮","星星","太阳"]]:
    ids=[lv.encode(w)[0] for w in seq]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    good=pred==ids[1]; gok+=good
    print(f"  归纳{seq}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"[归纳] {gok}/3",flush=True)