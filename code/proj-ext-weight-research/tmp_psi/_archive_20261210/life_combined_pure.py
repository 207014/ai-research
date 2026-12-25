# 纯权重整团组合(标准RoPE无patch):2头A3(head0 prev-token bias+head1 subject均值)+G4知识+A7归纳
# scale吸收进权重. 子空间A[0:128]B[128:256]K[256:384]. heads2 dk256
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=256; H=2
A=slice(0,128); B=slice(128,256); K=slice(256,384)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3: head0 prev-token(bias常数+R(+1)), head1 subject均值(wq=0)
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,H*HD,bias=True).double()
swa3.wk=torch.nn.Linear(d,H*HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
bq=np.zeros(H*HD); bk=np.zeros(H*HD)
bq[0:HD]=c*3.0; bk[0:HD]=Rc*3.0  # head0 prev-token; head1 bias=0(wq weight=0→均匀)
swa3.wq.bias.data=torch.tensor(bq,dtype=torch.float64)
swa3.wk.bias.data=torch.tensor(bk,dtype=torch.float64)
WV=np.zeros((H*HD,d)); WO=np.zeros((d,H*HD))
WV[0:128, A]=np.eye(128); WO[B,0:128]=np.eye(128)  # head0 prev→B
WV[256:256+128, A]=np.eye(128); WO[A,256:256+128]=np.eye(128)*0.5  # head1均值→A
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64)
swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:128]=3.0
# A7 induction head0: q读A k读B wv读A wo→A
swa7=m.blocks[7].mix
WQ7=np.zeros((H*HD,d)); WK7=np.zeros((H*HD,d)); WV7=np.zeros((H*HD,d)); WO7=np.zeros((d,H*HD))
WQ7[0:128,A]=np.eye(128); WK7[0:128,B]=np.eye(128); WV7[0:128,A]=np.eye(128); WO7[A,0:128]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
# G4知识:键捕获残差A(subject均值),值K
seqs=[lv.encode(f"{ka}的首都是") for ka,vb in facts]
R=P.capture_residual(m,4,seqs,lv)
Rk=R[:,A]; Vk=np.stack([emb[tid(vb)][:128] for ka,vb in facts])
codes=np.random.randn(len(facts),HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:len(facts)].T
g4=m.blocks[4].mix
Wq4=np.zeros((H*HD,d)); Wq4[0:HD,A]=codes.T@np.linalg.pinv(Rk.T)
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(H*HD,d,dtype=torch.float64)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
WO4=np.zeros((d,H*HD)); WO4[K,0:128]=np.eye(128)*3.0
g4.wo.weight.data=torch.tensor(WO4,dtype=torch.float64)
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    val=np.zeros(HD); val[:128]=Vk[i]
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(val,dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
# scale吸收进wq/wk(无sdpa patch)
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size,:128]/np.linalg.norm(emb[:lv.size,:128],axis=1,keepdims=True)+1e-9
def gen_k(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hk=h[K]
    return int(np.argmax(enK@(hk/(np.linalg.norm(hk)+1e-9))))
print("=== 知识QA(纯权重) ===",flush=True)
ok=0
for ka,vb in facts:
    pred=gen_k(lv.encode(f"{ka}的首都是")); good=lv.decode([pred])==vb; ok+=good
    print(f"  {ka}的首都是→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"知识{ok}/5",flush=True)
print("=== 归纳(纯权重) ===",flush=True)
gok=0
for seq in [["学习","鱼","猫","学习"],["春天","巴黎","骨头","春天"],["太阳","月亮","星星","太阳"]]:
    ids=[lv.encode(w)[0] for w in seq]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    good=pred==ids[1]; gok+=good
    print(f"  {seq}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"归纳{gok}/3",flush=True)