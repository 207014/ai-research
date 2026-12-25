# 多语言+泛化验证(通用标志):中英 corpus,未见prompt写律线性推广
# life真实前向零训练. 语义emb来自35B多语言output.weight
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_out.npy").astype(np.float64)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=8,dk=64,dv=64,ffn=512,chunk=8,window_max=128,
           card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,min_gap=3,fan=4,
           hl_base=2.0,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
corpus=[
 "因为下雨所以带伞。","如果努力就能成功。","你好呀很高兴见到你。",
 "先打开文件然后读取内容。","猫喜欢吃鱼。",
 "The capital of China is Beijing.","Hello nice to meet you.",
 "First open the file then read it.","If you work hard you will succeed.",
]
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
for li in [0,1,2,4,5,6]: setup_g(m.blocks[li].mix,0.0)
swa=m.blocks[3].mix
swa.wq.weight.data.zero_(); swa.wk.weight.data.zero_()
swa.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
swa.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*0.5
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
g4=m.blocks[4].mix; _o4=g4.forward; cap={}
def cap4(x,st=None,impl="auto"): cap['x']=x.detach().clone(); return _o4(x,st,impl)
g4.forward=cap4
R=[]; NXT=[]
with torch.no_grad():
    for sent in corpus:
        ids=lv.encode(sent)
        lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([ids]),ctx,window=128); x=cap['x'][0]
        for t in range(len(ids)-1): R.append(x[t].numpy()); NXT.append(ids[t+1])
R=np.stack(R); N=len(R); g4.forward=_o4
codes=np.random.randn(N,H,dk)
if N<=dk:
    for h in range(H):
        Q,_=np.linalg.qr(codes[:,h,:].T); codes[:,h,:]=Q[:,:N].T
else:
    codes/=np.linalg.norm(codes,axis=2,keepdims=True)
Wq=np.zeros((H*dk,d))
for h in range(H): Wq[h*dk:(h+1)*dk]=codes[:,h,:].T@np.linalg.pinv(R.T)
g4.wq.weight.data=torch.tensor(Wq,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq,dtype=torch.float64)
g4.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for i in range(N):
    val=emb[NXT[i]][:H*dv].reshape(H,dv)
    for h in range(H): S[0,h]+=torch.outer(torch.tensor(codes[i,h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
def patch4(x,st=None,impl="auto"):
    return _o4(x,{"S":S.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g4.C,dtype=x.dtype)},impl)
g4.forward=patch4
print(f"多语言统一组合 {len(corpus)}句 {N}位置",flush=True)
def gen(prompt,n=12):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    seq=torch.tensor([ids]); out=[]
    with torch.no_grad():
        o=m(seq,ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
        for _ in range(n-1):
            if t in lv.end_ids: break
            o=m(torch.tensor([[t]]),ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
    return lv.decode(out)
print("=== 英文生成 ===",flush=True)
for p in ["The capital of China is","Hello nice","Thank you for","First open the file","If you work hard"]:
    print(f"  [{p}]→{gen(p)}",flush=True)
print("=== 泛化(未见prompt) ===",flush=True)
for p in ["因为下雪","如果认真","先检查","The capital of Japan","Hello"]:
    print(f"  [{p}]→{gen(p)}",flush=True)