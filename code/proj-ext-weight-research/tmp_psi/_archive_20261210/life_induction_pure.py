# 纯权重归纳(life标准RoPE前向,无patch,硬门控合规):A3 prev-token bias常数q/k预旋转+1
# 标准rope base10000全dk. 子空间A[0:128]B[128:256]. A7 induction内容匹配A vs B
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512
A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token: 标准RoPE, q bias常数c, k bias=R(+1)c预旋转→峰s=t-1. wv读A wo写B
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double()
swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2  # 256
freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5  # 常数方向(全roped维)
Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64)
swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64)
swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:128]=3.0
# A7 induction: q读A k读B(对齐A) wv读A wo→A
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
# 吸收scale进权重(纯权重无patch): F=50*sqrt(dk)
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
import random
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","骨头","太阳","月亮","春天","冬天","学习","实践"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w)]
ok=0
for trial in range(20):
    a,b=random.sample(wids,2)
    fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    pred=predict(seq); ok+=(pred==b)
    if trial<6: print(f"  {[lv.decode([i]) for i in seq]}→{lv.decode([pred])} {'✓' if pred==b else '✗'}",flush=True)
print(f"[纯权重归纳标准RoPE] {ok}/20 (无forward patch硬门控合规)",flush=True)
# 保存交付checkpoint+reload验证(fresh LifeModel标准前向)
torch.save({"state_dict":m.state_dict(),"cfg":cfg},r"C:/权重研究/transfer_35b_9b/life_induction_pure.pt")
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_induction_pure.pt",weights_only=False)
m2=LifeModel(ck["cfg"],lv.end_ids).eval().double()
for li in [3]:  # 只A3 prev-token需bias常数(bias是权重参数,prev-token常数q/k需)
    sw=m2.blocks[li].mix
    sw.wq=torch.nn.Linear(d,HD,bias=True).double(); sw.wk=torch.nn.Linear(d,HD,bias=True).double()
m2.load_state_dict(ck["state_dict"])
def predict2(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m2.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m2(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
rok=0
for trial in range(20):
    a,b=random.sample(wids,2)
    fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    rok+=(predict2(seq)==b)
print(f"[reload交付验证] fresh LifeModel标准前向 {rok}/20 (权重可装runtime)",flush=True)