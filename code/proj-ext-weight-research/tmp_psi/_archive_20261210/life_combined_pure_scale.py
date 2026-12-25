# 纯权重组合v2:单头512(A3 prev-token+A7归纳已证100%)+G0/G1非线性编码subject上下文+G4知识
# 标准RoPE无patch scale吸收. 知识subject走GDN上下文(非SWA均值)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512
A=slice(0,128); B=slice(128,256); K=slice(256,384)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
 ("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),
 ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),
 ("泰国","曼谷"),("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),
 ("瑞典","斯德哥尔摩"),("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),
 ("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
# G0/G1非线性编码(subject上下文),G2/5/6零
P.nonlinear_encoder(m,(0,1),wo=0.15,A_log=-2.0)
for li in [2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token单头(bias常数+R(+1))
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double(); swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64)
swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:128]=3.0
# A7 induction
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
# G4知识:键捕获残差(全512,G0/G1上下文),值K
seqs=[lv.encode(f"{ka}的首都是") for ka,vb in facts]
R=P.capture_residual(m,4,seqs,lv)
Vk=np.stack([emb[tid(vb)][:128] for ka,vb in facts])
codes=np.random.randn(len(facts),HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:len(facts)].T
g4=m.blocks[4].mix
Wq4=codes.T@np.linalg.pinv(R.T)
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(HD,d,dtype=torch.float64)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
WO4=np.zeros((d,HD)); WO4[K,0:128]=np.eye(128)*3.0
g4.wo.weight.data=torch.tensor(WO4,dtype=torch.float64)
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    val=np.zeros(HD); val[:128]=Vk[i]
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(val,dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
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
print("=== 知识QA规模化 ===",flush=True)
ok=0
for i,(ka,vb) in enumerate(facts):
    pred=gen_k(lv.encode(f"{ka}的首都是")); good=lv.decode([pred])==vb or vb.startswith(lv.decode([pred])); ok+=good
    if i<5: print(f"  {ka}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"知识{ok}/{len(facts)}",flush=True)
print("=== 归纳 ===",flush=True)
import random
words=["学习","实践","鱼","骨头","太阳","月亮","春天","冬天","猫","狗","巴黎","东京"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w)]
gok=0
for trial in range(20):
    a,b=random.sample(wids,2)
    fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([seq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    gok+=(pred==b)
print(f"归纳{gok}/20",flush=True)
torch.save({"state_dict":m.state_dict(),"cfg":cfg,"S4":S4},r"C:/权重研究/transfer_35b_9b/life_combined_pure_scale.pt")
print("交付 life_combined_pure_scale.pt",flush=True)