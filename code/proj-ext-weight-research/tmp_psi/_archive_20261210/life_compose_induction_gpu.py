# 律组合正路:归纳链组合(已证2步100%). 指代+知识当链环 他→小明→老师, 归纳传递组合涌现
# context=[pronoun,subject,subject,property,pronoun]→2步归纳pronoun→subject→property
import sys, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(7)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
F=50.0*np.sqrt(HD)
swa3.wq.bias.data=torch.tensor(c*3.0*F,dtype=DT,device=DEV); swa3.wk.bias.data=torch.tensor(Rc*3.0*F,dtype=DT,device=DEV)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=3.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=5.0
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
facts=[(a,b) for a,b in [("猫","鱼"),("狗","骨头"),("太阳","月亮"),("春天","冬天"),("学习","实践"),("森林","河流"),("山脉","海洋"),("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("老师","职业"),("医生","职业"),("苹果","水果"),("香蕉","水果"),("汽车","交通"),("飞机","交通"),("钢琴","乐器"),(" violin","乐器")] if lv.encode(a) and len(lv.encode(a))==1 and lv.encode(b) and len(lv.encode(b))==1]
pronouns=["他","她","它"]  # 单token查询
_words=[w for w in ["猫","鱼","水","太阳","月亮","夜晚","中国","北京","城市","法国","巴黎","春天","冬天","雪","学习","实践","知识","森林","河流","海洋","钢琴","乐器","音乐","苹果","水果","食物","汽车","交通","工具","狗","骨头","老师","医生","工人","护士","职业","桌子","椅子","家具","红色","颜色","蓝色","天空","大海","高山","树木","花草","夏天","秋天"] if lv.encode(w) and len(lv.encode(w))==1]
_words=list(dict.fromkeys(_words)); import random as _rnd; _rnd.seed(42)
ok=0; tot=0
for _t in range(100):
    a,b,cc=_rnd.sample(_words,3)
    s=lv.encode(a)[0]; prop=lv.encode(cc)[0]; pr=lv.encode(b)[0]
    seq=[lv.encode(a)[0],lv.encode(b)[0],lv.encode(b)[0],lv.encode(cc)[0]]
    q=lv.encode(a)[0]; gen=[]
    for step in range(2):
        pred=predict(seq+[q]); gen.append(pred); q=pred
    good=(gen[-1]==prop); ok+=good; tot+=1
    if tot<=8: print(f"  {a}→{b}→{cc}: 生成{[lv.decode([g]) for g in gen]} {'✓' if good else '✗'}",flush=True)
print(f"[归纳链组合涌现] {ok}/{tot}={ok/tot*100:.0f}%",flush=True)