# 整团整合:海量知识PKM(v2)+归纳推理律 同模型共存. 知识K[256:512]区+归纳A/B[0:256]正交+A7 n1 K-zero隔离
# 权重层解(非硬门控):K投影保OV 53%能量,归纳A/B不被知识腐蚀. 测知识cos(h[K],OV[K])+归纳+传递
import sys, json, numpy as np, torch, random
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0); random.seed(2)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_pkm_full10240.pt",weights_only=False)
cfg=ck["cfg"]; sd=ck["state_dict"]
m=LifeModel(cfg,lv.end_ids).eval().double()
pkm=m.blocks[2].ffn; pkm.w1=torch.nn.Linear(d,d,bias=True).double()
m.load_state_dict(sd)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=m.emb.weight.data.numpy()
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
gain=20.0
W2=np.zeros((d,d)); W2[256:512,256:512]=np.eye(256)*gain/gv  # 知识只写K区,A/B=0不腐蚀归纳
pkm.w2.weight.data=torch.tensor(W2,dtype=torch.float64)
# A3 prev-token + A7 induction (纯权重配方)
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double(); swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64); swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
md=E[:,A].mean(0); md=md/(np.linalg.norm(md)+1e-9)
WV[A,A]=np.eye(128)-np.outer(md,md); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
READ=[]; VAL=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if rids: READ.append(rids[:8]); VAL.append(OV[int(L),int(eid)])
VAL=np.stack(VAL); N=len(READ)
VALK=VAL[:,K]; VALKn=VALK/(np.linalg.norm(VALK,axis=1,keepdims=True)+1e-9)
# 知识cos(h[K],OV[K]) 抽样300
idxs=random.sample(range(N),300); kok=0; kcs=0
for i in idxs:
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([READ[i]]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hk=h[K]; hkn=hk/(np.linalg.norm(hk)+1e-9)
    cc=float(hkn@VALKn[i]); kcs+=cc; kok+=(cc>0.5)
print(f"[整团知识K区] {kok}/300={kok/300*100:.1f}% cos{kcs/300:.3f}",flush=True)
# 归纳20
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","沙漠"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w))==1]
gok=0
for t in range(30):
    a,b=random.sample(wids,2); fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([seq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]; pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    gok+=(pred==b)
print(f"[整团归纳] {gok}/30={gok/30*100:.0f}%",flush=True)
# 传递2步20
tok=0
for t in range(20):
    ch=random.sample(wids,3); ctx_seq=[ch[0],ch[1],ch[1],ch[2]]
    q=ch[0]; gen=[]
    for step in range(2):
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([ctx_seq+[q]]),ctx,window=128)
        h=o["h"][0,-1].numpy(); ha=h[A]; p=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9)))); gen.append(p); q=p
    tok+=(gen[-1]==ch[-1])
print(f"[整团传递2步] {tok}/20={tok/20*100:.0f}%",flush=True)
torch.save({"state_dict":m.state_dict(),"cfg":cfg},r"C:/权重研究/transfer_35b_9b/life_whole_massive_base.pt")
print("[交付] life_whole_massive_base.pt (海量知识+归纳+传递整团)",flush=True)