# 有意义语义权重涌现2跳+3跳:跨域语义图全关联存PKM权重,query X不给链,当场多跳组合出没背过的答案. 推理深度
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
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
pairs=[
 ("猫","鱼"),("牛","草"),("羊","草"),("马","草"),("鸟","虫"),("兔","草"),("鱼","水"),("虫","草"),
 ("鸟","天"),("马","地"),("牛","田"),("羊","山"),("猫","兽"),("鸟","禽"),("鱼","鳞"),
 ("日","光"),("月","夜"),("春","花"),("夏","热"),("秋","凉"),("冬","雪"),("风","雨"),("云","雨"),
 ("雷","电"),("雨","水"),("雪","冷"),("火","热"),("冰","冷"),("海","水"),("河","水"),("湖","水"),("山","石"),
 ("花","香"),("草","绿"),("树","木"),("木","材"),("竹","叶"),("花","植"),
 ("学","思"),("思","想"),("读","写"),("听","说"),("问","答"),("学","问"),("思","虑"),("读","书"),
 ("医","药"),("师","书"),("农","田"),("工","器"),("兵","武"),("渔","网"),("药","治"),
 ("木","桌"),("土","陶"),("金","器"),("石","碑"),("皮","革"),("桌","器"),
 ("雨","湿"),("光","明"),("夜","暗"),("水","海"),("水","湿"),("草","原"),("田","农"),("书","读"),
 ("手","拿"),("脚","走"),("眼","看"),("耳","听"),("口","说"),("心","想"),("头","思"),
 ("喜","乐"),("怒","火"),("哀","泪"),("乐","笑"),("悲","哭"),("爱","心"),
 ("红","火"),("蓝","天"),("绿","草"),("白","雪"),("黑","夜"),("黄","土"),
 ("东","日"),("西","月"),("南","热"),("北","冷"),("上","天"),("下","地"),
 ("年","月"),("月","日"),("日","时"),("春","秋"),("朝","暮"),
 ("父","子"),("母","女"),("兄","弟"),("姐","妹"),("夫","妻"),
 ("米","饭"),("麦","面"),("茶","水"),("酒","醉"),("糖","甜"),("盐","咸"),
 ("房","屋"),("门","户"),("窗","光"),("床","睡"),
 ("天","空"),("地","土"),("星","光"),("刀","切"),("笔","写"),("车","行"),("船","渡"),("灯","光"),
 ("甜","糖"),("咸","盐"),("酸","醋"),("辣","椒"),("苦","药"),
 ("字","文"),("词","句"),("句","章"),("数","算"),("算","术"),("文","字"),
 ("拿","手"),("走","脚"),("看","眼"),("笑","乐"),("哭","悲"),("切","刀"),("行","车"),
]
def tok(w):
    ids=lv.encode(w)
    if len(ids)==1 and np.linalg.norm(E[ids[0],A])>1e-6: return ids[0]
    return None
assoc={}
for a,b in pairs:
    ta,tb=tok(a),tok(b)
    if ta is not None and tb is not None and ta!=tb: assoc[ta]=tb
# 2跳/3跳新链(终点没直接背过)
chains2=[(x,y,assoc[y]) for x,y in assoc.items() if y in assoc and assoc[y]!=x and assoc.get(x)!=assoc[y]]
chains3=[]
for x,y in assoc.items():
    if y in assoc:
        z=assoc[y]
        if z in assoc:
            w=assoc[z]
            if w!=x and assoc.get(x)!=w and y!=z: chains3.append((x,y,z,w))
random.shuffle(chains2); random.shuffle(chains3)
print(f"[语义图] {len(assoc)}关联 2跳新链{len(chains2)} 3跳新链{len(chains3)}",flush=True)
print("3跳样本:",[(lv.decode([x]),lv.decode([y]),lv.decode([z]),lv.decode([w])) for x,y,z,w in chains3[:8]],flush=True)
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,:64]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
alltoks=sorted(set(list(assoc.keys())+list(assoc.values())))
tokemb=np.stack([emb[t] for t in alltoks]); cc=tokemb-tokemb.mean(0)
_,_,Vt=np.linalg.svd(cc,full_matrices=False); Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf; tokq={}
with torch.no_grad():
    for t in alltoks:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([[t]],device=DEV),ctx,window=128); tokq[t]=cap['q'][-1].cpu().numpy().astype(np.float64)
pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
srcs=sorted(assoc.keys())
k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2)); srcidx={}
for i,s in enumerate(srcs):
    q=tokq[s]; q1=q[0,0]; q2=q[0,1]
    k1[0,i]=q1/(np.linalg.norm(q1)+1e-9); k2[0,i]=q2/(np.linalg.norm(q2)+1e-9); srcidx[s]=i
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for s,t in assoc.items():
    g=srcidx[s]*n+srcidx[s]; V[g]+=emb[t]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv; pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
def gen_weight(start,n=4):
    seq=[start]; out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
            t=int(np.argmax(enK@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return out
ok2=0; f2=[]
for x,y,z in chains2:
    gen=gen_weight(x,2); good=(len(gen)>=2 and gen[-1]==z); ok2+=good
    if not good and len(f2)<8: f2.append((lv.decode([x]),lv.decode([z]),[lv.decode([g]) for g in gen]))
print(f"[2跳语义涌现] {ok2}/{len(chains2)}={ok2/max(1,len(chains2))*100:.1f}%",flush=True)
ok3=0; f3=[]
for x,y,z,w in chains3:
    gen=gen_weight(x,3); good=(len(gen)>=3 and gen[-1]==w); ok3+=good
    if not good and len(f3)<10: f3.append((lv.decode([x]),lv.decode([y]),lv.decode([z]),lv.decode([w]),[lv.decode([g]) for g in gen]))
print(f"[3跳语义涌现] {ok3}/{len(chains3)}={ok3/max(1,len(chains3))*100:.1f}% (推理深度)",flush=True)
print("3跳失败:",f3,flush=True)