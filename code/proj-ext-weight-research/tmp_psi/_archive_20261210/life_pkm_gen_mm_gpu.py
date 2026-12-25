# 纯权重PKM生成式批量全量:~80对(prompt→expected)多类型自动评估. GPU无patch标准前向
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
d=512; HD=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=emb.copy()
import numpy as _np
_mk=_np.random.RandomState(0).randn(5,128); _Q,_=_np.linalg.qr(_mk.T); E[2:7,:128]=_Q[:,:5].T*2.0  # marker正交emb路由可分
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,),pkm_sub=512,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
pkm=m.blocks[2].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=DT).to(DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
caps=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("美国","华盛顿"),
 ("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),("加拿大","渥太华"),
 ("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),("泰国","曼谷"),
 ("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),("瑞典","斯德哥尔摩"),
 ("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),("土耳其","安卡拉"),
 ("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯")]
pairs=[(f"{a}的首都是",b) for a,b in caps]
pairs+=[("你好呀","很高兴见到你"),("早上好","今天天气不错"),("谢谢你的","帮助"),("再见","下次再聊"),
 ("请问你叫","什么名字"),("不客气","应该的"),("很高兴","认识你"),("今天天气","不错"),
 ("先打开文件","然后读取内容"),("第一步分析","需求第二步设计方案"),("先检查错误","再修复问题"),
 ("先学习","再实践最后总结"),("因为下雨","所以带伞"),("如果努力","就能成功"),
 ("先分析需求","再设计方案"),("打开文件","读取内容"),("检查错误","修复问题"),
 ("猫喜欢吃","鱼"),("狗喜欢吃","骨头"),("一年有","四季"),("太阳从","东边升起"),
 ("春天之后是","夏天"),("冬天之后是","春天"),("学习之后是","实践")]
mm=[(2,"显卡"),(3,"身体"),(4,"结果"),(5,"时间"),(6,"空间"),(2,"视觉"),(3,"触觉"),(4,"因果")]
corpus=[p+e+"。" for p,e in pairs]
mm_seqs=[(mid,lv.encode(e+"。")) for mid,e in mm]
QQ=[]; VAL=[]
corpus_ids=[lv.encode(sent) for sent in corpus]+[[mid]+ce for mid,ce in mm_seqs]
with torch.no_grad():
    for ids in corpus_ids:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([ids],device=DEV),ctx,window=128)
        q=cap['q'].cpu().numpy().astype(np.float64)
        for t in range(len(ids)-1):
            QQ.append(q[t]); VAL.append(emb[ids[t+1]])
QQ=np.stack(QQ); VAL=np.stack(VAL); N=len(QQ); pkm.forward=_pf
print(f"[生成式批量] {len(pairs)}对 {N}转移 GPU sub128",flush=True)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for cidx in range(k):
            mm=lab==cidx
            if mm.sum(): cc[cidx]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
occ=int((cnt>0).sum()); cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=DT).to(DEV)*20/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
print(f"[编译] {N}→{n*n}格 实占{occ}",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def generate(prompt,n=16):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h/(np.linalg.norm(h)+1e-9)
            t=int(np.argmax(en@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
ok=0; capok=0; otherok=0; nother=0
for i,(p,e) in enumerate(pairs):
    g=generate(p); good=(g==e or e.startswith(g) or g.startswith(e))
    ok+=good
    if i<len(caps): capok+=good
    else: nother+=1; otherok+=good
    if not good and i<40: print(f"  ✗[{p}]→{g} (期{e})",flush=True)
mmok=0
for mid,e in mm:
    seq=[mid]; out=[]
    with torch.no_grad():
        for _ in range(8):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h/(np.linalg.norm(h)+1e-9)
            t=int(np.argmax(en@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    g=lv.decode(out); good=(g==e or e.startswith(g) or g.startswith(e)); mmok+=good
    print(f"  MM[{mid}]→{g}(期{e}){'✓' if good else '✗'}",flush=True)
print(f"[多模态生成式] {mmok}/{len(mm)}",flush=True)
print(f"[生成式批量全量] {ok}/{len(pairs)}={ok/len(pairs)*100:.1f}% | 首都{capok}/{len(caps)} | 对话干活推理常识{otherok}/{nother}",flush=True)
torch.save({"state_dict":{k:v.cpu() for k,v in m.state_dict().items()},"cfg":cfg},r"C:/权重研究/transfer_35b_9b/life_pkm_gen_mm2.pt")
print("[交付] life_pkm_gen_mm2.pt",flush=True)