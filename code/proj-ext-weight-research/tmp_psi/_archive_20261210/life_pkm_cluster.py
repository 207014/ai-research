# PKM product-key海量超64:100事实i1=i//4,i2=i%4,k1/k2组均值,末token q+RMS修复
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=emb.copy(); E[:,128:256]=0.0  # B区零(归纳隔离预留)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,),pkm_sub=128,pkm_heads=1,pkm_k=1,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
pairs=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),("泰国","曼谷"),("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),("瑞典","斯德哥尔摩"),("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯"),("智利","圣地亚哥"),("秘鲁","利马"),("哥伦比亚","波哥大"),("委内瑞拉","加拉加斯"),("墨西哥","墨西哥城"),("古巴","哈瓦那"),("巴基斯坦","伊斯兰堡"),("孟加拉","达卡"),("斯里兰卡","科伦坡"),("尼泊尔","加德满都"),("缅甸","内比都"),("柬埔寨","金边"),("老挝","万象"),("马来西亚","吉隆坡"),("新加坡","新加坡"),("印度尼西亚","雅加达"),("菲律宾","马尼拉"),("蒙古","乌兰巴托"),("朝鲜","平壤"),("哈萨克斯坦","阿斯塔纳"),("乌克兰","基辅"),("白俄罗斯","明斯克"),("罗马尼亚","布加勒斯特"),("保加利亚","索非亚"),("塞尔维亚","贝尔格莱德"),("克罗地亚","萨格勒布"),("斯洛伐克","布拉迪斯拉发"),("立陶宛","维尔纽斯"),("拉脱维亚","里加"),("爱沙尼亚","塔林"),("冰岛","雷克雅未克"),("爱尔兰","都柏林"),("新西兰","惠灵顿"),("南非","比勒陀利亚"),("尼日利亚","阿布贾"),("肯尼亚","内罗毕"),("摩洛哥","拉巴特"),("阿尔及利亚","阿尔及尔"),("突尼斯","突尼斯市"),("利比亚","的黎波里"),("苏丹","喀土穆"),("埃塞俄比亚","亚的斯亚贝巴"),("坦桑尼亚","达累斯萨拉姆"),("乌干达","坎帕拉"),("加纳","阿克拉"),("喀麦隆","雅温得"),("约旦","安曼"),("黎巴嫩","贝鲁特"),("叙利亚","大马士革"),("也门","萨那"),("阿曼","马斯喀特"),("卡塔尔","多哈"),("科威特","科威特城"),("巴林","麦纳麦"),("阿联酋","阿布扎比"),("乌兹别克斯坦","塔什干"),("土库曼斯坦","阿什哈巴德"),("吉尔吉斯斯坦","比什凯克"),("塔吉克斯坦","杜尚别"),("阿富汗","喀布尔"),("尼泊尔2","加德满都2"),("不丹","廷布"),("马尔代夫","马累"),("文莱","斯里巴加湾"),("东帝汶","帝力"),("巴布亚新几内亚","莫尔兹比港"),("斐济","苏瓦"),("萨摩亚","阿皮亚"),("汤加","努库阿洛法")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
pairs=[(a,b) for a,b in pairs if tid(a) is not None and tid(b) is not None]
for li in [0,1,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
pkm=m.blocks[2].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=torch.float64)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=torch.float64)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
seqs=[lv.encode(f"{a}的首都是") for a,b in pairs]
QQ=[]
with torch.no_grad():
    for sq in seqs:
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq]),ctx,window=128); QQ.append(cap['q'][-1].numpy())
QQ=np.stack(QQ); N=len(QQ); pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
# 几何k-means乘积键:q_half1→i1簇,q_half2→i2簇
def kmeans(X,k,it=60):
    c=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@c.T).argmax(1)
        for cc in range(k):
            mm=lab==cc
            if mm.sum(): c[cc]=X[mm].mean(0)
        c/=np.linalg.norm(c,axis=1,keepdims=True)+1e-9
    return c,(X@c.T).argmax(1)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=torch.float64); pkm.k2.data=torch.tensor(k2,dtype=torch.float64)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i,(a,b) in enumerate(pairs):
    g=int(l1[i])*n+int(l2[i]); V[g]+=emb[tid(b)]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=torch.float64)
pkm.w1=torch.nn.Linear(d,d,bias=True).double()
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=torch.float64)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=torch.float64)/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=torch.float64)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen_k(sq):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([sq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
ok=0
for i,(a,b) in enumerate(pairs):
    pred=gen_k(seqs[i]); good=lv.decode([pred])==b or b.startswith(lv.decode([pred])); ok+=good
print(f"[PKM product-key海量] {ok}/{N}事实",flush=True)