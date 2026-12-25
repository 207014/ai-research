# 海量scale>512:2层召回(G4,G5)各≤512+非线性编码增秩+迭代捕获
# ~100国家首都N~600. life真实前向零训练海量知识
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,chunk=8,window_max=128,
           card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,min_gap=3,fan=4,
           hl_base=2.0,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
pairs=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
 ("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),
 ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),
 ("泰国","曼谷"),("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),
 ("瑞典","斯德哥尔摩"),("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),
 ("捷克","布拉格"),("匈牙利","布达佩斯"),("奥地利","维也纳"),("瑞士","伯尔尼"),("比利时","布鲁塞尔"),
 ("爱尔兰","都柏林"),("新西兰","惠灵顿"),("南非","比勒陀利亚"),("尼日利亚","阿布贾"),("肯尼亚","内罗毕"),
 ("摩洛哥","拉巴特"),("阿尔及利亚","阿尔及尔"),("突尼斯","突尼斯市"),("利比亚","的黎波里"),("苏丹","喀土穆"),
 ("埃塞俄比亚","亚的斯亚贝巴"),("坦桑尼亚","达累斯萨拉姆"),("乌干达","坎帕拉"),("加纳","阿克拉"),("喀麦隆","雅温得"),
 ("阿根廷","布宜诺斯艾利斯"),("智利","圣地亚哥"),("秘鲁","利马"),("哥伦比亚","波哥大"),("委内瑞拉","加拉加斯"),
 ("墨西哥","墨西哥城"),("古巴","哈瓦那"),("危地马拉","危地马拉城"),("巴拿马","巴拿马城"),("哥斯达黎加","圣何塞"),
 ("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("以色列","耶路撒冷"),
 ("约旦","安曼"),("黎巴嫩","贝鲁特"),("叙利亚","大马士革"),("也门","萨那"),("阿曼","马斯喀特"),
 ("卡塔尔","多哈"),("科威特","科威特城"),("巴林","麦纳麦"),("阿联酋","阿布扎比"),("巴基斯坦","伊斯兰堡"),
 ("孟加拉","达卡"),("斯里兰卡","科伦坡"),("尼泊尔","加德满都"),("缅甸","内比都"),("柬埔寨","金边"),
 ("老挝","万象"),("马来西亚","吉隆坡"),("新加坡","新加坡"),("印度尼西亚","雅加达"),("菲律宾","马尼拉"),
 ("蒙古","乌兰巴托"),("朝鲜","平壤"),("哈萨克斯坦","阿斯塔纳"),("乌兹别克斯坦","塔什干"),("乌克兰","基辅"),
 ("白俄罗斯","明斯克"),("罗马尼亚","布加勒斯特"),("保加利亚","索非亚"),("塞尔维亚","贝尔格莱德"),("克罗地亚","萨格勒布"),
 ("斯洛伐克","布拉迪斯拉发"),("斯洛文尼亚","卢布尔雅那"),("立陶宛","维尔纽斯"),("拉脱维亚","里加"),("爱沙尼亚","塔林"),
 ("冰岛","雷克雅未克"),("卢森堡","卢森堡市"),("马耳他","瓦莱塔"),("塞浦路斯","尼科西亚"),("摩纳哥","摩纳哥城")]
corpus=[f"{a}的首都是{b}。" for a,b in pairs]
corpus+=[
 "你好呀很高兴见到你。","早上好今天天气不错。","谢谢你的帮助。","不客气应该的。",
 "再见下次再聊。","请问你叫什么名字。","我是Ψ模型很高兴认识你。","对不起没关系。",
 "欢迎你来到这里。","祝你生日快乐。","恭喜你成功了。","加油你可以的。",
 "先打开文件然后读取内容。","第一步分析需求第二步设计方案。","先检查错误再修复问题。",
 "先收集数据再分析结果。","第一步准备材料第二步开始制作。","先规划路线再出发旅行。",
 "因为下雨所以带伞。","如果努力就能成功。","先学习再实践最后总结。",
 "因为寒冷所以穿衣。","如果坚持就会胜利。","先思考再行动最后反思。",
 "猫喜欢吃鱼。","狗喜欢吃骨头。","鸟会飞。","鱼会游泳。","太阳从东边升起。",
 "水往低处流。","春天花开。","冬天雪落。","一年有四季。","地球绕太阳转。",
 "The capital of China is Beijing。","The capital of France is Paris。",
 "Hello nice to meet you。","Thank you for your help。",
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
for li in [4,5,6]: setup_g(m.blocks[li].mix,0.0)
for li in [0,1,2]:
    g=m.blocks[li].mix; setup_g(g,0.15)
    g.wb.bias=torch.nn.Parameter(torch.full((H,),0.0,dtype=torch.float64))
    g.A_log.data=torch.full((H,),-2.0,dtype=torch.float64)
swa=m.blocks[3].mix
swa.wq.weight.data.zero_(); swa.wk.weight.data.zero_()
swa.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
swa.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*0.5
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 捕获G4输入残差+next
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
print(f"海量 {len(corpus)}国 {N}位置 rank{np.linalg.matrix_rank(R)}",flush=True)
# PCA排序确定性均衡3组(保证≤ceil(N/3)<512+几何有序)
Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
Rc=Rn-Rn.mean(0)
_,_,Vt=np.linalg.svd(Rc,full_matrices=False)
pc=Vt[0]; scores=Rn@pc
order=np.argsort(scores)
lab=np.zeros(N,dtype=int)
for i,idx in enumerate(order): lab[idx]=i*3//N
print(f"PCA均衡3组{[int((lab==g).sum()) for g in range(3)]}",flush=True)
layers=[4,5,6]; S_dict={}; orig={li:m.blocks[li].mix.forward for li in layers}; caps={li:{} for li in layers}
def mkcap(li):
    _o=orig[li]
    def cf(x,st=None,impl="auto"): caps[li]['x']=x.detach().clone(); return _o(x,st,impl)
    return cf
for li in layers: m.blocks[li].mix.forward=mkcap(li)
for gi,li in enumerate(layers):
    idx=np.where(lab==gi)[0]; ng=len(idx)
    g=m.blocks[li].mix
    codes=np.random.randn(ng,H,dk)
    for h in range(H):
        if ng<=dk:
            Q,_=np.linalg.qr(codes[:,h,:].T); codes[:,h,:]=Q[:,:ng].T
        else:
            codes[:,h,:]/=np.linalg.norm(codes[:,h,:],axis=1,keepdims=True)
    Rg=[]
    with torch.no_grad():
        for sent in corpus:
            ids=lv.encode(sent)
            lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
            m(torch.tensor([ids]),ctx,window=128); x=caps[li]['x'][0]
            for t in range(len(ids)-1): Rg.append(x[t].numpy())
    Rg=np.stack(Rg)[idx]
    Wq=np.zeros((H*dk,d))
    for h in range(H): Wq[h*dk:(h+1)*dk]=codes[:,h,:].T@np.linalg.pinv(Rg.T)
    g.wq.weight.data=torch.tensor(Wq,dtype=torch.float64); g.wk.weight.data=torch.tensor(Wq,dtype=torch.float64)
    g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
    S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
    for j,i in enumerate(idx):
        val=emb[NXT[i]][:H*dv].reshape(H,dv)
        for h in range(H): S[0,h]+=torch.outer(torch.tensor(codes[j,h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
    _o=orig[li]
    def mkp(g,S,_o):
        def pf(x,st=None,impl="auto"):
            return _o(x,{"S":S.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g.C,dtype=x.dtype)},impl)
        g.forward=pf
    S_dict[li]=S.clone(); mkp(g,S,_o)
print("2层迭代捕获布线完成",flush=True)
def gen(prompt,n=6):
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
tests=[("中国的首都是","北京"),("土耳其的首都是","安卡拉"),("秘鲁的首都是","利马"),
 ("你好呀","很高兴"),("谢谢你的","帮助"),("先打开文件","然后"),("因为下雨","所以"),
 ("如果努力","成功"),("猫喜欢吃","鱼"),("春天","花开"),("地球绕","太阳"),
 ("The capital of China is","Beijing"),("Hello nice","meet"),("祝你生日","快乐")]
ok=0
for p,exp in tests:
    r=gen(p); good=exp in r; ok+=good
    print(f"  [{p}]→{r} {'✓' if good else '✗'}",flush=True)
print(f"混合海量召回{ok}/{len(tests)}",flush=True)
# 保存交付checkpoint:模型权重+知识S(快权重)
torch.save({"state_dict":m.state_dict(),"S_dict":S_dict,"cfg":cfg},r"C:\权重研究	ransfer_35b_9b\life_mega_deliverable.pt")
print("保存交付checkpoint life_mega_deliverable.pt (模型权重+知识S快权重)",flush=True)
# reload验证:fresh model+ S入ctx.gdn
ck=torch.load(r"C:\权重研究	ransfer_35b_9b\life_mega_deliverable.pt",weights_only=False)
m2=LifeModel(ck["cfg"],lv.end_ids).eval().double()
m2.load_state_dict(ck["state_dict"])
def gen2(prompt,n=6):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m2.new_ctx(1,[lib],identity=[[]])
    for li,S in ck["S_dict"].items(): ctx.gdn[li]={"S":S.clone(),"conv":torch.zeros(1,cfg.conv_k-1,m2.blocks[li].mix.C,dtype=torch.float64)}
    seq=torch.tensor([ids]); out=[]
    with torch.no_grad():
        o=m2(seq,ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
        for _ in range(n-1):
            if t in lv.end_ids: break
            o=m2(torch.tensor([[t]]),ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
    return lv.decode(out)
print("=== reload验证(持久权重复现) ===",flush=True)
rok=0
for p,exp in tests[:6]:
    r=gen2(p); good=exp in r; rok+=good
    print(f"  [{p}]→{r} {'✓' if good else '✗'}",flush=True)
print(f"reload复现{rok}/6",flush=True)