# 单头大容量规模化:heads=1 dk=512 dv=512(H*dv=d自洽),键容量512正交≥130
# 免头路由,统一组合直接scale. d512 GGGAGGGA不变. life真实前向零训练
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
corpus=[
 "中国的首都是北京。","法国的首都是巴黎。","日本的首都是东京。","德国的首都是柏林。",
 "英国的首都是伦敦。","美国的首都是华盛顿。","俄罗斯的首都是莫斯科。","韩国的首都是首尔。",
 "意大利的首都是罗马。","西班牙的首都是马德里。","加拿大的首都是渥太华。","澳大利亚的首都是堪培拉。",
 "巴西的首都是巴西利亚。","印度的首都是新德里。","埃及的首都是开罗。",
 "你好呀很高兴见到你。","早上好今天天气不错。","谢谢你的帮助。","不客气应该的。",
 "再见下次再聊。","请问你叫什么名字。","我是Ψ模型很高兴认识你。",
 "先打开文件然后读取内容。","第一步分析需求第二步设计方案。","先检查错误再修复问题。",
 "因为下雨所以带伞。","如果努力就能成功。","先学习再实践最后总结。",
 "猫喜欢吃鱼。","狗喜欢吃骨头。","鸟会飞。","鱼会游泳。","太阳从东边升起。",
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
# G0,1,2非线性上下文编码器:beta>0写序列,wo小贡献
for li in [0,1,2]:
    g=m.blocks[li].mix; setup_g(g,0.15)
    g.wb.bias=torch.nn.Parameter(torch.full((H,),0.0,dtype=torch.float64))  # beta=0.5写
    g.A_log.data=torch.full((H,),-2.0,dtype=torch.float64)  # 中等衰减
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
for h in range(H):
    Q,_=np.linalg.qr(codes[:,h,:].T); codes[:,h,:]=Q[:,:N].T  # N=130<512正交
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
print(f"非线性ctx {N}位置 rank{np.linalg.matrix_rank(R)}/{N}",flush=True)
def gen(prompt,n=10):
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
ok=0; tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("日本的首都是","东京"),("德国的首都是","柏林"),
       ("你好呀","很高兴"),("因为下雨","所以"),("先打开文件","然后"),("猫喜欢吃","鱼"),("谢谢你的","帮助"),("再见","下次")]
for p,exp in tests:
    r=gen(p); good=exp in r; ok+=good
    print(f"  [{p}]→{r} {'✓' if good else '✗'}",flush=True)
print(f"正确{ok}/{len(tests)}",flush=True)