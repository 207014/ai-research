# 多步传递推理生成律(纯权重归纳组合,思考非查表):A→B,B→C⇒A→C 两步生成式归纳
# 独立单token词避开首都共享子词干涉. 复用已证归纳配方(A3 prev-token+A7 induction)
import sys, numpy as np, torch, random
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0); random.seed(1)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); O=slice(256,384)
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
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double(); swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64); swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=3.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
# 根治（非增益补丁）：归纳结果写独立输出区 O，读出只读 O。
# 病根=原写法 WO7[A,A] 把答案写回 A 区，而查询词 emb 也在 A 区 ⇒ 读出是两者相加，
# 谁赢取决于幅度（A7 输出经 RoPE 衰减 0.49–0.86，自身 0.514）⇒ 结构性竞争，增益只是暂时压过。
# 分区后查询词身份不参与读出竞争，答案幅度无关胜负。O 区本是原始归纳配方的输出区。
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[O,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=5.0
# 长链近因二义修正（2026-12-07 推导，非扫参）：
# 序列首位置的 prev-token 缓冲落回自身，与真正的「上一次出现」携带同一个键 ⇒ 内容分相同，
# 胜负只剩 RoPE。score(d)-score(d+1)=Σ a_i²·2sin((2d+1)θ_i/2)sin(θ_i/2)，θ_i=base^(-i/half)。
# 该项恒正 ⟺ θ_i<π/(2d+1)。取 d_max=30 ⇒ θ<π/61 ⇒ i≥83（留 45 内容维）。置零快速旋转对后每项非负，
# 近因数学上必胜，二义消除。等价于 35B partial RoPE（内容放非快速旋转维），纯权重实现。
_half=HD//2; _base=10000.0
_cut=int(np.ceil(np.log(1/(np.pi/61))/np.log(_base)*_half))
_keep=np.ones(HD,dtype=bool); _keep[:_cut]=False; _keep[_half:_half+_cut]=False
swa7.wq.weight.data[torch.tensor(~_keep)]=0.0
swa7.wk.weight.data[torch.tensor(~_keep)]=0.0
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
enO=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9  # 词方向仍在A坐标，读出取O区
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ho=h[O]
    return int(np.argmax(enO@(ho/(np.linalg.norm(ho)+1e-9))))
# 独立单token词池(无共享子词)
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","沙漠"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w))==1]
print(f"[词池] {len(wids)}独立单token词",flush=True)
def transitive(chain_len, trials=30):
    ok=0; step_ok=0
    for t in range(trials):
        chain=random.sample(wids,chain_len+1)  # a0→a1→...→a_n
        # 固定原始上下文+渐进查询: context=[a0 a1 a1 a2 ... a_{n-1} a_n], 查询token逐步a0→a1→...
        ctx_seq=[]
        for i in range(chain_len): ctx_seq+=[chain[i],chain[i+1]]
        cur=list(ctx_seq); good=True; q=chain[0]; gen=[]
        for step in range(chain_len):
            p=predict(cur+[q]); gen.append(p)
            if p!=chain[step+1]: good=False
            q=p  # 渐进查询,上下文不累积生成token(避重复出现消歧)
        ok+=(gen[-1]==chain[-1]); step_ok+=good
        if t<4:
            print(f"  {'→'.join(lv.decode([c]) for c in chain)} | 生成{[lv.decode([g]) for g in gen]} {'✓' if gen[-1]==chain[-1] else '✗'}",flush=True)
    return ok,step_ok,trials
for L in [1,2,3,4,5]:
    ok,sok,n=transitive(L)
    print(f"[传递推理 {L}步] 结论{ok}/{n}={ok/n*100:.0f}% 全链{sok}/{n}={sok/n*100:.0f}%",flush=True)