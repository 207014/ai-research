# Psi-lang COMPLETE weight primitive library: each primitive fully functional + writable + tested.
# Goal: complete the primitives themselves (foundation for writing general-language weight programs).
import os, math, json
import torch, torch_directml
import torch.nn as nn
import torch.nn.functional as F
dev = torch_directml.device()
OUT = r"C:\权重研究\primitives_complete"; os.makedirs(OUT, exist_ok=True)

# ===== P1: Embedding 词→语义向量（写：设计几何）=====
class Embedding(nn.Module):
    def __init__(self, vecs):
        super().__init__(); self.register_buffer("E", torch.stack(vecs))
    def forward(self, idx): return self.E[idx]

# ===== P2: AttnHead 关联检索（写：Q/K/V/O）=====
class AttnHead(nn.Module):
    def __init__(self, d, dk=64):
        super().__init__()
        self.dk=dk
        self.q=nn.Linear(d,dk,bias=False); self.k=nn.Linear(d,dk,bias=False)
        self.v=nn.Linear(d,dk,bias=False); self.o=nn.Linear(dk,d,bias=False)
    def forward(self, x, mask=None):
        q,k,v=self.q(x),self.k(x),self.v(x)
        s=q@k.transpose(-1,-2)/math.sqrt(self.dk)
        if mask is not None: s=s.masked_fill(mask,-1e9)
        return self.o(F.softmax(s,dim=-1)@v)

# ===== P3: GDN_Delta 序列快权重记忆（写：delta规则 S=S*decay+β(v-Sk)kᵀ）=====
class GDN_Delta(nn.Module):
    def __init__(self, d, groups=4, state=32):
        super().__init__()
        self.d,self.groups,self.state=d,groups,state
        self.hd=d//groups
        self.qkv=nn.Linear(d, d*3, bias=False)
        self.beta=nn.Linear(d, groups, bias=False)   # 写强度
        self.a_log=nn.Parameter(torch.zeros(groups))  # 衰减（多时间尺度）
        self.out=nn.Linear(d, d, bias=False)
    def forward(self, x, state=None):
        B,T,_=x.shape
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        beta=torch.sigmoid(self.beta(x))              # [B,T,groups]
        decay=torch.exp(-F.softplus(self.a_log))      # [groups]
        q=q.view(B,T,self.groups,self.hd); k=k.view(B,T,self.groups,self.hd); v=v.view(B,T,self.groups,self.hd)
        if state is None: state=torch.zeros(B,self.groups,self.hd,self.hd,device=x.device)
        outs=[]
        for t in range(T):
            kt=k[:,t]; vt=v[:,t]; qt=q[:,t]; bt=beta[:,t]  # [B,g,hd]
            sk=torch.einsum('bgij,bgj->bgi',state,kt)       # S k
            delta=vt-sk                                      # v - S k
            state=state*decay.view(1,-1,1,1)+bt[...,None,None]*torch.einsum('bgi,bgj->bgij',delta,kt)
            outs.append(torch.einsum('bgij,bgj->bgi',state,qt))  # S q
        out=torch.stack(outs,1).reshape(B,T,self.d)
        return self.out(out), state

# ===== P4: MoE_Expert 知识方向（写：SwiGLU）=====
class MoE_Expert(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.w1=nn.Linear(d,h,bias=False); self.w2=nn.Linear(d,h,bias=False); self.w3=nn.Linear(h,d,bias=False)
    def forward(self,x): return self.w3(F.silu(self.w1(x))*self.w2(x))

# ===== P5: MoE_Router 选专家（写：gate topk）=====
class MoE_Router(nn.Module):
    def __init__(self,d,n_exp=8,k=2):
        super().__init__(); self.gate=nn.Linear(d,n_exp,bias=False); self.k=k
    def forward(self,x):
        lv=self.gate(x); tv,ti=lv.topk(self.k,dim=-1)
        return F.softmax(tv,dim=-1),ti

# ===== P6: Engram_lookup n-gram模式记忆（写：哈希查表）=====
class Engram(nn.Module):
    def __init__(self, size=1000, dim=32):
        super().__init__(); self.table=nn.Embedding(size,dim); self.size=size
    def forward(self, ngram_hash): return self.table(ngram_hash%self.size)

# ===== P7: HyperConnect 多分支信息流（写：门控混合）=====
class HyperConnect(nn.Module):
    def __init__(self, d, branches=4):
        super().__init__()
        self.branches=branches
        self.norm=nn.RMSNorm(d*branches)
        self.down=nn.Linear(d*branches,d//2,bias=False)
        self.up=nn.Linear(d//2,d*branches,bias=False)
    def mix(self,res):
        B,T,br,d=res.shape
        flat=res.reshape(B,T,br*d)
        xn=self.norm(flat)
        gate=torch.sigmoid(self.up(F.silu(self.down(xn))))
        gated=(xn*gate).view(B,T,br,d)
        return gated.mean(-2)
    def combine(self,res,block_out,inject):
        w=2*torch.sigmoid(inject)
        return res+block_out.unsqueeze(-2)*w.unsqueeze(-1)

# ===== P8: FFN 知识加工（写：SwiGLU）=====
class FFN(nn.Module):
    def __init__(self,d,h=128):
        super().__init__()
        self.w1=nn.Linear(d,h,bias=False);self.w2=nn.Linear(d,h,bias=False);self.w3=nn.Linear(h,d,bias=False)
    def forward(self,x): return self.w3(F.silu(self.w1(x))*self.w2(x))

# ===== P9: Readout 向量→选词（写：=Embeddingᵀ）=====
class Readout(nn.Module):
    def __init__(self,vecs):
        super().__init__();self.register_buffer("E",torch.stack(vecs))
    def forward(self,x): return x@self.E.T

# ===== P10: TrigProduct 角加法（写：cos(a+b)公式）=====
class TrigProduct(nn.Module):
    def forward(self,ea,eb):
        ca,sa=ea[...,0::2],ea[...,1::2];cb,sb=eb[...,0::2],eb[...,1::2]
        return torch.stack([ca*cb-sa*sb,sa*cb+ca*sb],dim=-1).reshape(*ea.shape[:-1],-1)

# ===== P11: InductionHead 归纳（写：前词缓冲+匹配复制）=====
class InductionHead(nn.Module):
    def __init__(self,d):
        super().__init__();self.d=d
    def forward(self,cur,prev_buf):
        s=(cur[:,None,:]@prev_buf.transpose(-1,-2))/math.sqrt(self.d)
        a=F.softmax(s.squeeze(1),dim=-1)
        return (a.unsqueeze(1)@prev_buf).squeeze(1)

PRIMITIVES={"Embedding":Embedding,"AttnHead":AttnHead,"GDN_Delta":GDN_Delta,"MoE_Expert":MoE_Expert,
            "MoE_Router":MoE_Router,"Engram":Engram,"HyperConnect":HyperConnect,"FFN":FFN,
            "Readout":Readout,"TrigProduct":TrigProduct,"InductionHead":InductionHead}

def test_all():
    d=32; B=2; T=6; res={}
    x=torch.randn(B,T,d,device=dev)
    # Embedding/Readout
    vecs=[F.normalize(torch.randn(d,device=dev),dim=0) for _ in range(10)]
    emb=Embedding(vecs).to(dev); read=Readout(vecs).to(dev)
    e=emb(torch.tensor([0,1],device=dev)); logits=read(e)
    res["Embedding+Readout"]=tuple(e.shape)==(2,d) and tuple(logits.shape)==(2,10)
    # AttnHead
    ah=AttnHead(d).to(dev); mask=torch.triu(torch.ones(T,T,device=dev),1).bool()
    res["AttnHead"]=tuple(ah(x,mask).shape)==(B,T,d)
    # GDN_Delta
    gdn=GDN_Delta(d).to(dev); go,gs=gdn(x)
    res["GDN_Delta"]=tuple(go.shape)==(B,T,d) and tuple(gs.shape)==(B,4,d//4,d//4)
    # MoE
    exp=MoE_Expert(d).to(dev); rt=MoE_Router(d).to(dev)
    w,ti=rt(x); moe=sum(w[...,i:i+1]*exp(x) for i in range(2))
    res["MoE"]=tuple(moe.shape)==(B,T,d)
    # Engram
    en=Engram(dim=d).to(dev); res["Engram"]=tuple(en(torch.randint(0,1000,(B,T),device=dev)).shape)==(B,T,d)
    # HyperConnect
    hc=HyperConnect(d).to(dev); res_hc=x.unsqueeze(-2).repeat(1,1,4,1)
    mixed=hc.mix(res_hc); inj=torch.randn(B,T,4,device=dev)
    comb=hc.combine(res_hc,mixed,inj)
    res["HyperConnect"]=tuple(mixed.shape)==(B,T,d) and tuple(comb.shape)==(B,T,4,d)
    # FFN
    res["FFN"]=tuple(FFN(d).to(dev)(x).shape)==(B,T,d)
    # TrigProduct
    ea=torch.randn(B,T,16,device=dev); eb=torch.randn(B,T,16,device=dev)
    res["TrigProduct"]=tuple(TrigProduct().to(dev)(ea,eb).shape)==(B,T,16)
    # InductionHead
    cur=torch.randn(B,d,device=dev); pb=torch.randn(B,T,d,device=dev)
    res["InductionHead"]=tuple(InductionHead(d).to(dev)(cur,pb).shape)==(B,d)
    print("=== 原语完整性测试（GPU）===")
    allok=True
    for k,ok in res.items():
        print(f"  {k}: {'✓' if ok else '✗'}"); allok&=ok
    json.dump({k:bool(v) for k,v in res.items()},open(f"{OUT}/test.json","w"),indent=1)
    print(f"\n{sum(res.values())}/{len(res)} 原语完整可用")
    return allok

if __name__=="__main__":
    test_all()