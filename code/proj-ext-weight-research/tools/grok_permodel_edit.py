# [grok线 v3 定案] per-model targeted 编辑（多种子边界坐实）
"""Psi-lang per-model flow: parse THIS model's program -> understand its rule structure
-> identify weak/incomplete rule components -> targeted completion -> recompile -> test.
Like reading a specific codebase then patching it (not a universal rule)."""
import sys, math, time, json, os, copy
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(14)
P=23; D=64
OUT=r"C:\权重研究\evidence\grok_permodel"; os.makedirs(OUT,exist_ok=True)
class GrokModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(P+1,D); self.pos=nn.Embedding(3,D)
        self.attn=nn.MultiheadAttention(D,4,batch_first=True); self.ln1=nn.LayerNorm(D)
        self.mlp=nn.Sequential(nn.Linear(D,256),nn.ReLU(),nn.Linear(256,D))
        self.ln2=nn.LayerNorm(D); self.unembed=nn.Linear(D,P)
    def forward(self,a,b):
        eq=torch.full_like(a,P); t=torch.stack([a,b,eq],1); x=self.emb(t)+self.pos(torch.arange(3))
        h,_=self.attn(x,x,x,need_weights=False); x=self.ln1(x+h); x=self.ln2(x+self.mlp(x)); return self.unembed(x[:,2])
def all_pairs():
    a=torch.arange(P).repeat_interleave(P); b=torch.arange(P).repeat(P); return a,b,(a+b)%P
def testacc(m,a,b,y,te):
    m.eval()
    with torch.no_grad(): return (m(a[te],b[te]).argmax(-1)==y[te]).float().mean().item()
def parse_program(m):
    m.eval()
    with torch.no_grad():
        s=torch.arange(P); aa=s.repeat_interleave(P); bb=s.repeat(P)
        acts=[]; hook=m.mlp[0].register_forward_hook(lambda mod,i,o:acts.append(o.detach()))
        m(aa,bb); hook.remove(); H=acts[0][:,2]
        sumidx=(aa+bb)%P; resp=torch.zeros(P,H.shape[1])
        for k in range(P): resp[k]=H[sumidx==k].mean(0)
        resp=resp-resp.mean(0)
        freq=torch.arange(1,P//2+1)
        basis=F.normalize(torch.cos(2*math.pi*freq[:,None]*s[None,:]/P),dim=-1)
        proj=basis@F.normalize(resp,dim=0); maxproj=proj.abs().max(0).values
        prog=[dict(neuron=j,freq=int(proj[:,j].abs().argmax())+1,coeff=float(maxproj[j])) for j in range(256)]
        return prog

def main():
    torch.manual_seed(0); m=GrokModel()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1.0,betas=(0.9,0.98))
    a,b,y=all_pairs(); n=len(a); perm=torch.randperm(n); tr,te=perm[:n//2],perm[n//2:]
    t0=time.time()
    for step in range(6000):   # PARTIAL grok (room to complete)
        m.train(); loss=F.cross_entropy(m(a[tr],b[tr]),y[tr]); opt.zero_grad(); loss.backward(); opt.step()
    base=testacc(m,a,b,y,te)
    prog=parse_program(m)
    from collections import Counter
    strong=[p for p in prog if p['coeff']>0.5]
    freqs=Counter(p['freq'] for p in strong)
    rule_freqs=[f for f,c in freqs.most_common(3)]   # THIS model's rule frequencies
    print(f"base test={base:.3f} (partial grok)",flush=True)
    print(f"parsed THIS model's rule freqs: {rule_freqs} (dist {dict(freqs)})",flush=True)
    # UNDERSTAND: find weak/incomplete rule components (neurons at rule freq but coeff 0.2-0.5)
    weak=[p for p in prog if p['freq'] in rule_freqs and 0.2<p['coeff']<=0.5]
    print(f"weak/incomplete rule components: {len(weak)} neurons (coeff 0.2-0.5 at rule freqs)",flush=True)
    results={"base":base,"rule_freqs":rule_freqs,"weak_count":len(weak),"edits":{}}
    # TARGETED EDIT: complete weak rule components (boost toward strong), per-model
    for target in [0.6,0.8,1.0]:
        mm=copy.deepcopy(m); scale=torch.ones(256)
        for p in weak:
            scale[p['neuron']]=target/max(p['coeff'],0.1)   # bring weak up to target
        with torch.no_grad(): mm.mlp[2].weight.mul_(scale[None,:])
        acc=testacc(mm,a,b,y,te); results["edits"][f"complete_weak_to_{target}"]=acc
        print(f"  complete weak rule neurons to coeff {target}: test={acc:.3f} (delta {acc-base:+.3f})",flush=True)
    # compare: naive boost ALL rule-freq neurons (the failed universal approach)
    mm=copy.deepcopy(m); scale=torch.ones(256)
    for p in prog:
        if p['freq'] in rule_freqs and p['coeff']>0.5: scale[p['neuron']]=1.5
    with torch.no_grad(): mm.mlp[2].weight.mul_(scale[None,:])
    acc=testacc(mm,a,b,y,te); results["naive_boost_strong_1.5"]=acc
    print(f"  [compare] naive boost strong rule x1.5: test={acc:.3f} (delta {acc-base:+.3f})",flush=True)
    json.dump(results,open(f"{OUT}/result.json","w"),indent=1)
    best=max(results["edits"].values())
    print(f"\nBEST per-model completion: {best:.3f} vs base {base:.3f} (delta {best-base:+.3f})",flush=True)
    print("DONE",flush=True)
if __name__=="__main__": main()