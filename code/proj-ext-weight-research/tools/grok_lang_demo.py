# [grok线 v2] 语言演示；已被 grok_permodel_edit.py (v3定案) 取代
"""Psi-lang full demo: full grokking -> parse Fourier program -> edit program -> recompile weights -> test.
Demonstrates weight<->program bidirectional loop on a FORMED circuit."""
import sys, math, time, json, os, copy
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(14)
P=23; D=64
OUT=r"C:\权重研究\evidence\grok_lang"; os.makedirs(OUT,exist_ok=True)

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
        proj=basis@F.normalize(resp,dim=0)   # match grok_dissect: normalize resp
        maxproj=proj.abs().max(0).values
        prog=[]
        for j in range(256):
            kb=int(proj[:,j].abs().argmax())
            prog.append(dict(neuron=j,freq=kb+1,coeff=float(maxproj[j]),phase=0.0))
        return prog

def main():
    torch.manual_seed(0); m=GrokModel()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1.0,betas=(0.9,0.98))
    a,b,y=all_pairs(); n=len(a); perm=torch.randperm(n); tr,te=perm[:n//2],perm[n//2:]
    t0=time.time()
    for step in range(15000):
        m.train(); loss=F.cross_entropy(m(a[tr],b[tr]),y[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if step%3000==0: print(f"step{step} test={testacc(m,a,b,y,te):.3f} ({time.time()-t0:.0f}s)",flush=True)
    base=testacc(m,a,b,y,te)
    torch.save(m.state_dict(),f"{OUT}/grok_full.pt")
    prog=parse_program(m)
    strong=[p for p in prog if p['coeff']>0.5]
    from collections import Counter
    freqs=Counter(p['freq'] for p in strong)
    print(f"\n=== PARSED PROGRAM (full grok, test={base:.3f}) ===",flush=True)
    print(f"strong Fourier neurons: {len(strong)}/256, freq dist: {dict(sorted(freqs.items()))}",flush=True)
    # show a few program lines (readable code)
    print("sample program lines (neuron: freq coeff phase):",flush=True)
    for p in strong[:8]: print(f"  neuron[{p['neuron']}] = cos(2pi*{p['freq']}*s/{P} + {p['phase']:.2f}) * {p['coeff']:.2f}",flush=True)
    results={"base_acc":base,"strong":len(strong),"freq_dist":dict(freqs)}

    # === EDIT PROGRAM -> RECOMPILE -> TEST ===
    # Edit 1: zero out a non-dominant frequency (lesion a circuit component)
    dom=[f for f,c in freqs.most_common()]
    print(f"\n=== PROGRAM EDITS (recompile via mlp output scaling) ===",flush=True)
    if len(dom)>=2:
        lesion_freq=dom[-1]  # least dominant rule freq
        mm=copy.deepcopy(m)
        with torch.no_grad():
            for p in prog:
                if p['freq']==lesion_freq and p['coeff']>0.3: mm.mlp[2].weight[:,p['neuron']]=0
        acc=testacc(mm,a,b,y,te); results[f"lesion_freq{lesion_freq}"]=acc
        print(f"  lesion freq {lesion_freq} (zero its neurons): test={acc:.3f} (delta {acc-base:+.3f})",flush=True)
    # Edit 2: boost dominant rule frequency
    for gain in [1.5,2.0]:
        if not dom: break
        mm=copy.deepcopy(m); scale=torch.ones(256)
        for p in prog:
            if p['freq']==dom[0] and p['coeff']>0.5: scale[p['neuron']]=gain
        with torch.no_grad(): mm.mlp[2].weight.mul_(scale[None,:])
        acc=testacc(mm,a,b,y,te); results[f"boost_domfreq_gain{gain}"]=acc
        print(f"  boost dominant freq {dom[0]} gain={gain}: test={acc:.3f} (delta {acc-base:+.3f})",flush=True)
    json.dump(results,open(f"{OUT}/result.json","w"),indent=1)
    json.dump(prog,open(f"{OUT}/program.json","w"),indent=1)
    print("DONE",flush=True)
if __name__=="__main__": main()