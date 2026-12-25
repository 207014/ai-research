# [grok线 v1] 早期程序提取；已被 grok_permodel_edit.py (v3定案) 取代
"""Weight-space programming language prototype: grokking Fourier circuit <-> program.
Parse weights -> Fourier program (frequencies/coeffs/phases). Compile program -> weights.
Edit program (complete partial circuits) -> recompile -> test grokking jump."""
import sys, math, time, json, os
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(14)
P=23; D=64
OUT=r"C:\权重研究\evidence\grok_program"; os.makedirs(OUT,exist_ok=True)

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

def parse_fourier_program(m):
    """Parse MLP neuron responses -> Fourier program: per neuron (freq k, coeff c, phase phi)."""
    m.eval()
    with torch.no_grad():
        s=torch.arange(P); aa=s.repeat_interleave(P); bb=s.repeat(P)
        acts=[]; hook=m.mlp[0].register_forward_hook(lambda mod,i,o:acts.append(o.detach()))
        m(aa,bb); hook.remove(); H=acts[0][:,2]
        sumidx=(aa+bb)%P; resp=torch.zeros(P,H.shape[1])
        for k in range(P): resp[k]=H[sumidx==k].mean(0)
        resp=resp-resp.mean(0)
        # full Fourier basis (cos+sin) for each freq
        freq=torch.arange(1,P//2+1)
        cosb=torch.cos(2*math.pi*freq[:,None]*s[None,:]/P)
        sinb=torch.sin(2*math.pi*freq[:,None]*s[None,:]/P)
        basis=torch.cat([cosb,sinb],0)  # [2F, P]
        basis=F.normalize(basis,dim=-1)
        proj=basis@resp  # [2F, 256]
        F_=len(freq)
        prog=[]
        for j in range(256):
            cc=proj[:F_,j]; ss=proj[F_:,j]
            amp=torch.sqrt(cc**2+ss**2)
            kbest=int(amp.argmax())
            prog.append(dict(neuron=j, freq=kbest+1, coeff=float(amp[kbest]),
                             phase=float(torch.atan2(ss[kbest],cc[kbest]))))
        return prog, resp

def main():
    torch.manual_seed(0); m=GrokModel()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1.0,betas=(0.9,0.98))
    a,b,y=all_pairs(); n=len(a); perm=torch.randperm(n); tr,te=perm[:n//2],perm[n//2:]
    t0=time.time()
    for step in range(6000):
        m.train(); loss=F.cross_entropy(m(a[tr],b[tr]),y[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if step%2000==0: print(f"step{step} test={testacc(m,a,b,y,te):.3f} ({time.time()-t0:.0f}s)",flush=True)
    base=testacc(m,a,b,y,te)
    prog,resp=parse_fourier_program(m)
    strong=[p for p in prog if p['coeff']>0.5]
    print(f"\nbase test={base:.3f}, parsed program: {len(strong)} strong Fourier neurons",flush=True)
    from collections import Counter
    freqs=Counter(p['freq'] for p in strong)
    print(f"frequency distribution: {dict(freqs)}",flush=True)
    results={"base_acc":base,"strong_neurons":len(strong),"freq_dist":dict(freqs)}
    # PROGRAM EDIT: amplify weak-but-present rule frequencies (complete partial circuit)
    # identify dominant rule freqs, boost neurons at those freqs in mlp output
    import copy
    dom_freqs=[f for f,c in freqs.most_common(3)]
    print(f"dominant rule freqs: {dom_freqs}",flush=True)
    for gain in [1.3,1.6,2.0]:
        mm=copy.deepcopy(m)
        scale=torch.ones(256)
        for p in prog:
            if p['freq'] in dom_freqs and p['coeff']>0.2:
                scale[p['neuron']]=gain
        with torch.no_grad(): mm.mlp[2].weight.mul_(scale[None,:])
        acc=testacc(mm,a,b,y,te)
        results[f"edit_freq_boost_{gain}"]=acc
        print(f"  program edit boost rule-freq gain={gain}: test={acc:.3f} (delta {acc-base:+.3f})",flush=True)
    json.dump(results,open(f"{OUT}/result.json","w"),indent=1)
    json.dump(prog,open(f"{OUT}/program.json","w"),indent=1)
    print("DONE",flush=True)

if __name__=="__main__": main()