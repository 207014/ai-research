"""Psi-lang FROM-SCRATCH weight programming: hand-write Fourier mod-add circuit weights.
NO training. Construct weights analytically from the known algorithm, verify it computes (a+b)%p.
Proves manual weight programming (more general than symbolic code: directly encode the function)."""
import math, json, os
import torch, torch.nn as nn
torch.set_num_threads(8)
P=23; K=11   # all frequencies 1..11 for p=23
OUT=r"C:\权重研究\evidence\fourier_program"; os.makedirs(OUT,exist_ok=True)

class FourierModAdd(nn.Module):
    """Hand-programmed Fourier circuit for (a+b) mod P.
    emb[a] = [cos(2pi k a/P), sin(2pi k a/P)]_k
    cos(k(a+b)) = cos(ka)cos(kb) - sin(ka)sin(kb)   (bilinear, hand-set)
    sin(k(a+b)) = sin(ka)cos(kb) + cos(ka)sin(kb)
    logits[c] = sum_k cos(k(a+b))cos(kc) + sin(k(a+b))sin(kc) = sum_k cos(k(a+b-c))
              -> maximized at c = (a+b) mod P
    """
    def __init__(self):
        super().__init__()
        # HAND-SET embedding: Fourier features
        emb=torch.zeros(P,2*K)
        for a in range(P):
            for k in range(1,K+1):
                emb[a,2*(k-1)]=math.cos(2*math.pi*k*a/P)
                emb[a,2*(k-1)+1]=math.sin(2*math.pi*k*a/P)
        self.emb=nn.Embedding.from_pretrained(emb,freeze=True)
        # HAND-SET unembedding: Fourier readout
        unemb=torch.zeros(P,2*K)
        for c in range(P):
            for k in range(1,K+1):
                unemb[c,2*(k-1)]=math.cos(2*math.pi*k*c/P)
                unemb[c,2*(k-1)+1]=math.sin(2*math.pi*k*c/P)
        self.unembed=nn.Linear(2*K,P,bias=False)
        with torch.no_grad(): self.unembed.weight.copy_(unemb)
        # bilinear product weights computed analytically in forward (the "program")
    def forward(self,a,b):
        ea=self.emb(a); eb=self.emb(b)   # [B,2K]
        ca=ea[:,0::2]; sa=ea[:,1::2]      # cos(ka), sin(ka)
        cb=eb[:,0::2]; sb=eb[:,1::2]
        cos_sum=ca*cb - sa*sb             # cos(k(a+b))  [B,K]
        sin_sum=sa*cb + ca*sb             # sin(k(a+b))
        feat=torch.stack([cos_sum,sin_sum],dim=2).reshape(-1,2*K)  # interleave
        return self.unembed(feat)         # logits [B,P]

def main():
    m=FourierModAdd()
    n_params=sum(p.numel() for p in m.parameters())
    a=torch.arange(P).repeat_interleave(P); b=torch.arange(P).repeat(P); y=(a+b)%P
    with torch.no_grad():
        logits=m(a,b); pred=logits.argmax(-1)
        acc=(pred==y).float().mean().item()
    print(f"=== HAND-PROGRAMMED Fourier mod-add (NO training) ===",flush=True)
    print(f"parameters: {n_params} (all hand-set analytically)",flush=True)
    print(f"accuracy on all {P*P} pairs: {acc*100:.1f}%",flush=True)
    # show a few examples
    print("examples (a,b -> pred, true):",flush=True)
    for i in [0,5,17,100,300,528]:
        print(f"  {a[i].item()} + {b[i].item()} mod {P} = {pred[i].item()} (true {y[i].item()})",flush=True)
    # compare: random weights (unprogrammed) baseline
    mr=FourierModAdd()
    with torch.no_grad():
        mr.unembed.weight.normal_(0,0.1)
        logr=mr(a,b); accr=(logr.argmax(-1)==y).float().mean().item()
    print(f"\nrandom unembed baseline: {accr*100:.1f}% (chance ~{100/P:.1f}%)",flush=True)
    json.dump({"hand_programmed_acc":acc,"random_baseline_acc":accr,"params":n_params,"P":P,"K":K},
              open(f"{OUT}/result.json","w"),indent=1)
    print(f"\nPROOF: hand-programmed weights compute mod-add at {acc*100:.0f}% WITHOUT training.",flush=True)
    print("Psi-lang from-scratch weight programming WORKS (function encoded directly, no gradient).",flush=True)
    print("DONE",flush=True)
if __name__=="__main__": main()