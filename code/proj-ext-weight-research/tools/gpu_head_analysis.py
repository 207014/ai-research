# GPU functional analysis: induction heads on Qwen2.5-0.5B via DirectML (AMD GPU).
import os, json
os.environ['HF_ENDPOINT']='https://hf-mirror.com'; os.environ['NO_PROXY']='*'
import torch, torch_directml
from transformers import AutoModelForCausalLM, AutoTokenizer
dev=torch_directml.device()
OUT=r'C:\权重研究\full_parse'; os.makedirs(OUT,exist_ok=True)
M=r'C:\aimodels\Qwen2.5-0.5B-Instruct'
tok=AutoTokenizer.from_pretrained(M)
m=AutoModelForCausalLM.from_pretrained(M,torch_dtype=torch.float32,attn_implementation='eager').to(dev)
m.eval()
nL=m.config.num_hidden_layers; nH=m.config.num_attention_heads
print('GPU loaded, layers',nL,'heads',nH,flush=True)
g=torch.Generator().manual_seed(0); T=48; sv=50
acc=torch.zeros(nL,nH); cnt=0
with torch.no_grad():
    for it in range(20):
        seq=torch.randint(0,sv,(T,),generator=g)
        out=m(seq[None].to(dev),output_attentions=True)
        atts=out.attentions
        targets=[]
        for t in range(1,T):
            prev=(seq[:t]==seq[t]).nonzero().flatten()
            if len(prev):
                tp=int(prev[-1])+1
                if tp<T and tp!=t: targets.append((t,tp))
        if not targets: continue
        for li in range(min(nL,len(atts))):
            a=atts[li]
            if a is None: continue
            a=a[0].cpu()
            for t,tp in targets: acc[li]+=a[:,t,tp]
        cnt+=1
if cnt: acc/=cnt
flat=sorted([(float(acc[l,h]),l,h) for l in range(nL) for h in range(nH)],reverse=True)
print('top induction heads (0.5B GPU):')
for s,l,h in flat[:12]: print(f'  L{l} H{h}: {s:.3f}')
json.dump([dict(score=s,layer=l,head=h) for s,l,h in flat[:30]],open(f'{OUT}/heads_05b_gpu.json','w'),indent=1)
print('saved heads_05b_gpu.json')