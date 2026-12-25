# 修正后全量10240评估:gain20压残差+正确度量cos(h,OV残差方向) 全量非抽样
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_pkm_full10240.pt",weights_only=False)
cfg=ck["cfg"]; sd=ck["state_dict"]; d=512
m=LifeModel(cfg,lv.end_ids).eval().double()
pkm=m.blocks[2].ffn; pkm.w1=torch.nn.Linear(d,d,bias=True).double()
m.load_state_dict(sd)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=torch.float64)*20/gv  # gain20压输入残差
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
READ=[]; VAL=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if rids: READ.append(rids[:8]); VAL.append(OV[int(L),int(eid)])
VAL=np.stack(VAL); N=len(READ)
VALn=VAL/(np.linalg.norm(VAL,axis=1,keepdims=True)+1e-9)
print(f"[全量修正评估] {N}专家 gain20 cos(h,OV)",flush=True)
ok=0; cs=0.0
for i in range(N):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([READ[i]]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hn=h/(np.linalg.norm(h)+1e-9)
    c=float(hn@VALn[i]); cs+=c; ok+=(c>0.5)
    if i%2000==0: print(f"  {i}/{N} 当前{ok/(i+1)*100:.1f}% cos{cs/(i+1):.3f}",flush=True)
print(f"[全量10240真数字] 残差复现OV {ok}/{N}={ok/N*100:.1f}% 平均cos{cs/N:.3f}",flush=True)