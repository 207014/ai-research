# 全量生成权重移植：35B全组件→life全8层(Procrustes对齐)，让life前向有35B生成动态
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb_life=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_transferred.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P.npy")  # [512,2048]
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=8,dk=64,dv=64,ffn=2048,chunk=8,window_max=128,
           window_train=(32,128),card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,
           min_gap=3,fan=4,hl_base=2.0,pkm_layers=(2,5),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb_life[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
Pt=torch.tensor(P,dtype=torch.float64)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
def ld(n): return np.load(f"{W}/{n}.npy").astype(np.float64)
# 35B 40层→life 8层映射: life层i ← 35B层 i*5
n_transferred=0
for li in range(cfg.n_layers):
    L35=li*5
    blk=m.blocks[li]
    if blk.kind=="G":
        g=blk.mix
        # GDN: wq/wk/wv [H*dk,d]←35B ssm投影P旋转; 35B attn_qkv_gate[12288,2048]取q/k/v段
        qkv=ld(f"blk_{L35}_attn_qkv_gate_weight")  # [12288,2048]
        # q段[0:4096],k段[4096:8192],v段[8192:12288] (35B inner4096)
        g.wq.weight.data=torch.tensor(qkv[:H*dk,:]@P.T,dtype=torch.float64)
        g.wk.weight.data=torch.tensor(qkv[4096:4096+H*dk,:]@P.T,dtype=torch.float64)
        g.wv.weight.data=torch.tensor(qkv[8192:8192+H*dv,:]@P.T,dtype=torch.float64)
        # ssm_out[2048,4096]→wo[d,H*dv]: P@out[:, :H*dv]
        so=ld(f"blk_{L35}_ssm_out_weight")
        g.wo.weight.data=torch.tensor(P@so[:,:H*dv],dtype=torch.float64)
        g.wg.weight.data*=0.1; g.wb.weight.data*=0.1
        n_transferred+=1
    else:  # A层 SWA
        swa=blk.mix
        wq=ld(f"blk_{L35}_attn_q_weight")  # [8192,2048]
        wk=ld(f"blk_{L35}_attn_k_weight")  # [512,2048]
        wv=ld(f"blk_{L35}_attn_v_weight")
        wo=ld(f"blk_{L35}_attn_output_weight")  # [2048,4096]
        swa.wq.weight.data=torch.tensor(wq[:H*cfg.dk,:]@P.T,dtype=torch.float64)
        swa.wk.weight.data=torch.tensor(np.tile(wk[:cfg.dk,:],(H,1))@P.T,dtype=torch.float64)
        swa.wv.weight.data=torch.tensor(np.tile(wv[:cfg.dv,:],(H,1))@P.T,dtype=torch.float64)
        swa.wo.weight.data=torch.tensor(P@wo[:,:H*cfg.dv],dtype=torch.float64)
        n_transferred+=1
    # FFN: 35B共享专家→life FFN (P旋转)
    if hasattr(blk.ffn,'w3'):
        gate=ld(f"blk_{L35}_ffn_gate_shexp_weight")  # [512,2048]
        up=ld(f"blk_{L35}_ffn_up_shexp_weight")
        down=ld(f"blk_{L35}_ffn_down_shexp_weight")  # [2048,512]
        ff=cfg.ffn
        blk.ffn.w1.weight.data=torch.tensor(gate[:ff,:]@P.T,dtype=torch.float64)
        blk.ffn.w2.weight.data=torch.tensor(up[:ff,:]@P.T,dtype=torch.float64)
        blk.ffn.w3.weight.data=torch.tensor(P@down[:,:ff],dtype=torch.float64)
print(f"全量移植{n_transferred}层组件权重→life",flush=True)
# 测生成
def generate(prompt,n=15):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64)
    ctx=m.new_ctx(1,[lib],identity=[[ids[:3],[ids[-1]]]])
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            o=m(torch.tensor([seq]),ctx,window=128)
            t=int(o["logits"][0,-1].argmax()); out.append(t); seq.append(t)
            if t in lv.end_ids: break
    return lv.decode(out)
for p in ["中国的首都是","你好","北京"]:
    print(f"  [{p}]→{generate(p)}",flush=True)
torch.save(m.state_dict(),r"C:\权重研究\transfer_35b_9b\life_full_weights.pt")
print("全量权重移植模型保存",flush=True)