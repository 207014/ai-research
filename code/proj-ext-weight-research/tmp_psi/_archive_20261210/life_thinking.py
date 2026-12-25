# life思考能力：写归纳头注意力→模式推理（思考基本动作，非查知识）
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model import vocab as V
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
voc=V.Vocab.build("abcdefgh。！？",400)
cfg=Config(vocab_size=voc.size,d=64,heads=4,dk=16,dv=16,ffn=128,chunk=8,window_max=16,
           window_train=(8,16),card_dim=64,k_ret=2,ret_rounds=2,cand_m=8,unit_cap=12,
           min_gap=3,fan=3,hl_base=2.0,pkm_layers=(2,5),pkm_sub=8,pkm_heads=2,pkm_k=4,pkm_dq=8)
m=LifeModel(cfg,voc.end_ids).eval().double()
for n in ("wq_res","age_b","sal_b","lvl_b","pq"): torch.nn.init.normal_(getattr(m,n).weight,std=0.5)
# 词嵌入：单位正交（内容匹配）
d=64; vocab_n=voc.size
E=np.eye(vocab_n,d)*1.0
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
# 写A层SWA为归纳头：Q=当前内容,K=前词内容,V=内容,wo直通→匹配前词复制后词
# 找A层
a_layers=[i for i,b in enumerate(m.blocks) if b.kind=="A"]
print("A层",a_layers)
blk=m.blocks[a_layers[0]]
swa=blk.mix
H=cfg.heads; dh=cfg.dk
# 归纳：wq=Identity(当前内容query), wk=Identity(前词key), wv=Identity, wo=Identity
# 注意力匹配当前词到历史同词，复制其后词。需prev-token偏移。
# 简化内容匹配头：wq/wk=I使同词高分，wv/wo=I复制
I=torch.eye(d,dtype=torch.float64)
swa.wq.weight.data=I[:H*dh,:d] if H*dh<=d else torch.eye(H*dh,d,dtype=torch.float64)
swa.wk.weight.data=swa.wq.weight.data.clone()
swa.wv.weight.data=torch.eye(H*cfg.dv,d,dtype=torch.float64)
swa.wo.weight.data=torch.eye(d,H*cfg.dv,dtype=torch.float64)
# 测试模式补全：a b c a → 应预测b（归纳复制）
def run(tokens):
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64)
    ctx=m.new_ctx(1,[lib],identity=[[tokens[:2],[tokens[-1]]]])
    with torch.no_grad():
        out=m(torch.tensor([tokens]),ctx,window=16)
    return out["logits"][0,-1]
c2i=voc.c2i
seq=[c2i['a'],c2i['b'],c2i['c'],c2i['a']]
lg=run(seq)
top=torch.topk(lg,3).indices.tolist()
print("序列 a b c a → 预测top3:",[voc.chars[t] if t<len(voc.chars) else str(t) for t in top])
print("归纳目标 b 排名:",int((lg>lg[c2i['b']]).sum())+1)
print("=> life归纳头思考：模式补全（思考基本动作）")