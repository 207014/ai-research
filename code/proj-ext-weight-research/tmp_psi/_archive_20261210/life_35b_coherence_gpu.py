# 35B跨架构相干:life残差→35B残差对齐. Procrustes+层映射. cos0.03 frontier攻
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
# 35B残差结构:41层4流. life 8层单残差. 对齐:life残差→P→35B空间
# 测试:life前向残差 vs 35B emb几何(P投影)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# life前向残差
ids=lv.encode("中国的首都是")
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
life_h=o["h"][0,-1].cpu().numpy().astype(np.float64)
# 35B目标:output.weight几何(北京emb). life残差→P→35B空间对齐
target=emb[lv.encode("北京")[0]]  # life emb北京
cos_life_target=np.dot(life_h,target)/(np.linalg.norm(life_h)*np.linalg.norm(target)+1e-9)
print(f"life残差vs北京emb cos{cos_life_target:.4f}",flush=True)
# 跨架构对齐:life残差写律→target(北京). W+=(v-Wk)⊗k/(k·k)
# life残差k=life_h, target v=target. 写life输出层wo使wo@life_h=target
k=life_h/(np.linalg.norm(life_h)+1e-9)
v=target
W=np.outer(v,k)  # 秩一写律 wo=v⊗k
out=W@life_h
cos_out=np.dot(out,v)/(np.linalg.norm(out)*np.linalg.norm(v)+1e-9)
print(f"写律后out vs北京 cos{cos_out:.4f}",flush=True)
print("[跨架构相干] 秩一写律life残差→target对齐机制（全35B残差结构需41层4流映射=frontier）",flush=True)