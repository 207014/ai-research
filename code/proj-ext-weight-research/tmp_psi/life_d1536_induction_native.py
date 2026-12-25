# 主线：把已证归纳思考电路(A B C A→B, ICL核心)放大到d1536，接life原生tied logits。
# life自己的前向生成答案，非外挂read_O解码器、非宿主chain循环。判据=未见新序列原生top1。GPU。
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel

DEV = torch_directml.device()
if DEV.type == "cpu": raise RuntimeError("GPU required")
DT = torch.float32
D = 1536; HD = 1536; H = 1
A = slice(0, 384); B = slice(384, 768); O = slice(768, 1152); P = slice(1152, 1536)

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
bundle = r"C:\权重研究\transfer_35b_9b\token_io_d1536_20261207"
inp = np.load(bundle + r"\input_directions.npy").astype(np.float64)
lids = np.load(bundle + r"\life_ids.npy")
sem = np.zeros((lv.size, D)); sem[lids] = inp
semA = sem[:, :384]
semA = semA / (np.linalg.norm(semA, axis=1, keepdims=True) + 1e-9)
E = np.zeros((lv.size, D))
E[:, A] = semA * 2.0
E[:, O] = semA * 2.0          # 原生tied head从O区读：emb[:,O]=语义坐标 ⇒ h[O]·emb[t,O]在t=答案时最大

cfg = Config(vocab_size=lv.size, d=D, heads=H, dk=HD, dv=HD, ffn=512, card_dim=D, chunk=8,
             window_max=128, pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
T = lambda a: torch.tensor(np.asarray(a), dtype=DT, device=DEV)
m.emb.weight.data = T(E)
m.fnorm.weight.data = torch.ones(D, dtype=DT, device=DEV)
for li in (0, 1, 2, 4, 5, 6):
    g = m.blocks[li].mix
    g.wo.weight.data.zero_(); g.wb.weight.data.zero_()
    g.wb.bias = torch.nn.Parameter(torch.full((H,), -10.0, dtype=DT, device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data = torch.full((H,), -10.0, dtype=DT, device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
for blk in m.blocks:
    if hasattr(blk.ffn, "w3"): blk.ffn.w3.weight.data.zero_()

F = 50.0 * np.sqrt(HD); half = HD // 2
freqs = 10000.0 ** (-np.arange(half) / half)
c = np.ones(HD) * 0.5; Rc = np.zeros(HD)
for i in range(half):
    co, si = np.cos(freqs[i]), np.sin(freqs[i])
    Rc[i] = co * c[i] - si * c[i + half]; Rc[i + half] = si * c[i] + co * c[i + half]
# A3 prev-token：位置移位写B缓冲
s3 = m.blocks[3].mix
s3.wq = torch.nn.Linear(D, HD, bias=True).to(DT).to(DEV)
s3.wk = torch.nn.Linear(D, HD, bias=True).to(DT).to(DEV)
s3.wq.weight.data.zero_(); s3.wk.weight.data.zero_()
s3.wq.bias.data = T(c * 3.0 * F); s3.wk.bias.data = T(Rc * 3.0 * F)
WV = np.zeros((HD, D)); WO = np.zeros((D, HD))
WV[A, A] = np.eye(384); WO[B, A] = np.eye(384)
s3.wv.weight.data = T(WV); s3.wo.weight.data = T(WO)
s3.sink_k.data.zero_(); s3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:384] = 3.0
# A7 归纳：当前A匹配B缓冲→复制答案A内容到O区
s7 = m.blocks[7].mix
WQ = np.zeros((HD, D)); WK = np.zeros((HD, D)); WV7 = np.zeros((HD, D)); WO7 = np.zeros((D, HD))
WQ[A, A] = np.eye(384); WK[A, B] = np.eye(384); WV7[A, A] = np.eye(384); WO7[O, A] = np.eye(384)
s7.wq.weight.data = T(WQ * F); s7.wk.weight.data = T(WK * F)
s7.wv.weight.data = T(WV7); s7.wo.weight.data = T(WO7)
s7.sink_k.data.zero_(); s7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:768] = 5.0
# 近因数学确定：置零快速旋转对
d_max = 30
cut = int(np.ceil(np.log(1 / (np.pi / (2 * d_max + 1))) / np.log(10000.0) * half))
keep = np.ones(HD, dtype=bool); keep[:cut] = False; keep[half:half + cut] = False
kt = torch.tensor(~keep, device=DEV)
s7.wq.weight.data[kt] = 0.0; s7.wk.weight.data[kt] = 0.0

def native_top1(ids):
    lib = TorchLibrary(card_dim=D, dtype=DT, device=DEV); ctx = m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = m(torch.tensor([ids], device=DEV, dtype=torch.long), ctx, window=128)
    return int(o["logits"][0, -1].argmax().item())   # 原生tied logits

# 未见新序列归纳：随机选内容词token，构造 A B C A → 应原生生成 B
rs = np.random.default_rng(7)
content = [i for i in range(286, lv.size) if np.linalg.norm(semA[i]) > 0.5]
ok = 0; trials = 40; rows = []
for _ in range(trials):
    a, b, cc = rs.choice(content, 3, replace=False).tolist()
    pred = native_top1([a, b, cc, a])
    good = pred == b; ok += good
    rows.append((lv.decode([a]), lv.decode([b]), lv.decode([cc]), lv.decode([pred]), good))
for a, b, cc, p, good in rows[:15]:
    print(f"  [{a} {b} {cc} {a}]→{p} (期{b}) {'OK' if good else 'XX'}", flush=True)
print(f"[d1536原生归纳思考] 未见新序列 {ok}/{trials}", flush=True)
torch.save(dict(cfg=cfg, state={k: v.detach().cpu() for k, v in m.state_dict().items()},
                regions=dict(A=[0, 384], B=[384, 768], O=[768, 1152], P=[1152, 1536]), d=D, rope_cut=cut,
                design="d1536 native induction thinking; native tied-logits readout; no external decoder/host loop"),
           r"C:\权重研究\transfer_35b_9b\life_d1536_induction_native.pt", _use_new_zipfile_serialization=False)
print("saved life_d1536_induction_native.pt", flush=True)
