"""把已解析的 10240 个专家功能(读什么->写什么)当预制件,写进 life 的 PKM,考 life 能不能用。
不抓新数据、不数砖。用 complete_program.json + 已证的聚类寻址写入。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.memory import PKMemory

STARTED = time.time()
DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
D = 512
HALF = 64
SUB = 1024

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
program = json.loads((ROOT / "complete_program.json").read_text(encoding="utf-8"))

pairs = []
for layer, experts in program.items():
    for eid, info in experts.items():
        reads, writes = info.get("read", []), info.get("write", [])
        if not reads or not writes:
            continue
        r_ids, w_ids = lv.encode(reads[0]), lv.encode(writes[0])
        if len(r_ids) >= 1 and len(w_ids) >= 1:
            pairs.append((r_ids[0], w_ids[0], int(layer), int(eid)))
pairs = list(dict.fromkeys((r, w) for r, w, _, _ in pairs))
print(f"prefab pairs {len(pairs)} {time.time() - STARTED:.0f}s", flush=True)

keys = torch.tensor(emb[[r for r, _ in pairs]], dtype=torch.float32, device=DEV)
values = torch.tensor(emb[[w for _, w in pairs]], dtype=torch.float32, device=DEV)
keys = torch.nn.functional.normalize(keys, dim=1)
values = torch.nn.functional.normalize(values, dim=1)

torch.manual_seed(0)
proj0 = torch.linalg.qr(torch.randn(D, HALF, device=DEV))[0].T.contiguous()
proj1 = torch.linalg.qr(torch.randn(D, HALF, device=DEV))[0].T.contiguous()
half0 = torch.nn.functional.normalize(keys @ proj0.T, dim=1)
half1 = torch.nn.functional.normalize(keys @ proj1.T, dim=1)


def kmeans(points, clusters, iterations=25):
    centres = points[torch.randperm(len(points), device=DEV)[:clusters]].clone()
    for _ in range(iterations):
        assign = torch.argmax(points @ centres.T, dim=1)
        for cluster in range(clusters):
            members = points[assign == cluster]
            if len(members):
                centres[cluster] = torch.nn.functional.normalize(members.mean(0), dim=0)
    return torch.argmax(points @ centres.T, dim=1), centres


row, row_centres = kmeans(half0, SUB)
col, col_centres = kmeans(half1, SUB)
cell = row * SUB + col
collisions = int(len(cell) - len(np.unique(cell.cpu().numpy())))
print(f"collisions {collisions} {time.time() - STARTED:.0f}s", flush=True)

cfg = Config(vocab_size=lv.size, d=D, heads=1, dk=64, dv=64, ffn=512,
             pkm_layers=(5,), pkm_sub=SUB, pkm_heads=1, pkm_k=32, pkm_dq=128)
wq = torch.zeros(cfg.pkm_heads * cfg.pkm_dq, D, device=DEV)
wq[:HALF] = proj0
wq[HALF:2 * HALF] = proj1
k1 = torch.full((cfg.pkm_heads, SUB, HALF), -1.0, device=DEV)
k2 = torch.full((cfg.pkm_heads, SUB, HALF), -1.0, device=DEV)
k1[0] = row_centres
k2[0] = col_centres
table = torch.zeros(SUB * SUB, D, device=DEV)
table[cell] = values
values_embedding = torch.nn.Embedding(SUB * SUB, D, _weight=table).to(DEV)
memory = PKMemory(cfg, values_embedding).to(DEV).eval()
memory.wq.weight.data.copy_(wq)
memory.k1.data.copy_(k1)
memory.k2.data.copy_(k2)
head_gate = torch.zeros(cfg.pkm_heads, D, device=DEV)
memory.wg.weight.data.copy_(head_gate)
memory.wg.bias.data.zero_()
norm = torch.nn.RMSNorm(D).to(DEV)
norm.weight.data.fill_(1.0)
print(f"PKM written {time.time() - STARTED:.0f}s", flush=True)

embedding = torch.tensor(emb, dtype=torch.float32, device=DEV)
hits = 0
with torch.no_grad():
    for start in range(0, len(keys), 1024):
        batch = keys[start:start + 1024]
        idx, weights, _ = memory.lookup(norm(batch))
        read = (weights[..., None] * torch.nn.functional.embedding(
            idx.reshape(len(idx), -1), table).view(len(idx), cfg.pkm_heads, cfg.pkm_k, D)).sum(2)
        read = torch.nn.functional.normalize(read.sum(1), dim=1)
        predicted = torch.argmax(read @ embedding.T, dim=1)
        target = torch.tensor([w for _, w in pairs[start:start + 1024]], dtype=torch.long, device=DEV)
        hits += int((predicted == target).sum())
summary = {
    "question": "Can life use the 35B's parsed expert functions as prefabricated parts?",
    "training": "none",
    "source": "complete_program.json (10240 experts already parsed: read -> write)",
    "prefab_pairs": len(pairs),
    "collisions": collisions,
    "retrieval_accuracy": hits / len(pairs),
    "note": "Each pair is one expert's top read token -> top write token, mapped into life's vocabulary. "
            "Retrieval asks whether life's PKM returns the write token when given the read token.",
}
out = ROOT / "evidence_repair_20261206" / "expert_prefabs_in_life_pkm.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
