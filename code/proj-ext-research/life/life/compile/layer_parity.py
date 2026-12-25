"""逐层整链对拍：用源转储 hc_init 喂我们的 CompiledBlock（fp32 源权重），逐层 l_last rel。
定位整链自由跑偏低的实现根因（逐原语对但整链偏 = 协调 bug）。"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0, r"D:\研究\life")
from life.compile.compile_35b import make_cfg, src, compile_gdn, compile_swa, compile_hc, compile_moe, ATTN
from life.compile.model import CompiledModel
from life.model.moe import ExpertStore
from life.compile.compile_35b import INT8

DUMP = Path(r"D:\权重研究_dump\activations_native_20261208\prompt_001_dialogue_01")
rows = [json.loads(l) for l in (DUMP / "manifest.jsonl").open(encoding="utf-8")]
def get(n, occ=0):
    r = [x for x in rows if x["name"] == n][occ]
    return np.fromfile(DUMP / r["file"], dtype=np.float32).reshape(tuple(reversed(r["ne"]))).squeeze().astype(np.float64)
def rel(a, b): return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

cfg = make_cfg()
store = ExpertStore(INT8, list(range(40)), cache_slots=512)
m = CompiledModel(cfg, set(), expert_store=store).eval()
rep = {}
for L, blk in enumerate(m.blocks):
    compile_hc(blk.n1, L, "attn", rep); compile_hc(blk.n2, L, "ffn", rep)
    if blk.kind == "G": compile_gdn(blk, L, rep)
    else: compile_swa(blk, L, rep)
    compile_moe(blk, L, rep)
m.out_head.gamma.data = torch.from_numpy(src("output_hc_norm_weight").reshape(4, 2048))
from life.compile.compile_35b import _set_linear
_set_linear(m.out_head.down, src("output_hc_down_weight")); _set_linear(m.out_head.up, src("output_hc_up_weight"))

R = get("hc_init").reshape(-1, 4, 2048)
x = torch.from_numpy(R.reshape(1, -1, 8192)).float()
T = R.shape[0]
pos = torch.arange(T)[None]
rels = []
with torch.no_grad():
    for L, blk in enumerate(m.blocks):
        if blk.kind == "G":
            x, _ = blk(x, None)
        else:
            x, _ = blk(x, None, pos, 4096, None, None, None)
        lref = get(f"l_last-{L}").reshape(-1, 4, 2048)
        r = rel(x[0].numpy().reshape(-1, 4, 2048), lref)
        rels.append(r)
        print(f"L{L:2d} {blk.kind} l_last rel {r:.5f}", flush=True)
print("max rel:", max(rels), "L39 rel:", rels[-1])