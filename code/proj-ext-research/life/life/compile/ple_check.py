"""PLE 注入对拍 + 整链前 6 层（含 PLE）vs 源转储。只建前 6 块省 RAM。"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, json, re
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0, r"D:\研究\life")
from life.compile.compile_35b import make_cfg, src, compile_gdn, compile_swa, compile_hc, compile_moe, INT8, _set_linear
from life.compile.model import CompiledBlock
from life.model.moe import ExpertStore
from life.model.ple import EngramPLE, ple_emb

DUMP = Path(r"D:\权重研究_dump\activations_native_20261208\prompt_001_dialogue_01")
rows = [json.loads(l) for l in (DUMP / "manifest.jsonl").open(encoding="utf-8")]
def get(n, occ=0):
    r = [x for x in rows if x["name"] == n][occ]
    return np.fromfile(DUMP / r["file"], dtype=np.float32).reshape(tuple(reversed(r["ne"]))).squeeze().astype(np.float64)
def rel(a, b): return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
s = (DUMP / "stderr.log").read_text(encoding="utf-8", errors="replace")
i = s.find("number of input tokens"); n = int(re.search(r"number of input tokens = (\d+)", s[i:i+80]).group(1))
ids = [int(m) for m in re.findall(r"I\s+(\d+)\s*\n", s[i:i+20000])][:n]

cfg = make_cfg()
store = ExpertStore(INT8, list(range(6)), cache_slots=256)
blocks = []
for L in range(6):
    k = cfg.pattern[L]
    from life.model.moe import SparseMoE
    ffn = SparseMoE(2048, 256, k=8, ffn_sh=512, store=store, layer=L)
    blk = CompiledBlock(cfg, k, (cfg.hl_base, cfg.hl_base ** 2), ffn).eval()
    rep = {}
    compile_hc(blk.n1, L, "attn", rep); compile_hc(blk.n2, L, "ffn", rep)
    if k == "G": compile_gdn(blk, L, rep)
    else: compile_swa(blk, L, rep)
    compile_moe(blk, L, rep)
    blocks.append(blk)
ple = EngramPLE(2048, 4).eval()
_set_linear(ple.key, src("blk_1_ple_key_weight")); _set_linear(ple.value, src("blk_1_ple_value_weight"))
ple.norm_key.data = torch.from_numpy(src("blk_1_ple_norm_key_weight").reshape(4, 2048))
ple.norm_query.data = torch.from_numpy(src("blk_1_ple_norm_query_weight").reshape(4, 2048))
ple.norm_conv.data = torch.from_numpy(src("blk_1_ple_norm_conv_weight").reshape(4, 2048))
ple.conv.data = torch.from_numpy(src("blk_1_ple_conv1d_weight"))
tab = np.load(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy", mmap_mode="r")
pe = ple_emb([], ids, tab)
R = get("hc_init").reshape(-1, 4, 2048)
x = torch.from_numpy(R.reshape(1, -1, 8192)).float()
T = R.shape[0]; pos = torch.arange(T)[None]
hist = torch.zeros(1, ple.hist, 8192)
with torch.no_grad():
    for L, blk in enumerate(blocks):
        if L == 1:
            x, hist = ple(x, torch.from_numpy(pe)[None].float(), hist)
        if blk.kind == "G": x, _ = blk(x, None)
        else: x, _ = blk(x, None, pos, 4096, None, None, None)
        lref = get(f"l_last-{L}").reshape(-1, 4, 2048)
        print(f"L{L} {blk.kind} rel {rel(x[0].numpy().reshape(-1,4,2048), lref):.5f}", flush=True)