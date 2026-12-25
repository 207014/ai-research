# -*- coding: utf-8 -*-
"""大配置整套运行时验证 · 第1步：按 life_gen_massive1024_gpu.py 的构造方式在 CPU 重建骨架，
strict 加载 life_gen_massive1024.pt。输出骨架到 verify_large_skeleton.pt（仅本次验证用）。
只读 D:\研究\life；不写那里任何文件。"""
import sys, os, json, time, traceback
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I 下手动补脚本目录（仅本目录，非下载材料）
import numpy as np
import torch
torch.set_num_threads(4)
torch.set_default_dtype(torch.float32)
DT = torch.float32
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.model import LifeModel

CKPT = r"C:\权重研究\transfer_35b_9b\life_gen_massive1024.pt"
SKEL = r"C:\权重研究\tmp_psi\verify_large_skeleton.pt"
RES = r"C:\权重研究\reverse_35b\verify_runtime_large_load.json"

def main():
    t0 = time.time()
    torch.manual_seed(0)
    lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
    print(f"[vocab] size={lv.size} n_end_ids={len(lv.end_ids)}", flush=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    print(f"[ckpt] keys={list(ck.keys())} cfg={cfg}", flush=True)
    # 与构建脚本逐字相同的骨架修改（值随后全部被 checkpoint 覆盖；这里只为键/形状一致）
    torch.manual_seed(0)
    m = LifeModel(cfg, lv.end_ids).eval().float()
    H = 1; d = cfg.d; HD = cfg.dk
    for li in [0, 1, 2, 4, 6]:
        g = m.blocks[li].mix
        g.wb.bias = torch.nn.Parameter(torch.full((H,), -10.0, dtype=DT))
        g.A_log.data = torch.full((H,), -10.0, dtype=DT)
    swa3 = m.blocks[3].mix
    swa3.wq = torch.nn.Linear(d, HD, bias=True).float()
    swa3.wk = torch.nn.Linear(d, HD, bias=True).float()
    pkm = m.blocks[5].ffn
    pkm.w1 = torch.nn.Linear(d, d, bias=True).float()
    sd = ck["state_dict"]
    missing, unexpected = m.load_state_dict(sd, strict=True), None
    print(f"[load] strict OK: {missing}", flush=True)
    n_rand_check = sum(1 for k in sd if k.endswith(("wq.bias", "wk.bias", "w1.bias")) and "blocks" in k)
    print(f"[load] bias 键数(构建脚本替换产物)={n_rand_check}", flush=True)
    m.eval()
    torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "cfg": cfg}, SKEL,
               _use_new_zipfile_serialization=False)  # torch 2.4.1 Windows zip 写>2GB单张量损坏，走 legacy
    # 快速前向冒烟：一个短句
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=cfg.card_dim, dtype=DT)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    ids = lv.encode("今天天气很好。")
    with torch.no_grad():
        out = m(torch.tensor([ids]), ctx, window=128)
    lg = out["logits"][0, -1]
    top = torch.topk(lg, 5)
    res = {
        "ok": True, "seconds": round(time.time() - t0, 2),
        "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "vocab_size": lv.size, "strict_load": True,
        "n_params": m.param_count(), "n_state_keys": len(sd),
        "bias_keys": n_rand_check,
        "smoke_forward": {"input": "今天天气很好。", "n_ids": len(ids),
                          "top5": [[lv.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)]},
        "skeleton_path": SKEL,
    }
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    with open(RES, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res["smoke_forward"], ensure_ascii=False), flush=True)
    print(f"[done] {res['seconds']}s -> {RES}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        with open(RES, "w", encoding="utf-8") as f:
            json.dump({"ok": False, "error": traceback.format_exc()}, f, ensure_ascii=False, indent=1)
        sys.exit(1)