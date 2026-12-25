"""开放生成验收（自身输出递推，非 teacher-forced）：held-out 前缀贪心续写，报原始字符串。
整链协调硬验收的一部分：说人话 + 知识 + 推理共存。CPU int8（与 retention 共存）或 GPU 间隙。"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0, r"D:\研究\life")
from life.compile.parity import load_compiled
from life.model.lib import TorchLibrary

OUT = Path(r"C:\权重研究\reverse_35b\self_arch_gen.json")
CKPT = r"D:\研究\life\checkpoints\compiled_35b_self\weights_int8.pt"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json")
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tk.decode(list(ids))
    if args.gpu:
        import torch_directml
        dev = torch_directml.device()
    else:
        dev = torch.device("cpu")
    m, cfg, store = load_compiled(CKPT, dev, int8=True)
    held = json.load(open(r"C:\权重研究\reverse_35b\native_heldout_20261208.json", encoding="utf-8"))[: args.limit]
    R = {"scope": "开放生成（自身递推）：自研架构编译身体", "samples": []}
    for hh in held:
        ids = enc(hh["text"])
        ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim)]); ctx.write = False
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            out = m(x, ctx, window=4096, opt={"backbone": True})
        cur = int(out["logits"][0, -1].argmax())
        new = []
        t0 = time.time()
        for _ in range(args.n):
            new.append(cur)
            xt = torch.tensor([[cur]], device=dev)
            with torch.no_grad():
                o = m(xt, ctx, window=4096, opt={"backbone": True})
            cur = int(o["logits"][0, -1].argmax())
        cont = dec(new)
        R["samples"].append({"id": hh["id"], "category": hh["category"], "prefix": hh["text"],
                             "continuation": cont, "seconds": round(time.time() - t0, 1)})
        print(f"{hh['id']}: {cont!r}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("artifact", OUT)


if __name__ == "__main__":
    main()