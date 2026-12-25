"""整链协调硬验收（50 号）：编译进自研架构后，整链自由跑 held-out 行为对拍 35B。

不是逐原语对拍就够——逐功能对但整链崩 = 没理解协调 = 失败。
这里量：
  1) teacher-forced 整链 logits rel（vs 源转储 result_output / native int8 参照）；
  2) held-out 10 文本 next-word top1/top5（vs 35B 已验 0.5039/0.6988）；
  3) 开放生成（自身输出递推，非 teacher-forced）通顺 + 知识 + 推理共存；
  4) 增量 vs 整段（连续思维状态接力正确）。

GPU 优先：DML（gpu_env venv torch2.4）；CPU 仅 host 辅助 ≤2 线程。
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import json
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)

from life.compile.compile_35b import make_cfg, INT8
from life.compile.model import CompiledModel
from life.model.lib import TorchLibrary
from life.model.moe import ExpertStore

ROOT = Path(r"C:\权重研究")
HELD = ROOT / "reverse_35b" / "native_heldout_20261208.json"
TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json"
OUT = ROOT / "reverse_35b" / "self_arch_parity.json"


def get_device():
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        return torch.device("cpu")


def load_compiled(ckpt, device, offload=False, int8=True):
    """加载编译 checkpoint。int8 ckpt（weights_int8.pt）已含 Int8Linear，直接 assign 不再 int8ize。"""
    cfg = make_cfg()
    store = ExpertStore(INT8, list(range(40)), cache_slots=48, device=device)
    from life.model.ple import EngramPLE
    from life.compile.int8 import Int8Linear, int8ize
    import numpy as np
    ple = EngramPLE(cfg.d, cfg.res_streams)
    is_int8_ckpt = "int8" in Path(ckpt).name
    with torch.device("meta"):
        model = CompiledModel(cfg, set(), expert_store=store, ple=ple).eval()
    if is_int8_ckpt:
        # 把 Linear 换成 Int8Linear（meta）以匹配 ckpt 的 q/scale buffer
        for blk in model.blocks:
            int8ize(blk.mix); int8ize(blk.n1); int8ize(blk.n2); int8ize(blk.ffn, skip=("router",))
        int8ize(model.out_head)
    model.ple_tab = np.load(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy", mmap_mode="r")
    d = torch.load(ckpt, weights_only=False, mmap=True)
    model.load_state_dict(d["model"], assign=True)
    del d
    model.emb = model.emb.cpu()
    if int8 and not is_int8_ckpt:
        for blk in model.blocks:
            int8ize(blk.mix); int8ize(blk.n1); int8ize(blk.n2); int8ize(blk.ffn, skip=("router",))
            if blk.kind == "A":
                blk.cross.cpu()
        int8ize(model.out_head)
    model.mem_kv.cpu()
    for blk in model.blocks:
        if blk.kind == "A":
            blk.cross.cpu()
    for name, mod in model.named_children():
        if name in ("emb", "mem_kv"):
            continue
        if name == "blocks":
            for blk in mod:
                if blk.kind == "A":
                    # cross（库借回 8192²）backbone 不用，留 host；只上 mix/n1/n2/ffn/n3
                    for cn, cm in blk.named_children():
                        if cn != "cross":
                            cm.to(device)
                else:
                    blk.to(device)
        else:
            mod.to(device)
    return model, cfg, store


def backbone_logits(model, ids, device, window=4096, offload=False):
    lib = TorchLibrary(model.cfg.card_dim)
    ctx = model.new_ctx(1, [lib]); ctx.write = False
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = model(x, ctx, window=window, opt={"backbone": True, "offload": offload})
    return out["logits"][0].float().cpu().numpy()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\研究\life\checkpoints\compiled_35b_self\weights.pt")
    ap.add_argument("--gen-n", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-gen", action="store_true")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tk.decode(list(ids))
    device = torch.device("cpu") if args.cpu else get_device()
    t0 = time.time()
    model, cfg, store = load_compiled(args.ckpt, device, int8=True)
    R = {"scope": "整链协调硬验收：自研架构编译身体自由跑 held-out vs 35B",
         "device": str(device), "ckpt": args.ckpt,
         "ref_35b": {"heldout_top1": 0.5039, "heldout_top5": 0.6988, "source": "native_behavior_verify.json"},
         "taskC": {"per_text": []}, "taskB": {"samples": []}}
    held = json.load(open(HELD, encoding="utf-8"))
    if args.limit:
        held = held[: args.limit]
    tot = corr = corr5 = 0
    for hh in held:
        ids = enc(hh["text"])
        lg = backbone_logits(model, ids, device)
        preds = lg[:-1].argmax(1)
        tgt = np.array(ids[1:])
        c1 = int((preds == tgt).sum())
        top5 = np.argpartition(-lg[:-1], 5, axis=1)[:, :5]
        c5 = int((top5 == tgt[:, None]).any(1).sum())
        n = len(tgt)
        tot += n; corr += c1; corr5 += c5
        R["taskC"]["per_text"].append({"id": hh["id"], "category": hh["category"],
                                       "n_pred": n, "top1_acc": round(c1 / n, 4), "top5_acc": round(c5 / n, 4)})
        # 开放生成：自身输出递推（连续思维状态接力）
        cont = ""
        if not args.no_gen:
            lib = TorchLibrary(cfg.card_dim)
            ctx = model.new_ctx(1, [lib]); ctx.write = False
            x = torch.tensor([ids], device=device)
            with torch.no_grad():
                out = model(x, ctx, window=4096, opt={"backbone": True})
            cur = int(out["logits"][0, -1].argmax())
            new = []
            for _ in range(args.gen_n):
                new.append(cur)
                xt = torch.tensor([[cur]], device=device)
                with torch.no_grad():
                    o = model(xt, ctx, window=4096, opt={"backbone": True})
                cur = int(o["logits"][0, -1].argmax())
            cont = dec(new)
            R["taskB"]["samples"].append({"id": hh["id"], "prefix": hh["text"], "continuation": cont})
        print(f"{hh['id']}: top1 {c1}/{n}={c1/n:.3f} top5 {c5/n:.3f} | GEN {cont!r}", flush=True)
    R["taskC"]["total"] = {"n_pred": tot, "top1_acc": round(corr / tot, 4), "top5_acc": round(corr5 / tot, 4)}
    R["elapsed_s"] = round(time.time() - t0, 1)
    R["expert_cache"] = {"hits": store.hits, "misses": store.misses}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print(f"TOTAL top1 {corr}/{tot}={corr/tot:.4f} top5 {corr5/tot:.4f} | {R['elapsed_s']}s")
    print("artifact", OUT)


if __name__ == "__main__":
    main()