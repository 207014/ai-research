"""补充验收：增量 vs 整段（连续思维状态接力）+ 反馈三臂（经历改变后果）。

int8 CPU 模型（省 RAM，与 retention 共存）。反馈可写子集 = 最后 4 层 + 共享专家的 fp32 delta。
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
from life.compile.int8 import int8ize, Int8Linear
from life.model.lib import TorchLibrary
from life.model.moe import ExpertStore
from life.run.sleep import upper_params, only_grad
from life.train.train import learn_step, make_opt

OUT = Path(r"C:\权重研究\reverse_35b\self_arch_extra.json")
CKPT = r"D:\研究\life\checkpoints\compiled_35b_self\weights_int8.pt"


def load(writable_last=0):
    cfg = make_cfg()
    store = ExpertStore(INT8, list(range(40)), cache_slots=300)
    from life.model.ple import EngramPLE
    import numpy as np
    ple = EngramPLE(cfg.d, cfg.res_streams)
    with torch.device("meta"):
        m = CompiledModel(cfg, set(), expert_store=store, ple=ple).eval()
    # int8 ckpt：先换 Int8Linear（meta）匹配 q/scale
    for blk in m.blocks:
        int8ize(blk.mix); int8ize(blk.n1); int8ize(blk.n2); int8ize(blk.ffn, skip=("router",))
    int8ize(m.out_head)
    m.ple_tab = np.load(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy", mmap_mode="r")
    d = torch.load(CKPT, weights_only=False, mmap=True)
    m.load_state_dict(d["model"], assign=True); del d
    m.emb = m.emb.cpu()
    # 可写 delta：最后 writable_last 层的 Int8Linear 加 fp32 delta
    if writable_last:
        for i, blk in enumerate(m.blocks):
            if i >= 40 - writable_last:
                for mod in blk.modules():
                    if isinstance(mod, Int8Linear):
                        mod.delta = torch.nn.Parameter(torch.zeros(mod.out_features, mod.in_features))
    m.mem_kv.cpu()
    for blk in m.blocks:
        if blk.kind == "A":
            blk.cross.cpu()
    return m, cfg, store


def bb(m, ids, ctx=None, window=4096):
    if ctx is None:
        ctx = m.new_ctx(1, [TorchLibrary(m.cfg.card_dim)]); ctx.write = False
    x = torch.tensor([ids])
    with torch.no_grad():
        out = m(x, ctx, window=window, opt={"backbone": True})
    return out, ctx


def main():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json")
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    R = {}
    m, cfg, store = load()
    # 1) 增量 vs 整段：整段一次前向 vs 分两段接力，末位 logits 应一致（连续思维状态正确）
    ids = enc("用户：我家猫喜欢吃什么？\n助手：猫通常喜欢吃")
    full, _ = bb(m, ids)
    ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim)]); ctx.write = False
    bb(m, ids[:10], ctx)
    inc, _ = bb(m, ids[10:], ctx)
    rel = float(np.linalg.norm(full["logits"][0, -1].numpy() - inc["logits"][0, -1].numpy()) /
                (np.linalg.norm(full["logits"][0, -1].numpy()) + 1e-12))
    R["incremental_vs_full"] = {"rel": rel, "top1_match": bool(full["logits"][0, -1].argmax() == inc["logits"][0, -1].argmax())}
    print("incremental rel:", rel, R["incremental_vs_full"]["top1_match"], flush=True)
    del m
    # 2) 反馈三臂（可写最后 4 层 delta）
    cases = [
        {"say": "我去商店", "ctx": "用户：你刚才去哪了？\n助手：",
         "bad": "。不对，你一直在家。", "good": "。对，你买了苹果。", "none": "。今天天气不错。"},
    ]
    R["feedback"] = []
    m2, _, _ = load(writable_last=4)      # 一次加载，三臂共用底座（省 RAM）
    # 只让最后4层的 delta 可写（反传图小，省 RAM）；其余冻结
    writable = []
    for i, blk in enumerate(m2.blocks):
        if i >= 36:
            for mod in blk.modules():
                if isinstance(mod, Int8Linear) and mod.delta is not None:
                    writable.append(mod.delta)
    for p in m2.parameters():
        p.requires_grad_(False)
    for p in writable:
        p.requires_grad_(True)
    opts = make_opt(m2, 1e-2, 0.0, writable)
    # 底座快照（参数 + 优化器状态），每臂学完回滚
    snap = {n: p.detach().clone() for n, p in m2.named_parameters() if p.requires_grad}
    snap_opt = [{id(p): {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}
                 for p, st in opt.state.items()} for opt in opts]
    def rollback():
        with torch.no_grad():
            for n, p in m2.named_parameters():
                if n in snap:
                    p.copy_(snap[n])
            for opt, so in zip(opts, snap_opt):
                opt.state.clear()
                for g in opt.param_groups:
                    for p in g["params"]:
                        if id(p) in so:
                            opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in so[id(p)].items()}
    for c in cases:
        ctx_ids = enc(c["ctx"]); say_ids = enc(c["say"])
        rec = {"say": c["say"], "arms": {}}
        for arm in ("bad", "good", "none"):
            rollback()
            def nll_of():
                seq = ctx_ids + say_ids
                x = torch.tensor([seq[:-1]]); y = torch.tensor([seq[1:]])
                cx = m2.new_ctx(1, [TorchLibrary(m2.cfg.card_dim)]); cx.write = False
                with torch.no_grad():
                    o = m2(x, cx, targets=y, window=4096, opt={"backbone": True})
                return float(o["nll"][0, len(ctx_ids) - 1:].mean())
            n0 = nll_of()
            seq = ctx_ids + say_ids + enc(c[arm])
            x = torch.tensor([seq[:-1]]); y = torch.tensor([seq[1:]])
            mask = torch.zeros_like(y, dtype=torch.bool)
            mask[0, len(ctx_ids) + len(say_ids) - 1:] = True
            for _ in range(1):
                cx = m2.new_ctx(1, [TorchLibrary(m2.cfg.card_dim)]); cx.write = False
                with torch.enable_grad():
                    o = m2(x, cx, targets=y, window=4096, opt={"backbone": True})
                    wt = mask.to(o["nll"].dtype)
                    loss = (o["nll"] * wt).sum() / wt.sum()
                    learn_step(m2, opts, loss, 1.0)
            n1 = nll_of()
            rec["arms"][arm] = {"nll_before": round(n0, 4), "nll_after": round(n1, 4),
                                "ratio": round(float(np.exp(n1 - n0)), 4)}
        R["feedback"].append(rec)
        print("feedback", rec, flush=True)
    R["feedback_holds"] = all(c["arms"]["bad"]["ratio"] > 1.0 and c["arms"]["none"]["ratio"] < 1.2 for c in R["feedback"])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("feedback_holds:", R["feedback_holds"], "artifact", OUT)


if __name__ == "__main__":
    main()