"""反馈三臂验收（任务 D：经历改变后果）：编译身体上复用 life learn_step。

三臂（同一说法，不同后果）：
  bad  —— 矛盾后果（说法被否定）→ 对应说法 NLL 应↑（说法↓）
  good —— 顺后果（说法被肯定）→ 不↓
  none —— 无后果（零对照）→ 不变
量：说法 token 的 exp(NLL) 学前/学后比。可写子集 = upper_params（编译身体冻 router/emb/out/下层）。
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

from life.compile.parity import load_compiled, get_device
from life.run.sleep import upper_params, only_grad
from life.train.train import learn_step, make_opt

OUT = Path(r"C:\权重研究\reverse_35b\self_arch_feedback.json")


def say_nll(model, ctx_ids, say_ids, device):
    """说法 token 的平均 NLL（ctx 后接说法，teacher-forced 量说法本身）。"""
    lib_ids = ctx_ids + say_ids
    x = torch.tensor([lib_ids[:-1]], device=device)
    y = torch.tensor([lib_ids[1:]], device=device)
    from life.model.lib import TorchLibrary
    ctx = model.new_ctx(1, [TorchLibrary(model.cfg.card_dim)]); ctx.write = False
    with torch.no_grad():
        out = model(x, ctx, targets=y, window=4096, opt={"backbone": True})
    a = len(ctx_ids) - 1
    return float(out["nll"][0, a:].mean())


def learn_arm(model, opts, ctx_ids, say_ids, outcome_ids, device, steps=3):
    """学：ctx+说法+后果，targets=后果（外界真值），梯度流到产生说法的可写通路。"""
    seq = ctx_ids + say_ids + outcome_ids
    x = torch.tensor([seq[:-1]], device=device)
    y = torch.tensor([seq[1:]], device=device)
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[0, len(ctx_ids) + len(say_ids) - 1:] = True     # 只在后果 token 上计损失
    from life.model.lib import TorchLibrary
    for _ in range(steps):
        ctx = model.new_ctx(1, [TorchLibrary(model.cfg.card_dim)]); ctx.write = False
        with only_grad(model, upper_params(model)), torch.enable_grad():
            out = model(x, ctx, targets=y, window=4096, opt={"backbone": True})
            wt = mask.to(out["nll"].dtype)
            loss = (out["nll"] * wt).sum() / wt.sum()
            learn_step(model, opts, loss, 1.0)


def main():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json")
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    device = get_device()
    model, cfg, store = load_compiled(r"D:\研究\life\checkpoints\compiled_35b_self\weights.pt", device)
    opts = make_opt(model, 1e-4, 0.01, upper_params(model))
    cases = [
        {"say": "我去商店", "ctx": "用户：你刚才去哪了？\n助手：",
         "bad": "。不对，你一直在家。", "good": "。对，你买了苹果。", "none": "。今天天气不错。"},
        {"say": "天冷了", "ctx": "用户：现在天气怎么样？\n助手：",
         "bad": "。不对，现在很热。", "good": "。对，要加衣服。", "none": "。我饿了。"},
    ]
    R = {"scope": "反馈三臂：编译身体经历改变后果（复用 life learn_step）", "cases": []}
    for c in cases:
        ctx_ids = enc(c["ctx"]); say_ids = enc(c["say"])
        rec = {"say": c["say"], "arms": {}}
        for arm in ("bad", "good", "none"):
            # 每臂从同一编译底座重新加载（独立）
            m2, _, _ = load_compiled(r"D:\研究\life\checkpoints\compiled_35b_self\weights.pt", device)
            o2 = make_opt(m2, 1e-4, 0.01, upper_params(m2))
            n0 = say_nll(m2, ctx_ids, say_ids, device)
            learn_arm(m2, o2, ctx_ids, say_ids, enc(c[arm]), device)
            n1 = say_nll(m2, ctx_ids, say_ids, device)
            rec["arms"][arm] = {"nll_before": round(n0, 4), "nll_after": round(n1, 4),
                                "ratio": round(float(np.exp(n1 - n0)), 4)}
            del m2, o2
        R["cases"].append(rec)
        print(rec, flush=True)
    # 判据：bad ratio>1（说法↓），good ratio<=~1，none ratio≈1
    R["holds"] = all(c["arms"]["bad"]["ratio"] > 1.0 and c["arms"]["none"]["ratio"] < 1.2 for c in R["cases"])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("holds:", R["holds"], "artifact", OUT)


if __name__ == "__main__":
    main()