#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读检查小梦 B0LM checkpoint；默认不分配 9GB 权重。

这个探针使用 ``map_location='meta'``，只检查 metadata、参数拓扑和形状。
传 ``--forward`` 时才会在 CPU mmap 加载权重并做一个极短前向；它仍不会写
checkpoint 或接管任何服务。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_CKPT = (
    r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth"
    r"\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
)
DEFAULT_IMPL = r"C:\AI\xiaomeng成品\实现"


def _shape_mismatch(ckpt_state: dict[str, Any], model_state: dict[str, Any]) -> dict[str, Any]:
    missing = sorted(k for k in model_state if k not in ckpt_state)
    unexpected = sorted(k for k in ckpt_state if k not in model_state)
    mismatch = {
        k: {"checkpoint": list(ckpt_state[k].shape), "model": list(model_state[k].shape)}
        for k in sorted(set(ckpt_state).intersection(model_state))
        if tuple(ckpt_state[k].shape) != tuple(model_state[k].shape)
    }
    return {"missing": missing, "unexpected": unexpected, "mismatch": mismatch}


def inspect(path: str, impl: str, do_forward: bool = False) -> dict[str, Any]:
    import torch

    sys.path.insert(0, impl)
    from lm_model import B0LM, CharTokenizer  # type: ignore

    t0 = time.time()
    ck = torch.load(path, map_location="meta", weights_only=True)
    state = ck.get("state") or {}
    cfg = dict(ck.get("cfg") or {})
    vocab = ck.get("vocab") or {}
    tok = CharTokenizer.from_dict(vocab)
    model = B0LM(tok, cfg=cfg, device="meta")
    topology = _shape_mismatch(state, model.state_dict())
    result: dict[str, Any] = {
        "path": os.path.abspath(path),
        "bytes": os.path.getsize(path),
        "cfg": cfg,
        "vocab_size": tok.vocab_size(),
        "state_keys": len(state),
        "model_param_count": int(model.param_count()),
        "checkpoint_param_count": int(
            sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))
        ),
        "step": ck.get("step"),
        "epoch": ck.get("epoch"),
        "main_loss": ck.get("main_loss"),
        "shape_check": {
            "missing": len(topology["missing"]),
            "unexpected": len(topology["unexpected"]),
            "mismatch": len(topology["mismatch"]),
        },
        "metadata_seconds": round(time.time() - t0, 3),
    }

    if do_forward:
        # Release the meta checkpoint before mapping CPU tensors.
        del ck, state, model
        ck_cpu = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        tok_cpu = CharTokenizer.from_dict(ck_cpu["vocab"])
        model_cpu = B0LM(tok_cpu, cfg=dict(ck_cpu["cfg"]), device="cpu")
        missing, unexpected = model_cpu.load_state_dict(ck_cpu["state"], strict=False)
        model_cpu.eval()
        ids = [tok_cpu.bos_id()] + tok_cpu.encode("你好")
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits = model_cpu(x)
        result["forward"] = {
            "shape": list(logits.shape),
            "finite": bool(torch.isfinite(logits).all().item()),
            "missing": len(missing),
            "unexpected": len(unexpected),
            "seconds": round(time.time() - t0, 3),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--implementation", default=DEFAULT_IMPL)
    parser.add_argument("--forward", action="store_true", help="also run a CPU mmap forward probe")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.checkpoint, args.implementation, args.forward), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
