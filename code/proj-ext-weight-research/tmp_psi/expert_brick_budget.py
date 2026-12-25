"""算砖数:单个输入路由选中的8个专家,其 firing 部分需要多少 15x15 PKM 仿射砖。
对照 life 每 token 64 砖预算。纯计算,用已提取权重+已有激活,不抓新数据。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_program import PsiProgram

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
BRICK = 15
BUDGET = 64

program = PsiProgram()
snapshot_dir = ROOT / "activations"
if not (snapshot_dir / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    snapshot_dir = Path(r"D:\权重研究_dump\old_activations_archive\activations")
rows = [json.loads(line) for line in (snapshot_dir / "manifest.jsonl").open(encoding="utf-8")]


def read(name, layer):
    row = next(row for row in rows if row["name"] == f"{name}-{layer}")
    data = np.fromfile(snapshot_dir / row["file"], dtype=np.float32).astype(np.float64)
    return data.reshape(tuple(reversed(row["ne"])))


results = []
for layer in (0, 8, 16, 24, 32, 38):
    block = program.load_layer(layer)
    weights = block["weights"]
    mixed = read("hc_mixed", layer).reshape(-1, 2048)
    routed = read("ffn_moe_topk", layer).reshape(-1, 8).astype(np.int64)
    for position in range(min(2, len(mixed))):
        x = mixed[position]
        selected = routed[position]
        gate = np.stack([np.asarray(weights["ffn_gate_exps_weight"][e]) for e in selected])
        up = np.stack([np.asarray(weights["ffn_up_exps_weight"][e]) for e in selected])
        g = gate @ x
        u = up @ x
        activation = (g / (1 + np.exp(-g))) * u
        peak = np.abs(activation).max(axis=1, keepdims=True)
        firing = np.abs(activation) > 0.05 * peak
        per_expert = firing.sum(axis=1)
        width_tiles = int(np.ceil(512 / BRICK))
        bricks = int(sum(3 * int(np.ceil(count / BRICK)) * width_tiles for count in per_expert))
        results.append({"layer": layer, "position": position,
                        "firing_channels": int(per_expert.sum()),
                        "firing_per_expert": per_expert.tolist(),
                        "bricks_needed": bricks, "budget": BUDGET, "fits": bricks <= BUDGET})
        print(f"L{layer} pos{position}: firing={int(per_expert.sum())} bricks={bricks} budget={BUDGET} "
              f"{'OK' if bricks <= BUDGET else 'OVER'}", flush=True)

summary = {
    "question": "How many 15x15 PKM affine bricks does one input's selected experts need, versus the 64-brick budget?",
    "brick_side": BRICK,
    "budget_per_token": BUDGET,
    "results": results,
    "note": "Firing threshold is 5% of each expert peak. Each firing channel needs its gate row, up row and down "
            "column moved, each a 512-wide vector, so bricks = 3 * ceil(firing/15) * ceil(512/15) per expert. "
            "The first version of this script divided the channel count by 225, which was wrong.",
}
out = ROOT / "evidence_repair_20261206" / "expert_brick_budget.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
