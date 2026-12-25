"""数参数:life S1 现有规模 vs 源35B无损复现所需规模。只构造不前向。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\研究\life")
import torch
from life.model.config import S1
from life.model.model import LifeModel

model = LifeModel(S1, [0, 1])
total = sum(p.numel() for p in model.parameters())
by_kind = {}
for name, param in model.named_parameters():
    key = name.split(".")[0] if name.startswith("mem_values") else "blocks"
    by_kind[key] = by_kind.get(key, 0) + param.numel()

source_moe = 32_212_254_720          # 原理第十节：40层路由专家 gate/up/down 系数
source_gdn_state = 30 * 32 * 128 * 128
summary = {
    "life_s1_parameters": int(total),
    "life_s1_by_group": {k: int(v) for k, v in by_kind.items()},
    "life_s1_gdn_state_entries": 5 * 8 * 64 * 64,
    "source_moe_coefficients": source_moe,
    "source_gdn_state_entries": source_gdn_state,
    "ratio_source_moe_to_life_params": source_moe / total,
    "note": "Parameter count only, no forward pass. life S1 is 8 blocks d512; the source has 40 layers "
            "with 256 routed experts each. The ratio is the size multiple a lossless life would need.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\lossless_cost_scale.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
