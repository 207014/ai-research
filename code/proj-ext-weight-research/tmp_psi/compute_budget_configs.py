"""算力账(不是内存账):无损复现各配置每token的稠密计算量 vs 源35B。
内存占用不计入约束;只算每token实际执行的乘加。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.model import LifeModel

model = LifeModel(S1, [0, 1])
dense = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("mem_values"))
total = sum(p.numel() for p in model.parameters())
pkm_reads = len(S1.pkm_layers) * S1.pkm_heads * S1.pkm_k * S1.d

SOURCE_ACTIVE = 3_000_000_000      # Qwen4-35B-A3B: 3B active per token
SOURCE_TOTAL = 35_000_000_000


def flops(active):
    return 2 * active


def scale_dense(params_at_512, d):
    """Dense projections in life's blocks scale as d^2."""
    return params_at_512 * (d / 512) ** 2


configs = {
    "life_s1_now(d512,8块)": dense,
    "life(d2048,8块)": scale_dense(dense, 2048),
    "life(d2048,40块)": scale_dense(dense, 2048) * 40 / 8,
}
summary = {
    "criterion": "per-token dense compute; memory footprint is not a constraint",
    "life_s1_total_params": int(total),
    "life_s1_dense_params": int(dense),
    "life_s1_pkm_values_read_per_token": int(pkm_reads),
    "source_active_params_per_token": SOURCE_ACTIVE,
    "source_total_params": SOURCE_TOTAL,
    "configs": {
        name: {
            "dense_params_per_token": int(value),
            "flops_per_token": int(flops(value)),
            "relative_to_source": value / SOURCE_ACTIVE,
        }
        for name, value in configs.items()
    },
    "note": "Dense projections scale as d^2; the source is already sparse (3B active of 35B), so a lossless "
            "life that mirrors every layer costs about the same compute as the source. Any compute saving must "
            "come from not mirroring computation that capability does not need, not from smaller memory.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\compute_budget_configs.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
