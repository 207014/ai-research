"""通用积木集有多大?汇总所有已有转储的专家 firing,算前 K 个专家的覆盖率。
不穷举 10240,而是问:多少通用件覆盖大部分计算。"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\权重研究\reverse_35b")
_ARCH = Path(r"D:\权重研究_dump\old_activations_archive")  # 旧转储已移D(49号§5.3)
def _dd(name):
    d = ROOT / name
    return d if (d / "manifest.jsonl").exists() else _ARCH / name
_mt = ROOT / "multitask" if (ROOT / "multitask").exists() else _ARCH / "multitask"
SNAPSHOTS = [_dd("activations")] + sorted(_mt.glob("*")) + \
            [_dd(n) for n in ("activations_long2", "activations_long3", "activations_long4",
                                "activations_layers_all", "activations_manifold_long")]

counts = Counter()
per_layer = {}
used = 0
for snap in SNAPSHOTS:
    manifest = snap / "manifest.jsonl"
    if not manifest.is_dir() and manifest.exists():
        for line in manifest.open(encoding="utf-8"):
            row = json.loads(line)
            if not row["name"].startswith("ffn_moe_topk-"):
                continue
            layer = int(row["name"].split("-")[1])
            import numpy as np
            data = np.fromfile(snap / row["file"], dtype=np.float32).astype(np.int64).ravel()
            counts.update((layer, int(e)) for e in data)
            per_layer.setdefault(layer, Counter()).update(int(e) for e in data)
            used += 1

total = sum(counts.values())
coverage = {}
for K in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
    coverage[K] = sum(n for _, n in counts.most_common(K)) / total

summary = {
    "question": "How many general blocks cover most of the actual computation, across all captured inputs?",
    "routing_events": used,
    "total_selections": total,
    "distinct_experts_used": len(counts),
    "experts_available": 10240,
    "coverage_by_K": {str(k): v for k, v in coverage.items()},
    "note": "Each routing event selects 8 of 256 experts in one layer. Coverage is the share of all selections "
            "accounted for by the K most frequently selected experts globally.",
}
out = ROOT / "evidence_repair_20261206" / "general_block_coverage.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
