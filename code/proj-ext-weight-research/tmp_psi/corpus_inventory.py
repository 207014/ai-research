"""盘点本地可用语料:按类型统计字节数,决定关联统计的规模上限。"""
import json
from pathlib import Path

ROOTS = [Path(r"C:\权重研究"), Path(r"D:\研究"), Path(r"C:\aimodels\llama.cpp")]
TEXT = {".md", ".txt", ".py", ".cpp", ".h", ".hpp", ".json", ".yaml", ".yml", ".csv", ".c", ".cc"}
SKIP = {"node_modules", ".git", "build", "__pycache__", "reverse_35b", "psi_compiler_real", "evidence_repair_20261206"}

totals, biggest = {}, []
for root in ROOTS:
    if not root.exists():
        continue
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT:
            continue
        if any(part in SKIP for part in path.parts):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        totals[path.suffix.lower()] = totals.get(path.suffix.lower(), 0) + size
        biggest.append((size, str(path)))

biggest.sort(reverse=True)
summary = {
    "roots": [str(root) for root in ROOTS],
    "bytes_by_suffix": dict(sorted(totals.items(), key=lambda item: -item[1])),
    "total_bytes": sum(totals.values()),
    "largest_files": [[size, path] for size, path in biggest[:15]],
    "note": "Inventory only; no content read. Excludes build outputs and dumped tensor directories.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\corpus_inventory.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
