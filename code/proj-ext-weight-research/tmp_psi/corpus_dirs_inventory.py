"""盘点 D:\语料 与 D:\语言能力语料 的现存内容:每个子目录大小、文件类型、样本文件名。
并标记哪些是模型生成/蒸馏数据(零训练约束下不可用)。"""
import json
from collections import Counter
from pathlib import Path

ROOTS = [Path(r"D:\语料"), Path(r"D:\语言能力语料")]
MODEL_GENERATED = {"bespoke_stratos", "chinese_r1_110k", "coig_cqia", "magpie_qwen2_zh", "medical_o1",
                   "mixture_of_thoughts", "numina_math", "opencode_reasoning", "openo1_sft",
                   "openthoughts_114k", "sharegpt_zh", "supenor_reasoning", "tulu3_sft", "cosmopedia_v2"}


def scan(root):
    entries = []
    for child in sorted(root.iterdir()):
        if child.is_file():
            entries.append({"name": child.name, "kind": "file", "bytes": child.stat().st_size})
            continue
        total, count, suffixes, samples = 0, 0, Counter(), []
        for path in child.rglob("*"):
            if not path.is_file():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            total += size
            count += 1
            suffixes[path.suffix.lower()] += 1
            if len(samples) < 4:
                samples.append(path.name)
        entries.append({"name": child.name, "kind": "dir", "bytes": total, "files": count,
                        "top_suffixes": dict(suffixes.most_common(5)), "samples": samples,
                        "model_generated": child.name.lower() in MODEL_GENERATED})
    return entries


report = {}
for root in ROOTS:
    if not root.exists():
        report[str(root)] = {"error": "missing"}
        continue
    entries = scan(root)
    report[str(root)] = {
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "entries": entries,
    }

summary = {
    "roots": report,
    "model_generated_folders_flagged": sorted(MODEL_GENERATED),
    "note": "Folders listed in _distill_audit.json are model-distilled SFT data and cosmopedia_v2 is "
            "synthetic; under the zero-training rule they must not be used to write weights. Only real "
            "text corpora are usable.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\corpus_dirs_inventory.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
for root, data in report.items():
    if "entries" not in data:
        print(root, data, flush=True)
        continue
    print(f"\n== {root} total {data['total_bytes'] / 1e9:.2f} GB", flush=True)
    for entry in data["entries"]:
        if entry["kind"] == "file":
            print(f"  file {entry['name']} {entry['bytes'] / 1e6:.1f} MB", flush=True)
        else:
            flag = " [MODEL-GENERATED: 不可用]" if entry.get("model_generated") else ""
            print(f"  dir  {entry['name']} {entry['bytes'] / 1e9:.2f} GB files={entry['files']} "
                  f"{entry['top_suffixes']}{flag}", flush=True)
print(f"\nartifact {out}", flush=True)
