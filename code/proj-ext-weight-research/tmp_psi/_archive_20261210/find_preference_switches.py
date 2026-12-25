"""在已算出的 64 个方向里找「偏好开关」:去掉它整体 KL 小,且它偏好的词语义连贯。
纯计算,用已有的方向与 3 个隐状态,不跑模型。"""
import json
import re
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
EV = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
DUMP = Path(r"C:\权重研究\reverse_35b\head_ablation_local")

head = np.load(WT / "output_weight.npy").astype(np.float64)
directions = np.load(EV / "output_head_directions.npz")["directions"]
singular = np.load(EV / "output_head_directions.npz")["singular"]
structure = json.loads((EV / "output_head_structure.json").read_text(encoding="utf-8"))

hiddens = []
for index in range(3):
    manifest = DUMP / f"p{index}" / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    row = next(row for row in rows if row["name"] == "result_norm")
    data = np.fromfile(DUMP / f"p{index}" / row["file"], dtype=np.float32).astype(np.float64)
    hiddens.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1))


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def category(token):
    if re.search(r"[*_#`>\[\]{}()]", token):
        return "format"
    if re.fullmatch(r"[\s\W]+", token):
        return "punct"
    if re.search(r"[一-鿿]", token):
        return "cjk"
    if re.fullmatch(r"[A-Za-z]+", token.strip()):
        return "alpha"
    return "other"


full = [softmax(head @ h) for h in hiddens]
records = []
for index in range(directions.shape[1]):
    d = directions[:, index]
    kls, drops = [], []
    ids = structure["directions"][index]["top_token_ids"]
    for h, p in zip(hiddens, full):
        q = softmax(head @ (h - (h @ d) * d))
        kls.append(float(np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300)))))
        drops.append(float(abs(q[ids].sum() - p[ids].sum()) / max(p[ids].sum(), 1e-12)))
    tokens = structure["directions"][index].get("top_tokens", [])
    cats = [category(t) for t in tokens]
    dominant = max(set(cats), key=cats.count) if cats else "none"
    records.append({
        "rank": index,
        "energy_share": float(singular[index] ** 2 / (singular ** 2).sum()),
        "mean_kl": float(np.mean(kls)),
        "mean_target_change": float(np.mean(drops)),
        "dominant_category": dominant,
        "category_purity": cats.count(dominant) / len(cats) if cats else 0,
        "top_tokens": tokens[:6],
    })

switches = [r for r in records if r["mean_kl"] < 0.05 and r["category_purity"] >= 0.6]
switches.sort(key=lambda r: -r["mean_target_change"])
summary = {
    "question": "Which output-head directions are targeted preference switches (small global KL, coherent token set)?",
    "criteria": {"max_mean_kl": 0.05, "min_category_purity": 0.6},
    "candidates": switches,
    "all_directions": records,
    "note": "Computed from the already-decomposed directions and three captured hidden states; no model run. "
            "A preference switch must change its own tokens a lot while leaving the rest of the distribution alone.",
}
out = EV / "preference_switch_candidates.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"candidates {len(switches)}", flush=True)
for r in switches[:10]:
    print(f"  rank{r['rank']} kl={r['mean_kl']:.4f} change={r['mean_target_change']:.2f} "
          f"cat={r['dominant_category']}({r['category_purity']:.2f}) {r['top_tokens']}", flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
