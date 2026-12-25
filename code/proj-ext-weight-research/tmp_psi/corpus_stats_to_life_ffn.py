"""机制验证:语料共现统计 -> 写律 -> life 真实 FFN -> 未见文本的下一个词预测。
零训练、不碰源模型输出。判据:①被覆盖位置上 life 前向是否取回统计指定的词;②整体是否超过一元基线。"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.model import FFN
from life.model.vocab import BPEVocab

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOTS = [Path(r"C:\权重研究"), Path(r"D:\研究")]
SKIP = {"node_modules", ".git", "build", "__pycache__", "reverse_35b", "psi_compiler_real",
        "evidence_repair_20261206", "archive", "evidence", "tmp_psi"}
D, H, ALPHA, TOP_PAIRS, TOP_TOKENS = 512, 1536, 5.0, 1536, 8192

vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
files = []
for root in ROOTS:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"} and not any(p in SKIP for p in path.parts):
            files.append(path)
files.sort()
heldout_files = set(files[::5])
train_text, heldout_text = [], []
for path in files:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        continue
    (heldout_text if path in heldout_files else train_text).append(text)
print(f"files {len(files)} train {len(train_text)} heldout {len(heldout_files)}", flush=True)

train_ids = [vocab.encode(text) for text in train_text]
held_ids = [vocab.encode(text) for text in heldout_text]
train_ids = [ids for ids in train_ids if len(ids) > 1]
held_ids = [ids for ids in held_ids if len(ids) > 1]
print(f"train tokens {sum(map(len, train_ids))} heldout tokens {sum(map(len, held_ids))} "
      f"vocab {vocab.size} {time.time() - STARTED:.0f}s", flush=True)

unigram = Counter(token for ids in train_ids for token in ids)
bigram = Counter()
for ids in train_ids:
    bigram.update(zip(ids[:-1], ids[1:]))
selected = bigram.most_common(TOP_PAIRS)
written = {left: right for (left, right), _ in selected}
frequent = [token for token, _ in unigram.most_common(TOP_TOKENS)]
slot = {token: index for index, token in enumerate(frequent)}

cooc = np.zeros((TOP_TOKENS, TOP_TOKENS), dtype=np.float32)
for ids in train_ids:
    for left, right in zip(ids[:-1], ids[1:]):
        i, j = slot.get(left), slot.get(right)
        if i is not None and j is not None:
            cooc[i, j] += 1.0
total = cooc.sum()
row_sum = cooc.sum(1, keepdims=True)
col_sum = cooc.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    ppmi = np.log(np.maximum(cooc * total / (row_sum * col_sum + 1e-9), 1e-9))
ppmi[ppmi < 0] = 0.0
_, _, vt = np.linalg.svd(ppmi, full_matrices=False)
basis = vt[:D]

embedding = np.zeros((vocab.size, D), dtype=np.float64)
for token, index in slot.items():
    embedding[token] = basis[index]
embedding /= (np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-9)


def gpu(array):
    return torch.tensor(np.array(array, copy=True), dtype=torch.float32, device=DEVICE)


norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)
ffn = FFN(D, H).to(DEVICE).eval()
gate = np.zeros((H, D))
up = np.zeros((H, D))
down = np.zeros((D, H))
for index, (left, right) in enumerate(written.items()):
    gate[index] = ALPHA * embedding[left]
    up[index] = ALPHA * embedding[left]
    down[:, index] = ALPHA * embedding[right]
ffn.w1.weight.data = gpu(gate)
ffn.w2.weight.data = gpu(up)
ffn.w3.weight.data = gpu(down)
head = gpu(embedding.astype(np.float32))

positions = [(ids[index], ids[index + 1]) for ids in held_ids for index in range(len(ids) - 1)]
covered = [(left, right) for left, right in positions if left in written]
print(f"heldout positions {len(positions)} covered {len(covered)}", flush=True)

hits, total_covered = 0, 0
for start in range(0, len(covered), 512):
    chunk = covered[start:start + 512]
    queries = np.stack([embedding[left] for left, _ in chunk])
    with torch.no_grad():
        hidden = ffn(norm(gpu(queries)))
        logits = hidden @ head.T
    predicted = torch.argmax(logits, dim=1).cpu().numpy()
    hits += int(sum(int(p) == right for p, (_, right) in zip(predicted, chunk)))
    total_covered += len(chunk)

most_common = unigram.most_common(1)[0][0]
baseline = sum(1 for _, right in positions if right == most_common) / len(positions)
accuracy_all = hits / len(positions)
summary = {
    "question": "Can corpus co-occurrence statistics, written into life's FFN, predict held-out text?",
    "device": str(DEVICE),
    "module": "life.model.model.FFN(d=512, h=1536) + RMSNorm, head tied to the written embedding table",
    "training": "none; statistics are counted from local text and written with the rank-one write law",
    "corpus": {"files": len(files), "train_files": len(train_text), "heldout_files": len(heldout_files),
               "train_tokens": int(sum(map(len, train_ids))), "heldout_tokens": int(sum(map(len, held_ids)))},
    "written_pairs": len(written),
    "heldout_positions": len(positions),
    "covered_positions": len(covered),
    "coverage": len(covered) / len(positions),
    "covered_accuracy_life_forward": hits / max(total_covered, 1),
    "overall_accuracy": accuracy_all,
    "unigram_baseline_accuracy": baseline,
    "note": "covered_accuracy tests the mechanism (does life's forward retrieve the statistically specified "
            "next token). overall_accuracy vs unigram_baseline tests whether the statistics carry signal. "
            "Local natural-language text is only about 10 MB and domain-narrow, so this is a mechanism "
            "check, not a general language ability result.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\corpus_stats_written_into_life_ffn.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
