"""把语料关联写进 life 的 PKM。设计由推导得出:
- 半键 = 键的两个正交主成分块(前64维/次64维),信息独立
- 格子地址 = 两个半投影各自的 k-means 聚类号(512x512=262144 格)
- 干扰被 top-k=32 封顶,与 N 无关(FFN 是 √N)
零训练。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from dataclasses import replace
from life.model.config import S1
from life.model.memory import PKMemory
from life.model.vocab import BPEVocab

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE, HALF = 512, 8192, 40_000_000, 32, 64
CFG = replace(S1, pkm_sub=1024)
CLUSTERS, ITERATIONS = CFG.pkm_sub, 25


def stamp(label):
    print(f"{label} {time.time() - STARTED:.0f}s", flush=True)


vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
documents, chars = [], 0
with CORPUS.open("r", encoding="utf-8", errors="replace") as stream:
    for line in stream:
        text = json.loads(line)["text"]
        documents.append(text)
        chars += len(text)
        if chars >= CHAR_BUDGET:
            break
cut = int(len(documents) * 0.8)
tokenised = [vocab.encode(text) for text in documents]
train_ids = [ids for ids in tokenised[:cut] if len(ids) > 1]
held_ids = [ids for ids in tokenised[cut:] if len(ids) > 1]
train_gpu = torch.tensor(np.fromiter((token for ids in train_ids for token in ids), dtype=np.int64),
                         dtype=torch.long, device=DEVICE)
unigram = torch.zeros(vocab.size, device=DEVICE)
unigram.index_add_(0, train_gpu, torch.ones(train_gpu.numel(), device=DEVICE))
frequent = torch.topk(unigram, TOP_TOKENS).indices
slot = torch.full((vocab.size,), -1, dtype=torch.long, device=DEVICE)
slot[frequent] = torch.arange(TOP_TOKENS, device=DEVICE)
left, right = slot[train_gpu[:-1]], slot[train_gpu[1:]]
keep = (left >= 0) & (right >= 0)
cooc = torch.zeros(TOP_TOKENS * TOP_TOKENS, device=DEVICE)
cooc.index_add_(0, left[keep] * TOP_TOKENS + right[keep], torch.ones(int(keep.sum()), device=DEVICE))
cooc = cooc.reshape(TOP_TOKENS, TOP_TOKENS)
total, row_sum, col_sum = cooc.sum(), cooc.sum(1, keepdim=True), cooc.sum(0, keepdim=True)
ppmi = torch.clamp(torch.log(torch.clamp(cooc * total / (row_sum * col_sum + 1e-9), min=1e-9)), min=0.0)
best_right = torch.argmax(cooc, dim=1)
del train_gpu, left, right, keep, cooc

torch.manual_seed(0)
omega = torch.randn(TOP_TOKENS, D + OVERSAMPLE, device=DEVICE)
sample = ppmi @ omega
for _ in range(2):
    sample = ppmi @ (ppmi.T @ sample)
q, _ = torch.linalg.qr(sample)
small = (q.T @ ppmi) @ (ppmi.T @ q)
eigenvalues, eigenvectors = np.linalg.eigh(small.cpu().numpy().astype(np.float64))
order = np.argsort(eigenvalues)[::-1][:D]
singular = np.sqrt(np.maximum(eigenvalues[order], 1e-12))
vectors = (ppmi.T @ (q @ torch.tensor(eigenvectors[:, order], dtype=torch.float32,
                                      device=DEVICE))) / torch.tensor(singular, dtype=torch.float32, device=DEVICE)
embedding = torch.zeros(vocab.size, D, device=DEVICE)
embedding[frequent] = torch.nn.functional.normalize(vectors, dim=1)
stamp("statistics and embedding")

keys = embedding[frequent]
values = embedding[frequent[best_right]]
axes_d = torch.arange(D, device=DEVICE)
random0 = torch.randn(D, HALF, device=DEVICE)
random1 = torch.randn(D, HALF, device=DEVICE)
projection0 = torch.linalg.qr(random0)[0].T.contiguous()
projection1 = torch.linalg.qr(random1)[0].T.contiguous()
half0 = torch.nn.functional.normalize(keys @ projection0.T, dim=1)
half1 = torch.nn.functional.normalize(keys @ projection1.T, dim=1)


def kmeans(points, clusters, iterations):
    centres = points[torch.randperm(len(points), device=DEVICE)[:clusters]].clone()
    for _ in range(iterations):
        assign = torch.argmax(points @ centres.T, dim=1)
        for cluster in range(clusters):
            members = points[assign == cluster]
            if len(members):
                centres[cluster] = torch.nn.functional.normalize(members.mean(0), dim=0)
    return torch.argmax(points @ centres.T, dim=1), centres


row, row_centres = kmeans(half0, CLUSTERS, ITERATIONS)
col, col_centres = kmeans(half1, CLUSTERS, ITERATIONS)
cell = row * CLUSTERS + col
collisions = int(len(cell) - len(np.unique(cell.cpu().numpy())))
stamp(f"clustered rows/cols, collisions={collisions}")

wq = torch.zeros(CFG.pkm_heads * CFG.pkm_dq, D, device=DEVICE)
wq[:HALF] = projection0
wq[HALF:2 * HALF] = projection1
k1 = torch.full((CFG.pkm_heads, CFG.pkm_sub, HALF), -1.0, device=DEVICE)
k2 = torch.full((CFG.pkm_heads, CFG.pkm_sub, HALF), -1.0, device=DEVICE)
k1[0, :CLUSTERS] = row_centres
k2[0, :CLUSTERS] = col_centres
table = torch.zeros(CFG.pkm_sub ** 2, D, device=DEVICE)
table[cell] = values
values_embedding = torch.nn.Embedding(CFG.pkm_sub ** 2, D, _weight=table).to(DEVICE)
memory = PKMemory(CFG, values_embedding).to(DEVICE).eval()
memory.wq.weight.data.copy_(wq)
head_gate = torch.zeros(CFG.pkm_heads, D, device=DEVICE)
head_gate[0] = 0.0
head_gate[1:] = -30.0
memory.wg.weight.data.copy_(head_gate)
memory.wg.bias.data.zero_()
memory.k1.data.copy_(k1)
memory.k2.data.copy_(k2)
for name, tensor in (("k1", memory.k1.data), ("k2", memory.k2.data)):
    print(f"{name} dtype={tensor.dtype} shape={tuple(tensor.shape)} "
          f"contig={tensor.is_contiguous()} nan={bool(tensor.isnan().any())} "
          f"inf={bool(tensor.isinf().any())} min={float(tensor.min()):.3f} "
          f"max={float(tensor.max()):.3f} device={tensor.device}", flush=True)
norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)
stamp("PKM written")

hits, total = 0, 0
with torch.no_grad():
    for start in range(0, len(keys), 1024):
        batch = keys[start:start + 1024]
        idx, weights, _ = memory.lookup(norm(batch))
        read = (weights[..., None] * torch.nn.functional.embedding(
            idx.reshape(len(idx), -1), table).view(len(idx), CFG.pkm_heads, CFG.pkm_k, D)).sum(2)
        read = torch.nn.functional.normalize(read.sum(1), dim=1)
        predicted = torch.argmax(read @ embedding.T, dim=1)
        target = frequent[best_right][start:start + 1024]
        hits += int((predicted == target).sum())
        total += len(batch)
stamp(f"retrieval {hits}/{total}")

positions = [(ids[index], ids[index + 1]) for ids in held_ids for index in range(len(ids) - 1)]
written = {int(left_id): int(right_id) for left_id, right_id in zip(frequent.tolist(), frequent[best_right].tolist())}
covered = [(left_id, right_id) for left_id, right_id in positions if left_id in written]
capability = sum(1 for left_id, right_id in covered if written[left_id] == right_id) / max(len(covered), 1)
summary = {
    "question": "Do corpus associations written into life's PKM come back through life's own read path?",
    "device": str(DEVICE),
    "training": "none",
    "design": "cell = (kmeans cluster of half0, kmeans cluster of half1); half0/half1 are the first and second "
              "64 principal components of the key, so they carry independent information",
    "associations": int(len(keys)),
    "cells": int(CFG.pkm_sub ** 2),
    "collisions": collisions,
    "retrieval_accuracy": hits / total,
    "heldout_positions": len(positions),
    "coverage": len(covered) / len(positions),
    "bigram_top1_rate_on_covered": capability,
    "note": "retrieval_accuracy is whether life's PKM read returns the written value. "
            "bigram_top1_rate_on_covered is how often the written continuation is the token that actually "
            "follows in unseen documents, which is the ceiling of a bigram model, not a capability score.",
}
out = ROOT / "evidence_repair_20261206" / "corpus_associations_in_life_pkm.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
