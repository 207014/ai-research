"""生成器规模化:从真实语料自动编三元组关联进 life PKM,测编译规模与取回率。
不用手写:统计(词A,词B)->下一词C,键=A、B嵌入叠加,值=C嵌入,由聚类寻址自动落格。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.config import Config, S1
from life.model.memory import PKMemory
from life.model.vocab import BPEVocab

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE, HALF = 512, 8192, 40_000_000, 32, 64
SUB = 1024
CFG = Config(vocab_size=32284, d=D, heads=1, dk=64, dv=64, ffn=512,
             pkm_layers=(5,), pkm_sub=SUB, pkm_heads=1, pkm_k=32, pkm_dq=128)


def stamp(label):
    print(f"{label} {time.time() - STARTED:.0f}s", flush=True)


vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
CFG.vocab_size = vocab.size
documents, chars = [], 0
with CORPUS.open("r", encoding="utf-8", errors="replace") as stream:
    for line in stream:
        text = json.loads(line)["text"]
        documents.append(text)
        chars += len(text)
        if chars >= CHAR_BUDGET:
            break
tokenised = [vocab.encode(text) for text in documents]
ids = [seq for seq in tokenised if len(seq) > 2]
flat = np.fromiter((t for seq in ids for t in seq), dtype=np.int64)
stamp(f"corpus tokens {len(flat)}")

gpu = torch.tensor(flat, dtype=torch.long, device=DEVICE)
unigram = torch.zeros(vocab.size, device=DEVICE)
unigram.index_add_(0, gpu, torch.ones(gpu.numel(), device=DEVICE))
frequent = torch.topk(unigram, TOP_TOKENS).indices
slot = torch.full((vocab.size,), -1, dtype=torch.long, device=DEVICE)
slot[frequent] = torch.arange(TOP_TOKENS, device=DEVICE)

# Trigram counts: (a, b) -> c. Key = a+b in embedding space, value = c.
a, b, c = slot[gpu[:-2]], slot[gpu[1:-1]], slot[gpu[2:]]
keep = (a >= 0) & (b >= 0) & (c >= 0)
pair = a[keep] * TOP_TOKENS + b[keep]
code = pair * TOP_TOKENS + c[keep]
sorted_code, _ = torch.sort(code)
boundary = torch.ones_like(sorted_code, dtype=torch.bool)
boundary[1:] = sorted_code[1:] != sorted_code[:-1]
unique = sorted_code[boundary]
run_id = (torch.cumsum(boundary.to(torch.int32), 0) - 1).to(torch.int64)
counts = torch.bincount(run_id.cpu(), minlength=int(unique.numel())).to(DEVICE)
del sorted_code, boundary, run_id
stamp(f"distinct trigrams {int(unique.numel())}")

# Embedding: PPMI over bigrams among frequent tokens, then top-512.
pair_all = slot[gpu[:-1]] * TOP_TOKENS + slot[gpu[1:]]
valid = (slot[gpu[:-1]] >= 0) & (slot[gpu[1:]] >= 0)
cooc = torch.zeros(TOP_TOKENS * TOP_TOKENS, device=DEVICE)
cooc.index_add_(0, pair_all[valid], torch.ones(int(valid.sum()), device=DEVICE))
cooc = cooc.reshape(TOP_TOKENS, TOP_TOKENS)
total, row_sum, col_sum = cooc.sum(), cooc.sum(1, keepdim=True), cooc.sum(0, keepdim=True)
ppmi = torch.clamp(torch.log(torch.clamp(cooc * total / (row_sum * col_sum + 1e-9), min=1e-9)), min=0.0)
del cooc
torch.manual_seed(0)
omega = torch.randn(TOP_TOKENS, D + OVERSAMPLE, device=DEVICE)
sample = ppmi @ omega
for _ in range(2):
    sample = ppmi @ (ppmi.T @ sample)
q, _ = torch.linalg.qr(sample)
small = (q.T @ ppmi) @ (ppmi.T @ q)
ev, evec = np.linalg.eigh(small.cpu().numpy().astype(np.float64))
order = np.argsort(ev)[::-1][:D]
sing = np.sqrt(np.maximum(ev[order], 1e-12))
vectors = (ppmi.T @ (q @ torch.tensor(evec[:, order], dtype=torch.float32, device=DEVICE))) / \
          torch.tensor(sing, dtype=torch.float32, device=DEVICE)
embedding = torch.zeros(vocab.size, D, device=DEVICE)
embedding[frequent] = torch.nn.functional.normalize(vectors, dim=1)
del ppmi, sample, small
stamp("embedding ready")

proj0 = torch.linalg.qr(torch.randn(D, HALF, device=DEVICE))[0].T.contiguous()
proj1 = torch.linalg.qr(torch.randn(D, HALF, device=DEVICE))[0].T.contiguous()
results = []
for cap in (10_000, 50_000, 200_000):
    take = min(cap, int(counts.numel()))
    print(f"scale N={take} (counts {counts.numel()}, unique {unique.numel()})", flush=True)
    top = torch.topk(counts, take)
    selected = unique[top.indices]
    left = frequent[selected // (TOP_TOKENS * TOP_TOKENS)]
    middle = frequent[(selected // TOP_TOKENS) % TOP_TOKENS]
    right = frequent[selected % TOP_TOKENS]
    keys = torch.nn.functional.normalize(embedding[left] + embedding[middle], dim=1)
    values = embedding[right]
    half0 = torch.nn.functional.normalize(keys @ proj0.T, dim=1)
    half1 = torch.nn.functional.normalize(keys @ proj1.T, dim=1)

    def kmeans(points, clusters, iterations=15):
        cent = points[torch.randperm(len(points), device=DEVICE)[:clusters]].clone()
        for _ in range(iterations):
            assign = torch.argmax(points @ cent.T, dim=1)
            sums = torch.zeros(clusters, points.shape[1], device=DEVICE)
            cnt = torch.zeros(clusters, device=DEVICE)
            sums.index_add_(0, assign, points)
            cnt.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
            cent = torch.nn.functional.normalize(sums / cnt.clamp_min(1.0)[:, None], dim=1)
        return torch.argmax(points @ cent.T, dim=1), cent

    row, row_c = kmeans(half0, SUB)
    col, col_c = kmeans(half1, SUB)
    cell = row * SUB + col
    collisions = int(len(cell) - len(np.unique(cell.cpu().numpy())))
    wq = torch.zeros(CFG.pkm_heads * CFG.pkm_dq, D, device=DEVICE)
    wq[:HALF], wq[HALF:2 * HALF] = proj0, proj1
    k1 = torch.full((CFG.pkm_heads, SUB, HALF), -1.0, device=DEVICE)
    k2 = torch.full((CFG.pkm_heads, SUB, HALF), -1.0, device=DEVICE)
    k1[0], k2[0] = row_c, col_c
    table = torch.zeros(SUB * SUB, D, device=DEVICE)
    table[cell] = values
    values_embedding = torch.nn.Embedding(SUB * SUB, D, _weight=table).to(DEVICE)
    memory = PKMemory(CFG, values_embedding).to(DEVICE).eval()
    memory.wq.weight.data.copy_(wq)
    memory.k1.data.copy_(k1)
    memory.k2.data.copy_(k2)
    memory.wg.weight.data.zero_()
    memory.wg.bias.data.zero_()
    norm = torch.nn.RMSNorm(D).to(DEVICE)
    norm.weight.data.fill_(1.0)
    hits = 0
    with torch.no_grad():
        for start in range(0, len(keys), 2048):
            batch = keys[start:start + 2048]
            idx, weights, _ = memory.lookup(norm(batch))
            read = (weights[..., None] * torch.nn.functional.embedding(
                idx.reshape(len(idx), -1), table).view(len(idx), CFG.pkm_heads, CFG.pkm_k, D)).sum(2)
            read = torch.nn.functional.normalize(read.sum(1), dim=1)
            predicted = torch.argmax(read @ embedding.T, dim=1)
            hits += int((predicted == right[start:start + 2048]).sum())
    record = {"associations": take, "collisions": collisions, "collision_rate": collisions / take,
              "retrieval_accuracy": hits / take}
    results.append(record)
    print(f"N={take} collisions={collisions} ({collisions / take * 100:.1f}%) "
          f"retrieval={hits / take * 100:.1f}% {time.time() - STARTED:.0f}s", flush=True)
    del memory, values_embedding, table, keys, values

summary = {
    "question": "Can the generator compile corpus trigram associations into life at scale, automatically?",
    "training": "none",
    "source": "zh_clean trigrams (a,b)->c; key = emb[a]+emb[b], value = emb[c]",
    "cells": SUB * SUB, "results": results,
    "note": "Associations are compiled from counted statistics with the proven clustering addressing; "
            "no per-item hand-writing. Retrieval asks whether life returns the specified next token.",
}
out = ROOT / "evidence_repair_20261206" / "generator_scale_trigrams.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
