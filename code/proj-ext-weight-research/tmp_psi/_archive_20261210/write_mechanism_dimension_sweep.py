"""诊断:机制准确率为何只有39.6%。扫维度 d=512/1024/2048,并量每档键的重叠度。
键=PPMI-SVD 词向量,写 8192 条一对一关联进 life FFN(d,32768),量 life 前向是否取回统计指定的词。"""
import json
import sys
import time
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
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
H, ALPHA, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE, PAIRS = 32768, 5.0, 8192, 40_000_000, 32, 8192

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
best_count = cooc[torch.arange(TOP_TOKENS, device=DEVICE), best_right]
keep_slots = torch.topk(best_count, PAIRS).indices
written_left = frequent[keep_slots]
written_right = frequent[best_right[keep_slots]]
del train_gpu, left, right, keep, cooc
print(f"prepared {time.time() - STARTED:.0f}s", flush=True)

positions = [(ids[index], ids[index + 1]) for ids in held_ids for index in range(len(ids) - 1)]
covered = [(left_id, right_id) for left_id, right_id in positions if int(left_id) in set(written_left.tolist())]
covered_left = torch.tensor([left_id for left_id, _ in covered], dtype=torch.long, device=DEVICE)
print(f"covered positions {len(covered)} {time.time() - STARTED:.0f}s", flush=True)

records = []
for d in (512, 1024, 2048):
    torch.manual_seed(0)
    omega = torch.randn(TOP_TOKENS, d + OVERSAMPLE, device=DEVICE)
    sample = ppmi @ omega
    for _ in range(2):
        sample = ppmi @ (ppmi.T @ sample)
    q, _ = torch.linalg.qr(sample)
    small = (q.T @ ppmi) @ (ppmi.T @ q)
    eigenvalues, eigenvectors = np.linalg.eigh(small.cpu().numpy().astype(np.float64))
    order = np.argsort(eigenvalues)[::-1][:d]
    singular = np.sqrt(np.maximum(eigenvalues[order], 1e-12))
    vectors = (ppmi.T @ (q @ torch.tensor(eigenvectors[:, order], dtype=torch.float32,
                                          device=DEVICE))) / torch.tensor(singular, dtype=torch.float32,
                                                                          device=DEVICE)
    embedding = torch.zeros(vocab.size, d, device=DEVICE)
    embedding[frequent] = torch.nn.functional.normalize(vectors.T, dim=1)

    keys = embedding[written_left]
    gram = keys @ keys.T
    gram.fill_diagonal_(-float("inf"))
    nn_cosine = float(gram.max(dim=1).values.mean())

    norm = torch.nn.RMSNorm(d).to(DEVICE)
    norm.weight.data.fill_(1.0)
    ffn = FFN(d, H).to(DEVICE).eval()
    index = torch.arange(PAIRS, device=DEVICE)
    gate = torch.zeros(H, d, device=DEVICE)
    up = torch.zeros(H, d, device=DEVICE)
    down = torch.zeros(d, H, device=DEVICE)
    gate[index] = ALPHA * keys
    up[index] = ALPHA * keys
    down[:, index] = ALPHA * embedding[written_right].T
    ffn.w1.weight.data, ffn.w2.weight.data, ffn.w3.weight.data = gate, up, down
    head = embedding.T.contiguous()

    target_of = dict(zip(written_left.tolist(), written_right.tolist()))
    hits = 0
    with torch.no_grad():
        for start in range(0, len(covered), 1024):
            chunk = covered[start:start + 1024]
            queries = embedding[torch.tensor([left_id for left_id, _ in chunk], dtype=torch.long, device=DEVICE)]
            predicted = torch.argmax(ffn(norm(queries)) @ head, dim=1).tolist()
            hits += sum(int(p) == target_of[left_id] for p, (left_id, _) in zip(predicted, chunk))
    record = {"d": d, "mechanism_accuracy": hits / len(covered),
              "mean_nearest_neighbour_cosine": nn_cosine,
              "flops_per_token": 2 * d * H}
    records.append(record)
    print(f"d={d} mechanism={record['mechanism_accuracy']:.3f} nn_cosine={nn_cosine:.3f} "
          f"flops={record['flops_per_token'] / 1e6:.0f}M {time.time() - STARTED:.0f}s", flush=True)
    del ffn, norm, embedding, gate, up, down, head

summary = {
    "question": "Why does the mechanism accuracy sit at 39.6%, and does dimension recover it?",
    "pairs_written": PAIRS,
    "neurons": H,
    "records": records,
    "note": "mechanism_accuracy is whether life's forward retrieves the continuation the statistics specify. "
            "If it rises with d while nearest-neighbour cosine falls, the limit is dimension, not the write law.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\write_mechanism_dimension_sweep.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
