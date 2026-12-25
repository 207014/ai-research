"""真实语料链路(GPU 版):zh_clean 共现统计 -> 写律 -> life FFN -> 未见文档的下一个词预测。
零训练。除读文件/分词(顺序 Python)与一个 512x512 小特征分解外,全部在显卡上做。"""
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
D, H, ALPHA, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE = 512, 32768, 5.0, 8192, 40_000_000, 32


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
stamp(f"read+tokenise docs={len(documents)} train_tokens={sum(map(len, train_ids))} "
      f"heldout_tokens={sum(map(len, held_ids))}")

train_flat = np.fromiter((token for ids in train_ids for token in ids), dtype=np.int64)
train_gpu = torch.tensor(train_flat, dtype=torch.long, device=DEVICE)
unigram_gpu = torch.zeros(vocab.size, device=DEVICE)
unigram_gpu.index_add_(0, train_gpu, torch.ones(train_gpu.numel(), device=DEVICE))
frequent = torch.topk(unigram_gpu, TOP_TOKENS).indices
slot_gpu = torch.full((vocab.size,), -1, dtype=torch.long, device=DEVICE)
slot_gpu[frequent] = torch.arange(TOP_TOKENS, device=DEVICE)

left = slot_gpu[train_gpu[:-1]]
right = slot_gpu[train_gpu[1:]]
keep = (left >= 0) & (right >= 0)
flat = left[keep] * TOP_TOKENS + right[keep]
cooc = torch.zeros(TOP_TOKENS * TOP_TOKENS, device=DEVICE)
cooc.index_add_(0, flat, torch.ones(flat.numel(), device=DEVICE))
cooc = cooc.reshape(TOP_TOKENS, TOP_TOKENS)
del train_gpu, left, right, flat, keep
total = cooc.sum()
row_sum = cooc.sum(1, keepdim=True)
col_sum = cooc.sum(0, keepdim=True)
ppmi = torch.clamp(torch.log(torch.clamp(cooc * total / (row_sum * col_sum + 1e-9), min=1e-9)), min=0.0)
stamp("cooccurrence+PPMI on GPU")

# Randomised range finder: the top-512 right singular vectors without any GPU SVD.
torch.manual_seed(0)
omega = torch.randn(TOP_TOKENS, D + OVERSAMPLE, device=DEVICE)
sample = ppmi @ omega
for _ in range(2):
    sample = ppmi @ (ppmi.T @ sample)
q, _ = torch.linalg.qr(sample)
small = (q.T @ ppmi) @ (ppmi.T @ q)                     # (k, k) symmetric
eigenvalues, eigenvectors = np.linalg.eigh(small.cpu().numpy().astype(np.float64))
order = np.argsort(eigenvalues)[::-1][:D]
singular = np.sqrt(np.maximum(eigenvalues[order], 1e-12))
right_vectors = (ppmi.T @ (q @ torch.tensor(eigenvectors[:, order], dtype=torch.float32,
                                           device=DEVICE))) / torch.tensor(singular, dtype=torch.float32,
                                                                           device=DEVICE)
basis = right_vectors.T                                     # (D, TOP_TOKENS)
stamp("randomised top-512 singular vectors on GPU")

embedding = torch.zeros(vocab.size, D, device=DEVICE)
embedding[frequent] = torch.nn.functional.normalize(basis.T, dim=1)
stamp("embedding built")

best_right = torch.argmax(cooc, dim=1)
best_count = cooc[torch.arange(TOP_TOKENS, device=DEVICE), best_right]
keep_slots = torch.topk(best_count, min(H, TOP_TOKENS)).indices
written_left = frequent[keep_slots].tolist()
written_right = frequent[best_right[keep_slots]].tolist()
del cooc, best_count
stamp(f"selected {len(written_left)} one-to-one pairs")

norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)
ffn = FFN(D, H).to(DEVICE).eval()
gate = torch.zeros(H, D, device=DEVICE)
up = torch.zeros(H, D, device=DEVICE)
down = torch.zeros(D, H, device=DEVICE)
index = torch.arange(len(written_left), device=DEVICE)
left_ids = torch.tensor(written_left, dtype=torch.long, device=DEVICE)
right_ids = torch.tensor(written_right, dtype=torch.long, device=DEVICE)
gate[index] = ALPHA * embedding[left_ids]
up[index] = ALPHA * embedding[left_ids]
down[:, index] = ALPHA * embedding[right_ids].T
ffn.w1.weight.data = gate
ffn.w2.weight.data = up
ffn.w3.weight.data = down
head = embedding.T.contiguous()
stamp("weights written into life FFN")

written_set = set(written_left)
target_of = dict(zip(written_left, written_right))
positions = [(ids[index], ids[index + 1]) for ids in held_ids for index in range(len(ids) - 1)]
covered = [(left_id, right_id) for left_id, right_id in positions if left_id in written_set]
mechanism_hits, capability_hits = 0, 0
with torch.no_grad():
    for start in range(0, len(covered), 1024):
        chunk = covered[start:start + 1024]
        queries = embedding[torch.tensor([left_id for left_id, _ in chunk], dtype=torch.long, device=DEVICE)]
        logits = ffn(norm(queries)) @ head
        predicted = torch.argmax(logits, dim=1).tolist()
        mechanism_hits += sum(int(p) == target_of[left_id] for p, (left_id, _) in zip(predicted, chunk))
        capability_hits += sum(int(p) == right_id for p, (_, right_id) in zip(predicted, chunk))
stamp(f"evaluated {len(covered)} covered positions")

most_common = int(torch.argmax(unigram_gpu).item())
summary = {
    "question": "Do corpus statistics written into life's FFN predict the next token on unseen documents?",
    "device": str(DEVICE),
    "training": "none; weights come from counted statistics and the rank-one write law",
    "compute_path": "co-occurrence, PPMI and the top-512 singular vectors run on the GPU; only file reading, "
                    "tokenisation and one 512x512 eigen-decomposition run on the CPU",
    "corpus": {"file": str(CORPUS), "documents": len(documents), "chars": chars,
               "train_tokens": int(sum(map(len, train_ids))), "heldout_tokens": int(sum(map(len, held_ids)))},
    "ffn": {"d": D, "neurons": H, "macs_per_token": D * H, "flops_per_token": 2 * D * H},
    "written_pairs": len(written_left),
    "pair_form": "one-to-one: each written key is a token, its value is that token's most frequent continuation",
    "heldout_positions": len(positions),
    "coverage": len(covered) / len(positions),
    "mechanism_accuracy": mechanism_hits / max(len(covered), 1),
    "capability_accuracy_on_covered": capability_hits / max(len(covered), 1),
    "capability_accuracy_overall": capability_hits / len(positions),
    "unigram_baseline_overall": sum(1 for _, right_id in positions if right_id == most_common) / len(positions),
    "tokens_without_embedding": int(vocab.size - TOP_TOKENS),
    "note": "mechanism_accuracy asks whether life's forward retrieves the continuation the statistics specify. "
            "capability_accuracy asks how often that continuation is the token that actually follows, which a "
            "bigram model can only match at its own top-1 rate. The first run of this script wrote several "
            "values per key and compared against the actual next token; that was a design error, not a "
            "property of the write law.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\zh_corpus_written_into_life_ffn.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
