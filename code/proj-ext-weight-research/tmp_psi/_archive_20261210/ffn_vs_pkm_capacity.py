"""对比 life 的 FFN 与 PKM 在 d=512 下能装多少真实关联(同一批 PPMI 键、一对一关联)。
FFN 干扰来自全部 N 个神经元;PKM 只读 top-k=32 个格子,干扰有界。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.memory import PKMemory
from life.model.model import FFN

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, ALPHA, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE = 512, 5.0, 8192, 40_000_000, 32
FFN_NEURONS = 32768

vocab_size = 32284
documents, chars = [], 0
with CORPUS.open("r", encoding="utf-8", errors="replace") as stream:
    for line in stream:
        text = json.loads(line)["text"]
        documents.append(text)
        chars += len(text)
        if chars >= CHAR_BUDGET:
            break
from life.model.vocab import BPEVocab
vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
vocab_size = vocab.size
cut = int(len(documents) * 0.8)
tokenised = [vocab.encode(text) for text in documents]
train_ids = [ids for ids in tokenised[:cut] if len(ids) > 1]
train_gpu = torch.tensor(np.fromiter((token for ids in train_ids for token in ids), dtype=np.int64),
                         dtype=torch.long, device=DEVICE)
unigram = torch.zeros(vocab_size, device=DEVICE)
unigram.index_add_(0, train_gpu, torch.ones(train_gpu.numel(), device=DEVICE))
frequent = torch.topk(unigram, TOP_TOKENS).indices
slot = torch.full((vocab_size,), -1, dtype=torch.long, device=DEVICE)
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
order_by_count = torch.argsort(best_count, descending=True)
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
embedding = torch.zeros(vocab_size, D, device=DEVICE)
embedding[frequent] = torch.nn.functional.normalize(vectors.T, dim=1)
print(f"prepared {time.time() - STARTED:.0f}s", flush=True)

half = S1.pkm_dq // 2
norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)
records = []


def ffn_trial(pairs):
    slots = order_by_count[:pairs]
    keys, values = embedding[frequent[slots]], embedding[frequent[best_right[slots]]]
    ffn = FFN(D, FFN_NEURONS).to(DEVICE).eval()
    index = torch.arange(pairs, device=DEVICE)
    gate = torch.zeros(FFN_NEURONS, D, device=DEVICE)
    up = torch.zeros(FFN_NEURONS, D, device=DEVICE)
    down = torch.zeros(D, FFN_NEURONS, device=DEVICE)
    gate[index], up[index], down[:, index] = ALPHA * keys, ALPHA * keys, ALPHA * values.T
    ffn.w1.weight.data, ffn.w2.weight.data, ffn.w3.weight.data = gate, up, down
    with torch.no_grad():
        out = torch.nn.functional.normalize(ffn(norm(keys)), dim=1)
    hits = int((torch.argmax(out @ embedding.T, dim=1) == frequent[best_right[slots]]).sum())
    del ffn, gate, up, down
    return hits / pairs


def pkm_trial(pairs):
    """Each association owns one cell; life's own lookup picks the top-k cells and weights."""
    slots = order_by_count[:pairs]
    keys, values = embedding[frequent[slots]], embedding[frequent[best_right[slots]]]
    cells = torch.arange(pairs, device=DEVICE)
    row, col = cells // S1.pkm_sub, cells % S1.pkm_sub
    wq = torch.zeros(S1.pkm_heads * S1.pkm_dq, D, device=DEVICE)
    wq[:half] = torch.eye(half, D, device=DEVICE)
    wq[S1.pkm_dq:S1.pkm_dq + half] = torch.eye(half, D, device=DEVICE)
    k1 = torch.full((S1.pkm_heads, S1.pkm_sub, half), -1.0, device=DEVICE)
    k2 = torch.full((S1.pkm_heads, S1.pkm_sub, half), -1.0, device=DEVICE)
    half_keys = keys[:, :half]
    half_keys = half_keys / (half_keys.norm(dim=1, keepdim=True) + 1e-9)
    used_rows = torch.unique(row)
    row_of = torch.full((S1.pkm_sub,), -1, dtype=torch.long, device=DEVICE)
    row_of[used_rows] = torch.arange(used_rows.numel(), device=DEVICE)
    for position, cell in enumerate(cells.tolist()):
        k1[0, row[cell], :half] = half_keys[position]
        k2[0, col[cell], :half] = half_keys[position]
    table = torch.zeros(S1.pkm_sub ** 2, D, device=DEVICE)
    table[cells] = values
    values_embedding = torch.nn.Embedding(S1.pkm_sub ** 2, D, _weight=table).to(DEVICE)
    memory = PKMemory(S1, values_embedding).to(DEVICE).eval()
    memory.wq.weight.data = wq
    memory.k1.data, memory.k2.data = k1, k2
    with torch.no_grad():
        idx, weights, _ = memory.lookup(norm(keys))
        read = (weights[..., None] * torch.nn.functional.embedding(
            idx.reshape(len(idx), -1), table).view(len(idx), S1.pkm_heads, S1.pkm_k, D)).sum(2)
        read = torch.nn.functional.normalize(read.sum(1), dim=1)
    hits = int((torch.argmax(read @ embedding.T, dim=1) == frequent[best_right[slots]]).sum())
    del memory, values_embedding, table
    return hits / pairs


for pairs in (2048, 8192, 32768, 65536):
    if pairs > TOP_TOKENS:
        continue
    ffn_score = ffn_trial(pairs)
    pkm_score = pkm_trial(pairs)
    records.append({"pairs": pairs, "ffn_accuracy": ffn_score, "pkm_accuracy": pkm_score})
    print(f"N={pairs} ffn={ffn_score:.3f} pkm={pkm_score:.3f} {time.time() - STARTED:.0f}s", flush=True)

summary = {
    "question": "At d=512, how many real associations does life's PKM hold compared with its FFN?",
    "device": str(DEVICE),
    "keys": "PPMI-SVD embeddings of the most frequent tokens, unit normalised",
    "pkm": {"sub": S1.pkm_sub, "heads": S1.pkm_heads, "k": S1.pkm_k, "dq": S1.pkm_dq},
    "ffn_neurons": FFN_NEURONS,
    "records": records,
    "note": "FFN interference comes from all N neurons; PKM reads only its top-k cells, so its interference is "
            "bounded by k rather than N. Both use life's own modules and the same keys and values.",
}
out = ROOT / "evidence_repair_20261206" / "ffn_vs_pkm_capacity.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
