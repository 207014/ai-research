"""把机制准确率低的四个候选因素分开:N(条数)、alpha(激活尺度)、值混淆(排序名次)、键重叠。
固定 d=512、PPMI 词向量、life FFN(d,32768),写 N 条一对一关联。
报:top-1(机制准确率)、top-5、目标值余弦 vs 最大非目标余弦。"""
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
D, H, TOP_TOKENS, CHAR_BUDGET, OVERSAMPLE = 512, 32768, 8192, 40_000_000, 32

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
embedding = torch.zeros(vocab.size, D, device=DEVICE)
embedding[frequent] = torch.nn.functional.normalize(vectors.T, dim=1)
print(f"prepared {time.time() - STARTED:.0f}s", flush=True)

positions = [(ids[index], ids[index + 1]) for ids in held_ids for index in range(len(ids) - 1)]
norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)


def trial(pairs, alpha):
    slots = order_by_count[:pairs]
    written_left = frequent[slots]
    written_right = frequent[best_right[slots]]
    target_of = dict(zip(written_left.tolist(), written_right.tolist()))
    covered = [(left_id, right_id) for left_id, right_id in positions if left_id in target_of]
    keys = embedding[written_left]
    gram = keys @ keys.T
    gram.fill_diagonal_(-float("inf"))
    nn_cosine = float(gram.max(dim=1).values.mean())
    value_gram = embedding[written_right] @ embedding[written_right].T
    value_gram.fill_diagonal_(-float("inf"))
    value_nn = float(value_gram.max(dim=1).values.mean())

    ffn = FFN(D, H).to(DEVICE).eval()
    index = torch.arange(pairs, device=DEVICE)
    gate = torch.zeros(H, D, device=DEVICE)
    up = torch.zeros(H, D, device=DEVICE)
    down = torch.zeros(D, H, device=DEVICE)
    gate[index] = alpha * keys
    up[index] = alpha * keys
    down[:, index] = alpha * embedding[written_right].T
    ffn.w1.weight.data, ffn.w2.weight.data, ffn.w3.weight.data = gate, up, down
    head = embedding.T.contiguous()

    top1 = top5 = 0
    target_cos, rival_cos = [], []
    with torch.no_grad():
        for start in range(0, len(covered), 1024):
            chunk = covered[start:start + 1024]
            ids_chunk = torch.tensor([left_id for left_id, _ in chunk], dtype=torch.long, device=DEVICE)
            hidden = torch.nn.functional.normalize(ffn(norm(embedding[ids_chunk])), dim=1)
            logits = hidden @ head
            ranking = torch.argsort(logits, dim=1, descending=True)
            targets = torch.tensor([target_of[left_id] for left_id, _ in chunk], dtype=torch.long, device=DEVICE)
            hits = (ranking[:, :5] == targets[:, None])
            top1 += int(hits[:, 0].sum())
            top5 += int(hits.any(dim=1).sum())
            target_cos.append(float((hidden * embedding[targets]).sum(1).mean()))
            masked = logits.clone()
            masked.scatter_(1, targets[:, None], float("-inf"))
            rival_cos.append(float(masked.max(dim=1).values.mean()))
    del ffn, gate, up, down
    return {"pairs": pairs, "alpha": alpha, "positions": len(covered),
            "mechanism_top1": top1 / len(covered), "mechanism_top5": top5 / len(covered),
            "mean_target_cosine": float(np.mean(target_cos)), "mean_best_rival_cosine": float(np.mean(rival_cos)),
            "key_nn_cosine": nn_cosine, "value_nn_cosine": value_nn}


records = [trial(pairs, 5.0) for pairs in (512, 2048, 8192)]
records += [trial(2048, alpha) for alpha in (20.0, 50.0)]
summary = {
    "question": "Which factor limits the mechanism accuracy: number of facts, activation scale, key overlap or value confusion?",
    "d": D, "neurons": H,
    "records": records,
    "note": "top5 much higher than top1 means the failure is value confusion (the right value is among the "
            "closest but another is closer). top5 close to top1 means the FFN output itself misses the target.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\write_mechanism_factor_isolation.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
for record in records:
    print(f"N={record['pairs']} alpha={record['alpha']} top1={record['mechanism_top1']:.3f} "
          f"top5={record['mechanism_top5']:.3f} target={record['mean_target_cosine']:.3f} "
          f"rival={record['mean_best_rival_cosine']:.3f} key_nn={record['key_nn_cosine']:.3f} "
          f"value_nn={record['value_nn_cosine']:.3f}", flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
