"""真实句子写进 life PKM,考未见句子的下一个词。零训练。
机制沿用已证的抓取路径:把句子前缀喂进 life 前向,抓 PKM 查询,值=下一个词向量,按查询聚类分格。"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel

STARTED = time.time()
DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
DT = torch.float32
torch.set_default_device(DEV)
_orig_eye = torch.eye
def _eye_cpu(*a, **k):
    k['device'] = 'cpu'
    return _orig_eye(*a, **k).to(DEV)
torch.eye = _eye_cpu
import life.model.attn as AT
_orig_rope = AT.rope
AT.rope = lambda x, pos, base=1e7: _orig_rope(x, pos, base=1e7)
torch.manual_seed(0)

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d = 512; HD = 512; A = slice(0, 128); B = slice(128, 256); K = slice(256, 512)
emb = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E = np.zeros((lv.size, d)); E[:, A] = emb[:, :128] * 2.0
cfg = Config(vocab_size=lv.size, d=d, heads=1, dk=HD, dv=HD, ffn=512, card_dim=512, chunk=8,
             window_max=128, pkm_layers=(5,), pkm_sub=512, pkm_heads=1, pkm_k=1, pkm_dq=128, n_sink=1)

CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
TRAIN_SENTENCES, HELD_SENTENCES, CHAR_BUDGET = 1500, 500, 30_000_000
sentences, chars = [], 0
with CORPUS.open("r", encoding="utf-8", errors="replace") as stream:
    for line in stream:
        text = json.loads(line)["text"]
        chars += len(text)
        for piece in re.split(r"[。！？\n]", text):
            piece = piece.strip()
            if 8 <= len(piece) <= 40:
                sentences.append(piece)
        if chars >= CHAR_BUDGET or len(sentences) >= TRAIN_SENTENCES + HELD_SENTENCES:
            break
train_sentences = sentences[:TRAIN_SENTENCES]
held_sentences = sentences[TRAIN_SENTENCES:TRAIN_SENTENCES + HELD_SENTENCES]
print(f"sentences train={len(train_sentences)} held={len(held_sentences)} {time.time() - STARTED:.0f}s", flush=True)

m = LifeModel(cfg, lv.end_ids).eval().float().to(DEV)
m.emb.weight.data = torch.tensor(E, dtype=DT, device=DEV)
m.fnorm.weight.data = torch.ones(d, dtype=DT, device=DEV)
H = 1
for li in [0, 1, 2, 4, 6]:
    g = m.blocks[li].mix
    g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias = torch.nn.Parameter(torch.full((H,), -10.0, dtype=DT, device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data = torch.full((H,), -10.0, dtype=DT, device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
for blk in m.blocks:
    if hasattr(blk.ffn, 'w3'):
        blk.ffn.w3.weight.data.zero_()
swa3 = m.blocks[3].mix
swa3.wq = torch.nn.Linear(d, HD, bias=True).float().to(DEV)
swa3.wk = torch.nn.Linear(d, HD, bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half = HD // 2; freqs = 1e7 ** (-np.arange(half) / half)
c = np.ones(HD) * 0.5; Rc = np.zeros(HD)
for i in range(half):
    co, si = np.cos(freqs[i]), np.sin(freqs[i])
    Rc[i] = co * c[i] - si * c[i + half]; Rc[i + half] = si * c[i] + co * c[i + half]
F = 50.0 * np.sqrt(HD)
swa3.wq.bias.data = torch.tensor(c * 3.0 * F, dtype=DT, device=DEV)
swa3.wk.bias.data = torch.tensor(Rc * 3.0 * F, dtype=DT, device=DEV)
WV = np.zeros((HD, d)); WO = np.zeros((d, HD)); md = E[:, A].mean(0); md = md / (np.linalg.norm(md) + 1e-9)
WV[A, A] = np.eye(128) - np.outer(md, md); WO[B, A] = np.eye(128)
swa3.wv.weight.data = torch.tensor(WV, dtype=DT, device=DEV)
swa3.wo.weight.data = torch.tensor(WO, dtype=DT, device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128] = 1.0
swa7 = m.blocks[7].mix
WQ7 = np.zeros((HD, d)); WK7 = np.zeros((HD, d)); WV7 = np.zeros((HD, d)); WO7 = np.zeros((d, HD))
WQ7[A, A] = np.eye(128); WK7[A, B] = np.eye(128); WV7[A, A] = np.eye(128); WO7[A, A] = np.eye(128)
swa7.wq.weight.data = torch.tensor(WQ7 * F, dtype=DT, device=DEV)
swa7.wk.weight.data = torch.tensor(WK7 * F, dtype=DT, device=DEV)
swa7.wv.weight.data = torch.tensor(WV7, dtype=DT, device=DEV)
swa7.wo.weight.data = torch.tensor(WO7, dtype=DT, device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256] = 4.0; m.blocks[7].n1.weight.data[256:512] = 0.0

pkm = m.blocks[5].ffn
WQD = np.zeros((cfg.pkm_heads * cfg.pkm_dq, d)); WQD[:64, :64] = np.eye(64); WQD[64:128, 128:192] = np.eye(64)
pkm.wq.weight.data = torch.tensor(WQD, dtype=DT, device=DEV)
pkm.qn.weight.data = torch.ones(cfg.pkm_dq // 2, dtype=DT, device=DEV)
cap = {}; _pf = pkm.forward
def capf(x):
    xf = x.reshape(-1, d); q = pkm.qn(pkm.wq(xf).view(-1, cfg.pkm_heads, 2, cfg.pkm_dq // 2))
    cap['q'] = q.detach().clone(); return _pf(x)
pkm.forward = capf
SEQ = []; VAL = []
for sentence in train_sentences:
    ids = lv.encode(sentence + "。")
    for t in range(len(ids) - 1):
        SEQ.append(ids[:t + 1]); VAL.append(emb[ids[t + 1]])
QQ = []
BATCH = 256
with torch.no_grad():
    for start in range(0, len(SEQ), BATCH):
        chunk = SEQ[start:start + BATCH]
        width = max(len(sq) for sq in chunk)
        padded = torch.zeros(len(chunk), width, dtype=torch.long, device=DEV)
        for row, sq in enumerate(chunk):
            padded[row, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=DEV)
        lib = TorchLibrary(card_dim=512, dtype=DT, device=DEV)
        ctx = m.new_ctx(len(chunk), [lib] * len(chunk), identity=[[]] * len(chunk))
        m(padded, ctx, window=128)
        queries = cap['q'].cpu().numpy()
        for row, sq in enumerate(chunk):
            QQ.append(queries[row * width + len(sq) - 1])
QQ = np.stack(QQ).astype(np.float64); pkm.forward = _pf; VAL = np.stack(VAL); N = len(QQ)
print(f"captured {N} prefixes {time.time() - STARTED:.0f}s", flush=True)
n = cfg.pkm_sub; dq2 = cfg.pkm_dq // 2
q1 = QQ[:, 0, 0, :]; q2 = QQ[:, 0, 1, :]
q1n = q1 / (np.linalg.norm(q1, axis=1, keepdims=True) + 1e-9)
q2n = q2 / (np.linalg.norm(q2, axis=1, keepdims=True) + 1e-9)
def kmeans(X, k, it=40):
    cc = X[np.random.choice(len(X), min(k, len(X)), replace=False)].copy()
    for _ in range(it):
        lab = (X @ cc.T).argmax(1)
        for ci in range(k):
            mm = lab == ci
            if mm.sum():
                cc[ci] = X[mm].mean(0)
        cc /= np.linalg.norm(cc, axis=1, keepdims=True) + 1e-9
    return cc, (X @ cc.T).argmax(1)
c1, l1 = kmeans(q1n, n); c2, l2 = kmeans(q2n, n)
k1 = np.zeros((cfg.pkm_heads, n, dq2)); k2 = np.zeros((cfg.pkm_heads, n, dq2))
k1[0, :len(c1)] = c1; k2[0, :len(c2)] = c2
pkm.k1.data = torch.tensor(k1, dtype=DT, device=DEV); pkm.k2.data = torch.tensor(k2, dtype=DT, device=DEV)
V = np.zeros((n * n, d)); cnt = np.zeros(n * n)
for i in range(N):
    g = int(l1[i]) * n + int(l2[i]); V[g] += VAL[i]; cnt[g] += 1
cnt[cnt == 0] = 1; V /= cnt[:, None]
pkm.values[0].weight.data = torch.tensor(V, dtype=DT, device=DEV)
pkm.w1 = torch.nn.Linear(d, d, bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data = torch.full((d,), 3.0, dtype=DT, device=DEV)
gv = float(torch.nn.functional.silu(torch.tensor(3.0)))
alltok = np.stack([emb[ids[-1]] for ids in (lv.encode(s + "。") for s in train_sentences)])
cc = alltok - alltok.mean(0); _, _, Vt = np.linalg.svd(cc, full_matrices=False)
Pk = np.zeros((256, 512)); Pk[:min(256, len(Vt))] = Vt[:256]
W2 = np.zeros((d, d)); W2[256:512, :] = Pk * 20 / gv
pkm.w2.weight.data = torch.tensor(W2, dtype=DT, device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data = torch.full((cfg.pkm_heads,), 10.0, dtype=DT, device=DEV)
enK = emb[:lv.size, K] / (np.linalg.norm(emb[:lv.size, K], axis=1, keepdims=True) + 1e-9)
enA = E[:lv.size, A] / (np.linalg.norm(E[:lv.size, A], axis=1, keepdims=True) + 1e-9)
print(f"PKM written {time.time() - STARTED:.0f}s", flush=True)


def next_token(prefix_ids):
    with torch.no_grad():
        lib = TorchLibrary(card_dim=512, dtype=DT, device=DEV); ctx = m.new_ctx(1, [lib], identity=[[]])
        o = m(torch.tensor([prefix_ids], device=DEV), ctx, window=128)
        h = o["h"][0, -1].cpu().numpy().astype(np.float64)
        hk = h[K] / (np.linalg.norm(h[K]) + 1e-9); ha = h[A] / (np.linalg.norm(h[A]) + 1e-9)
        return int(np.argmax(enK @ hk + 2.0 * enA @ ha))


hits = total = 0
held_seq, held_target = [], []
for sentence in held_sentences:
    ids = lv.encode(sentence + "。")
    for t in range(1, len(ids)):
        held_seq.append(ids[:t]); held_target.append(ids[t])
with torch.no_grad():
    for start in range(0, len(held_seq), BATCH):
        chunk = held_seq[start:start + BATCH]
        width = max(len(sq) for sq in chunk)
        padded = torch.zeros(len(chunk), width, dtype=torch.long, device=DEV)
        for row, sq in enumerate(chunk):
            padded[row, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=DEV)
        lib = TorchLibrary(card_dim=512, dtype=DT, device=DEV)
        ctx = m.new_ctx(len(chunk), [lib] * len(chunk), identity=[[]] * len(chunk))
        out = m(padded, ctx, window=128)["h"]
        for row, sq in enumerate(chunk):
            h = out[row, len(sq) - 1].cpu().numpy().astype(np.float64)
            hk = h[K] / (np.linalg.norm(h[K]) + 1e-9); ha = h[A] / (np.linalg.norm(h[A]) + 1e-9)
            predicted = int(np.argmax(enK @ hk + 2.0 * enA @ ha))
            hits += int(predicted == held_target[start + row])
            total += 1
summary = {
    "question": "Does life predict the next token of unseen real sentences after writing corpus sentences into PKM?",
    "training": "none",
    "train_sentences": len(train_sentences),
    "held_sentences": len(held_sentences),
    "captured_prefixes": N,
    "heldout_positions": total,
    "next_token_accuracy": hits / total,
    "note": "Knowledge is real corpus sentences written through the proven capture path; the test sentences "
            "were never written. This is next-token continuation, not multi-hop composition.",
}
out_path = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\corpus_sentences_in_life_pkm.json")
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
