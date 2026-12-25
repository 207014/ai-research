"""预训练基座 pipeline（新核心 life/core，批量 CE，基座先学再冻）。
数据复用 life/train/data.load_texts；基座阶段全参数可训（emb+底层），存底后生命阶段再冻坐标。
用法：python -m life.core.pretrain --root D:/语料/四类预训练语料_最终整理 --cats 01_中文语料 --steps 2000 --out D:/研究/evidence/pretrain_base
"""
import argparse
import json
import os
import time

import torch

from life.core.config import CoreConfig
from life.core.model import CoreModel
from life.model import vocab as V
from life.train.data import load_texts, clean_text


def build_batches(texts, voc, batch, tlen, seed=0):
    """文本→token 流→[B,T] 批量（next-token 预训练）。"""
    g = torch.Generator().manual_seed(seed)
    ids = []
    for t in texts:
        ids += voc.encode(clean_text(t)) + [V.STOP]
    ids = torch.tensor(ids, dtype=torch.long)
    n = (len(ids) - 1) // (batch * tlen)
    ids = ids[:n * batch * tlen + 1]
    x = ids[:-1].reshape(n, batch, tlen)
    y = ids[1:].reshape(n, batch, tlen)
    perm = torch.randperm(n, generator=g)
    return x[perm], y[perm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/语料/四类预训练语料_最终整理")
    ap.add_argument("--cats", default="01_中文语料")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tlen", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--bpe", default=None,
                    help="BPE 词表目录（含 bpe.json + vocab.json）。语言预训练用这个（1.56 字/token，"
                         "比字符级省 1.6 倍 token）；不给则从语料建字符级词表。")
    ap.add_argument("--extra-chars", default="",
                    help="强制入词表的符号（生命阶段课程要用：abcdefghXYZW→？。 等）。"
                         "预训练与生命阶段必须共用同一词表，否则『认字坐标』对不上、课程符号走字节回退。")
    ap.add_argument("--out", default="D:/研究/evidence/pretrain_base")
    a = ap.parse_args()
    torch.set_num_threads(14)
    os.makedirs(a.out, exist_ok=True)

    cats = a.cats.split(",")
    tr, wi = load_texts(a.root, cats, limit=a.limit)
    print(f"loaded {len(tr)} train texts, {len(wi)} witness", flush=True)
    if a.bpe:
        voc = V.BPEVocab.from_file(os.path.join(a.bpe, "vocab.json"))
        print(f"BPE 词表 {a.bpe} -> size {voc.size}", flush=True)
    else:
        voc = V.Vocab.build("".join(tr[:200]), a.vocab_size)
        if a.extra_chars:
            missing = [c for c in a.extra_chars if c not in voc.c2i]
            if missing:
                voc = V.Vocab(voc.chars + missing)      # 追加而非替换：语料字符一个不丢
            print(f"extra-chars 入表 {len(missing)} 个 -> vocab {voc.size}", flush=True)
    cfg = CoreConfig(vocab_size=voc.size, d=a.d, n_layers=a.layers, heads=max(1, a.d // 128),
                     dk=128, dv=128, n_lo=0, chunk=64, use_mlp=True, ffn=a.ffn)   # n_lo=0 只冻字典；heads=d/128 同 CORE
    m = CoreModel(cfg)
    for p in m.parameters():
        p.requires_grad_(True)   # 基座阶段 emb+底层也可训（先学再冻）
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    xb, yb = build_batches(tr, voc, a.batch, a.tlen)
    nb = xb.shape[0]
    print(f"vocab {voc.size}, params {m.param_count()/1e6:.1f}M, {nb} batches", flush=True)
    t0 = time.time()
    step = 0
    while step < a.steps:
        for i in range(nb):
            if step >= a.steps:
                break
            x, y = xb[i:i+1].reshape(a.batch, a.tlen), yb[i:i+1].reshape(a.batch, a.tlen)
            lg, _ = m(x)
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, voc.size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f"step{step} loss={loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": m.state_dict(), "cfg": cfg.__dict__}, os.path.join(a.out, "base.pt"))
    if a.bpe:
        # BPE 必须连 bpe.json 一起存，否则 nurture 无法重建分词器（只存 chars 会被当字符级词表误读）
        import shutil
        shutil.copy(os.path.join(a.bpe, "bpe.json"), os.path.join(a.out, "bpe.json"))
        shutil.copy(os.path.join(a.bpe, "vocab.json"), os.path.join(a.out, "vocab.json"))
    else:
        json.dump(voc.chars, open(os.path.join(a.out, "vocab.json"), "w", encoding="utf-8"))
    print(f"DONE saved base to {a.out}/base.pt ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()