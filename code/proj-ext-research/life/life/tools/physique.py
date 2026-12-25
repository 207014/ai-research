"""体格定案实验（18 号）：三档配置各训同样多“字”，比每字见证损失、速度、参数。
    A  d=256  字符级 5393      （s1 同款宽度；新流：文章 + 对话、<空> 分隔、clean_text）
    B  d=512  字符级 5393      （宽度翻倍）
    C  d=512  BPE 32k          （宽度翻倍 + 子词，1.58 字/token）
公平性：同一批文档、同一批见证文档（按文档哈希切）、同 seed、同学习率规则（余弦按各自步数）；
“同样多字”不是同样多 token——C 的 token 少 1.58×，步数按 token 数折算，墙钟差就是 BPE 的收益。
损失按“每字 nats”算（token nll 按文档累加 / 文档字数），三档才可比。
用法：python -m life.tools.physique --profile A|B|C --out D:/研究/evidence/physique_20261201 [--chars 3000000]
"""
import argparse, json, os, random, time
from pathlib import Path
import torch
from life.model import vocab as V
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import clean_text, dialogue_turns, load_records, load_texts, make_dialogue_stream, make_stream
from life.train.train import StreamSource, mix_makes, train

ROOT = "D:/语料/四类预训练语料_最终整理"
DIALOGUE_SRC_IDX = (18, 19, 20, 21)            # 白名单里四个对话源的编号（交接文档 §4.3 核过）
PROFILES = {
    "A": dict(d=256, heads=4, dk=64, dv=64, ffn=768, bpe=False),
    "B": dict(d=512, heads=8, dk=64, dv=64, ffn=1536, bpe=False),
    "C": dict(d=512, heads=8, dk=64, dv=64, ffn=1536, bpe=True, tok="checkpoints/tokenizer"),
    # D：想象空间的"分辨率"跟 d512 默认一样细（头维 128、快权重状态 128×128），但 d 和稠密参数是 d256 的量级——"细"靠头维不靠 d
    "D": dict(d=256, heads=2, dk=128, dv=128, ffn=768, bpe=False),
    # E：D 的身子 + 8k BPE（嵌入占比 ~15% 达标；C 档证明 BPE 对对话有 −0.12 的独立贡献）
    "E": dict(d=256, heads=2, dk=128, dv=128, ffn=768, bpe=True, tok="checkpoints/tokenizer_8k"),
    # F：D 的身子 + 32k BPE。BPE 的理由是"吸收效率"（C vs B 实测 +23% 字/s），不是嵌入占比——
    # 嵌入是查表（没出现的 token 行不变、O(1) 计算），PanGu-π 的 <20% 稠密经验不适用于我们
    "F": dict(d=256, heads=2, dk=128, dv=128, ffn=768, bpe=True, tok="checkpoints/tokenizer"),
}


def log(*a):
    print(*a, flush=True)


def load_mix(root, dialogue_frac=0.3, limit=12000):
    """文章（非对话源）+ 对话（四个对话源）各取一批，见证按文档哈希切（与 load_texts 同一规则）。
    _approved_files 一次给出类别下所有批准文件；按路径里是否含对话源目录名分组。"""
    from life.train.data import _approved_files, _iter_records, is_witness_doc, record_text
    w = json.loads((Path(root) / "01_中文语料" / "训练白名单.json").read_text(encoding="utf-8"))
    srcs = w.get("approved_main_sources") or w.get("approved_main")
    dlg_names = {Path(srcs[i]).name for i in DIALOGUE_SRC_IDX}
    files = _approved_files(Path(root), "01_中文语料")
    n_txt, n_dlg = int(limit * (1 - dialogue_frac)), int(limit * dialogue_frac)
    tr_t, wi_t, tr_d, wi_d = [], [], [], []
    for f in files:
        is_dlg = any(part in dlg_names for part in f.parts)
        if is_dlg:
            if len(tr_d) + len(wi_d) >= n_dlg:
                continue
            for d in _iter_records([f]):
                (wi_d if is_witness_doc(record_text(d), 10) else tr_d).append(d)
                if len(tr_d) + len(wi_d) >= n_dlg:
                    break
        else:
            if len(tr_t) + len(wi_t) >= n_txt:
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        t = json.loads(line).get("text", "")
                    except Exception:
                        continue
                    if t:
                        (wi_t if is_witness_doc(t, 10) else tr_t).append(t)
                    if len(tr_t) + len(wi_t) >= n_txt:
                        break
    return tr_t, wi_t, tr_d, wi_d


def wit_nats_per_char(m, voc, docs, is_dlg, T=128, max_docs=400, seed=0):
    """见证集上每字 nats：每个文档单独成流，累加 token nll，除以文档字数。对话文档用对话流格式。"""
    m.eval()
    docs = docs[:max_docs] if len(docs) > max_docs else docs
    tot_nll = tot_chars = 0.0
    with torch.no_grad():
        for d in docs:
            lib = TorchLibrary(m.cfg.card_dim)
            ctx = m.new_ctx(1, [lib])
            if is_dlg:
                ts = dialogue_turns(d)[:40]
                if len(ts) < 2:
                    continue
                toks = []
                for i in range(0, len(ts) - 1, 2):
                    toks += [V.SPECIAL_ID["<外>"]] + voc.encode(clean_text(ts[i])) + [V.STOP, V.SELF, V.SPECIAL_ID["<说>"]] + voc.encode(clean_text(ts[i + 1])) + [V.STOP]
                chars = sum(len(clean_text(t)) for t in ts[: len(ts) // 2 * 2])
            else:
                t = clean_text(d)
                toks, chars = voc.encode(t), len(t)
            toks = toks[: 4096]
            if len(toks) < 8:
                continue
            for a in range(0, len(toks) - 1, T):
                x = torch.tensor([toks[a: a + T]])
                if x.shape[1] < 2:
                    break
                y = torch.tensor([toks[a + 1: a + 1 + x.shape[1]]])
                if y.shape[1] != x.shape[1]:
                    x = x[:, : y.shape[1]]
                    if x.shape[1] < 2:
                        break
                out = m(x, ctx, targets=y, window=min(m.cfg.window_max, T))
                tot_nll += float(out["nll"].sum())
            tot_chars += chars
    return tot_nll / max(tot_chars, 1), tot_chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chars", type=int, default=3_000_000, help="训练用的字数（三档相同）")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    p = PROFILES[a.profile]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    tr_t, wi_t, tr_d, wi_d = load_mix(ROOT)
    log(f"[{a.profile}] docs: text {len(tr_t)} (+{len(wi_t)} wit), dialogue {len(tr_d)} (+{len(wi_d)} wit)  {time.time()-t0:.0f}s")

    if p["bpe"]:
        from life.model.vocab import BPEVocab
        voc = BPEVocab.from_file(p.get("tok", "checkpoints/tokenizer") + "/vocab.json")
    else:
        from life.train.data import build_vocab
        voc = build_vocab([t for t in tr_t[:2000]] + [" ".join(d.get("dialogue", [])[:10]) for d in tr_d[:500]], 8192)

    # 混合流：复用 train.py 的 mix_makes（按权重随机挑一个造流函数）；对话流用 load_records 的记录
    from life.train.train import mix_makes
    dlg_recs = [d for d in tr_d if len(dialogue_turns(d)) >= 2]
    make = mix_makes([make_stream(tr_t, voc), make_dialogue_stream(dlg_recs, voc)], weights=[0.7, 0.3])

    cfg = Config(vocab_size=voc.size, d=p["d"], heads=p["heads"], dk=p["dk"], dv=p["dv"], ffn=p["ffn"],
                 window_max=256, card_dim=p["d"], pkm_sub=128 if p["d"] == 256 else 256, pkm_dq=p["d"] // 2)
    m = LifeModel(cfg, voc.end_ids)
    n_param = m.param_count()
    emb = m.emb.weight.numel()
    log(f"[{a.profile}] vocab {voc.size}  params {n_param/1e6:.1f}M  emb {emb/n_param*100:.1f}%  d={p['d']}")

    # 估 token/字：用前 20 篇文章 + 20 篇对话
    samp = [clean_text(t) for t in tr_t[:20]] + [clean_text(" ".join(dialogue_turns(d)[:6])) for d in tr_d[:20]]
    cpt = sum(len(voc.encode(s)) for s in samp) / max(1, sum(len(s) for s in samp))
    steps = int(a.chars * cpt / (a.T * a.B))
    log(f"[{a.profile}] tokens/char {cpt:.3f}  → {steps} steps of {a.T}×{a.B}")

    hist = train(m, StreamSource(make, B=a.B, seed=1), T=a.T, steps=steps, lr=a.lr, log=max(1, steps // 12), use_teacher=False)
    t_train = time.time() - t0
    n_wit, c_wit = wit_nats_per_char(m, voc, wi_t, False)
    n_wit_d, c_wit_d = wit_nats_per_char(m, voc, wi_d, True)
    rec = {"profile": a.profile, "d": p["d"], "bpe": p["bpe"], "vocab": voc.size, "params_M": n_param / 1e6, "emb_frac": emb / n_param,
           "tokens_per_char": cpt, "steps": steps, "chars": a.chars, "train_loss_last": sum(hist[-max(1, steps // 20):]) / len(hist[-max(1, steps // 20):]),
           "wit_nats_per_char_text": n_wit, "wit_nats_per_char_dialogue": n_wit_d, "wit_chars": [c_wit, c_wit_d],
           "train_seconds": t_train, "tok_per_s": steps * a.T * a.B / t_train, "chars_per_s": a.chars / t_train,
           "hist_every": [hist[i] for i in range(0, len(hist), max(1, len(hist) // 20))]}
    json.dump(rec, open(Path(a.out) / f"{a.profile}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log(f"[{a.profile}] DONE {json.dumps({k: v for k, v in rec.items() if k != 'hist_every'}, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
