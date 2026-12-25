"""成长曲线实验（21 号）：F 档初始模型 → N 个醒睡周期 + 不睡冻结对照 → 每周期量 unseen 损失。
用法（在 life/ 下）：
  python -m life.tools.growth_curve pretrain --out D:/研究/evidence/growth_20261202
  python -m life.tools.growth_curve grow    --out D:/研究/evidence/growth_20261202 --cycles 6
  python -m life.tools.growth_curve grow    --out ... --resume
"""
import argparse, copy, hashlib, json, pickle, random, time
from dataclasses import asdict
from pathlib import Path
import torch
from life.model import vocab as V
from life.model.config import VALIDATION
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.run.life import Life
from life.run.sleep import save_weights
from life.train.data import (_approved_files, _iter_records, clean_text, dialogue_turns,
                             make_dialogue_stream, make_stream, record_text)
from life.train.train import StreamSource, mix_makes, train

ROOT = "D:/语料/四类预训练语料_最终整理"
TOK = "checkpoints/tokenizer/vocab.json"


def log(*a):
    print(*a, flush=True)


def bucket(text):
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "pretrain" if h < 6 else ("live" if h < 8 else "witness")


def load_split(root, need_pretrain=6000, need_live=4000, need_witness=300):
    """按 MD5 三分；文章/对话分开返回。取到配额即停（不打乱，文件顺序确定）。"""
    out = {k: {"text": [], "dlg": []} for k in ("pretrain", "live", "witness")}
    files = _approved_files(Path(root), "01_中文语料")
    for f in files:
        for d in _iter_records([f]):
            is_dlg = bool(d.get("dialogue")) or ("turns" in d and d.get("form") == "dialogue")
            t = record_text(d)
            if not t:
                continue
            k = bucket(t)
            key = "dlg" if is_dlg else "text"
            quota = {"pretrain": need_pretrain, "live": need_live, "witness": need_witness}[k]
            if len(out[k][key]) >= quota:
                continue
            out[k][key].append(d if is_dlg else t)
        if all(len(out[k][key]) >= {"pretrain": need_pretrain, "live": need_live, "witness": need_witness}[k]
               for k in out for key in ("text", "dlg")):
            break
    return out


def mix_factory(texts, dlgs, voc):
    """70% 文章 / 30% 对话；两个造流函数都带事件边界。"""
    dlgs = [d for d in dlgs if len(dialogue_turns(d)) >= 2]
    return mix_makes([make_stream(texts, voc), make_dialogue_stream(dlgs, voc)], weights=[0.7, 0.3])


def chars_per_token(samples, voc):
    return sum(len(voc.encode(s)) for s in samples) / max(1, sum(len(s) for s in samples))


def doc_tokens(d, voc, is_dlg):
    """把一篇 live 文档变成 token 流（与训练流同格式）。"""
    if is_dlg:
        ts = dialogue_turns(d)
        out = []
        for i in range(0, len(ts) - 1, 2):
            out += [V.SPECIAL_ID["<外>"]] + voc.encode(clean_text(ts[i])) + [V.STOP, V.SELF, V.SPECIAL_ID["<说>"]] + voc.encode(clean_text(ts[i + 1])) + [V.STOP]
        if len(ts) % 2 == 1:
            out += [V.SPECIAL_ID["<外>"]] + voc.encode(clean_text(ts[-1])) + [V.STOP, V.SELF, V.SPECIAL_ID["<静>"], V.STOP]
        return out + [V.SPECIAL_ID["<空>"]]
    return voc.encode(clean_text(d)) + [V.SPECIAL_ID["<空>"]]


@torch.no_grad()
def feed_tokens(m, ctx, toks, T=256):
    """只前向、写库；targets 仅用于 _finish 写重要度，不反传。"""
    for a in range(0, len(toks) - 1, T):
        x = torch.tensor([toks[a:a + T]])
        y = torch.tensor([toks[a + 1:a + 1 + x.shape[1]]])
        if y.shape[1] != x.shape[1]:
            x = x[:, :y.shape[1]]
        if x.shape[1] >= 2:
            m(x, ctx, targets=y, window=256)


@torch.no_grad()
def eval_docs(m, voc, docs, is_dlg, lib=None, max_docs=100, max_chars=1200):
    """评测 nats/字。lib=None → 每篇空库（测权重）；lib 给定 → 接活库（测完整记忆）。不写库。"""
    m.eval()
    docs = docs[:max_docs]
    tot_nll = tot_chars = 0.0
    for d in docs:
        # 用副本并照常写库：空库时库里至少要有当前文档的前几句，_find 才不会越界；副本不污染活臂/冻臂的真库
        use_lib = copy.deepcopy(lib) if lib is not None else TorchLibrary(m.cfg.card_dim)
        ctx = m.new_ctx(1, [use_lib])
        ctx.write = True
        ctx.pos = ctx.reset_pos = (use_lib.end_pos[-1] + 1) if len(use_lib.end_pos) else 0
        toks = doc_tokens(d, voc, is_dlg)[:4096]
        if len(toks) < 8:
            continue
        chars = sum(len(clean_text(t)) for t in dialogue_turns(d)) if is_dlg else len(clean_text(d))
        for a in range(0, len(toks) - 1, 256):
            x = torch.tensor([toks[a:a + 256]])
            y = torch.tensor([toks[a + 1:a + 1 + x.shape[1]]])
            if y.shape[1] != x.shape[1]:
                x = x[:, :y.shape[1]]
            if x.shape[1] < 2:
                break
            out = m(x, ctx, targets=y, window=256)
            tot_nll += float(out["nll"].sum())
        tot_chars += chars
    return tot_nll / max(tot_chars, 1), tot_chars


def save_state(path, live, frozen, cycle, history):
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"live": live.m.state_dict(), "frozen": frozen.m.state_dict(),
                "live_lib": live.lib, "frozen_lib": frozen.lib,
                "live_ctx": live.ctx, "frozen_ctx": frozen.ctx,
                "live_rng": live.rng.get_state(), "frozen_rng": frozen.rng.get_state(),
                "cycle": cycle, "history": history}, path / "state.pt")


def load_state(path, voc):
    d = torch.load(path / "state.pt", weights_only=False)
    def build(which):
        m = LifeModel(VALIDATION, voc.end_ids)
        m.load_state_dict(d[which])
        life = Life(m, voc, d[which + "_lib"], window=256, temp=0.5, seed=7, path=None)
        life.ctx = d[which + "_ctx"]
        life.rng.set_state(d[which + "_rng"])
        return life
    return build("live"), build("frozen"), d["cycle"], d["history"]


def pretrain(out, chars=1_000_000):
    t0 = time.time()
    voc = BPEVocab.from_file(TOK)
    data = load_split(ROOT)
    log("split:", {k: {kk: len(vv) for kk, vv in v.items()} for k, v in data.items()})
    m = LifeModel(VALIDATION, voc.end_ids)
    make = mix_factory(data["pretrain"]["text"], data["pretrain"]["dlg"], voc)
    samp = [clean_text(t) for t in data["pretrain"]["text"][:20]] + [clean_text(" ".join(dialogue_turns(d)[:6])) for d in data["pretrain"]["dlg"][:20]]
    cpt = chars_per_token(samp, voc)
    steps = int(chars * cpt / (256 * 4))
    log(f"F pretrain: {m.param_count()/1e6:.2f}M params, {cpt:.3f} tok/char, {steps} steps")
    # 从零预训练必须全参数可学：protect_lower=True（train 默认，为在线防遗忘设）会冻住随机初始化的
    # emb/fnorm/建卡头/前2层 ⇒ 底座是随机数永不学 ⇒ 输出乱码（12-07 冒烟权重不会说话的根因）。
    src = StreamSource(make, B=4, seed=1)
    train(m, src, T=256, steps=steps, lr=2e-3, log=max(1, steps // 10),
          use_teacher=False, protect_lower=False)
    # 训完存盘前再确认一次目录（长跑防外因丢失）
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "pretrained"
    save_weights(m, str(ck))
    json.dump(asdict(VALIDATION), open(ck / "config.json", "w", encoding="utf-8"), indent=1)
    (ck / "vocab.json").write_text(Path(TOK).read_text(encoding="utf-8"), encoding="utf-8")
    (ck / "bpe.json").write_text(Path(TOK).with_name("bpe.json").read_text(encoding="utf-8"), encoding="utf-8")
    log(f"pretrain done in {(time.time()-t0)/60:.1f} min -> {ck}")


def grow(out, cycles, resume, batch_size=200, eval_count=60):
    voc = BPEVocab.from_file(TOK)
    data = load_split(ROOT)
    if resume:
        live, frozen, start, history = load_state(out, voc)
        log("resumed from cycle", start)
    else:
        ck = out / "pretrained" / "weights.pt"
        if not ck.exists():
            raise SystemExit("先跑 pretrain")
        state = torch.load(ck, weights_only=True)["model"]
        def build():
            m = LifeModel(VALIDATION, voc.end_ids)
            m.load_state_dict(state)
            return Life(m, voc, TorchLibrary(VALIDATION.card_dim), window=256, temp=0.5, seed=7, path=None)
        live, frozen, start, history = build(), build(), 0, []
    # live 文档打乱成固定顺序，每周期一批
    rnd = random.Random(123)
    live_docs = [("text", d) for d in data["live"]["text"]] + [("dlg", d) for d in data["live"]["dlg"]]
    rnd.shuffle(live_docs)
    per_cycle = batch_size                                  # 固定批量：1 周期冒烟也不会把全部 live 文档喂一遍
    wit = [("text", d) for d in data["witness"]["text"]] + [("dlg", d) for d in data["witness"]["dlg"]]
    rnd.shuffle(wit)
    wit = wit[:eval_count]
    for cyc in range(start, cycles):
        t0 = time.time()
        batch = live_docs[cyc * per_cycle:(cyc + 1) * per_cycle]
        log(f"cycle {cyc}: live docs {len(batch)}")
        for kind, d in batch:
            toks = doc_tokens(d, voc, kind == "dlg")
            feed_tokens(live.m, live.ctx, toks)
            feed_tokens(frozen.m, frozen.ctx, toks)
        live.path = str(out / f"cycle_{cyc}")
        live.sleep()
        rec = {"cycle": cyc, "live_docs": len(batch), "lib_n": live.lib.n}
        for name, m, lib in (("live_empty", live.m, None), ("frozen_empty", frozen.m, None),
                             ("live_lib", live.m, live.lib), ("frozen_lib", frozen.m, frozen.lib)):
            rec[name + "_text"], _ = eval_docs(m, voc, [d for k, d in wit if k == "text"], False, lib)
            rec[name + "_dlg"], _ = eval_docs(m, voc, [d for k, d in wit if k == "dlg"], True, lib)
        rec["seconds"] = time.time() - t0
        history.append(rec)
        save_state(out, live, frozen, cyc + 1, history)
        json.dump(history, open(out / "history.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        log("cycle", cyc, json.dumps(rec, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pretrain", "grow"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--chars", type=int, default=1_000_000, help="pretrain 字数（冒烟可设 20000）")
    ap.add_argument("--batch-size", type=int, default=200, help="每周期 live 文档数")
    ap.add_argument("--eval-docs", type=int, default=60, help="每周期 witness 文档数")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(14)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.phase == "pretrain":
        pretrain(out, a.chars)
    else:
        grow(out, a.cycles, a.resume, a.batch_size, a.eval_docs)


if __name__ == "__main__":
    main()
