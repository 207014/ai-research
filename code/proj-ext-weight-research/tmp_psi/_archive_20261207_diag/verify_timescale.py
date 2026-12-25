"""受控对照：在「只上层+年龄复习」基础上，再冻时间尺度（48个标量），看速率与新课。

改动：sleep.upper_params 加 freeze_time_scale（默认True），排除 GDN 的
      A_log / dt_bias / mix.wa.bias —— 它们决定 rest_rate（记多久），是时间底座。
      wa.weight（内容驱动的门）保留可学。

对照两档，其余全同（同 s2 ckpt / 同阶段3新课 / 同 1200 步 / 同年龄分桶复习）：
  C  只上层+年龄复习（不冻时间尺度）—— 已测 Δ+0.0457、新课 0.235→0.353
  D  C + 冻时间尺度
判据：旧课速率 AND 新课 acc AND **L6 半衰期是否保住**（直接量时间底座）。
"""
import sys, json, time, math, random
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.run.sleep import upper_params
from life.train.data import load_texts, load_vocab, make_stream
from life.train.train import StreamSource, make_opt, set_lr, anneal, _step
from life.train.teacher import LexicalTeacher
from life.train import stages

ROOT = "D:/语料/四类预训练语料_最终整理"
CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\timescale_freeze_check.json")
STEPS, T, B = 1200, 128, 2

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = torch.load(str(CK / "weights.pt"), weights_only=True)["model"]


def fresh():
    m = LifeModel(cfg, voc.end_ids)
    s = dict(sd)
    s.setdefault("pos_w", torch.zeros(()))
    m.load_state_dict(s, strict=True)
    return m


tr, wi = load_texts(ROOT, ("01_中文语料",), limit=3000)
wit_ids = []
for t_ in wi[:40]:
    ids = voc.encode(t_ if isinstance(t_, str) else str(t_))
    if len(ids) > 8:
        wit_ids.append(ids[:256])


def zh_loss(m):
    m.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for ids in wit_ids:
            ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim)], identity=[[]])
            out = m(torch.tensor([ids[:-1]]), ctx,
                    targets=torch.tensor([ids[1:]]), window=256)
            tot += float(out["nll"].sum()); cnt += out["nll"].numel()
    return tot / max(cnt, 1)


def halflife(m):
    """各 G 层半衰期中位（token）——直接量时间底座有没有被改写。"""
    out = {}
    for i, b in enumerate(m.blocks):
        if b.kind == "G":
            r = b.mix.rest_rate().detach().numpy()
            out[f"L{i}"] = round(float(np.median(np.log(2) / np.maximum(-r, 1e-12))), 1)
    return out


make3, eval3 = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=3000)
old_stream = make_stream(tr, voc)


def run(m, freeze_ts):
    torch.manual_seed(0)
    rnd = random.Random(0)
    src = StreamSource(make3, B=B, seed=1)
    old = StreamSource(old_stream, B=B, seed=2)
    opts = make_opt(m, 2e-3, 0.01, upper_params(m, freeze_time_scale=freeze_ts))
    ctx = m.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
    teacher = LexicalTeacher()
    pool = []
    m.train()
    for step in range(STEPS):
        set_lr(opts, 2e-3, step, STEPS)
        if step % 3 == 0:
            ox, _, _ = old.next(T)
            pool.append((step, ox[0].tolist()))
        if pool and step % 4 == 3:
            by = {}
            for idx, (born, ids) in enumerate(pool):
                by.setdefault(int(math.log2(step - born + 1)), []).append(idx)
            buckets = sorted(by); rnd.shuffle(buckets)
            j = by[buckets[0]][rnd.randrange(len(by[buckets[0]]))]
            ids = pool[j][1]
            x = torch.tensor([ids[:-1]] * B); y = torch.tensor([ids[1:]] * B)
        else:
            x, y, _ = src.next(T)
        ctx.detach()
        p = anneal(step, STEPS)
        out = m(x, ctx, targets=y, window=rnd.choice(cfg.window_train),
                opt={"train": True, "teacher": teacher, "p_ss": p, "lam_ret": p})
        _step(m, opts, out, 1.0)
    m.eval()


res = {"steps": STEPS, "n_witness": len(wit_ids),
       "change": "sleep.upper_params 加 freeze_time_scale：冻 A_log/dt_bias/wa.bias（48标量）",
       "criterion": "旧课速率 AND 新课acc AND L6半衰期"}
for tag, fts in (("C 不冻时间尺度", False), ("D 冻时间尺度", True)):
    m = fresh()
    z0, h0, n0 = zh_loss(m), halflife(m), eval3(m.eval())
    t0 = time.time()
    run(m, fts)
    z1, h1, n1 = zh_loss(m), halflife(m), eval3(m.eval())
    res[tag] = dict(zh_before=round(z0, 4), zh_after=round(z1, 4), zh_delta=round(z1 - z0, 4),
                    rate_per_1k=round((z1 - z0) / STEPS * 1000, 4),
                    new_before=n0.get("answer_acc"), new_after=n1.get("answer_acc"),
                    n_targets=n1.get("n_targets"),
                    halflife_before=h0, halflife_after=h1,
                    seconds=round(time.time() - t0, 1))
    print(f"{tag}: 旧课Δ{z1-z0:+.4f} 速率{(z1-z0)/STEPS*1000:.4f}/千步 | "
          f"新课 {n0.get('answer_acc'):.4f}→{n1.get('answer_acc'):.4f} (n={n1.get('n_targets')}) | "
          f"L6半衰期 {h0.get('L6')}→{h1.get('L6')} ({time.time()-t0:.0f}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)