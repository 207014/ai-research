"""第二层：按年龄分桶复习，接进课程训练。验旧课能不能止住塌。

已确认的前提（读代码）：
  - 课程训练有库但「只放这条流自己更早的内容」（train.py:123 注释），跨课历史不在里面
    ⇒ 直接调 pick_replay 抽不到旧课，那会是假接。
  - pick_replay 的关键是 log2(now-end_pos) 分桶、每桶按 sal+1 抽一条、桶序随机
    ⇒ 很老的经历也有机会被抽到。
  - 课程混流固定 3:1 且复习永远同一批 ⇒ 老经验多样性没保住。

本实现：把「复习」从固定比例混流，改为**按年龄分桶抽样**——
  维护旧课片段池（带插入时的 step 作为年龄），每步按 log2(age) 分桶、每桶抽一条，
  与新课交替喂。分桶公式与 pick_replay 一致，不新造机制。

对照三档（同 ckpt / 同新课 / 同步数）：
  A 全量更新 + 无复习（历史原样）
  B 只上层 + 无复习（第一层，已验 Δ+0.263@600）
  C 只上层 + 按年龄分桶复习（本步）
判据：旧课中文见证损失 Δ。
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
from life.train.data import load_texts, load_vocab, make_stream
from life.train.train import StreamSource, make_opt, set_lr, anneal, _step
from life.train.teacher import LexicalTeacher
from life.train import stages

ROOT = "D:/语料/四类预训练语料_最终整理"
CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\age_replay_longrun.json")
STEPS, T, B = 1200, 128, 2

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = torch.load(str(CK / "weights.pt"), weights_only=True)["model"]


def fresh():
    m = LifeModel(cfg, voc.end_ids)
    s = dict(sd)
    if "pos_w" not in s:
        s["pos_w"] = torch.zeros(())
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


make3, eval3 = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=3000)
old_stream = make_stream(tr, voc)          # 旧课（中文）素材源


def train_with_replay(m, steps, protect, replay_mode):
    """replay_mode: None | 'fixed'（3:1混流等价） | 'age'（按年龄分桶）"""
    torch.manual_seed(0)
    rnd = random.Random(0)
    src = StreamSource(make3, B=B, seed=1)
    old = StreamSource(old_stream, B=B, seed=2)
    opts = make_opt(m, 2e-3, 0.01, None if not protect else __import__(
        "life.run.sleep", fromlist=["upper_params"]).upper_params(m))
    ctx = m.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
    teacher = LexicalTeacher()
    pool = []          # (插入step, ids) 旧课片段池
    m.train()
    for step in range(steps):
        set_lr(opts, 2e-3, step, steps)
        # 每 3 步存一条旧课片段进池（带年龄）
        if step % 3 == 0:
            ox, _, _ = old.next(T)
            pool.append((step, ox[0].tolist()))
        if replay_mode == "age" and pool and step % 4 == 3:
            # 按 log2(age) 分桶，每桶抽一条，桶序随机 —— 与 pick_replay 同公式
            by = {}
            for idx, (born, ids) in enumerate(pool):
                by.setdefault(int(math.log2(step - born + 1)), []).append(idx)
            buckets = sorted(by)
            rnd.shuffle(buckets)
            j = by[buckets[0]][rnd.randrange(len(by[buckets[0]]))]
            ids = pool[j][1]
            x = torch.tensor([ids[:-1]] * B)
            y = torch.tensor([ids[1:]] * B)
        else:
            x, y, _ = src.next(T)
        ctx.detach()
        p = anneal(step, steps)
        out = m(x, ctx, targets=y, window=rnd.choice(cfg.window_train),
                opt={"train": True, "teacher": teacher, "p_ss": p, "lam_ret": p})
        _step(m, opts, out, 1.0)
    m.eval()


res = {"steps": STEPS, "n_witness": len(wit_ids), "criterion": "旧课Δ AND 新课acc 都要看",
       "design": "按年龄log2分桶抽旧课片段，与新课交替；分桶公式同 pick_replay"}
for tag, protect, mode in (("A 全量+无复习(原样)", False, None),
                           ("B 只上层+无复习", True, None),
                           ("C 只上层+年龄分桶复习", True, "age")):
    m = fresh()
    b0 = zh_loss(m)
    n0 = eval3(m.eval())
    t0 = time.time()
    train_with_replay(m, STEPS, protect, mode)
    a0 = zh_loss(m)
    n1 = eval3(m.eval())
    res[tag] = dict(zh_before=round(b0, 4), zh_after=round(a0, 4), zh_delta=round(a0 - b0, 4),
                    new_before=n0, new_after=n1,
                    seconds=round(time.time() - t0, 1))
    print(f"{tag}: 旧课 {b0:.4f}→{a0:.4f} Δ{a0-b0:+.4f} | "
          f"新课acc {n0.get('answer_acc')}→{n1.get('answer_acc')} "
          f"(n={n1.get('n_targets')}) ({time.time()-t0:.0f}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)