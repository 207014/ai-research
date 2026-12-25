"""写律实验的语料管线：只读语料头部、固定切分、同一把尺子。

梯度臂和写律臂都只从这里取数据（同一批文档、同一词表、同一种子、同一把留出尺子），
两边不各自造流 —— 对照才成立。

与 life/train/data.py 的差别只有一处：造流函数尊重传入的 rng，所以 B 条流各读各的文档。
（data.make_stream 忽略传入 rng，B 条流完全相同；那是旧行为，这里不改它，只是两条臂都不用它。）
"""
import itertools
import json

import torch

from life.model import vocab as V
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.train.data import clean_text
from life.train.train import StreamSource

CORPUS = r"D:\语料\zh_clean\clean_c.jsonl"
PROBES = ("今天天气", "我去商店", "他说的话", "这个问题")


def load_texts(path=CORPUS, n_train=2000, n_wit=200):
    """读头部 n_train + n_wit 篇：前 n_train 篇训练，后 n_wit 篇留出。不打乱、不重叠。"""
    tr, wi = [], []
    with open(path, encoding="utf-8") as f:
        for line in itertools.islice(f, n_train + n_wit):
            t = json.loads(line).get("text", "")
            if not t:
                continue
            (tr if len(tr) < n_train else wi).append(t)
    return tr, wi


def build_vocab(train_texts, size=8192):
    """字符级词表（+ 字节回退），只在训练文本上建。字符级下一个 token 就是一个字，损失即每字 nats。"""
    return V.Vocab.build("".join(train_texts), size)


def make(texts, voc):
    """造流函数：随机取一篇，清掉 Markdown/换行，篇与篇之间用 <空> 隔开（事件边界）。"""
    enc = voc.encode
    gap = [V.SPECIAL_ID["<空>"]]

    def make_one(rng):
        buf = []
        while len(buf) < 4096:
            buf += enc(clean_text(texts[rng.randrange(len(texts))])) + gap
        return buf, []
    return make_one


def stage_cfg(vocab_size, stage):
    """两个阶段的身体。stage 1 = 极小身体（d128 / 4 层）；stage 2 = s2 同款身体（d256 / 8 层 GGGAGGGA，2 头 × 128）。"""
    if stage == 1:
        return Config(vocab_size=vocab_size, d=128, pattern="GGAG", heads=4, dk=32, dv=32, ffn=384,
                      window_max=256, window_train=(64, 128, 256), card_dim=128, pkm_sub=128, pkm_dq=64, pkm_layers=(3,))
    return Config(vocab_size=vocab_size, d=256, heads=2, dk=128, dv=128, ffn=768,
                  window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)


def held_source(make_wit, B, T, seed=99, n_win=32):
    return StreamSource(make_wit, B=B, seed=seed)


@torch.no_grad()
def held_ce(model, make_wit, device, B=4, T=128, n_win=32, seed=99, window=256):
    """留出损失：每 token 交叉熵的均值（字符级 = 每字 nats）。每次都从同一批留出 token 起算，数字才可比。"""
    src = StreamSource(make_wit, B=B, seed=seed)
    ctx = model.new_ctx(B, [TorchLibrary(model.cfg.card_dim, device=device) for _ in range(B)])
    tot, n = 0.0, 0
    for _ in range(n_win):
        x, y, _ = src.next(T)
        out = model(x.to(device), ctx, targets=y.to(device), window=window)
        tot += float(out["nll"].sum())
        n += out["nll"].numel()
    return tot / n


@torch.no_grad()
def generate(model, voc, prompt, device, n_new=40, window=256):
    """贪心续写：把 prompt 原样喂进去，逐 token 续 n_new 个，自身输出喂回。看它说不说人话。"""
    ctx = model.new_ctx(1, [TorchLibrary(model.cfg.card_dim, device=device)])
    lg = model(torch.tensor([voc.encode(prompt)], device=device), ctx, window=window)["logits"][0, -1]
    out = []
    for _ in range(n_new):
        t = int(lg.argmax())
        out.append(t)
        lg = model(torch.tensor([[t]], device=device), ctx, window=window)["logits"][0, -1]
    return voc.decode(out)


def probes(model, voc, device, n_new=40):
    return {p: generate(model, voc, p, device, n_new) for p in PROBES}
