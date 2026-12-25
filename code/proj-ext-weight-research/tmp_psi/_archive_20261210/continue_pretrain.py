"""续训：3M 字底座（损失6.27，半会说话）再喂 6M 字，全参数，目标损失<5。

现状（lang_base_20261208c）：能说碎片（"我妈说，你妈说"、1+1=2.5.2），
有词有短句法但不通顺。s2 参照：3.7 才通顺（但词表小 6 倍，不可直接比）。
本续训用同一语料池（load_split 同配额同顺序，StreamSource 无限流会重复覆盖，
6M 字 ≈ 4664 步 ≈ 池子 679 万字的 0.9 遍）。
每 500 步存一次 checkpoint（防再丢），日志落盘。
"""
import sys, json, time
from pathlib import Path
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
import os
os.chdir(LIFE)
torch.set_num_threads(8)
from life.model.config import VALIDATION
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.train.train import StreamSource, train
from life.run.sleep import save_weights
from life.tools.growth_curve import load_split, mix_factory, chars_per_token, ROOT
from life.train.data import clean_text, dialogue_turns

OUT = Path(r"D:/研究/evidence/lang_base_20261208c")
voc = BPEVocab.from_file("checkpoints/tokenizer/vocab.json")
data = load_split(ROOT)
m = LifeModel(VALIDATION, voc.end_ids)
m.load_state_dict(torch.load(str(OUT / "pretrained" / "weights.pt"), weights_only=True)["model"], strict=True)
make = mix_factory(data["pretrain"]["text"], data["pretrain"]["dlg"], voc)
samp = [clean_text(t) for t in data["pretrain"]["text"][:20]] + [clean_text(" ".join(dialogue_turns(d)[:6])) for d in data["pretrain"]["dlg"][:20]]
cpt = chars_per_token(samp, voc)
total = int(6_000_000 * cpt / (256 * 4))
CHUNK = 500
print(f"续训 {total} 步，每 {CHUNK} 步存盘", flush=True)
src = StreamSource(make, B=4, seed=2)   # 换 seed 换流位置
done = 0
t0 = time.time()
while done < total:
    n = min(CHUNK, total - done)
    train(m, src, T=256, steps=n, lr=2e-3, log=100, use_teacher=False, protect_lower=False)
    done += n
    save_weights(m, str(OUT / "pretrained"))
    print(f"== 存盘 {done}/{total} ({(time.time()-t0)/60:.0f}min) ==", flush=True)
print("续训完成", flush=True)