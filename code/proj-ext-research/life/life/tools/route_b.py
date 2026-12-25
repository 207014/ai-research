"""路线 B 实验：按顺序上五门课，每上完一门睡一觉（只做睡眠重放，不做梦）。
对照是 checkpoints/ 里已有的 s1→s5（顺序上课、不睡觉）。

每一步都落盘，可从任意一门课接着跑（--from N）。每个点量一次尺子（life.tools.ruler）。

  课次   白天（睡前库里装什么）              睡眠学习用的材料
  1 语言   读真实文章（纯文本）               库里读到的句子
  2 检索   同上                               同上
  3 事实   事实-问答流                         同上
  4 算术   带步骤算术                         同上
  5 生活   过日子（格式流）                    库里的外界格句子

睡眠参数全程固定（lr=0.3, steps=6），不针对单个点调。
没有接受/回滚门，见证变化只记账。

用法：python -m life.tools.route_b --out checkpoints_b [--from 1] [--sleep-lr 0.3]
"""
import argparse
import json
import os
import random
import time

import torch

from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model import vocab as V
from life.run.life import Life
from life.run.sleep import Sleeper, save_weights
from life.train import stages
from life.train.data import (build_vocab, load_texts, load_records, load_vocab, make_stream, record_text, save_vocab)
from life.train.train import StreamSource, mix_makes, train
from life.tools import ruler

ROOT = "D:/语料/四类预训练语料_最终整理"


def log(*a):
    print(*a, flush=True)


def s1_cfg(voc):
    from life.model.config import Config
    return Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768, window_max=256,
                  window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)


def build_course(stage, voc, mix_review):
    """一门课：返回 (make, use_teacher, evaluate)。与 run_train.py 的课表一致。
    mix_review=False：纯单科（与基线同条件）；True：新课 3:1 掺中文复习。"""
    cats = ["04_数学语料"] if stage == 4 else ["01_中文语料"]
    if stage in (1, 2):
        tr, wi = load_texts(ROOT, cats, limit=20000)
        return make_stream(tr, voc), stage >= 2, None
    if stage in (3, 4):
        tr, wi = load_records(ROOT, cats, limit=20000)
        if stage == 3:
            make, ev = stages.stage3(ROOT, voc, categories=cats, limit=20000)
            make, teacher = make, True
        else:
            make, ev = stages.stage4(voc)
            teacher = False
        if mix_review:
            make = mix_makes([make, make_stream(tr, voc)], weights=[3, 1])
        return make, teacher, ev
    return stages.stage5(voc)[0], True, stages.stage5(voc)[1]


def live_a_day(m, cfg, voc, stage, n_windows=24, T=256):
    """睡前过一天：把这门课的流读进一个新库（前向、无梯度、照常写库）。
    返回 (库, 每句的来源)。模型不自己选动作——实验只问睡眠学习能不能保住旧课。"""
    if stage == 5:
        make = stages.stage5(voc)[0]
        ids, _ = make(random.Random(77))
    else:
        make, _, _ = build_course(stage, voc, mix_review=False)
        src = StreamSource(make, B=1, seed=77)
        ids = []
        while len(ids) < n_windows * T:
            ids += src.next(T)[0][0].tolist()
    lib = TorchLibrary(cfg.card_dim)
    ctx = m.new_ctx(1, [lib])
    # 不足一个窗口的尾巴也要读（一条命只有 237 个 token < T，旧条件 range(0, len-T, T) 会整段漏掉）
    with torch.no_grad():
        for a in range(0, len(ids), T):
            m(torch.tensor([ids[a: a + T]]), ctx, window=256)
    return lib


@torch.no_grad()
def nap(m, voc, cfg, lib, lr, steps=6):
    """一觉：只做睡眠重放。用一个临时 Life 提供 Sleeper 需要的接口，不调用 Life.sleep()。"""
    life = Life(m, voc, lib, window=256, temp=0.5, seed=7, path=None)
    life.sleep = lambda *a, **k: None
    sl = Sleeper(life, lr=lr, steps=steps)
    return sl.consolidate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints_b")
    ap.add_argument("--from", dest="frm", type=int, default=1, help="从第几门课接着跑（1..5）")
    ap.add_argument("--sleep-lr", type=float, default=0.3)
    ap.add_argument("--no-sleep", action="store_true", help="只上课不睡觉（应复现基线，用来校验实验脚本）")
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    torch.set_num_threads(14)
    os.makedirs(a.out, exist_ok=True)
    jpath = os.path.join(a.out, "route_b_log.jsonl")

    def name(stage):
        return os.path.join(a.out, f"b{stage}_d256.pt")

    def record(d):
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(jpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    for stage in range(a.frm, 6):
        t0 = time.time()
        if stage == 1:
            tr, wi = load_texts(ROOT, ["01_中文语料"], limit=20000)
            voc = build_vocab(tr, 8192)
            m = LifeModel(s1_cfg(voc), voc.end_ids)
            init = None
        else:
            # 上一门必须在本线路自己的输出目录里：悄悄去读另一条线的 checkpoint 会让实验起点说不清
            prev = name(stage - 1)
            if not os.path.isfile(os.path.join(prev, "weights.pt")):
                raise SystemExit(f"找不到上一门的 checkpoint：{prev}。请先跑第 {stage - 1} 门，或用 --from 1 从头跑。")
            init = prev
            voc = load_vocab(os.path.join(prev, "vocab.json"))
            m = LifeModel(s1_cfg(voc), voc.end_ids)
            m.load_state_dict(torch.load(os.path.join(prev, "weights.pt"), weights_only=True)["model"], strict=True)
        cfg = m.cfg
        make, teacher, _ = build_course(stage, voc, mix_review=False)
        log(f"[stage {stage}] init={init} vocab={voc.size} teacher={teacher}")
        train(m, StreamSource(make, B=4, seed=1), T=256, steps=a.steps, lr=2e-3, log=max(1, a.steps // 8), use_teacher=teacher)
        m.eval()
        # ---- 课后、睡前：量尺子并存盘（这是“课刚上完”的状态）
        ck = name(stage)
        save_weights(m, ck); save_vocab(voc, os.path.join(ck, "vocab.json"))
        r0 = ruler.measure(ck, {}, with_life=(stage == 5))
        record({"stage": stage, "point": "after_course_before_sleep", "ruler": r0})
        log(f"[stage {stage}] after course (before sleep): {r0}")
        if not a.no_sleep:
            lib = live_a_day(m, cfg, voc, stage)
            log(f"[stage {stage}] lived a day: lib entries {lib.n}")
            rec = nap(m, voc, cfg, lib, a.sleep_lr)
            log(f"[stage {stage}] sleep: {rec}")
            record({"stage": stage, "point": "sleep", "rec": rec, "lib_n": lib.n, "sleep_lr": a.sleep_lr})
            # ---- 睡后：再量一次并存盘。下一门课从这个 checkpoint 接。
            save_weights(m, ck)
            r1 = ruler.measure(ck, {}, with_life=(stage == 5))
            record({"stage": stage, "point": "after_sleep", "ruler": r1, "sleep": rec})
            log(f"[stage {stage}] after sleep: {r1}")
        log(f"[stage {stage}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
