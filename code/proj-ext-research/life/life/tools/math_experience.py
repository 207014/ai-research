"""数学经历实验（22 号）：初始 vs 只经历（库检索） vs 经历+睡，量带步骤算术 exact-match。
用法：python -m life.tools.math_experience --out D:/研究/evidence/math_20261202
公平性：同初始权重、同练习题（seed）、同考卷题（不同 seed）；答案级 exact-match。
"""
import argparse, json, time
from pathlib import Path
import torch
from life.model.config import VALIDATION
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.run.life import Life
from life.train.stages import arithmetic_stream, _eval_exact

TOK = "checkpoints/tokenizer/vocab.json"


def log(*a):
    print(*a, flush=True)


def measure(m, voc, tag, seed, T=128, n_windows=8, B=2, max_nd=2):
    # 考卷默认 max_nd=3：三位数是练习（两位）没见过的位数，排除"背答案"冒充"学会"
    wi = arithmetic_stream(voc, n_tokens=4096, max_nd=max_nd)
    em, n = _eval_exact(m, wi, T, n_windows, B, seed=seed, window=256)
    log(f"{tag:20s} exact_match {em:.4f}  ({int(em*n)}/{n})  nd<={max_nd}")
    return em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-steps", type=int, default=300, help="经历算术流的步数")
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--exam-seed", type=int, default=7777)
    ap.add_argument("--exam-nd", type=int, default=3, help="考卷位数：默认 3，练习是 2，测没见过的位数")
    a = ap.parse_args()
    torch.set_num_threads(14)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    voc = BPEVocab.from_file(TOK)
    state = torch.load("D:/研究/evidence/growth_20261202_fixed/pretrained/weights.pt", weights_only=True)["model"]

    results = {}
    # 1 初始
    m0 = LifeModel(VALIDATION, voc.end_ids); m0.load_state_dict(state)
    results["initial"] = measure(m0, voc, "initial", a.exam_seed, max_nd=a.exam_nd)
    del m0

    # 2 只经历：读算术流写库，权重不变
    m1 = LifeModel(VALIDATION, voc.end_ids); m1.load_state_dict(state)
    life = Life(m1, voc, TorchLibrary(VALIDATION.card_dim), window=256, temp=0.5, seed=7, path=None)
    make = arithmetic_stream(voc, n_tokens=a.T * a.B, max_nd=2)
    import random
    rnd = random.Random(42)
    t0 = time.time()
    for step in range(a.train_steps):
        ids, targets = make(rnd)
        from life.train.train import StreamSource
        # 直接喂 token 流（targets 只用于 _finish 写重要度）
        x = torch.tensor([ids[:a.T]])
        y = torch.tensor([ids[1:a.T + 1]])
        if y.shape[1] != x.shape[1]:
            x = x[:, :y.shape[1]]
        m1.eval()
        with torch.no_grad():
            m1(x, life.ctx, targets=y, window=256)
        if (step + 1) % 50 == 0:
            log(f"  experience step {step+1}/{a.train_steps}  lib {life.lib.n}  {(time.time()-t0):.0f}s")
    results["experience_only"] = measure(m1, voc, "experience only", a.exam_seed, max_nd=a.exam_nd)
    json.dump({"lib_n": life.lib.n}, open(out / "experience_info.json", "w", encoding="utf-8"))
    del life, m1

    # 3 经历+睡
    m2 = LifeModel(VALIDATION, voc.end_ids); m2.load_state_dict(state)
    life2 = Life(m2, voc, TorchLibrary(VALIDATION.card_dim), window=256, temp=0.5, seed=7, path=str(out))
    rnd = random.Random(42)
    for step in range(a.train_steps):
        ids, targets = make(rnd)
        x = torch.tensor([ids[:a.T]])
        y = torch.tensor([ids[1:a.T + 1]])
        if y.shape[1] != x.shape[1]:
            x = x[:, :y.shape[1]]
        with torch.no_grad():
            m2(x, life2.ctx, targets=y, window=256)
        if (step + 1) % 50 == 0:
            log(f"  exp+sleep step {step+1}/{a.train_steps}  lib {life2.lib.n}")
    life2.sleep()
    results["experience_sleep"] = measure(m2, voc, "experience + sleep", a.exam_seed, max_nd=a.exam_nd)

    json.dump(results, open(out / "results.json", "w", encoding="utf-8"), indent=1)
    log("DONE", results)


if __name__ == "__main__":
    main()
