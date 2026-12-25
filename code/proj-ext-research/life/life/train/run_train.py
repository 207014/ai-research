"""训练入口（五门课版）。**状态（2026-12-01）：保留不用，不是现行路线。**

它跑的五门课（1 语言塑形 → 2 检索 → 3 事实 → 4 数学 → 5 生活/后果）是顺序上的，每门 3000 步。
实测结果：每上完一门，只有那门是好的，前面的全被冲掉；最后的 s5 中文见证损失 27.1（随机是 8.59），
给它文章它续出来的是生活游戏的记号。每门的验收数只是“刚上完那门时”量的，不是同一个模型同时会五样。
这个结构已被判定走偏：训练的目的只是让它听懂人话（语言一门），事实/算术/生活不该当成课。
详见交接文档 `D:\\研究\14-交接文档-20261201.md`。留着是因为删了重建成本更高；代码没改。

设备默认 CPU（参考实现，S0 实测最快）；--device auto 基准谁快用谁。结果与调度分离。
阶段 3–5 的造流与评测在 life/train/stages.py；训练损失仍是 train.py 的加权语言损失，targets 只用于评测。
词表是模型一生状态的一部分：--init 时跟着 checkpoint 一起加载（绝不重建），--out 时一起存。
"""
import argparse
import os
import time

import torch

from life.model.config import Config
from life.model.model import LifeModel
from life.run.sleep import save_weights
from life.train import stages
from life.train.data import build_vocab, load_records, load_texts, load_vocab, make_stream, record_text, save_vocab
from life.train.toys import toy_vocab
from life.train.train import StreamSource, mix_makes, train, train_lives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/语料/四类预训练语料_最终整理")
    ap.add_argument("--categories", nargs="+", default=None, help="默认：阶段4=04_数学语料，其余=01_中文语料")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--device", default="cpu", help="cpu / auto（基准谁快用谁）/ dml（算子不支持会如实报错）")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--init", default=None, help="从 checkpoint 续训（目录或 weights.pt）；词表随之加载、不再重建")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.set_num_threads(14)
    t0 = time.time()
    cats = a.categories or (["04_数学语料"] if a.stage == 4 else ["01_中文语料"])
    evaluate, lives = None, False

    # 续训：词表跟 checkpoint（一生不变）；造流必须用同一个词表编码
    ckpt = None
    if a.init:
        ckpt = a.init if os.path.isfile(a.init) else os.path.join(a.init, "weights.pt")
        vp = os.path.join(os.path.dirname(ckpt), "vocab.json")
        voc = load_vocab(vp)
        print(f"续训自 {ckpt}（词表随 checkpoint：{voc.size}）")

    # 课程 = 新课 + 旧课复习（3:1）。注意：实测掺了复习旧课照样塌（s4b：中文 5.01→14.30），这个比例挡不住遗忘。
    review = []
    if a.stage in (1, 2):
        tr, wi = load_texts(a.root, cats, limit=a.limit)
        print(f"语料：训练 {len(tr)} 篇，见证 {len(wi)} 篇（{time.time()-t0:.0f}s）")
        if ckpt is None:
            voc = build_vocab(tr, a.vocab)
        make, use_teacher = make_stream(tr, voc), a.stage >= 2
    elif a.stage in (3, 4):
        tr, wi = load_records(a.root, cats, limit=a.limit)
        print(f"语料：训练 {len(tr)} 条，见证 {len(wi)} 条（{time.time()-t0:.0f}s）")
        if ckpt is None:
            voc = build_vocab([record_text(d) for d in tr + wi], a.vocab)
        if a.stage == 3:
            make, evaluate = stages.stage3(a.root, voc, categories=cats, limit=a.limit)
            use_teacher = True
        else:
            make, evaluate = stages.stage4(voc)
            use_teacher = False             # 算术答案在窗口内可算，不靠检索
        review = [make_stream(tr, voc)]      # 新课外读写中文（旧课复习）
    else:
        if ckpt is None:                    # 新生才用玩具词表；续训词表跟 checkpoint（生活流的字都在中文词表里）
            voc = toy_vocab()
        make, evaluate = stages.stage5(voc)
        use_teacher, lives = True, True
    if review:
        make = mix_makes([make] + review, weights=[3, 1])
        print("课程：新课 3 : 复习 1 混上")
    print(f"词表 {voc.size}，阶段 {a.stage}")

    cfg = Config(vocab_size=voc.size, d=a.d, heads=4, dk=a.d // 4, dv=a.d // 4, ffn=a.d * 3,
                 window_max=256, window_train=(64, 128, 256), card_dim=a.d, pkm_sub=128, pkm_dq=a.d // 2)
    m = LifeModel(cfg, voc.end_ids)
    if ckpt is not None:
        m.load_state_dict(torch.load(ckpt, weights_only=True)["model"], strict=True)
    if a.device == "auto":
        from life.gpu.gemm import auto_device
        # auto_device 基准 GEMM；但整步是控制流瓶颈（13号§3.3），小模型 DML 整步实测慢5倍
        # ⇒ auto 只在 GEMM 占主导（大形状）才选 dml，否则 cpu。
        dev = auto_device()
        a.device = "dml" if dev == "gpu" else "cpu"
        print("自动选设备:", a.device)
    if a.device == "dml":
        import torch_directml
        m = m.to(torch_directml.device())
        # DML 无稀疏COO ⇒ 值表走稠密（memory.py 已设备感知）；优化器须稠密 AdamW 收值表
    elif a.device == "ocl":
        raise SystemExit("OpenCL 算子库已就绪（life/gpu/，14测全过），整步驻留是第二套实现（13号§3.3），"
                         "等 S1+ 规模落地；当前请用 cpu 或 dml")
    print(f"参数 {m.param_count()/1e6:.1f}M，device={a.device}")

    log = max(1, a.steps // 8)
    if lives:
        train_lives(m, make, B=a.B, steps=a.steps, lr=a.lr, log=log, use_teacher=use_teacher)
    else:
        train(m, StreamSource(make, B=a.B, seed=1), T=a.T, steps=a.steps, lr=a.lr, log=log, use_teacher=use_teacher)
    if evaluate is not None:
        print("见证评测:", evaluate(m))
    if a.out:
        save_weights(m, a.out)
        save_vocab(voc, os.path.join(a.out, "vocab.json"))
        print("已存", a.out)


if __name__ == "__main__":
    main()