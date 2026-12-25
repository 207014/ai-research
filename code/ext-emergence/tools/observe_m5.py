"""M5 实时观察世界：只用于可视化，不参与正式 scale screen/validation。

保持 M5 冻结的局部物理常数和单位密度，只把世界线性尺寸减半，面积/初始单元/
总物质量子/工程 bond 容量同比缩小 4 倍，降低观察负载。观察器只读磁盘快照。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.m5_checkpoint import load_latest, save_checkpoint  # noqa: E402
from alife.gpu.m5_engine import M5Engine  # noqa: E402
from alife.gpu.m5_preview import write_m5_motion_snapshot, write_m5_preview_snapshot  # noqa: E402
from alife.gpu.m5_scale import build_config  # noqa: E402


def observation_config(seed: int, cost: float, mutation: float):
    cfg = build_config(cost, mutation, seed, steps=2_000_000_000)
    # 192 -> 96 means area /4. Preserve initial-unit and total-matter density exactly.
    cfg.grid = 96
    cfg.n_init = 300
    cfg.n_max = 1500
    cfg.total_matter_quanta = 1500
    cfg.max_bonds = 6000
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="M5 实时培养皿观察世界")
    ap.add_argument("--root", default="results/m5_live")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cost", type=float, default=1.0, choices=(0.25, 1.0, 4.0))
    ap.add_argument("--mutation", type=float, default=1.0, choices=(0.5, 1.0, 2.0))
    ap.add_argument("--motion-every", type=int, default=2)
    ap.add_argument("--preview-every", type=int, default=30)
    ap.add_argument("--checkpoint-every", type=int, default=3000)
    ap.add_argument("--sleep", type=float, default=0.03)
    args = ap.parse_args()

    root = Path(args.root)
    world_dir = root / f"m5_c{args.cost:g}_m{args.mutation:g}_seed{args.seed}"
    ckpt_dir = world_dir / "checkpoints"
    world_dir.mkdir(parents=True, exist_ok=True)

    cfg = observation_config(args.seed, args.cost, args.mutation)
    if (ckpt_dir / "latest.json").exists():
        eng = load_latest(ckpt_dir)
        expected = cfg.to_dict()
        got = eng.cfg.to_dict()
        # steps is not dynamical; otherwise require exact match.
        expected["steps"] = got["steps"]
        if got != expected:
            raise RuntimeError("M5 观察 checkpoint 与当前观察配置不一致，拒绝混跑")
        status = "续跑"
    else:
        eng = M5Engine(cfg)
        status = "新世界"

    display = "M5 实时培养皿 · 中等成本 · 中等变异"
    write_m5_preview_snapshot(
        eng, world_dir, world_id=world_dir.name, display_name=display,
        extra_stats={"运行状态": status, "用途": "只读观察，不计入正式实验"},
    )
    write_m5_motion_snapshot(eng, world_dir)
    last_motion = int(eng.t)
    last_preview = int(eng.t)
    last_checkpoint = int(eng.t)

    print(f"M5 观察世界运行中：{display} / seed {args.seed} / 第 {eng.t} 步", flush=True)
    print("与正式 M5 使用同一局部物理和密度；这里只缩小培养皿面积以保证实时观看。", flush=True)
    try:
        while True:
            eng.step()
            if eng.t - last_motion >= max(1, args.motion_every):
                write_m5_motion_snapshot(eng, world_dir)
                last_motion = int(eng.t)
            if eng.t - last_preview >= max(10, args.preview_every):
                write_m5_preview_snapshot(
                    eng, world_dir, world_id=world_dir.name, display_name=display,
                    extra_stats={"运行状态": "运行中", "用途": "只读观察，不计入正式实验"},
                )
                last_preview = int(eng.t)
            if eng.t - last_checkpoint >= max(args.preview_every, args.checkpoint_every):
                save_checkpoint(eng, ckpt_dir, keep=2)
                last_checkpoint = int(eng.t)
            if args.sleep > 0:
                time.sleep(args.sleep)
    except KeyboardInterrupt:
        pass
    finally:
        write_m5_preview_snapshot(
            eng, world_dir, world_id=world_dir.name, display_name=display,
            extra_stats={"运行状态": "已暂停", "用途": "只读观察，不计入正式实验"},
        )
        write_m5_motion_snapshot(eng, world_dir)
        save_checkpoint(eng, ckpt_dir, keep=2)
        print(f"M5 观察世界已保存：第 {eng.t} 步", flush=True)


if __name__ == "__main__":
    main()
