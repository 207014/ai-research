"""低负载观察世界播放器。

默认同时保留 3 个独立世界，但按轮询方式一小段一小段推进；每轮主动 sleep 让出 GPU。
观察窗口不参与模拟，只读这里写出的 results/live/<world>/latest.*。

用法：
    .\.venv-gpu\Scripts\python.exe tools\observe_worlds.py
    .\.venv-gpu\Scripts\python.exe tools\observe_worlds.py --all-nine
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.checkpoint import load_latest, save_checkpoint  # noqa: E402
from alife.gpu.engine_gpu import EngineGPU  # noqa: E402
from alife.gpu.m3c import (  # noqa: E402
    COST_FRACTIONS,
    MUTATION_MULTIPLIERS,
    build_config,
    load_stage1_overrides,
    regime_id,
)
from alife.gpu.preview import write_motion_snapshot, write_preview_snapshot  # noqa: E402


@dataclass(frozen=True)
class WorldSpec:
    cost: float
    mutation: float
    seed: int

    @property
    def world_id(self) -> str:
        return f"{regime_id(self.cost, self.mutation)}_seed{self.seed}"

    @property
    def display_name(self) -> str:
        cost_name = {0.01: "低信息成本", 0.05: "中信息成本", 0.20: "高信息成本"}[float(self.cost)]
        mut_name = {0.5: "慢结构变异", 1.0: "中结构变异", 2.0: "快结构变异"}[float(self.mutation)]
        return f"{cost_name} · {mut_name}"


def default_specs(all_nine: bool) -> list[WorldSpec]:
    if all_nine:
        # 每个物理 regime 一个世界；seed 固定为 1，避免默认同时驻留 27 个世界。
        return [WorldSpec(c, m, 1) for c in COST_FRACTIONS for m in MUTATION_MULTIPLIERS]
    # 默认只开 3 个差异明显的世界，减少显卡占用。
    return [
        WorldSpec(0.01, 2.0, 1),
        WorldSpec(0.05, 1.0, 3),
        WorldSpec(0.20, 2.0, 2),
    ]


def load_or_create(base: dict, spec: WorldSpec, root: Path):
    world_dir = root / spec.world_id
    ckpt_dir = world_dir / "checkpoints"
    cfg = build_config(base, spec.cost, spec.mutation, spec.seed)
    if (ckpt_dir / "latest.json").exists():
        eng = load_latest(ckpt_dir)
        if eng.cfg.to_dict() != cfg.to_dict():
            raise RuntimeError(f"{spec.world_id} 的 checkpoint 配置与当前规则不一致，拒绝续跑")
        resumed = True
    else:
        eng = EngineGPU(cfg)
        resumed = False
    write_preview_snapshot(
        eng,
        world_dir,
        world_id=spec.world_id,
        display_name=spec.display_name,
        extra_stats={"状态": "续跑" if resumed else "新世界"},
    )
    write_motion_snapshot(eng, world_dir)
    return eng, world_dir, ckpt_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="低负载数字生命观察世界播放器")
    ap.add_argument("--root", default="results/live", help="观察世界目录")
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--chunk", type=int, default=4, help="每次轮到一个世界时推进多少步")
    ap.add_argument("--motion-every", type=int, default=4, help="多少步写一次轻量运动帧")
    ap.add_argument("--preview-every", type=int, default=120, help="每个世界多少步写一次完整详情快照")
    ap.add_argument("--checkpoint-every", type=int, default=5000, help="多少步保存一次恢复点")
    ap.add_argument("--sleep", type=float, default=0.05, help="每轮主动让出 GPU 的秒数")
    ap.add_argument("--all-nine", action="store_true", help="运行 9 个 regime；默认只运行 3 个")
    ap.add_argument("--max-steps", type=int, default=0, help="每世界最多推进到多少步；0=持续运行")
    args = ap.parse_args()

    chunk = max(1, min(200, int(args.chunk)))
    motion_every = max(1, int(args.motion_every))
    preview_every = max(10, int(args.preview_every))
    checkpoint_every = max(preview_every, int(args.checkpoint_every))
    sleep_s = max(0.0, float(args.sleep))

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    base = load_stage1_overrides(args.calibration)
    specs = default_specs(bool(args.all_nine))

    worlds = []
    for spec in specs:
        eng, world_dir, ckpt_dir = load_or_create(base, spec, root)
        worlds.append(
            {
                "spec": spec,
                "eng": eng,
                "dir": world_dir,
                "ckpt": ckpt_dir,
                "last_preview": int(eng.t),
                "last_motion": int(eng.t),
                "last_checkpoint": int(eng.t),
                "extinct": eng.alive_count() == 0,
            }
        )
        print(f"已加载：{spec.display_name} / 随机种子 {spec.seed} / 第 {eng.t} 步", flush=True)

    print("播放器运行中；观察窗口只读 results/live。按 Ctrl+C 安全退出。", flush=True)
    try:
        while True:
            active = 0
            for w in worlds:
                if w["extinct"]:
                    continue
                eng = w["eng"]
                if args.max_steps > 0 and eng.t >= int(args.max_steps):
                    continue
                active += 1
                target = eng.t + chunk
                if args.max_steps > 0:
                    target = min(target, int(args.max_steps))
                while eng.t < target:
                    eng.step()

                if eng.t - w["last_motion"] >= motion_every:
                    write_motion_snapshot(eng, w["dir"])
                    w["last_motion"] = int(eng.t)

                if eng.t - w["last_preview"] >= preview_every:
                    alive = eng.alive_count()
                    write_preview_snapshot(
                        eng,
                        w["dir"],
                        world_id=w["spec"].world_id,
                        display_name=w["spec"].display_name,
                        extra_stats={"运行状态": "已灭绝" if alive == 0 else "运行中"},
                    )
                    w["last_preview"] = int(eng.t)
                    if alive == 0:
                        w["extinct"] = True
                        save_checkpoint(eng, w["ckpt"], keep=3)
                        w["last_checkpoint"] = int(eng.t)
                        print(f"世界灭绝：{w['spec'].display_name} / 第 {eng.t} 步", flush=True)

                if eng.t - w["last_checkpoint"] >= checkpoint_every:
                    save_checkpoint(eng, w["ckpt"], keep=3)
                    w["last_checkpoint"] = int(eng.t)

            if active == 0:
                break
            if sleep_s:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("正在保存当前观察世界……", flush=True)
    finally:
        for w in worlds:
            eng = w["eng"]
            write_preview_snapshot(
                eng,
                w["dir"],
                world_id=w["spec"].world_id,
                display_name=w["spec"].display_name,
                extra_stats={"运行状态": "已灭绝" if w["extinct"] else "已暂停"},
            )
            write_motion_snapshot(eng, w["dir"])
            if int(eng.t) != int(w["last_checkpoint"]):
                save_checkpoint(eng, w["ckpt"], keep=3)
        print("观察世界已保存。", flush=True)


if __name__ == "__main__":
    main()
