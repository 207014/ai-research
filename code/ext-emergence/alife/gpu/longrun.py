"""M2：单个 GPU 世界的无人值守长期运行器。

只做工程设施：checkpoint、恢复、轻量 JSONL 日志、状态文件、灭绝终止。
不添加任何生命机制，也不会在生物灭绝后读旧档“复活”。
"""
from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from ..config import Config
from .checkpoint import load_latest, save_checkpoint
from .engine_gpu import EngineGPU


@dataclass
class LongRunSettings:
    target_steps: int
    log_every: int = 1000
    checkpoint_every: int = 10000
    log_segment_steps: int = 100000
    keep_checkpoints: int = 3
    resume: bool = True

    def validate(self) -> None:
        if self.target_steps < 0:
            raise ValueError("target_steps 必须 >= 0")
        for name in ("log_every", "checkpoint_every", "log_segment_steps", "keep_checkpoints"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} 必须 > 0")


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _status(run_dir: Path, state: str, **extra: Any) -> None:
    obj: dict[str, Any] = {"state": state, **extra}
    _atomic_json(run_dir / "status.json", obj)


def _read_status(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / "status.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _log_path(run_dir: Path, step: int, segment_steps: int) -> Path:
    seg = int(step) // int(segment_steps)
    return run_dir / "logs" / f"events_{seg:06d}.jsonl"


def run_long_world(cfg: Config, run_dir: str | os.PathLike[str], settings: LongRunSettings) -> dict[str, Any]:
    settings.validate()
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    old_status = _read_status(run_dir)
    if old_status and old_status.get("state") == "extinct":
        # 关键约束：生物灭绝是实验结果，绝不从旧 checkpoint 自动复活。
        return old_status
    if old_status and old_status.get("state") == "completed":
        if int(old_status.get("step", 0)) >= int(settings.target_steps):
            return old_status

    latest_exists = (ckpt_dir / "latest.json").exists()
    if settings.resume and latest_exists:
        eng = load_latest(ckpt_dir)
        resumed = True
        # checkpoint 内的配置是动力学真相；拒绝用另一套生命规则续跑同一个世界。
        if eng.cfg.to_dict() != cfg.to_dict():
            raise ValueError("请求配置与 checkpoint 配置不同；禁止用改变后的生命规则续跑原世界")
    else:
        eng = EngineGPU(cfg)
        resumed = False
        _atomic_json(
            run_dir / "manifest.json",
            {
                "format_version": 1,
                "config": cfg.to_dict(),
                "longrun": asdict(settings),
                "rule_note": "M2 infrastructure only; no life mechanism added",
            },
        )

    start_t = int(eng.t)
    wall0 = time.perf_counter()
    _status(
        run_dir, "running", step=int(eng.t), seed=int(eng.cfg.seed), resumed=resumed,
        target_steps=int(settings.target_steps),
    )
    last_checkpoint_t = int(eng.t)

    try:
        while eng.t < settings.target_steps:
            # chunk 只由工程采样/checkpoint 边界决定；chunk 内没有 host 回传。
            next_log = ((eng.t // settings.log_every) + 1) * settings.log_every
            next_ckpt = ((eng.t // settings.checkpoint_every) + 1) * settings.checkpoint_every
            chunk_end = min(int(settings.target_steps), int(next_log), int(next_ckpt))
            n = max(1, chunk_end - int(eng.t))
            chunk_wall = time.perf_counter()
            for _ in range(n):
                eng.step()
            chunk_elapsed = time.perf_counter() - chunk_wall

            # 只在边界同步少量标量；灭绝一旦发生不可能自发复活，所以延迟检测不会改变生命。
            alive = eng.alive_count()
            div_total, div_dense = eng.division_counts()
            event = {
                "event": "sample",
                "step": int(eng.t),
                "alive": int(alive),
                "divisions": int(div_total),
                "dense_divisions": int(div_dense),
                "chunk_steps": int(n),
                "chunk_steps_per_second": float(n / max(chunk_elapsed, 1e-12)),
            }
            _append_jsonl(_log_path(run_dir, eng.t, settings.log_segment_steps), event)

            if eng.t - last_checkpoint_t >= settings.checkpoint_every or eng.t >= settings.target_steps:
                save_checkpoint(eng, ckpt_dir, keep=settings.keep_checkpoints)
                last_checkpoint_t = int(eng.t)

            if alive == 0:
                # 不加载旧档；该世界永久以 extinct 终止。检测精度 = log/checkpoint chunk 边界。
                if last_checkpoint_t != int(eng.t):
                    save_checkpoint(eng, ckpt_dir, keep=settings.keep_checkpoints)
                result = {
                    "state": "extinct",
                    "step": int(eng.t),
                    "seed": int(eng.cfg.seed),
                    "extinction_detection_interval_max": int(min(settings.log_every, settings.checkpoint_every)),
                    "wall_seconds_this_invocation": float(time.perf_counter() - wall0),
                }
                _status(run_dir, **result)
                return result

            _status(
                run_dir, "running", step=int(eng.t), seed=int(eng.cfg.seed), resumed=resumed,
                target_steps=int(settings.target_steps),
            )

        result = {
            "state": "completed",
            "step": int(eng.t),
            "seed": int(eng.cfg.seed),
            "start_step_this_invocation": start_t,
            "wall_seconds_this_invocation": float(time.perf_counter() - wall0),
        }
        _status(run_dir, **result)
        return result
    except BaseException as exc:
        # crash 不是生物灭绝。保留最近完整 checkpoint，下一进程可自动从 latest 恢复。
        crash = {
            "state": "crashed",
            "step": int(eng.t),
            "seed": int(eng.cfg.seed),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "latest_checkpoint_exists": (ckpt_dir / "latest.json").exists(),
        }
        _status(run_dir, **crash)
        raise

