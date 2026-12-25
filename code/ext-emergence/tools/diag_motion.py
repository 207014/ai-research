"""诊断：粒子的运动方向是否被网格轴锁定（排查近轴运动/渲染伪影）。"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.engine import Engine  # noqa: E402


def show(tag: str, ang: np.ndarray) -> None:
    if ang.size == 0:
        print(tag, "no samples")
        return
    # 角度折叠到 [0, 90] 度（轴对齐程度）；均匀随机应该约 1/3 落在 0-15 或 75-90
    a = np.degrees(np.arctan2(np.abs(np.sin(ang)), np.abs(np.cos(ang))))  # 0..90
    near_axis = float(np.mean((a < 10) | (a > 80)))
    uniform_expected = 20.0 / 90.0
    print(f"{tag}: n={ang.size} near-axis={near_axis:.3f} (uniform~{uniform_expected:.3f}) mean|v|={np.mean(ang):.3f}")


def main() -> None:
    # 1) 单一线性梯度：x 方向梯度，粒子应朝 +x 直线走
    cfg = Config(steps=120, grid=64, n_init=1, n_max=8, markers=3)
    eng = Engine(cfg)
    eng.parts.w[:] = 0.0
    eng.parts.w[0, 0] = 1.0  # 只对资源梯度响应
    eng.parts.theta[:] = 1e9
    eng.fields.resource = np.tile(np.linspace(0.0, 2.0, cfg.grid), (cfg.grid, 1))
    eng.parts.x[0], eng.parts.y[0] = 5.0, 32.0
    xs, ys = [], []
    for _ in range(60):
        eng.step()
        xs.append(float(eng.parts.x[0]))
        ys.append(float(eng.parts.y[0]))
    print("linear-x: x range", round(min(xs), 2), "->", round(max(xs), 2), " y range", round(min(ys), 2), "->", round(max(ys), 2))

    # 2) 真实平滑资源场：采样粒子速度方向，检查是否被轴锁定
    cfg2 = Config(steps=4000, grid=192, n_init=1200, n_max=6000, damage_base=0.0035, resource_regen=0.0006, maintenance=0.0015)
    eng2 = Engine(cfg2)
    angles = []
    for step in range(1200):
        eng2.step()
        if step % 10 == 0 and step > 50:
            act = eng2.parts.active()
            if act.size == 0:
                break
            G = cfg2.grid
            ix = np.clip(eng2.parts.x[act].astype(np.int64), 0, G - 1)
            iy = np.clip(eng2.parts.y[act].astype(np.int64), 0, G - 1)
            eng2.fields.compute_gradients()
            g = eng2.fields.grad.reshape(cfg2.markers + 1, 2, G * G)[:, :, iy * G + ix].transpose(2, 0, 1)
            v = np.einsum("nc,nck->nk", eng2.parts.w[act], g)
            sp = np.linalg.norm(v, axis=1)
            good = sp > 1e-6
            angles.append(np.arctan2(v[good, 1], v[good, 0]))
    ang = np.concatenate(angles) if angles else np.empty(0)
    show("taxis-velocity", ang)

    # 3) 粒子实际位移方向（每 10 步一次，配对位置不可得，用整体位移向量近似：位置差分，忽略出生/死亡不匹配）
    cfg3 = Config(steps=1200, grid=192, n_init=1200, n_max=6000, damage_base=0.0035, resource_regen=0.0006, maintenance=0.0015)
    eng3 = Engine(cfg3)
    prev = None
    disps = []
    for step in range(1200):
        eng3.step()
        if step % 10 == 0 and step > 50:
            act = eng3.parts.active()
            ms = eng3.parts
            if prev is not None and prev[0].size == act.size and np.array_equal(prev[1], ms.pid[act]):
                d = np.stack([ms.x[act] - prev[2], ms.y[act] - prev[3]], axis=1)
                sp = np.linalg.norm(d, axis=1)
                good = sp > 1e-6
                disps.append(np.arctan2(d[good, 1], d[good, 0]))
            prev = (act, ms.pid[act].copy(), ms.x[act].copy(), ms.y[act].copy())
    d = np.concatenate(disps) if disps else np.empty(0)
    show("displacement", d)


if __name__ == "__main__":
    main()
