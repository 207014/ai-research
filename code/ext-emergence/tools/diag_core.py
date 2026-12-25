"""诊断：团簇的空间尺度与"核心"可识别性（不参与正式结论）。"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.ndimage import binary_erosion, label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.engine import Engine  # noqa: E402


def snapshot_stats(eng: Engine) -> None:
    cfg = eng.cfg
    p = eng.parts
    G = cfg.grid
    act = p.active()
    ix = np.clip(p.x[act].astype(np.int64), 0, G - 1)
    iy = np.clip(p.y[act].astype(np.int64), 0, G - 1)
    occ = np.zeros((G, G), dtype=np.int64)
    np.add.at(occ, (iy, ix), 1)
    lab, nlab = label(occ > 0, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(lab[iy, ix], minlength=nlab + 1)
    big = [int(L) for L in np.flatnonzero(sizes >= 30) if L != 0]
    full = np.ones((3, 3), dtype=bool)
    rows = []
    for L in big[:6]:
        mask = lab == L
        margin = 5
        pad = np.pad(mask, margin, mode="wrap")
        c_full1 = binary_erosion(pad, structure=full, iterations=1)[margin:-margin, margin:-margin]
        c_full2 = binary_erosion(pad, structure=full, iterations=2)[margin:-margin, margin:-margin]
        yy, xx = np.nonzero(mask)
        h = int(yy.max() - yy.min() + 1) if yy.size else 0
        w = int(xx.max() - xx.min() + 1) if xx.size else 0
        rows.append((int(sizes[L]), int(mask.sum()), h, w, int(c_full1.sum()), int(c_full2.sum())))
    rows.sort(reverse=True)
    print(f"t={eng.t:5d} pop={act.size:5d} big={len(big):3d} top(size,cells,h,w,core1,core2)={rows[:6]}")


def main() -> None:
    cfg = Config(seed=0)
    eng = Engine(cfg)
    targets = [1000, 1500, 3000, 5000, 6500, 8000]
    for _ in range(max(targets)):
        eng.step()
        if eng.t in targets:
            snapshot_stats(eng)


if __name__ == "__main__":
    main()
