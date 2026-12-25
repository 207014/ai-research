"""诊断：分别看资源场、标记场、粒子位置，排查渲染伪影/近轴运动。"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.render import MARKER_COLORS  # noqa: E402


def main() -> None:
    npz = r"results/stage1/seed0_frames.npz"
    d = np.load(npz)
    ts = list(d["t"])
    picks = [ts.index(ts[0]), ts.index(ts[len(ts) // 3]), ts.index(ts[2 * len(ts) // 3]), ts.index(ts[-1])]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col, idx in enumerate(picks):
        res = d["resource"][idx].astype(np.float32)
        mf = d["marker_field"][idx].astype(np.float32)
        m = d["marker"][idx]
        x = d["x"][idx]
        y = d["y"][idx]
        valid = m >= 0
        ax = axes[0, col]
        ax.imshow(res, origin="lower", cmap="viridis")
        ax.set_title(f"resource t={int(d['t'][idx])}")
        ax = axes[1, col]
        ax.imshow(mf.sum(axis=0), origin="lower", cmap="magma")
        colors = [MARKER_COLORS[int(v) % len(MARKER_COLORS)] for v in m[valid]]
        ax.scatter(x[valid], y[valid], s=1.2, c=colors)
        ax.set_title(f"markers + particles t={int(d['t'][idx])}")
    fig.tight_layout()
    out = "results/stage1/_diag_fields.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
