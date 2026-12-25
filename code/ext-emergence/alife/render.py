"""把实验记录画出来：粒子快照、GIF、指标曲线。

注意：出图只用于观察，不进入适应度，也不参与任何选择。
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

MARKER_COLORS = ["#4cc9f0", "#f72585", "#ffd166", "#06d6a0", "#c77dff"]


def frames_to_arrays(frames: list[dict]) -> dict[str, np.ndarray]:
    """把变长粒子列表补齐成可 npz 保存的数组（x/y/energy 用 NaN，marker 用 -1 填充）。"""
    n = max(len(f["x"]) for f in frames)
    out: dict[str, np.ndarray] = {}
    for key, dtype, fill in (
        ("x", np.float32, np.nan),
        ("y", np.float32, np.nan),
        ("energy", np.float32, np.nan),
        ("marker", np.int16, -1),
    ):
        arr = np.full((len(frames), n), fill, dtype=dtype)
        for i, f in enumerate(frames):
            v = f[key]
            arr[i, : len(v)] = v.astype(dtype)
        out[key] = arr
    for key in ("resource", "marker_field", "damage"):
        out[key] = np.stack([f[key] for f in frames])
    out["t"] = np.array([f["t"] for f in frames], dtype=np.int32)
    return out


def _frame_valid(frame: dict) -> np.ndarray:
    m = np.asarray(frame["marker"])
    return m >= 0


def _frame_axes(ax, frame: dict, cfg: dict, title: str | None = None) -> None:
    G = cfg["grid"]
    resource = frame["resource"].astype(np.float32)
    mf = frame["marker_field"].astype(np.float32)  # (C, G, G)
    # 背景：资源灰度 + 标记场彩色
    bg = resource / (resource.max() + 1e-9)
    ax.imshow(bg, cmap="Greys", vmin=0.0, vmax=1.6, origin="lower", extent=(0, G, 0, G))
    if mf.ndim == 3 and mf.shape[0] > 0:
        rgb = np.zeros((G, G, 3), dtype=np.float32)
        for c in range(min(mf.shape[0], len(MARKER_COLORS))):
            color = np.array(matplotlib.colors.to_rgb(MARKER_COLORS[c]), dtype=np.float32)
            channel = np.clip(mf[c] / (mf[c].max() + 1e-9), 0, 1) ** 0.45
            rgb += channel[..., None] * color[None, None, :]
        ax.imshow(np.clip(rgb, 0, 1), origin="lower", extent=(0, G, 0, G), alpha=0.38)
    m = np.asarray(frame["marker"])
    x = np.asarray(frame["x"])
    y = np.asarray(frame["y"])
    valid = m >= 0
    x = x[valid]
    y = y[valid]
    m = m[valid]
    colors = [MARKER_COLORS[int(v) % len(MARKER_COLORS)] for v in m]
    ax.scatter(x, y, s=2.6, c=colors, alpha=0.95, linewidths=0)
    ax.set_xlim(0, G)
    ax.set_ylim(0, G)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title if title else f"t={int(frame['t'])}  pop={len(x)}", fontsize=8)


def render_frames(npz_path: str, out_dir: str, cfg: dict) -> list[str]:
    data = np.load(npz_path)
    n = int(data["x"].shape[0])
    if n == 0:
        return []
    os.makedirs(out_dir, exist_ok=True)
    outputs: list[str] = []

    # 1) 接触表：等间隔取最多 12 帧（覆盖涨落周期，而不是只看某一相）
    pick = np.linspace(0, n - 1, min(12, n)).astype(int)
    cols = min(4, len(pick))
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for k, idx in enumerate(pick):
        frame = {
            "t": int(data["t"][idx]),
            "x": data["x"][idx],
            "y": data["y"][idx],
            "marker": data["marker"][idx],
            "energy": data["energy"][idx],
            "resource": data["resource"][idx],
            "marker_field": data["marker_field"][idx],
            "damage": data["damage"][idx],
        }
        _frame_axes(axes[k], frame, cfg)
    for k in range(len(pick), len(axes)):
        axes[k].axis("off")
    fig.tight_layout()
    contact = os.path.join(out_dir, "contact.png")
    fig.savefig(contact, dpi=110)
    plt.close(fig)
    outputs.append(contact)

    # 2) 动画 GIF：每隔 step 抽一帧，控制文件大小
    step = max(1, n // 80)
    frames_idx = list(range(0, n, step))
    fig, ax = plt.subplots(figsize=(4.2, 4.2))

    def update(i: int):
        ax.clear()
        idx = frames_idx[i]
        frame = {
            "t": int(data["t"][idx]),
            "x": data["x"][idx],
            "y": data["y"][idx],
            "marker": data["marker"][idx],
            "energy": data["energy"][idx],
            "resource": data["resource"][idx],
            "marker_field": data["marker_field"][idx],
            "damage": data["damage"][idx],
        }
        _frame_axes(ax, frame, cfg)
        return []

    anim = FuncAnimation(fig, update, frames=len(frames_idx), interval=120, blit=False)
    gif = os.path.join(out_dir, "movie.gif")
    anim.save(gif, writer=PillowWriter(fps=8))
    plt.close(fig)
    outputs.append(gif)
    return outputs


def plot_metrics(seed_json: str, out_png: str) -> str:
    with open(seed_json, encoding="utf-8") as fh:
        s = json.load(fh)
    series = s["series"]
    t = [x["t"] for x in series]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))

    ax = axes[0, 0]
    ax.plot(t, [x["pop"] for x in series], label="population")
    ax.set_title("population")
    ax.set_xlabel("step")

    ax = axes[0, 1]
    ax.plot(t, [x["n_big"] for x in series], label="clusters >= min_cluster")
    ax.set_title("big clusters")
    ax.set_xlabel("step")

    ax = axes[0, 2]
    ax.plot(t, [x["max_cluster"] for x in series], label="max cluster size")
    ax.set_title("max cluster size")
    ax.set_xlabel("step")

    ax = axes[1, 0]
    vals = [np.mean(x["boundary_ratios"]) if x["boundary_ratios"] else np.nan for x in series]
    ax.plot(t, vals, label="mean boundary ratio")
    ax.axhline(1.5, color="r", ls="--", lw=0.8, label="threshold 1.5")
    ax.set_title("boundary ratio")
    ax.set_xlabel("step")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.plot(t, [x["in_big_frac"] for x in series], label="fraction in big clusters")
    ax.set_title("in-big-cluster fraction")
    ax.set_xlabel("step")

    ax = axes[1, 2]
    ax.plot(t, [x["traits"].get("lineages_alive", 0) for x in series], label="lineages alive")
    ax.plot(t, [x["traits"].get("marker_entropy", 0) for x in series], label="marker entropy")
    ax.set_title("diversity")
    ax.set_xlabel("step")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png
