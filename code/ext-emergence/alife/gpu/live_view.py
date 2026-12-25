"""单窗口中文观察器：只读磁盘快照，不运行第二套 GPU 世界。

特点：
- 只从 `preview.py` 生成的 latest.json + latest.npz 读取；
- 一个窗口切换多个世界；
- 鼠标滚轮缩放、左键拖动平移、双击复位；
- 单击粒子显示中文详情；
- 观察器绝不写回 EngineGPU，不参与选择、死亡、分裂或遗传。
"""
from __future__ import annotations

import json
import math
import os
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np

from .genome_program import decode_state_offset, decode_word
from .m5_reaction import explain_reaction_zh
from .preview import discover_preview_worlds, latest_motion_path, load_motion, load_preview


MOTION_POLL_MS = 33  # observer UI target ~=30 Hz; redraw still occurs only on a new motion frame


_LAYER_LABELS = {
    "综合": "combined",
    "S0高势物质": "resource",
    "总自由物质": "matter",
    "信号·综合": "marker",
    "信号0": "signal0",
    "信号1": "signal1",
    "信号2": "signal2",
    "身体存在场": "presence",
    "残骸能量场": "damage",
    "持久痕迹": "substrate",
    "物理相位": "phase",
    "身体质量": "mass",
    "工作能量": "energy",
    "junction": "junction",
    "基因长度": "genome",
}

_MARKER_COLORS = np.asarray(
    [
        (76, 201, 240),
        (247, 37, 133),
        (255, 209, 102),
        (6, 214, 160),
        (199, 125, 255),
    ],
    dtype=np.float32,
)


def _source_name(channel: int) -> str:
    names = {
        0: "常数",
        1: "附近资源",
        2: "附近损伤",
        3: "自身标记浓度",
        4: "自身能量",
        5: "资源横向梯度",
        6: "资源纵向梯度",
        7: "自身标记横向梯度",
        8: "自身标记纵向梯度",
        9: "内部持续状态",
        10: "当前位置持久痕迹",
    }
    if 16 <= int(channel) <= 23:
        return f"临时计算槽 {int(channel) - 16}"
    return names.get(int(channel), f"未连接输入通道 {int(channel)}")


def _destination_name(channel: int) -> str:
    if 16 <= int(channel) <= 23:
        return f"临时计算槽 {int(channel) - 16}"
    names = {
        24: "横向移动",
        25: "纵向移动",
        26: "摄取倍率",
        27: "分泌倍率",
        28: "内部持续状态",
        29: "当前位置持久痕迹",
    }
    return names.get(int(channel), f"未连接输出通道 {int(channel)}")


def _normalize(a: np.ndarray, q: float = 99.0) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    hi = float(np.percentile(finite, q))
    if not math.isfinite(hi) or hi <= 1.0e-12:
        hi = float(np.max(finite)) if finite.size else 1.0
    if not math.isfinite(hi) or hi <= 1.0e-12:
        hi = 1.0
    return np.clip(arr / hi, 0.0, 1.0)


def ppm_bytes(rgb: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    return f"P6\n{w} {h}\n255\n".encode("ascii") + arr.tobytes()


def _field_rgb(arrays: dict[str, np.ndarray], layer: str) -> np.ndarray:
    resource = np.asarray(arrays["resource"], dtype=np.float32)
    damage = np.asarray(arrays["damage"], dtype=np.float32)
    marker_field = np.asarray(arrays["marker_field"], dtype=np.float32)
    res = _normalize(resource)
    dmg = _normalize(damage)
    h, w = resource.shape

    if layer == "resource":
        g = (25.0 + 230.0 * res).astype(np.float32)
        return np.repeat(g[..., None], 3, axis=2)

    if layer == "damage":
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 255.0 * dmg
        rgb[..., 1] = 55.0 * dmg
        rgb[..., 2] = 25.0 * dmg
        return rgb

    if layer == "marker":
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        if marker_field.ndim == 3:
            for c in range(marker_field.shape[0]):
                v = _normalize(marker_field[c]) ** 0.5
                rgb += v[..., None] * _MARKER_COLORS[c % len(_MARKER_COLORS)][None, None, :]
        return np.clip(rgb, 0.0, 255.0)

    if layer.startswith("signal") and layer != "marker":
        try:
            channel = int(layer[-1])
        except (ValueError, IndexError):
            channel = 0
        if marker_field.ndim == 3 and marker_field.shape[0] > channel:
            v = _normalize(marker_field[channel]) ** 0.55
        else:
            v = np.zeros((h, w), dtype=np.float32)
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        color = _MARKER_COLORS[channel % len(_MARKER_COLORS)]
        rgb[:] = 12.0
        rgb += v[..., None] * color[None, None, :]
        return np.clip(rgb, 0.0, 255.0)

    if layer == "presence":
        presence = np.asarray(arrays.get("body_presence", np.zeros_like(resource)), dtype=np.float32)
        v = _normalize(presence) ** 0.55
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 16.0 + 80.0 * v
        rgb[..., 1] = 18.0 + 205.0 * v
        rgb[..., 2] = 22.0 + 230.0 * v
        return np.clip(rgb, 0.0, 255.0)

    if layer == "substrate":
        substrate = np.asarray(arrays.get("persistent_substrate", np.zeros_like(resource)), dtype=np.float32)
        v = np.clip(substrate, -1.0, 1.0)
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        pos = np.maximum(v, 0.0)
        neg = np.maximum(-v, 0.0)
        rgb[..., 0] = 35.0 + 210.0 * neg
        rgb[..., 1] = 35.0 + 190.0 * pos
        rgb[..., 2] = 35.0 + 220.0 * pos
        return np.clip(rgb, 0.0, 255.0)

    if layer == "matter":
        matter = np.asarray(arrays.get("free_matter", np.zeros_like(resource)), dtype=np.float32)
        v = _normalize(matter)
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 45.0 + 205.0 * v
        rgb[..., 1] = 35.0 + 155.0 * v
        rgb[..., 2] = 20.0 + 55.0 * v
        return np.clip(rgb, 0.0, 255.0)

    if layer in ("phase", "mass", "energy", "genome", "junction"):
        presence = np.asarray(arrays.get("body_presence", np.zeros_like(resource)), dtype=np.float32)
        v = (_normalize(presence) ** 0.60) * 0.22
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 10.0 + 50.0 * v
        rgb[..., 1] = 12.0 + 95.0 * v
        rgb[..., 2] = 15.0 + 110.0 * v
        return np.clip(rgb, 0.0, 255.0)

    grey = 18.0 + 105.0 * res
    rgb = np.repeat(grey[..., None], 3, axis=2)
    if marker_field.ndim == 3:
        for c in range(marker_field.shape[0]):
            v = (_normalize(marker_field[c]) ** 0.55) * 0.28
            color = _MARKER_COLORS[c % len(_MARKER_COLORS)]
            rgb = rgb * (1.0 - v[..., None]) + color[None, None, :] * v[..., None]
    rgb[..., 0] += 48.0 * dmg
    return np.clip(rgb, 0.0, 255.0)


def render_viewport(
    meta: dict,
    arrays: dict[str, np.ndarray],
    *,
    layer: str,
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    zoom: float,
    selected_pid: int | None = None,
) -> np.ndarray:
    """把世界快照画成当前视口。纯 CPU、只读。"""
    width = max(64, int(width))
    height = max(64, int(height))
    grid = float(meta["world_grid"])
    base_scale = min(width / grid, height / grid)
    scale = max(1.0e-6, base_scale * float(zoom))

    xs = center_x + (np.arange(width, dtype=np.float32) - width * 0.5) / scale
    ys = center_y - (np.arange(height, dtype=np.float32) - height * 0.5) / scale
    inside_x = (xs >= 0.0) & (xs < grid)
    inside_y = (ys >= 0.0) & (ys < grid)

    engine_name = str(meta.get("engine", ""))
    is_microscopy = engine_name in ("M5Engine", "M6Engine")
    field = _field_rgb(arrays, layer)
    if is_microscopy and layer == "combined":
        # M5 default view: microscopy-like culture medium rather than a synthetic heat map.
        # Resource remains visible as gentle illumination; chemical/damage remain faint context.
        resource = np.asarray(arrays["resource"], dtype=np.float32)
        damage = np.asarray(arrays["damage"], dtype=np.float32)
        res = _normalize(resource)
        dmg = _normalize(damage)
        h0, w0 = resource.shape
        field = np.zeros((h0, w0, 3), dtype=np.float32)
        field[..., 0] = 18.0 + 48.0 * res + 45.0 * dmg
        field[..., 1] = 25.0 + 78.0 * res
        field[..., 2] = 27.0 + 58.0 * res
        marker_field = np.asarray(arrays.get("marker_field", np.zeros((0, h0, w0))), dtype=np.float32)
        if marker_field.ndim == 3:
            for c in range(marker_field.shape[0]):
                v = (_normalize(marker_field[c]) ** 0.6) * 0.10
                color = _MARKER_COLORS[c % len(_MARKER_COLORS)]
                field = field * (1.0 - v[..., None]) + color[None, None, :] * v[..., None]
        field = np.clip(field, 0.0, 255.0)
    fh, fw = field.shape[:2]
    ix = np.clip((xs / grid * fw).astype(np.int32), 0, fw - 1)
    iy = np.clip((ys / grid * fh).astype(np.int32), 0, fh - 1)
    rgb = field[iy[:, None], ix[None, :]].astype(np.uint8, copy=True)
    outside = ~(inside_y[:, None] & inside_x[None, :])
    rgb[outside] = np.asarray((10, 10, 12), dtype=np.uint8)

    x = np.asarray(arrays.get("x", []), dtype=np.float32)
    y = np.asarray(arrays.get("y", []), dtype=np.float32)
    marker = np.asarray(arrays.get("marker", []), dtype=np.int32)
    lengths = np.asarray(arrays.get("genome_len", []), dtype=np.float32)
    pids = np.asarray(arrays.get("pid", []), dtype=np.int64)
    if x.size:
        sx_all = ((x - center_x) * scale + width * 0.5).astype(np.int32)
        sy_all = ((center_y - y) * scale + height * 0.5).astype(np.int32)

        # M5 dynamic bonds are observer-visible physical edges. Draw them before units.
        if "bond_a_pid" in arrays and "bond_b_pid" in arrays:
            screen = {int(pid): (int(sx_all[k]), int(sy_all[k])) for k, pid in enumerate(pids)}
            ba = np.asarray(arrays.get("bond_a_pid", []), dtype=np.int64)
            bb = np.asarray(arrays.get("bond_b_pid", []), dtype=np.int64)
            bs = np.asarray(arrays.get("bond_strength", np.ones(len(ba))), dtype=np.float32)
            bf = np.asarray(arrays.get("bond_last_flow", np.zeros(len(ba))), dtype=np.float32)
            for a_pid, b_pid, strength, flow in zip(ba, bb, bs, bf):
                pa = screen.get(int(a_pid)); pb = screen.get(int(b_pid))
                if pa is None or pb is None:
                    continue
                x0, y0 = pa; x1, y1 = pb
                # Skip long across-screen chords caused by torus wrap; both endpoint dots remain visible.
                if abs(x1 - x0) > width // 2 or abs(y1 - y0) > height // 2:
                    continue
                steps = max(abs(x1 - x0), abs(y1 - y0), 1)
                tt = np.linspace(0.0, 1.0, min(steps + 1, 512), dtype=np.float32)
                xx = np.rint(x0 + (x1 - x0) * tt).astype(np.int32)
                yy = np.rint(y0 + (y1 - y0) * tt).astype(np.int32)
                ok = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                # Flow brightens the edge; hue remains neutral so it does not imply cooperation/attack.
                v = int(np.clip(95.0 + 120.0 * min(1.0, abs(float(flow)) * 20.0) + 35.0 * float(strength), 0, 255))
                rgb[yy[ok], xx[ok]] = (v, v, v)

        sx = sx_all
        sy = sy_all
        visible = (sx >= -12) & (sx < width + 12) & (sy >= -12) & (sy < height + 12)
        sx = sx[visible]
        sy = sy[visible]
        mm = marker[visible]
        ll = lengths[visible]
        pp = pids[visible]

        if is_microscopy:
            phase_all = np.asarray(arrays.get("phase", np.ones_like(pids)), dtype=np.int8)
            phase = phase_all[visible]
            construction_all = np.asarray(
                arrays.get("construction_relation", phase_all == 2), dtype=np.int8
            )
            construction_relation = construction_all[visible] != 0
            energy_all = np.asarray(arrays.get("energy", np.ones_like(x)), dtype=np.float32)
            energy = energy_all[visible]
            if energy.size:
                e_scale = float(np.percentile(energy[np.isfinite(energy)], 90.0)) if np.any(np.isfinite(energy)) else 1.0
                e_scale = max(1.0e-6, e_scale)
                vitality = np.clip(energy / e_scale, 0.0, 1.0)
            else:
                vitality = np.zeros_like(sx, dtype=np.float32)

            # M6 carries real variable body radius. M5 falls back to the fixed world radius.
            radius_all = np.asarray(arrays.get("body_radius", np.full_like(x, float(meta.get("unit_radius", 0.25)))), dtype=np.float32)
            radius_visible = radius_all[visible]
            body_radius_each = np.clip(np.rint(radius_visible * scale), 2, 10).astype(np.int32)
            nascent_radius_each = (
                body_radius_each if engine_name == "M6Engine"
                else np.maximum(1, body_radius_each - 1)
            )

            # Physical body color is independent of the construction/copy relation. For M6 the
            # relation is rendered later as an outer rim; it never changes real body radius.
            if layer == "genome" and ll.size:
                lo = float(np.min(lengths)); hi = float(np.max(lengths)); den = max(1.0, hi - lo)
                gt = np.clip((ll - lo) / den, 0.0, 1.0)
                cell_colors = np.stack(
                    [70.0 + 185.0 * gt, 220.0 - 150.0 * gt, 255.0 - 210.0 * gt], axis=1
                ).astype(np.uint8)
            elif layer == "mass" and engine_name == "M6Engine":
                mass_all = np.asarray(arrays.get("body_mass", np.ones_like(x)), dtype=np.float32)
                mass = mass_all[visible]
                finite_mass = mass[np.isfinite(mass)]
                lo = float(np.min(finite_mass)) if finite_mass.size else 0.0
                hi = float(np.max(finite_mass)) if finite_mass.size else 1.0
                mt = np.clip((mass - lo) / max(1.0e-6, hi - lo), 0.0, 1.0)
                cell_colors = np.stack(
                    [70.0 + 185.0 * mt, 220.0 - 115.0 * mt, 235.0 - 185.0 * mt], axis=1
                ).astype(np.uint8)
            elif layer == "energy":
                et = vitality
                cell_colors = np.stack(
                    [65.0 + 190.0 * et, 70.0 + 180.0 * et, 105.0 + 75.0 * et], axis=1
                ).astype(np.uint8)
            elif layer == "phase":
                active_base = np.tile(np.asarray([75.0, 225.0, 185.0]), (len(phase), 1))
                if engine_name == "M6Engine":
                    cell_colors = active_base.astype(np.uint8)
                else:
                    nascent_base = np.tile(np.asarray([245.0, 175.0, 55.0]), (len(phase), 1))
                    inert_base = np.tile(np.asarray([115.0, 115.0, 125.0]), (len(phase), 1))
                    cell_colors = np.where(
                        (phase == 2)[:, None], nascent_base,
                        np.where((phase == 3)[:, None], inert_base, active_base),
                    ).astype(np.uint8)
            elif layer == "junction":
                if engine_name == "M6Engine":
                    cell_colors = np.tile(np.asarray([185.0, 195.0, 205.0]), (len(phase), 1)).astype(np.uint8)
                else:
                    cell_colors = np.where(
                        (phase == 3)[:, None],
                        np.tile(np.asarray([95.0, 95.0, 105.0]), (len(phase), 1)),
                        np.tile(np.asarray([185.0, 195.0, 205.0]), (len(phase), 1)),
                    ).astype(np.uint8)
            else:
                active_base = np.stack(
                    [85.0 + 55.0 * vitality, 170.0 + 70.0 * vitality, 165.0 + 60.0 * vitality], axis=1
                )
                nascent_base = np.stack(
                    [190.0 + 45.0 * vitality, 140.0 + 45.0 * vitality, 72.0 + 28.0 * vitality], axis=1
                )
                inert_base = np.stack(
                    [95.0 + 30.0 * vitality, 95.0 + 30.0 * vitality, 105.0 + 30.0 * vitality], axis=1
                )
                if engine_name == "M6Engine":
                    cell_colors = active_base.astype(np.uint8)
                else:
                    cell_colors = np.where(
                        (phase == 2)[:, None], nascent_base,
                        np.where((phase == 3)[:, None], inert_base, active_base),
                    ).astype(np.uint8)

            max_r = int(body_radius_each.max()) if body_radius_each.size else 2
            # Draw soft cytoplasm first, then a brighter membrane ring. Vectorized across all units
            # for each raster offset so 1000+ units remain interactive.
            for dx in range(-max_r, max_r + 1):
                for dy in range(-max_r, max_r + 1):
                    d2 = dx * dx + dy * dy
                    if engine_name == "M6Engine":
                        active_mask = d2 <= body_radius_each * body_radius_each
                        nascent_mask = np.zeros_like(active_mask)
                    else:
                        active_mask = (phase != 2) & (d2 <= body_radius_each * body_radius_each)
                        nascent_mask = (phase == 2) & (d2 <= nascent_radius_each * nascent_radius_each)
                    mask = active_mask | nascent_mask
                    if not np.any(mask):
                        continue
                    xx = sx + dx
                    yy = sy + dy
                    inside = mask & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                    if not np.any(inside):
                        continue
                    # Interior is dimmer; membrane is bright. Older engines retain their own
                    # lifecycle rendering; M6 always renders the full real material body.
                    active_ring = active_mask & (d2 >= np.maximum(0, (body_radius_each - 1) ** 2))
                    nascent_ring = nascent_mask & (d2 >= np.maximum(0, (nascent_radius_each - 1) ** 2))
                    ring = active_ring | nascent_ring
                    interior = inside & ~ring
                    if np.any(interior):
                        base = cell_colors[interior].astype(np.float32)
                        if engine_name != "M6Engine" and np.any(phase[interior] == 2):
                            # Hollow nascent interior: only a faint trace of construction matter.
                            nmask = phase[interior] == 2
                            base[nmask] *= 0.38
                        rgb[yy[interior], xx[interior]] = np.clip(base * 0.72, 0, 255).astype(np.uint8)
                    ring_inside = inside & ring
                    if np.any(ring_inside):
                        rgb[yy[ring_inside], xx[ring_inside]] = np.clip(
                            cell_colors[ring_inside].astype(np.float32) * 1.22 + 18.0, 0, 255
                        ).astype(np.uint8)

            if engine_name == "M6Engine" and np.any(construction_relation):
                # Construction is a relation on an already-real structure, not a smaller or
                # hollow lifecycle phase. Draw only an observer overlay outside the true body.
                outer_r = body_radius_each + 2
                inner_r = body_radius_each + 1
                max_outer = int(outer_r.max()) if outer_r.size else 0
                for dx in range(-max_outer, max_outer + 1):
                    for dy in range(-max_outer, max_outer + 1):
                        d2 = dx * dx + dy * dy
                        rim = construction_relation & (d2 <= outer_r * outer_r) & (d2 >= inner_r * inner_r)
                        if not np.any(rim):
                            continue
                        xx = sx + dx
                        yy = sy + dy
                        inside = rim & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                        if np.any(inside):
                            rgb[yy[inside], xx[inside]] = np.asarray([245, 175, 55], dtype=np.uint8)

            # Selected unit gets a thin white microscopy focus ring outside its membrane.
            if selected_pid is not None:
                sel = pp == int(selected_pid)
                if np.any(sel):
                    cx = int(sx[sel][0]); cy = int(sy[sel][0])
                    focus_r = int(body_radius_each[sel][0]) + 3
                    for a in range(0, 360, 6):
                        rad = math.radians(a)
                        xx = int(round(cx + focus_r * math.cos(rad)))
                        yy = int(round(cy + focus_r * math.sin(rad)))
                        if 0 <= xx < width and 0 <= yy < height:
                            rgb[yy, xx] = (245, 245, 245)
            return rgb

        if layer == "genome" and ll.size:
            lo = float(np.min(lengths))
            hi = float(np.max(lengths))
            den = max(1.0, hi - lo)
            t = np.clip((ll - lo) / den, 0.0, 1.0)
            colors = np.stack(
                [70.0 + 185.0 * t, 220.0 - 150.0 * t, 255.0 - 210.0 * t], axis=1
            ).astype(np.uint8)
        else:
            colors = _MARKER_COLORS[mm % len(_MARKER_COLORS)].astype(np.uint8)

        radius = 1 if scale < 4.0 else 2 if scale < 9.0 else 3
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                xx = np.clip(sx + dx, 0, width - 1)
                yy = np.clip(sy + dy, 0, height - 1)
                valid = (sx + dx >= 0) & (sx + dx < width) & (sy + dy >= 0) & (sy + dy < height)
                rgb[yy[valid], xx[valid]] = colors[valid]

        if selected_pid is not None:
            sel = pp == int(selected_pid)
            if np.any(sel):
                cx = int(sx[sel][0])
                cy = int(sy[sel][0])
                for r in (5, 6):
                    for a in range(0, 360, 10):
                        rad = math.radians(a)
                        xx = int(round(cx + r * math.cos(rad)))
                        yy = int(round(cy + r * math.sin(rad)))
                        if 0 <= xx < width and 0 <= yy < height:
                            rgb[yy, xx] = (255, 255, 255)
    return rgb


def _world_point_from_screen(
    meta: dict,
    *,
    sx: float,
    sy: float,
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    zoom: float,
) -> tuple[float, float]:
    grid = float(meta["world_grid"])
    base_scale = min(max(1, width) / grid, max(1, height) / grid)
    scale = base_scale * zoom
    wx = center_x + (sx - width * 0.5) / scale
    wy = center_y - (sy - height * 0.5) / scale
    return wx, wy


def nearest_particle(
    meta: dict,
    arrays: dict[str, np.ndarray],
    *,
    sx: float,
    sy: float,
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    zoom: float,
    max_pixels: float = 12.0,
) -> int | None:
    x = np.asarray(arrays.get("x", []), dtype=np.float32)
    if x.size == 0:
        return None
    y = np.asarray(arrays["y"], dtype=np.float32)
    grid = float(meta["world_grid"])
    scale = min(max(1, width) / grid, max(1, height) / grid) * zoom
    px = (x - center_x) * scale + width * 0.5
    py = (center_y - y) * scale + height * 0.5
    d2 = (px - sx) ** 2 + (py - sy) ** 2
    i = int(np.argmin(d2))
    if float(d2[i]) > float(max_pixels) ** 2:
        return None
    return i


def _format_m5_unit_details(meta: dict, arrays: dict[str, np.ndarray], i: int | None) -> str:
    if i is None:
        return "点击画布中的一个单元，这里会显示它的详细状态。"
    n = len(arrays.get("x", []))
    if not (0 <= int(i) < n):
        return "当前选中的单元已经不在最新快照中。"

    def f(name: str, default=0.0):
        a = arrays.get(name)
        return default if a is None or len(a) <= i else a[i]

    pid = int(f("pid", -1))
    phase = int(f("phase", 0))
    phase_name = {1: "活动单元 ACTIVE", 2: "构造中单元 NASCENT"}.get(phase, f"未知状态 {phase}")
    age = int(f("age", 0))
    energy = float(f("energy", 0.0))
    x = float(f("x", 0.0)); y = float(f("y", 0.0))
    vx = float(f("vx", 0.0)); vy = float(f("vy", 0.0))
    L = int(f("genome_len", 0))
    component_id = int(f("component_id", pid))
    component_size = int(f("component_size", 1))

    lines = [
        f"单元编号：{pid}",
        f"物理状态：{phase_name}",
        f"年龄：{age} 步",
        f"能量：{energy:.6f}",
        f"位置：({x:.3f}, {y:.3f})",
        f"速度：({vx:.4f}, {vy:.4f})",
        "",
        "结构观察（只由观察器计算，不参与动力学）：",
        f"  连通分量编号：{component_id}",
        f"  当前分量大小：{component_size} 个单元",
    ]

    ba = np.asarray(arrays.get("bond_a_pid", []), dtype=np.int64)
    bb = np.asarray(arrays.get("bond_b_pid", []), dtype=np.int64)
    bs = np.asarray(arrays.get("bond_strength", np.zeros(len(ba))), dtype=np.float32)
    br = np.asarray(arrays.get("bond_rest_length", np.zeros(len(ba))), dtype=np.float32)
    bf = np.asarray(arrays.get("bond_last_flow", np.zeros(len(ba))), dtype=np.float32)
    neighbors = []
    for k, (a_pid, b_pid) in enumerate(zip(ba, bb)):
        if int(a_pid) == pid:
            neighbors.append((int(b_pid), k, +1))
        elif int(b_pid) == pid:
            neighbors.append((int(a_pid), k, -1))
    lines += ["", f"物理连接：{len(neighbors)} 条"]
    if neighbors:
        for other, k, sign in neighbors:
            # bond_last_flow >0 means a->b; convert sign so positive means this unit sends outward.
            outward = float(bf[k]) * float(sign)
            lines.append(
                f"  邻居 {other}：强度 {float(bs[k]):.4f}，平衡长度 {float(br[k]):.4f}，"
                f"本步对外能量流 {outward:+.6f}"
            )
    else:
        lines.append("  （当前没有连接）")
    lines += [
        f"  本单元净 bond 能量流：{float(f('last_bond_net_flow')):+.6f}",
        f"  bond 机械负载：{float(f('bond_load_sum')):+.6f}",
        f"  表面信号：{float(f('surface_signal')):+.6f}",
        f"  当前连接倾向输出：{float(f('bond_affinity')):+.6f}",
        f"  当前能量势输出：{float(f('bond_energy_potential')):+.6f}",
    ]

    lines += [
        "",
        "局部构造输出：",
        f"  构造作用量：{float(f('build_effort')):+.6f}",
        f"  构造偏移：({float(f('build_offset_x')):+.6f}, {float(f('build_offset_y')):+.6f})",
        f"  模板权重：{float(f('template_weight')):+.6f}",
    ]
    if phase == 2:
        lines += [
            f"  构造者单元 PID：{int(f('builder_pid', -1))}",
            f"  遗传复制进度：{int(f('copy_progress', 0))} / {int(f('copy_target_len', 0))} 条",
            "  物质来源：构造开始时从当前位置自由物质池占用 1 个物质量子",
        ]
    else:
        lines.append("  物质状态：当前单元占用 1 个物质量子；ACTIVE 后不保留“物种/亲代”动力学标签")

    lo_words = np.asarray(arrays.get("genome_lo", np.zeros((n, 0), dtype=np.uint32)), dtype=np.uint32)
    hi_words = np.asarray(arrays.get("genome_hi", np.zeros((n, 0), dtype=np.uint32)), dtype=np.uint32)
    lines += ["", f"遗传程序：{L} 条 64 位 reaction"]
    if lo_words.ndim == 2 and hi_words.ndim == 2 and i < lo_words.shape[0] and L > 0:
        upto = min(L, lo_words.shape[1], hi_words.shape[1])
        for j in range(upto):
            lo = int(lo_words[i, j]); hi = int(hi_words[i, j])
            lines.append("  " + explain_reaction_zh(lo, hi, j))
            lines.append(f"      原始码：0x{hi:08X}{lo:08X}")
    else:
        lines.append("  （当前没有已完成的 reaction）")

    persistent = np.asarray(arrays.get("program_state", np.zeros((n, 0))), dtype=np.float32)
    lines += ["", "内部持续状态（跨时间保留）："]
    if persistent.ndim == 2 and i < persistent.shape[0] and persistent.shape[1] > 0:
        upto = min(max(L, int(f("copy_target_len", 0))), persistent.shape[1])
        for j, value in enumerate(persistent[i, :upto]):
            lines.append(f"  状态 {j:03d}：{float(value):+.6f}")
    else:
        lines.append("  （无可显示状态）")

    try:
        grid = float(meta["world_grid"])
        resource = np.asarray(arrays["resource"])
        damage = np.asarray(arrays["damage"])
        fx = min(resource.shape[1] - 1, max(0, int(x / grid * resource.shape[1])))
        fy = min(resource.shape[0] - 1, max(0, int(y / grid * resource.shape[0])))
        lines += [
            "",
            "脚下世界状态（观察快照近似）：",
            f"  资源：{float(resource[fy, fx]):.6f}",
            f"  损伤：{float(damage[fy, fx]):.6f}",
        ]
        if "persistent_substrate" in arrays:
            lines.append(f"  持久痕迹：{float(arrays['persistent_substrate'][fy, fx]):+.6f}")
        if "free_matter" in arrays:
            lines.append(f"  自由构造物质：{int(round(float(arrays['free_matter'][fy, fx])))} 个量子")
    except Exception:
        pass
    return "\n".join(lines)


def _format_m6_unit_details(meta: dict, arrays: dict[str, np.ndarray], i: int | None) -> str:
    if i is None:
        return "点击画布中的一个 M6 身体，这里会显示真实物质、能量、构造和连接状态。"
    n = len(arrays.get("x", []))
    if not (0 <= int(i) < n):
        return "当前选中的 M6 身体已经不在最新完整快照中。"

    def f(name: str, default=0.0):
        a = arrays.get(name)
        return default if a is None or len(a) <= i else a[i]

    pid = int(f("pid", -1))
    phase = int(f("phase", 0))
    phase_name = "物质结构" if phase == 1 else f"旧快照状态 {phase}（新模型载入后迁移为普通结构）"
    constructing = bool(int(f("construction_relation", 1 if phase == 2 else 0)))
    material = np.asarray(arrays.get("material", np.zeros((n, 4), dtype=np.int32)))
    parts = material[i] if material.ndim == 2 and i < material.shape[0] else np.zeros(4, dtype=np.int32)
    lines = [
        f"身体 PID：{pid}",
        f"物理状态：{phase_name}",
        f"构造复制关系：{'进行中' if constructing else '无'}",
        f"年龄：{int(f('age', 0))} 步",
        f"位置：({float(f('x')):.3f}, {float(f('y')):.3f})",
        f"速度：({float(f('vx')):+.4f}, {float(f('vy')):+.4f})",
        f"work energy：{float(f('energy')):.6f}",
        f"真实身体质量：{float(f('body_mass')):.6f}",
        f"真实身体半径：{float(f('body_radius')):.6f}",
        f"4态身体物质 S0/S1/S2/S3：{' / '.join(str(int(v)) for v in parts[:4])} microquanta",
        f"界面屏障状态：{float(f('interface_state')):.6f}",
        "",
        f"基因长度：{int(f('genome_len', 0))} 条 64 位 reaction",
        f"连通分量：{int(f('component_id', pid))}，大小 {int(f('component_size', 1))}",
        f"junction 机械负载：{float(f('bond_load_sum')):+.6f}",
        f"junction 净能量流：{float(f('last_bond_net_flow')):+.6f}",
        f"表面信号：{float(f('surface_signal')):+.6f}",
        f"连接倾向输出：{float(f('bond_affinity')):+.6f}",
        f"连接能量势：{float(f('bond_energy_potential')):+.6f}",
        "",
        "生长 / 构造关系：",
        f"  build effort：{float(f('build_effort')):+.6f}",
        f"  build offset：({float(f('build_offset_x')):+.5f}, {float(f('build_offset_y')):+.5f})",
        f"  template weight：{float(f('template_weight')):+.6f}",
        f"  builder PID：{int(f('builder_pid', -1)) if constructing else -1}",
        f"  hereditary copy：{int(f('copy_progress', 0))} / {int(f('copy_target_len', 0))}",
        "",
        "横向遗传片段：",
        f"  source PID：{int(f('fragment_source_pid', -1))}",
        f"  progress：{int(f('fragment_progress', 0))} / {int(f('fragment_target_len', 0))}",
        f"  mode：{int(f('fragment_mode', 0))}",
    ]

    ba = np.asarray(arrays.get("bond_a_pid", []), dtype=np.int64)
    bb = np.asarray(arrays.get("bond_b_pid", []), dtype=np.int64)
    bs = np.asarray(arrays.get("bond_strength", np.zeros(len(ba))), dtype=np.float32)
    bf = np.asarray(arrays.get("bond_last_flow", np.zeros(len(ba))), dtype=np.float32)
    neighbors = []
    for k, (a_pid, b_pid) in enumerate(zip(ba, bb)):
        if int(a_pid) == pid:
            neighbors.append((int(b_pid), k, +1))
        elif int(b_pid) == pid:
            neighbors.append((int(a_pid), k, -1))
    lines += ["", f"真实 junction：{len(neighbors)} 条"]
    for other, k, sign in neighbors[:16]:
        lines.append(
            f"  -> PID {other}：强度 {float(bs[k]):.4f}，对外能量流 {float(bf[k]) * sign:+.6f}"
        )
    if not neighbors:
        lines.append("  （当前没有 junction）")

    try:
        x = float(f("x")); y = float(f("y")); grid = float(meta["world_grid"])
        resource = np.asarray(arrays["resource"])
        fy = min(resource.shape[0] - 1, max(0, int(y / grid * resource.shape[0])))
        fx = min(resource.shape[1] - 1, max(0, int(x / grid * resource.shape[1])))
        lines += [
            "",
            "脚下环境（观察近似）：",
            f"  高势自由物质 S0：{float(resource[fy, fx]):.3f}",
            f"  总自由物质：{float(arrays['free_matter'][fy, fx]):.3f}",
            f"  残骸能量场：{float(arrays['damage'][fy, fx]):.6f}",
            f"  持久痕迹：{float(arrays['persistent_substrate'][fy, fx]):+.6f}",
        ]
    except Exception:
        pass
    return "\n".join(lines)


def format_particle_details(meta: dict, arrays: dict[str, np.ndarray], i: int | None) -> str:
    if str(meta.get("engine", "")) == "M6Engine":
        return _format_m6_unit_details(meta, arrays, i)
    if str(meta.get("engine", "")) == "M5Engine":
        return _format_m5_unit_details(meta, arrays, i)
    if i is None:
        return "点击画布中的一个粒子，这里会显示它的详细状态。"
    n = len(arrays.get("x", []))
    if not (0 <= int(i) < n):
        return "当前选中的粒子已经不在最新快照中。"

    def f(name: str, default=0.0):
        a = arrays.get(name)
        return default if a is None or len(a) <= i else a[i]

    pid = int(f("pid", -1))
    lineage = int(f("lineage", -1))
    marker = int(f("marker", -1))
    age = int(f("age", 0))
    energy = float(f("energy", 0.0))
    x = float(f("x", 0.0))
    y = float(f("y", 0.0))
    vx = float(f("vx", 0.0))
    vy = float(f("vy", 0.0))
    u = float(f("u", 0.0))
    theta = float(f("theta", 0.0))
    sigma = float(f("sigma", 0.0))
    L = int(f("genome_len", 0))
    w = np.asarray(arrays.get("w", np.zeros((n, 0))), dtype=np.float32)
    words = np.asarray(arrays.get("genome_words", np.zeros((n, 0), dtype=np.uint32)), dtype=np.uint32)
    persistent = np.asarray(arrays.get("program_state", np.zeros((n, 0))), dtype=np.float32)

    lines = [
        f"个体编号：{pid}",
        f"谱系编号：{lineage}",
        f"年龄：{age} 步",
        f"能量：{energy:.6f}",
        f"位置：({x:.3f}, {y:.3f})",
        f"速度：({vx:.4f}, {vy:.4f})",
        f"标记类型：{marker}",
        "",
        f"摄取参数：{u:.6f}",
        f"分裂阈值：{theta:.6f}",
        f"变异参数：{sigma:.6f}",
        f"基因长度：{L} 个 32 位遗传字",
    ]
    if w.ndim == 2 and i < w.shape[0]:
        vals = w[i]
        if vals.size:
            lines += ["", "趋化权重：", f"  资源：{float(vals[0]):+.5f}"]
            for j, v in enumerate(vals[1:], start=0):
                lines.append(f"  标记{j}：{float(v):+.5f}")

    if "program_move_x" in arrays:
        lines += [
            "",
            "当前遗传程序输出：",
            f"  移动 X：{float(f('program_move_x')):+.6f}",
            f"  移动 Y：{float(f('program_move_y')):+.6f}",
            f"  摄取调制：{float(f('program_u_log')):+.6f}",
            f"  分泌调制：{float(f('program_emit_log')):+.6f}",
        ]
        if "program_substrate_write" in arrays:
            lines.append(f"  持久痕迹写入请求：{float(f('program_substrate_write')):+.6f}")

    lines += ["", "遗传程序（中文解释）："]
    if words.ndim == 2 and i < words.shape[0] and L > 0:
        valid = words[i, : min(L, words.shape[1])]
        for j, word in enumerate(valid):
            decoded = decode_word(int(word))
            offset = decode_state_offset(int(word))
            target = j + offset
            state_note = ""
            if int(decoded["src"]) == 9 or int(decoded["dst"]) == 28:
                state_note = f"，状态目标位置 {target}（相对 {offset:+d}）"
            lines.append(
                f"  {j:02d}：读取“{_source_name(int(decoded['src']))}” → "
                f"写入“{_destination_name(int(decoded['dst']))}”，"
                f"增益 {float(decoded['gain']):+.3f}，偏置 {float(decoded['bias']):+.3f}{state_note}"
            )
            lines.append(f"      原始码：0x{int(word):08X}")
    else:
        lines.append("  （当前没有开放遗传字）")

    # 用降采样场给出近似局部环境，只作观察。
    try:
        grid = float(meta["world_grid"])
        resource = arrays["resource"]
        damage = arrays["damage"]
        fx = min(resource.shape[1] - 1, max(0, int(x / grid * resource.shape[1])))
        fy = min(resource.shape[0] - 1, max(0, int(y / grid * resource.shape[0])))
        lines += [
            "",
            "附近环境（观察快照近似）：",
            f"  资源：{float(resource[fy, fx]):.6f}",
            f"  损伤：{float(damage[fy, fx]):.6f}",
        ]
        substrate = arrays.get("persistent_substrate")
        if substrate is not None:
            lines.append(f"  持久痕迹：{float(substrate[fy, fx]):+.6f}")
    except Exception:
        pass

    if persistent.ndim == 2 and i < persistent.shape[0] and persistent.shape[1] > 0:
        lines += ["", "内部持续状态（跨时间保留）："]
        for j, value in enumerate(persistent[i, : min(L, persistent.shape[1])]):
            lines.append(f"  状态 {j:02d}：{float(value):+.6f}")
    else:
        lines += ["", "内部持续状态：当前世界未开放。"]
    return "\n".join(lines)


class LiveViewer:
    def __init__(self, preview_root: str = "results/live"):
        self.preview_root = Path(preview_root)
        self.root = tk.Tk()
        self.root.title("数字生命培养皿 · 显微实时观察")
        self.root.geometry("1180x820")
        self.root.minsize(860, 620)

        self.worlds: list[dict] = []
        self.world_by_label: dict[str, dict] = {}
        self.meta: dict | None = None
        self.arrays: dict[str, np.ndarray] | None = None
        self.motion_arrays: dict[str, np.ndarray] | None = None
        self.motion_step: int | None = None
        self.motion_mtime_ns: int | None = None
        self.preview_mtime_ns: int | None = None
        self.current_world_dir: str | None = None
        self.last_step: int | None = None
        self.selected_pid: int | None = None
        self.selected_index: int | None = None
        self.center_x = 0.0
        self.center_y = 0.0
        self.zoom = 1.0
        self.photo = None
        self.drag_start: tuple[float, float] | None = None
        self.drag_center_start: tuple[float, float] | None = None
        self.drag_moved = False
        self.detail_scroll_lock_until = 0.0
        self.pending_detail_text: str | None = None
        self.detail_last_text = ""
        self.last_slow_poll = 0.0

        self.world_var = tk.StringVar(value="")
        self.layer_var = tk.StringVar(value="综合")
        self.auto_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="正在寻找观察快照……")
        self.summary_var = tk.StringVar(value="")

        self._build_ui()
        self.scan_worlds(select_first=True)
        self.root.after(MOTION_POLL_MS, self._poll)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        top = ttk.Frame(self.root, padding=8)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="世界：").grid(row=0, column=0, sticky="w")
        self.world_combo = ttk.Combobox(top, textvariable=self.world_var, state="readonly")
        self.world_combo.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.world_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_selected_world(reset_view=True))

        ttk.Label(top, text="图层：").grid(row=0, column=2)
        layer_combo = ttk.Combobox(
            top, textvariable=self.layer_var, values=list(_LAYER_LABELS), state="readonly", width=13
        )
        layer_combo.grid(row=0, column=3, padx=(0, 8))
        layer_combo.bind("<<ComboboxSelected>>", lambda _e: self.redraw())

        ttk.Checkbutton(top, text="自动刷新", variable=self.auto_var).grid(row=0, column=4, padx=4)
        ttk.Button(top, text="立即刷新", command=self.refresh_current).grid(row=0, column=5, padx=4)
        ttk.Button(top, text="放大", command=lambda: self.zoom_by(1.25)).grid(row=0, column=6, padx=2)
        ttk.Button(top, text="缩小", command=lambda: self.zoom_by(0.8)).grid(row=0, column=7, padx=2)
        ttk.Button(top, text="聚焦生命", command=self.focus_life).grid(row=0, column=8, padx=4)
        ttk.Button(top, text="全世界", command=self.reset_view).grid(row=0, column=9, padx=4)

        body = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        body.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        left = ttk.Frame(body)
        right = ttk.Frame(body, width=330)
        body.add(left, weight=5)
        body.add(right, weight=2)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)
        right.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(left, bg="#0a0a0c", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.reset_view())

        ttk.Label(right, text="世界状态", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, sticky="w", pady=(2, 4)
        )
        ttk.Label(right, textvariable=self.summary_var, justify="left").grid(
            row=1, column=0, sticky="ew", pady=(0, 8)
        )
        ttk.Separator(right).grid(row=2, column=0, sticky="ew", pady=4)
        ttk.Label(right, text="选中单元", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=3, column=0, sticky="w", pady=(4, 4)
        )

        detail_frame = ttk.Frame(right)
        detail_frame.grid(row=4, column=0, sticky="nsew")
        detail_frame.rowconfigure(0, weight=1)
        detail_frame.columnconfigure(0, weight=1)
        self.detail = tk.Text(
            detail_frame,
            wrap="none",
            width=38,
            font=("Microsoft YaHei UI", 10),
            relief="solid",
            borderwidth=1,
        )
        self.detail_scroll = ttk.Scrollbar(detail_frame, orient="vertical", command=self.detail.yview)
        detail_scroll_x = ttk.Scrollbar(detail_frame, orient="horizontal", command=self.detail.xview)
        self.detail.configure(yscrollcommand=self.detail_scroll.set, xscrollcommand=detail_scroll_x.set)
        self.detail.grid(row=0, column=0, sticky="nsew")
        self.detail_scroll.grid(row=0, column=1, sticky="ns")
        detail_scroll_x.grid(row=1, column=0, sticky="ew")
        self.detail.bind("<MouseWheel>", self._on_detail_wheel)
        self._set_detail("点击画布中的一个粒子，这里会显示它的详细状态。")

        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(8, 3)).grid(
            row=2, column=0, sticky="ew"
        )

    def _on_detail_wheel(self, event):
        """右侧详情独立滚动；不要把滚轮事件传给世界画布。"""
        self.detail_scroll_lock_until = time.monotonic() + 1.2
        delta = -1 if event.delta > 0 else 1
        self.detail.yview_scroll(delta * 3, "units")
        return "break"

    def _set_detail(self, text: str, *, preserve_scroll: bool = False) -> None:
        if preserve_scroll and time.monotonic() < self.detail_scroll_lock_until:
            self.pending_detail_text = text
            return
        if text == self.detail_last_text:
            return
        old_y = self.detail.yview()[0] if preserve_scroll else 0.0
        self.detail.configure(yscrollcommand="")
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")
        self.detail.update_idletasks()
        self.detail.yview_moveto(old_y)
        self.detail.configure(yscrollcommand=self.detail_scroll.set)
        self.detail_scroll.set(*self.detail.yview())
        self.detail_last_text = text
        self.pending_detail_text = None

    def _flush_pending_detail(self) -> None:
        if self.pending_detail_text is None or time.monotonic() < self.detail_scroll_lock_until:
            return
        text = self.pending_detail_text
        self.pending_detail_text = None
        self._set_detail(text, preserve_scroll=True)

    def _display_arrays(self) -> dict[str, np.ndarray] | None:
        if self.arrays is None:
            return None
        if self.motion_arrays is None:
            return self.arrays
        merged = dict(self.arrays)
        merged.update(self.motion_arrays)
        return merged

    def _refresh_motion(self, *, force: bool = False) -> bool:
        if self.current_world_dir is None:
            return False
        path = latest_motion_path(self.current_world_dir)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return False
        signature = (path.name, mtime)
        if not force and signature == self.motion_mtime_ns:
            return False
        try:
            step, arrays = load_motion(self.current_world_dir)
        except Exception:
            return False
        self.motion_step = step
        self.motion_arrays = arrays
        self.motion_mtime_ns = signature
        return True

    def _world_label(self, row: dict) -> str:
        name = str(row.get("display_name") or row.get("world_id") or "未命名世界")
        seed = row.get("seed", "?")
        return f"{name} ｜ 随机种子 {seed}"

    def scan_worlds(self, select_first: bool = False) -> None:
        previous_dir = self.current_world_dir
        rows = discover_preview_worlds(self.preview_root)
        self.worlds = rows
        self.world_by_label.clear()
        labels = []
        for row in rows:
            label = self._world_label(row)
            labels.append(label)
            self.world_by_label[label] = row
        self.world_combo["values"] = labels

        if not labels:
            self.status_var.set(f"还没有可看的世界。等待 {self.preview_root} 下出现观察快照。")
            return

        chosen = None
        if previous_dir:
            for label, row in self.world_by_label.items():
                if row.get("world_dir") == previous_dir:
                    chosen = label
                    break
        if chosen is None and (select_first or not self.world_var.get()):
            chosen = labels[0]
        if chosen is not None and (self.world_var.get() != chosen or self.current_world_dir is None):
            self.world_var.set(chosen)
            self.load_selected_world(reset_view=self.meta is None)

    def load_selected_world(self, reset_view: bool = False) -> None:
        row = self.world_by_label.get(self.world_var.get())
        if not row:
            return
        world_dir = str(row["world_dir"])
        try:
            meta, arrays = load_preview(world_dir)
        except Exception as exc:
            self.status_var.set(f"读取快照失败：{exc}")
            return
        self.meta = meta
        self.arrays = arrays
        self.current_world_dir = world_dir
        self.last_step = int(meta.get("step", 0))
        try:
            self.preview_mtime_ns = (Path(world_dir) / "latest.json").stat().st_mtime_ns
        except OSError:
            self.preview_mtime_ns = None
        self.motion_arrays = None
        self.motion_step = None
        self.motion_mtime_ns = None
        self._refresh_motion(force=True)
        if reset_view:
            self.selected_pid = None
            self.selected_index = None
            if str(meta.get("engine", "")) == "M6Engine":
                self.focus_life(redraw=False)
            else:
                self.reset_view(redraw=False)
        else:
            self._rebind_selected_index()
        self._update_summary()
        self.redraw()
        self.status_var.set(
            f"正在查看：{meta.get('display_name', meta.get('world_id', '世界'))}，快照第 {self.last_step:,} 步。"
        )

    def _rebind_selected_index(self) -> None:
        if self.selected_pid is None or self.arrays is None:
            self.selected_index = None
            return
        pids = np.asarray(self.arrays.get("pid", []), dtype=np.int64)
        hit = np.flatnonzero(pids == int(self.selected_pid))
        self.selected_index = int(hit[0]) if hit.size else None
        if self.selected_index is None:
            self._set_detail("这个个体已经不在最新快照里，可能已经死亡。", preserve_scroll=False)
        else:
            self._set_detail(
                format_particle_details(self.meta, self.arrays, self.selected_index),
                preserve_scroll=True,
            )

    def refresh_current(self) -> None:
        if self.current_world_dir is None:
            self.scan_worlds(select_first=True)
            return
        meta_path = Path(self.current_world_dir) / "latest.json"
        try:
            mtime = meta_path.stat().st_mtime_ns
        except OSError:
            return
        if mtime == self.preview_mtime_ns:
            return
        try:
            meta, arrays = load_preview(self.current_world_dir)
        except Exception as exc:
            self.status_var.set(f"刷新失败：{exc}")
            return
        changed = int(meta.get("step", -1)) != self.last_step
        self.meta = meta
        self.arrays = arrays
        self.last_step = int(meta.get("step", 0))
        self.preview_mtime_ns = mtime
        self._rebind_selected_index()
        self._update_summary()
        self.redraw()
        if changed:
            self.status_var.set(f"已更新到第 {self.last_step:,} 步。")

    def _update_summary(self) -> None:
        if not self.meta:
            self.summary_var.set("")
            return
        stats = self.meta.get("stats", {})
        display = self._display_arrays()
        live_step = self.motion_step if self.motion_step is not None else int(self.meta.get("step", 0))
        live_population = len(display.get("x", [])) if display is not None else int(self.meta.get("population", 0))
        if str(self.meta.get("engine", "")) == "M6Engine":
            emergence = {}
            if self.current_world_dir:
                try:
                    with open(Path(self.current_world_dir) / "emergence.json", encoding="utf-8-sig") as fh:
                        emergence = json.load(fh)
                except Exception:
                    emergence = {}
            coherence = emergence.get("多体连接速度一致性")
            coherence_text = "-" if coherence is None else f"{float(coherence):.3f}"
            lines = [
                f"实时画面步数：{int(live_step):,}",
                f"完整详情步数：{int(self.meta.get('step', 0)):,}",
                f"当前物质结构总数：{int(live_population):,}",
                f"物质结构：{int(stats.get('物质结构', 0)):,}",
                f"当前构造复制关系：{int(stats.get('构造复制关系', 0)):,}",
                f"累计构造后代：{int(stats.get('累计构造后代', 0)):,}",
                f"junction：{int(stats.get('连接数', 0)):,}",
                f"观察者连通分量：{int(stats.get('连通分量', 0)):,}",
                f"最大连接体：{int(emergence.get('最大连接体大小', 1)):,} ｜ 多体连接体：{int(emergence.get('多体连接体数', 0)):,}",
                f"最长 junction 寿命下界：{int(emergence.get('最长junction寿命下界_步', 0)):,} 步",
                f"连接体速度一致性：{coherence_text}",
                f"HGT 活跃会话：{int(emergence.get('当前HGT会话', 0)):,}",
                f"本采样 新结构/复制完成/构造中断/结构消失：{int(emergence.get('本采样新增结构', 0))} / {int(emergence.get('本采样复制完成', 0))} / {int(emergence.get('本采样构造关系中断', 0))} / {int(emergence.get('本采样结构完全消失', 0))}",
                f"本步结构 得/失物质：{float(emergence.get('结构净得物质量_本步', 0.0)):.4f} / {float(emergence.get('结构净失物质量_本步', 0.0)):.4f}",
                f"本步 junction 能量流|Σ|：{float(emergence.get('junction能量流绝对和_本步', 0.0)):.6f}",
                f"自由物质量子：{int(stats.get('自由物质量子', 0)):,}",
                f"基因最短/中位/最长：{stats.get('基因最短', '-')} / {stats.get('基因中位', '-')} / {stats.get('基因最长', '-')}",
                f"容量截断 单元/基因/接触/junction：{int(stats.get('单元容量截断', 0))} / {int(stats.get('基因容量截断', 0))} / {int(stats.get('接触容量截断', 0))} / {int(stats.get('连接容量截断', 0))}",
                f"视图缩放：{self.zoom:.2f}×",
            ]
            self.summary_var.set("\n".join(lines))
            return
        if str(self.meta.get("engine", "")) == "M5Engine":
            lines = [
                f"实时画面步数：{int(live_step):,}",
                f"完整详情步数：{int(self.meta.get('step', 0)):,}",
                f"当前物质单元：{int(live_population):,}",
                f"活动单元：{int(stats.get('活动单元', 0)):,}",
                f"构造中单元：{int(stats.get('构造中单元', 0)):,}",
                f"物理连接：{int(stats.get('连接数', 0)):,}",
                f"观察者连通分量：{int(stats.get('连通分量', 0)):,}",
                f"自由物质量子：{int(stats.get('自由物质量子', 0)):,}",
                f"基因最短/中位/最长：{stats.get('基因最短', '-')} / {stats.get('基因中位', '-')} / {stats.get('基因最长', '-')}",
                f"容量截断 单元/基因/连接：{int(stats.get('单元容量截断', 0))} / {int(stats.get('基因容量截断', 0))} / {int(stats.get('连接容量截断', 0))}",
                f"视图缩放：{self.zoom:.2f}×",
            ]
            self.summary_var.set("\n".join(lines))
            return
        lines = [
            f"实时画面步数：{int(live_step):,}",
            f"完整详情步数：{int(self.meta.get('step', 0)):,}",
            f"人口：{int(live_population):,}",
            f"累计分裂：{int(stats.get('累计分裂', 0)):,}",
            f"密集区分裂：{int(stats.get('密集区分裂', 0)):,}",
            f"基因最短：{stats.get('基因最短', '-')}",
            f"基因中位：{stats.get('基因中位', '-')}",
            f"基因最长：{stats.get('基因最长', '-')}",
            f"视图缩放：{self.zoom:.2f}×",
        ]
        self.summary_var.set("\n".join(lines))

    def reset_view(self, redraw: bool = True) -> None:
        if self.meta:
            g = float(self.meta["world_grid"])
            self.center_x = g * 0.5
            self.center_y = g * 0.5
        self.zoom = 1.0
        if redraw:
            self._update_summary()
            self.redraw()

    def focus_life(self, redraw: bool = True) -> None:
        """Observer-only fit of current programmable bodies; never writes to the world."""
        display = self._display_arrays()
        if not self.meta or display is None:
            return
        x = np.asarray(display.get("x", []), dtype=np.float32)
        y = np.asarray(display.get("y", []), dtype=np.float32)
        if x.size == 0:
            self.reset_view(redraw=redraw)
            return
        phase = np.asarray(display.get("phase", np.ones(len(x))), dtype=np.int8)
        if str(self.meta.get("engine", "")) == "M6Engine":
            programmable = phase == 1
        else:
            # Older engines still use their own lifecycle representation.
            programmable = (phase == 1) | (phase == 2)
        if np.any(programmable):
            x = x[programmable]
            y = y[programmable]

        # Fit the programmable-body bounding box with generous context. This is observer-only:
        # it changes only camera center/zoom, never body coordinates or dynamics.
        g = float(self.meta["world_grid"])
        min_x, max_x = float(np.min(x)), float(np.max(x))
        min_y, max_y = float(np.min(y)), float(np.max(y))
        span_x = max(3.0, max_x - min_x)
        span_y = max(3.0, max_y - min_y)
        self.center_x = (min_x + max_x) * 0.5
        self.center_y = (min_y + max_y) * 0.5

        cw = max(640, self.canvas.winfo_width())
        ch = max(480, self.canvas.winfo_height())
        base_scale = min(cw / g, ch / g)
        target_scale = min(cw / (span_x * 1.30), ch / (span_y * 1.30))
        self.zoom = min(32.0, max(0.65, target_scale / max(1.0e-9, base_scale)))
        self._clamp_center()
        if redraw:
            self._update_summary()
            self.redraw()

    def zoom_by(self, factor: float, anchor: tuple[float, float] | None = None) -> None:
        if not self.meta:
            return
        old = self.zoom
        new = min(32.0, max(0.65, old * factor))
        if abs(new - old) < 1.0e-9:
            return
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        if anchor is None:
            anchor = (cw * 0.5, ch * 0.5)
        wx, wy = _world_point_from_screen(
            self.meta,
            sx=anchor[0],
            sy=anchor[1],
            width=cw,
            height=ch,
            center_x=self.center_x,
            center_y=self.center_y,
            zoom=old,
        )
        self.zoom = new
        g = float(self.meta["world_grid"])
        base = min(cw / g, ch / g)
        scale = base * new
        self.center_x = wx - (anchor[0] - cw * 0.5) / scale
        self.center_y = wy + (anchor[1] - ch * 0.5) / scale
        self._clamp_center()
        self._update_summary()
        self.redraw()

    def _clamp_center(self) -> None:
        if not self.meta:
            return
        g = float(self.meta["world_grid"])
        self.center_x = min(g, max(0.0, self.center_x))
        self.center_y = min(g, max(0.0, self.center_y))

    def _on_wheel(self, event) -> None:
        self.zoom_by(1.18 if event.delta > 0 else 1 / 1.18, anchor=(event.x, event.y))

    def _on_press(self, event) -> None:
        self.drag_start = (float(event.x), float(event.y))
        self.drag_center_start = (self.center_x, self.center_y)
        self.drag_moved = False

    def _on_drag(self, event) -> None:
        if not self.meta or self.drag_start is None or self.drag_center_start is None:
            return
        dx = float(event.x) - self.drag_start[0]
        dy = float(event.y) - self.drag_start[1]
        if abs(dx) + abs(dy) > 3:
            self.drag_moved = True
        g = float(self.meta["world_grid"])
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        scale = min(cw / g, ch / g) * self.zoom
        self.center_x = self.drag_center_start[0] - dx / scale
        self.center_y = self.drag_center_start[1] + dy / scale
        self._clamp_center()
        self.redraw()

    def _on_release(self, event) -> None:
        if not self.drag_moved:
            self.select_particle(event.x, event.y)
        self.drag_start = None
        self.drag_center_start = None
        self.drag_moved = False

    def select_particle(self, sx: float, sy: float) -> None:
        display = self._display_arrays()
        if not self.meta or display is None:
            return
        i = nearest_particle(
            self.meta,
            display,
            sx=sx,
            sy=sy,
            width=max(1, self.canvas.winfo_width()),
            height=max(1, self.canvas.winfo_height()),
            center_x=self.center_x,
            center_y=self.center_y,
            zoom=self.zoom,
        )
        self.selected_index = i
        if i is None:
            self.selected_pid = None
            self._set_detail("这里没有足够近的粒子。放大后再点会更容易选中。")
        else:
            self.selected_pid = int(np.asarray(display["pid"])[i])
            self._rebind_selected_index()
        self.redraw()

    def redraw(self) -> None:
        display = self._display_arrays()
        if not self.meta or display is None:
            return
        cw = max(64, self.canvas.winfo_width())
        ch = max(64, self.canvas.winfo_height())
        # 控制纯 CPU 重绘成本；窗口再大也不超过约 900x900 像素的底图。
        scale_down = max(1.0, max(cw / 900.0, ch / 900.0))
        rw = max(64, int(cw / scale_down))
        rh = max(64, int(ch / scale_down))
        rgb = render_viewport(
            self.meta,
            display,
            layer=_LAYER_LABELS.get(self.layer_var.get(), "combined"),
            width=rw,
            height=rh,
            center_x=self.center_x,
            center_y=self.center_y,
            zoom=self.zoom,
            selected_pid=self.selected_pid,
        )
        # 若画布很大，用最近邻重复到近似画布尺寸；不依赖 Pillow。
        if rw != cw or rh != ch:
            yi = np.clip((np.arange(ch) / ch * rh).astype(np.int32), 0, rh - 1)
            xi = np.clip((np.arange(cw) / cw * rw).astype(np.int32), 0, rw - 1)
            rgb = rgb[yi[:, None], xi[None, :]]
        self.photo = tk.PhotoImage(data=ppm_bytes(rgb), format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        if str(self.meta.get("engine", "")) == "M6Engine":
            stats = self.meta.get("stats", {})
            step = int(self.motion_step if self.motion_step is not None else self.meta.get("step", 0))
            hud = (
                f"M6  step {step:,}  ｜ 结构 {int(stats.get('物质结构', 0))}  "
                f"构造关系 {int(stats.get('构造复制关系', 0))}  "
                f"junction {int(stats.get('连接数', 0))}\n"
                f"图层：{self.layer_var.get()}  ｜ 缩放 {self.zoom:.2f}×  ｜ 点击身体查看真实物质 / 能量 / 遗传状态"
            )
            self.canvas.create_rectangle(8, 8, min(cw - 8, 690), 55, fill="#080b0d", outline="#4b5960")
            self.canvas.create_text(
                18, 15, text=hud, anchor="nw", fill="#e8edef", font=("Microsoft YaHei UI", 9)
            )

    def _poll(self) -> None:
        try:
            if self.auto_var.get():
                now = time.monotonic()
                if self._refresh_motion():
                    self._update_summary()
                    self.redraw()
                if now - self.last_slow_poll >= 1.0:
                    previous_count = len(self.worlds)
                    self.scan_worlds(select_first=not self.worlds)
                    if self.current_world_dir:
                        self.refresh_current()
                    if len(self.worlds) != previous_count:
                        self.status_var.set(f"发现 {len(self.worlds)} 个可观察世界。")
                    self.last_slow_poll = now
                self._flush_pending_detail()
        except Exception as exc:
            # The observer is not part of world dynamics. A transient/incompatible frame must
            # never kill Tk's periodic callback and permanently freeze an otherwise live view.
            self.status_var.set(f"观察帧刷新失败，继续重试：{exc}")
        finally:
            self.root.after(MOTION_POLL_MS, self._poll)

    def run(self) -> None:
        self.root.mainloop()


def run_live_view(preview_root: str = "results/live") -> None:
    LiveViewer(preview_root=preview_root).run()
