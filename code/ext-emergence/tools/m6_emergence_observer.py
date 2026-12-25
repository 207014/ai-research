"""Observer-only longitudinal physical metrics for an M6 snapshot stream.

Construction is an open copying/material-transfer relation between ordinary material structures.
This observer never invents lifecycle states and never mutates M6.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.preview import load_preview

HISTORY_SCHEMA = 3


def _empty_history() -> dict:
    return {
        "schema": HISTORY_SCHEMA,
        "step": -1,
        "pid": np.zeros(0, dtype=np.int64),
        "constructing": np.zeros(0, dtype=np.int8),
        "copy_progress": np.zeros(0, dtype=np.int16),
        "copy_target_len": np.zeros(0, dtype=np.int16),
        "edge_a": np.zeros(0, dtype=np.int64),
        "edge_b": np.zeros(0, dtype=np.int64),
        "edge_first": np.zeros(0, dtype=np.int64),
        "cum_new": 0,
        "cum_copy_completed": 0,
        "cum_copy_interrupted": 0,
        "cum_structure_gone": 0,
    }


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_history(path: Path) -> dict:
    if not path.exists():
        return _empty_history()
    try:
        with np.load(path, allow_pickle=False) as z:
            if "schema" not in z or int(z["schema"][0]) != HISTORY_SCHEMA:
                return _empty_history()
            return {
                "schema": HISTORY_SCHEMA,
                "step": int(z["step"][0]),
                "pid": z["pid"].astype(np.int64, copy=False),
                "constructing": z["constructing"].astype(np.int8, copy=False),
                "copy_progress": z["copy_progress"].astype(np.int16, copy=False),
                "copy_target_len": z["copy_target_len"].astype(np.int16, copy=False),
                "edge_a": z["edge_a"].astype(np.int64, copy=False),
                "edge_b": z["edge_b"].astype(np.int64, copy=False),
                "edge_first": z["edge_first"].astype(np.int64, copy=False),
                "cum_new": int(z["cum_new"][0]),
                "cum_copy_completed": int(z["cum_copy_completed"][0]),
                "cum_copy_interrupted": int(z["cum_copy_interrupted"][0]),
                "cum_structure_gone": int(z["cum_structure_gone"][0]),
            }
    except Exception:
        return _empty_history()


def _save_history(path: Path, h: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(
            fh,
            schema=np.asarray([HISTORY_SCHEMA], dtype=np.int16),
            step=np.asarray([int(h["step"])], dtype=np.int64),
            pid=np.asarray(h["pid"], dtype=np.int64),
            constructing=np.asarray(h["constructing"], dtype=np.int8),
            copy_progress=np.asarray(h["copy_progress"], dtype=np.int16),
            copy_target_len=np.asarray(h["copy_target_len"], dtype=np.int16),
            edge_a=np.asarray(h["edge_a"], dtype=np.int64),
            edge_b=np.asarray(h["edge_b"], dtype=np.int64),
            edge_first=np.asarray(h["edge_first"], dtype=np.int64),
            cum_new=np.asarray([int(h["cum_new"])], dtype=np.int64),
            cum_copy_completed=np.asarray([int(h["cum_copy_completed"])], dtype=np.int64),
            cum_copy_interrupted=np.asarray([int(h["cum_copy_interrupted"])], dtype=np.int64),
            cum_structure_gone=np.asarray([int(h["cum_structure_gone"])], dtype=np.int64),
        )
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _pair_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def _velocity_coherence(arrays: dict[str, np.ndarray]) -> float | None:
    comp = np.asarray(arrays.get("component_id", []), dtype=np.int64)
    size = np.asarray(arrays.get("component_size", []), dtype=np.int64)
    vx = np.asarray(arrays.get("vx", []), dtype=np.float64)
    vy = np.asarray(arrays.get("vy", []), dtype=np.float64)
    if not (len(comp) and len(comp) == len(size) == len(vx) == len(vy)):
        return None
    weighted = 0.0
    weight = 0
    for cid in np.unique(comp[size > 1]):
        mask = comp == cid
        if np.count_nonzero(mask) < 2:
            continue
        speeds = np.hypot(vx[mask], vy[mask])
        denom = float(speeds.sum())
        if denom <= 1e-12:
            continue
        coherence = float(math.hypot(float(vx[mask].sum()), float(vy[mask].sum())) / denom)
        n = int(np.count_nonzero(mask))
        weighted += max(0.0, min(1.0, coherence)) * n
        weight += n
    return None if weight == 0 else weighted / weight


def analyze_snapshot(meta: dict, arrays: dict[str, np.ndarray], history: dict) -> tuple[dict, dict]:
    step = int(meta.get("step", 0))
    pid = np.asarray(arrays.get("pid", []), dtype=np.int64)
    constructing = np.asarray(arrays.get("construction_relation", np.zeros(pid.size)), dtype=np.int8)
    copy_progress = np.asarray(arrays.get("copy_progress", np.zeros(pid.size)), dtype=np.int16)
    copy_target = np.asarray(arrays.get("copy_target_len", np.zeros(pid.size)), dtype=np.int16)

    previous_valid = int(history["step"]) >= 0 and int(history["step"]) < step
    now_index = {int(p): i for i, p in enumerate(pid)}
    prev_index = {int(p): i for i, p in enumerate(history["pid"])} if previous_valid else {}

    new_count = sum(1 for p in now_index if p not in prev_index) if previous_valid else 0
    copy_completed = 0
    copy_interrupted = 0
    structure_gone = 0
    if previous_valid:
        for p, i0 in prev_index.items():
            i1 = now_index.get(p)
            if i1 is None:
                structure_gone += 1
                continue
            if int(history["constructing"][i0]) and not int(constructing[i1]):
                target = int(copy_target[i1])
                progress = int(copy_progress[i1])
                if target > 0 and progress >= target:
                    copy_completed += 1
                else:
                    copy_interrupted += 1

    old_edges = {
        _pair_key(int(a), int(b)): int(first)
        for a, b, first in zip(history["edge_a"], history["edge_b"], history["edge_first"])
    }
    ja = np.asarray(arrays.get("bond_a_pid", []), dtype=np.int64)
    jb = np.asarray(arrays.get("bond_b_pid", []), dtype=np.int64)
    current_edges: list[tuple[int, int]] = []
    first_seen: list[int] = []
    ages: list[int] = []
    for a, b in zip(ja, jb):
        key = _pair_key(int(a), int(b))
        first = old_edges.get(key, step)
        current_edges.append(key); first_seen.append(first); ages.append(max(0, step - first))

    comp_size = np.asarray(arrays.get("component_size", []), dtype=np.int64)
    comp_id = np.asarray(arrays.get("component_id", []), dtype=np.int64)
    largest_component = int(comp_size.max()) if comp_size.size else 0
    connected_bodies = int(np.count_nonzero(comp_size > 1)) if comp_size.size else 0
    multi_component_count = int(len(np.unique(comp_id[comp_size > 1]))) if comp_id.size and comp_size.size == comp_id.size else 0

    frag_mode = np.asarray(arrays.get("fragment_mode", []), dtype=np.int8)
    flow = np.asarray(arrays.get("last_material_flow", []), dtype=np.int64)
    material_scale = max(1, int(meta.get("material_scale", 1)))
    structure_gain = structure_loss = 0
    if flow.ndim == 2 and flow.shape[0] == pid.size:
        net = flow.sum(axis=1, dtype=np.int64)
        structure_gain = int(net[net > 0].sum(dtype=np.int64))
        structure_loss = int((-net[net < 0]).sum(dtype=np.int64))

    body_mass = np.asarray(arrays.get("body_mass", []), dtype=np.float64)
    structure_mass = float(body_mass.sum()) if body_mass.size == pid.size else 0.0
    constructing_mass = float(body_mass[constructing != 0].sum()) if body_mass.size == pid.size else 0.0
    energy_flow = np.asarray(arrays.get("bond_last_flow", []), dtype=np.float64)
    coherence = _velocity_coherence(arrays)

    cum_new = int(history["cum_new"]) + new_count
    cum_complete = int(history["cum_copy_completed"]) + copy_completed
    cum_interrupted = int(history["cum_copy_interrupted"]) + copy_interrupted
    cum_gone = int(history["cum_structure_gone"]) + structure_gone

    metrics = {
        "step": step,
        "采样间隔步数": max(0, step - int(history["step"])) if previous_valid else 0,
        "本采样新增结构": int(new_count),
        "累计观察新增结构": int(cum_new),
        "当前构造复制关系": int(np.count_nonzero(constructing)),
        "本采样复制完成": int(copy_completed),
        "累计观察复制完成": int(cum_complete),
        "本采样构造关系中断": int(copy_interrupted),
        "累计观察构造关系中断": int(cum_interrupted),
        "本采样结构完全消失": int(structure_gone),
        "累计观察结构完全消失": int(cum_gone),
        "最大连接体大小": int(largest_component),
        "多体连接体数": int(multi_component_count),
        "连接中身体数": int(connected_bodies),
        "当前junction数": int(len(current_edges)),
        "最长junction寿命下界_步": int(max(ages) if ages else 0),
        "平均junction寿命下界_步": float(np.mean(ages)) if ages else 0.0,
        "当前HGT会话": int(np.count_nonzero(frag_mode)),
        "多体连接速度一致性": None if coherence is None else float(coherence),
        "结构净得物质量_本步": float(structure_gain) / material_scale,
        "结构净失物质量_本步": float(structure_loss) / material_scale,
        "junction能量流绝对和_本步": float(np.abs(energy_flow).sum()) if energy_flow.size else 0.0,
        "结构身体总质量": structure_mass,
        "构造关系中结构总质量": constructing_mass,
        "说明": "只读物理测量：结构只有存在/不存在；构造是关系，不是生命阶段。",
    }

    new_history = {
        "schema": HISTORY_SCHEMA,
        "step": step,
        "pid": pid.copy(),
        "constructing": constructing.copy(),
        "copy_progress": copy_progress.copy(),
        "copy_target_len": copy_target.copy(),
        "edge_a": np.asarray([x[0] for x in current_edges], dtype=np.int64),
        "edge_b": np.asarray([x[1] for x in current_edges], dtype=np.int64),
        "edge_first": np.asarray(first_seen, dtype=np.int64),
        "cum_new": cum_new,
        "cum_copy_completed": cum_complete,
        "cum_copy_interrupted": cum_interrupted,
        "cum_structure_gone": cum_gone,
    }
    return metrics, new_history


def process_once(observer_dir: Path) -> dict | None:
    try:
        meta, arrays = load_preview(observer_dir)
    except Exception:
        return None
    if str(meta.get("engine", "")) != "M6Engine":
        return None
    history_path = observer_dir / "emergence_history.npz"
    history = _load_history(history_path)
    if int(history["step"]) == int(meta.get("step", -1)):
        out_path = observer_dir / "emergence.json"
        if out_path.exists():
            try:
                return json.loads(out_path.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
    metrics, new_history = analyze_snapshot(meta, arrays, history)
    _save_history(history_path, new_history)
    _atomic_json(observer_dir / "emergence.json", metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", default="results/m6_long/world2_192x192/observer")
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    root = Path(args.observer)
    if args.once:
        m = process_once(root)
        if m is None:
            raise SystemExit("no readable M6 preview")
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return
    last_step = None
    while True:
        m = process_once(root)
        if m is not None and m.get("step") != last_step:
            last_step = m.get("step")
            print(json.dumps(m, ensure_ascii=False, separators=(",", ":")), flush=True)
        time.sleep(max(0.1, float(args.poll)))


if __name__ == "__main__":
    main()
