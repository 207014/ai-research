# -*- coding: utf-8 -*-
"""int8 npz（压缩 zip，不可 mmap）→ 裸 q.npy(int8)+scale.npy(f32) 缓存，mmap 友好。
主会话把源权重转 int8 存 D:\\权重研究_dump\\qwen4_int8\\*.npz；本脚本把它们展开成
D:\\权重研究_dump\\qwen4_int8_mmap\\{name}.q.npy / {name}.scale.npy，供 native_torch
外存专家按需 mmap 稀疏读（48号 M2）。断点续传：已存在且形状对则跳过。
我的缓存产物，不动源 npz。18 线程纪律不适用于 IO（单线程顺序解压）。
"""
import os, sys, time
from pathlib import Path
import numpy as np

SRC = Path(r"D:\权重研究_dump\qwen4_int8")
DST = Path(r"D:\权重研究_dump\qwen4_int8_mmap")


def convert_one(npz):
    name = npz.stem
    qf = DST / (name + ".q.npy")
    sf = DST / (name + ".scale.npy")
    if qf.exists() and sf.exists():
        try:
            q = np.load(qf, mmap_mode="r"); s = np.load(sf, mmap_mode="r")
            d = np.load(npz)
            if q.shape == d["q"].shape and s.shape == d["scale"].shape:
                return False
        except Exception:
            pass
    d = np.load(npz)
    q, s = d["q"], d["scale"]
    np.save(qf, q)
    np.save(sf, s)
    # 重读验证
    q2 = np.load(qf, mmap_mode="r"); s2 = np.load(sf, mmap_mode="r")
    assert np.array_equal(q2, q) and np.array_equal(s2, s), name
    return True


def main():
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.npz"))
    n = 0
    t0 = time.time()
    for f in files:
        if convert_one(f):
            n += 1
            if n % 50 == 0:
                print(f"{n} converted, {time.time()-t0:.0f}s", flush=True)
    print(f"done: {n} new, {len(files)} total, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()