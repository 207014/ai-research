"""Vulkan 后端 f64 支持与速度实测（不预设结果，跑出来是什么就报什么）。"""

import time

import taichi as ti

# 先用 f32 初始化，确认后端；f64 若失败会在这里报错
ti.init(arch=ti.vulkan)

n = 1 << 20
x32 = ti.field(dtype=ti.f32, shape=n)
x64 = ti.field(dtype=ti.f64, shape=n)


@ti.kernel
def fill32():
    for i in x32:
        x32[i] = 1.0 / (i + 1)


@ti.kernel
def fill64():
    for i in x64:
        x64[i] = 1.0 / (i + 1)


t0 = time.perf_counter()
fill32()
ti.sync()
t32 = time.perf_counter() - t0
print("f32 ok, first values:", x32[0], x32[1], x32[2])

t0 = time.perf_counter()
fill64()
ti.sync()
t64 = time.perf_counter() - t0
print("f64 ok, first values:", x64[0], x64[1], x64[2])
print(f"fill times: f32={t32:.4f}s f64={t64:.4f}s")
