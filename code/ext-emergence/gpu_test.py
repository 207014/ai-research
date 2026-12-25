"""Taichi/Vulkan 冒烟测试（《培养皿》v1.0 §28 原文）。"""

import taichi as ti

ti.init(arch=ti.vulkan)

x = ti.field(dtype=ti.f32, shape=1024)


@ti.kernel
def fill():
    for i in x:
        x[i] = i * 2.0


fill()

print(x[10])
print("Vulkan GPU OK")
