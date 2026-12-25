"""严格判定 Vulkan 后端 f64 是否真支持：用只有 f64 才能表示的值做断言。

说明：`1 + 1e-16` 在 f64 下也会舍入成 1.0（1e-16 < eps/2），因此不能作为判据；
这里只用 2^24+1（f32 必丢）与 1/3（f32 与 f64 位型不同）来判定。
"""

import numpy as np
import taichi as ti

ti.init(arch=ti.vulkan)

x = ti.field(dtype=ti.f64, shape=3)


@ti.kernel
def fill():
    x[0] = 16777217.0      # f32 会舍入成 16777216
    x[1] = 1.0 / 3.0
    x[2] = 1.0e-300        # f32 下溢为 0，f64 可表示


fill()
vals = x.to_numpy()
print("dtype:", vals.dtype)
print("values:", [float(v) for v in vals])

f64_ok = (
    vals[0] == 16777217.0
    and vals[1] == np.float64(1.0 / 3.0)
    and vals[2] == 1.0e-300
)
print("F64_STRICTLY_SUPPORTED:", bool(f64_ok))
print("16777217 exact:", bool(vals[0] == 16777217.0))
print("1/3 == float64:", bool(vals[1] == np.float64(1.0 / 3.0)))
print("1e-300 kept:", bool(vals[2] == 1.0e-300))
