---
id: know-ext-gpu-gabor-and-foveal-inspection
title: GPU 可分离 Gabor 与中央凹巡检——drop-in 加速的数值契约、三个隐蔽 bug 与三条纪律
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: CPU Gabor 换 OpenCL：320px 3.6×、1080p 原生 18×，drop-in。三个隐蔽 bug：相关≠卷积（G1 翻转全部反号而 energy 正确）、kernel cache 键必须是 (sigma,name)、边界必须 reflect 而非 clamp。中央凹 survey320+3×ROI：162ms/6.2fps 可读 14px 字。
tags: [OpenCL, GPU加速, Gabor, 中央凹, 数值契约, 守护测试]
source_paths:
  - C:/AI/技术分享/贡献件_GPU-Gabor加速器/接入说明.md
  - C:/AI/技术分享/贡献件_GPU-Gabor加速器/src/gpu_gabor.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "读 `接入说明.md` 全文(196行)；源码 `gpu_gabor.py`(18,143 B/369 行) 与守护测试(7,708 B/151 行)已逐字抢救但**未逐行读** ⇒ 结论全部来自接入说明的实测读数"
deletion_readiness: partial
what_would_be_lost: "读法、数值契约、三个 bug 的机制与守护测试名单已在本卡；**仍会失去**：(1) **源码本体**（本卡指向的 `gpu_gabor.py` 369 行与 `test_gpu_gabor.py` 151 行）—— 它已逐字抢救进 `code/ext-tech-sharing/贡献件_GPU-Gabor加速器/`，但本卡正文没有内联全部实现；(2) 中央凹模块 `modalities/vision/foveal.py`(348 行) 与 `test_foveal_inspection.py`(212 行) **未抢救**（只在千问工作树里，本卡未读）。"
salvaged_code:
  - code/ext-tech-sharing/贡献件_GPU-Gabor加速器/接入说明.md
  - code/ext-tech-sharing/贡献件_GPU-Gabor加速器/src/gpu_gabor.py
  - code/ext-tech-sharing/贡献件_GPU-Gabor加速器/tests/test_gpu_gabor.py
relations:
  - type: derived_from
    target: proj-ext-tech-sharing
    evidence: "接入说明的全部内容出自 C:/AI/技术分享/贡献件_GPU-Gabor加速器/接入说明.md（已逐字抢救）"
---

## 结论

**用 OpenCL 把 CPU 可分离 Gabor 换成 GPU，是 drop-in 加速，而且它改变了可行的设计空间**（`接入说明.md:11-21`）：

| 分辨率 | CPU 可分离 Gabor | GPU | 加速 |
|---|---|---|---|
| 320px（当时分析分辨率） | 19.8 ms | 5.5 ms | **3.6×** |
| **1080p 原生** | **1114 ms** | **62 ms** | **18×** |

**关键不是"快一点"**：CPU 下原生分辨率只有 **0.9 fps**（完全不可用），所以管线被迫降采样到 320px，**14px 的文字塌成 2.3px 不可读** ⇒ GPU 之后**"保帧率"与"看清细节"不再二选一**（`:21`）。

**数值契约（接入前必读）**（`:36-53`）：`GpuGaborAccelerator.orientation_energy(gray)` 的返回结构与 `learner._gabor_orientation_energy(gray)` **完全一致**：

```python
{sigma: {"energy": np.ndarray[H,W] float32,
         "dirs":   [np.ndarray[H,W] float32] * 8}}
```

⇒ **drop-in 替换，下游代码一行都不用改**。实测等价性（4 尺度 × 3 核 × 双轴 × 6 种帧形状）：`energy` 最大绝对差 **3.58e-07**、全部 8 个方向平面 **2.69e-07** ⇒ **float32 舍入级**。

## 成立条件与边界

**三条必须保留的设计纪律**（`:95-124`）：

1. **回退必须显式可查，不能静默**：本机枚举不到可用 GPU ⇒ 走 CPU（**合法**，但必须能通过 `gabor_device_status()` 查询）；**GPU 已选中却在运行中抛错 ⇒ 不许静默换 CPU**（会让同一会话的观测**不可复现**，必须向上抛出）。
2. **同时移除静默降级**：原树两处 `except Exception` 会把真实故障伪造成"没有物体/没有角点"的证据（`_gabor_orientation_energy` 返回 `{}, shape` ⇒ 下游读成"平坦画面"；`_harris_corners` 返回空数组 ⇒ "这帧没有角点"）—— **违反"缺失器官不得产生合成替代数据"**；真实故障应抛出并被拒绝。
3. **设备选择要测，不要假设**：本机实测同一 kernel，**gfx1030（RX 6800 XT）0.053 ms vs Intel UHD 770 0.251 ms（4.7× 差）**；加速器按"计算单元数 × 独显加权 × 显存加权"排序并逐个尝试，**不要硬编码设备索引**。

**★ 三个已修 bug（最有价值的部分，都有守护测试）**（`:127-158`）：

1. **相关 ≠ 卷积（最危险）**：kernel 内必须写 `k[ksize - 1 - i]`，不是 `k[i]`。`scipy` 的 `convolve2d/convolve1d` **会翻转核**；`G0`/`G2` 对称所以无影响，但 **`G1` 是反对称核（一阶导），翻转即变号** ⇒ 8 个 `odd` 方向平面**全部精确反号**，而 `energy` 因为读 `|odd|` 且 `B_cross` 含两个 G1 因子（符号抵消）**完全正确**。⇒ **只验 `energy` 发现不了这个 bug**；守护测试 `test_direction_planes_are_not_sign_flipped` 显式断言"与 +CPU 的差 < 与 -CPU 的差"。
2. **kernel buffer 不能用长度做键**：`G0/G1/G2` 在同一 sigma 下长度相同（7/13/25/49）但值完全不同；用 `size` 做缓存键会让后上传的核覆盖先上传的，实测数值差 **1.77** ⇒ 键必须是 `(sigma, name)`；守护测试 `test_kernel_cache_does_not_cross_contaminate_scales`。
3. **边界是 `reflect`，不是 clamp / mirror**：与 scipy `boundary='symm'` 的差 —— **reflect 2.384e-07 ✅**、mirror 5.775e-01 ❌、nearest（= GPU clamp 采样）**9.868e-01 ❌**。`reflect` 镜像**包含**边界样本（`d c b a | a b c d | d c b a`），而 GPU 默认 clamp 采样等价于 `nearest` ⇒ kernel 内手写 `reflect_index()`；守护测试 `test_reflect_boundary_not_edge_clamp`（用能量集中在边界的帧专门区分两者）。

**附：一个会编译失败的细节**（`:159-168`）：kernel 内方向平面的步长**必须声明为 `int`** —— `const int plane = width * height;` 对，`const float plane = (float)(width * height);` **错**（数组下标变成浮点）⇒ **AMD 与 Intel 两个 OpenCL 编译器都构建失败**（`array subscript is not an integer`）。当时加速器正确抛出了 `GpuGaborUnavailable` 而不是静默回退 —— **这条失败路径被真实验证过**。

**中央凹巡检（顺带可复用）**（`:181-194`）：解决的问题是"全帧提分辨率会崩帧率（1080p 原生 1468 ms / 0.7 fps），不提又读不了字（320px 下 14px 字只剩 2.3px）"；做法是**低分辨率全帧扫描定位 + 少数小区域原生分辨率细看**：

| 方案 | 耗时 | fps | 14px 字 |
|---|---|---|---|
| 中央凹 `survey320` + 3×ROI 原生 | 162 ms | 6.2 | **14.0 px 可读** |
| 固定 ROI 240×100 原生 | 12.5 ms | **80.0** | 14.0 px 可读 |

它**依赖 GPU Gabor 才划算**（CPU 下 ROI 也会慢）；`survey()` / `fixate()` 已拆开，调用方可复用编码器已算好的那趟 survey 以避免重复计算。

**已知边界（诚实声明）**（`:172-178`）：① **只加速 Gabor** —— `harris_corners`、连通域标记、`_region_features`、`_signature_64` 仍在 CPU；1080p 原生下 Gabor 之后 `_region_features` 成为**新主导项**。② **kernel 数固定 8 方向**（`synthesize` kernel 写死 `for (int i = 0; i < 8; i++)`，构造时校验 `len(basis.THETAS) == 8`，不匹配抛 `GpuGaborUnavailable`）。③ **buffer 按分辨率缓存，上限 4**，超出 FIFO 逐出；频繁变分辨率会重复分配。④ **不产出 `theta` 主导方向场**（物体级分割只消费 `odd` 与 `energy`；`FeatureMap.dominant_orientations` 的调用方继续用 CPU 路径）。

## 证据

- 性能与设计空间：`C:/AI/技术分享/贡献件_GPU-Gabor加速器/接入说明.md:11-21`。
- 数值契约与等价性：同文件 `:36-53`。
- 接入步骤（含设备获取三件套与懒加载单例）：同文件 `:59-91`。
- 三条纪律：同文件 `:95-124`（含两处 `except Exception` 的原文形状）。
- 三个 bug 与守护测试名：同文件 `:127-158`。
- 编译失败细节：同文件 `:159-168`。
- 中央凹读数与依赖关系：同文件 `:181-194`。
- 已知边界：同文件 `:172-178`。
- 源文件与守护测试已逐字抢救：`code/ext-tech-sharing/贡献件_GPU-Gabor加速器/`。
- 依赖：`pyopencl` + `numpy` + 包内 `gabor_filterbank.py`，**无外部模型**（`:6`）。

## 反例 / 已被证伪的相关说法

- **"验 `energy` 对就等于实现正确"** —— 反例：bug 1 下 `energy` 完全正确，而 8 个方向平面全部反号。
- **"GPU 默认 clamp 采样和 CPU 的边界处理一样"** —— 实测差 9.868e-01（nearest vs reflect）。
- **"OpenCL 里用浮点存数组步长无所谓"** —— 两个编译器都直接构建失败。
- **"GPU 已选中后出错就悄悄退回 CPU 更稳"** —— 明确判为**非法回退**（破坏可复现性），必须向上抛。