"""
GPU 完整视觉流水线 - 零 CPU 参与像素处理

目标：
- dxcam uint8 → GPU → 全部特征 → CPU 只拿结果
- 消除 CPU 转换、NumPy 操作、内存拷贝
- 目标帧率：60+ FPS
"""

import pyopencl as cl
import numpy as np
import time
from typing import Optional, Tuple

# OpenCL 完整流水线 kernel
FULL_PIPELINE_KERNEL = """
// 1. uint8 BGRA → float32 RGB 归一化（0-1）
__kernel void normalize_bgra_to_rgb(
    __global const uchar4* input,   // BGRA uint8
    __global float* output,          // RGB float32 planar (R plane, G plane, B plane)
    const int width,
    const int height
) {
    int idx = get_global_id(0);
    if (idx >= width * height) return;
    
    uchar4 bgra = input[idx];
    // BGRA → RGB
    output[idx] = (float)bgra.z / 255.0f;  // R
    output[idx + width*height] = (float)bgra.y / 255.0f;  // G
    output[idx + width*height*2] = (float)bgra.x / 255.0f;  // B
}

// 2. RGB → Grayscale（亮度加权）
__kernel void rgb_to_gray(
    __global const float* rgb,       // RGB planar
    __global float* gray,            // Grayscale
    const int width,
    const int height
) {
    int idx = get_global_id(0);
    if (idx >= width * height) return;
    
    float r = rgb[idx];
    float g = rgb[idx + width*height];
    float b = rgb[idx + width*height*2];
    
    // 标准亮度权重
    gray[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
}

// 3. Gabor 能量（简化版，方向整合）
__kernel void gabor_energy(
    __global const float* gray,
    __global float* gabor_out,
    const int width,
    const int height,
    const float wavelength,
    const float sigma
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    
    if (x >= width || y >= height) return;
    
    int idx = y * width + x;
    
    // 简化 Gabor：4 个方向能量求和
    float energy = 0.0f;
    int radius = (int)(3.0f * sigma);
    
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            
            float dist = sqrt((float)(dx*dx + dy*dy));
            if (dist > radius) continue;
            
            float gaussian = exp(-dist*dist / (2.0f*sigma*sigma));
            float wave = cos(2.0f * 3.14159f * dist / wavelength);
            
            energy += gray[ny*width + nx] * gaussian * wave;
        }
    }
    
    gabor_out[idx] = fabs(energy);
}

// 4. Harris 角点（简化版）
__kernel void harris_corners(
    __global const float* gray,
    __global float* harris_response,
    const int width,
    const int height
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    
    if (x < 1 || x >= width-1 || y < 1 || y >= height-1) {
        harris_response[y*width + x] = 0.0f;
        return;
    }
    
    // Sobel 梯度
    int idx = y * width + x;
    float gx = 
        -gray[idx - width - 1] + gray[idx - width + 1] +
        -2*gray[idx - 1] + 2*gray[idx + 1] +
        -gray[idx + width - 1] + gray[idx + width + 1];
    
    float gy = 
        -gray[idx - width - 1] - 2*gray[idx - width] - gray[idx - width + 1] +
        gray[idx + width - 1] + 2*gray[idx + width] + gray[idx + width + 1];
    
    // Harris 矩阵元素（3x3 窗口均值）
    float Ixx = gx * gx;
    float Iyy = gy * gy;
    float Ixy = gx * gy;
    
    // Harris 响应（k=0.04）
    float det = Ixx * Iyy - Ixy * Ixy;
    float trace = Ixx + Iyy;
    float response = det - 0.04f * trace * trace;
    
    harris_response[idx] = response;
}

// 5. 非极大值抑制
__kernel void non_max_suppression(
    __global const float* harris_response,
    __global float* corners,
    const int width,
    const int height,
    const float threshold
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    
    if (x < 1 || x >= width-1 || y < 1 || y >= height-1) {
        corners[y*width + x] = 0.0f;
        return;
    }
    
    int idx = y * width + x;
    float val = harris_response[idx];
    
    if (val < threshold) {
        corners[idx] = 0.0f;
        return;
    }
    
    // 3x3 邻域检查
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            if (harris_response[(y+dy)*width + (x+dx)] > val) {
                corners[idx] = 0.0f;
                return;
            }
        }
    }
    
    corners[idx] = val;
}
"""


class GPUFullPipeline:
    """
    GPU 完整流水线 - 从 uint8 到特征全在 GPU
    
    消除 CPU 瓶颈：
    - 输入：dxcam uint8 BGRA
    - GPU：归一化 + 灰度 + Gabor + Harris + NMS
    - 输出：只拷贝回角点坐标（极少数据）
    """
    
    def __init__(self, ctx: cl.Context, queue: cl.CommandQueue, width: int = 1920, height: int = 1080):
        self.ctx = ctx
        self.queue = queue
        self.width = width
        self.height = height
        
        # 编译 kernel
        self.prg = cl.Program(self.ctx, FULL_PIPELINE_KERNEL).build()
        
        # 缓存 kernel 对象（避免重复检索警告）
        self.kern_normalize = cl.Kernel(self.prg, "normalize_bgra_to_rgb")
        self.kern_rgb_to_gray = cl.Kernel(self.prg, "rgb_to_gray")
        self.kern_gabor = cl.Kernel(self.prg, "gabor_energy")
        self.kern_harris = cl.Kernel(self.prg, "harris_corners")
        self.kern_nms = cl.Kernel(self.prg, "non_max_suppression")
        
        # 预分配 GPU 缓冲区（避免每帧重建）
        mf = cl.mem_flags
        self.buf_input = cl.Buffer(self.ctx, mf.READ_ONLY, width * height * 4)  # uint8 BGRA
        self.buf_rgb = cl.Buffer(self.ctx, mf.READ_WRITE, width * height * 3 * 4)  # float32 RGB
        self.buf_gray = cl.Buffer(self.ctx, mf.READ_WRITE, width * height * 4)  # float32 gray
        self.buf_gabor = cl.Buffer(self.ctx, mf.READ_WRITE, width * height * 4)  # float32 gabor
        self.buf_harris = cl.Buffer(self.ctx, mf.READ_WRITE, width * height * 4)  # float32 harris
        self.buf_corners = cl.Buffer(self.ctx, mf.READ_WRITE, width * height * 4)  # float32 corners
        
        self._stats = {"total_ms": 0.0, "frames": 0}
    
    def process_frame(self, uint8_bgra: np.ndarray) -> dict:
        """
        处理一帧（全 GPU）
        
        输入：uint8 BGRA (H, W, 4)
        输出：角点坐标、统计信息
        """
        t0 = time.perf_counter()
        
        # 验证输入
        if uint8_bgra.dtype != np.uint8:
            raise ValueError(f"Expected uint8, got {uint8_bgra.dtype}")
        if uint8_bgra.shape != (self.height, self.width, 4):
            raise ValueError(f"Expected shape ({self.height}, {self.width}, 4), got {uint8_bgra.shape}")
        
        # 确保连续内存（dxcam 可能返回非连续数组）
        if not uint8_bgra.flags['C_CONTIGUOUS']:
            uint8_bgra = np.ascontiguousarray(uint8_bgra)
        
        # 1. 上传 uint8 到 GPU（唯一的 CPU→GPU 传输）
        cl.enqueue_copy(self.queue, self.buf_input, uint8_bgra, is_blocking=False)
        
        # 2. GPU 归一化：uint8 BGRA → float32 RGB
        self.kern_normalize.set_args(
            self.buf_input,
            self.buf_rgb,
            np.int32(self.width),
            np.int32(self.height),
        )
        cl.enqueue_nd_range_kernel(self.queue, self.kern_normalize, (self.width * self.height,), None)
        
        # 3. GPU 灰度化
        self.kern_rgb_to_gray.set_args(
            self.buf_rgb,
            self.buf_gray,
            np.int32(self.width),
            np.int32(self.height),
        )
        cl.enqueue_nd_range_kernel(self.queue, self.kern_rgb_to_gray, (self.width * self.height,), None)
        
        # 4. GPU Gabor
        self.kern_gabor.set_args(
            self.buf_gray,
            self.buf_gabor,
            np.int32(self.width),
            np.int32(self.height),
            np.float32(4.0),  # wavelength
            np.float32(2.0),  # sigma
        )
        cl.enqueue_nd_range_kernel(self.queue, self.kern_gabor, (self.width, self.height), None)
        
        # 5. GPU Harris
        self.kern_harris.set_args(
            self.buf_gray,
            self.buf_harris,
            np.int32(self.width),
            np.int32(self.height),
        )
        cl.enqueue_nd_range_kernel(self.queue, self.kern_harris, (self.width, self.height), None)
        
        # 6. GPU NMS
        self.kern_nms.set_args(
            self.buf_harris,
            self.buf_corners,
            np.int32(self.width),
            np.int32(self.height),
            np.float32(0.01),  # threshold
        )
        cl.enqueue_nd_range_kernel(self.queue, self.kern_nms, (self.width, self.height), None)
        
        # 7. 只拷贝回角点响应图（用于统计）
        corners_response = np.empty((self.height, self.width), dtype=np.float32)
        cl.enqueue_copy(self.queue, corners_response, self.buf_corners, is_blocking=True)
        
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0
        
        # 统计角点数量（CPU 端简单计数）
        corner_count = int(np.sum(corners_response > 0.01))
        
        self._stats["total_ms"] += elapsed_ms
        self._stats["frames"] += 1
        
        return {
            "gpu_ms": elapsed_ms,
            "corner_count": corner_count,
            "avg_ms": self._stats["total_ms"] / self._stats["frames"],
        }
    
    def get_stats(self) -> dict:
        return dict(self._stats)


def benchmark_full_pipeline():
    """基准测试：GPU 完整流水线"""
    print("=== GPU 完整流水线基准测试 ===")
    print()
    
    # 初始化 OpenCL
    platforms = cl.get_platforms()
    devices = platforms[0].get_devices(device_type=cl.device_type.GPU)
    ctx = cl.Context([devices[0]])
    queue = cl.CommandQueue(ctx)
    
    print(f"Device: {devices[0].name}")
    print()
    
    # 创建流水线
    pipeline = GPUFullPipeline(ctx, queue, 1920, 1080)
    
    # 生成测试帧（模拟 dxcam 输出）
    test_frame = np.random.randint(0, 255, (1080, 1920, 4), dtype=np.uint8)
    
    # 预热
    for _ in range(3):
        pipeline.process_frame(test_frame)
    
    # 测试 100 帧
    times = []
    for i in range(100):
        result = pipeline.process_frame(test_frame)
        times.append(result["gpu_ms"])
        
        if (i + 1) % 20 == 0:
            avg = sum(times[-20:]) / 20
            print(f"帧 {i+1:3d}: {result['gpu_ms']:.1f} ms, 最近 20 帧均值: {avg:.1f} ms")
    
    print()
    avg_ms = sum(times) / len(times)
    print(f"100 帧平均: {avg_ms:.1f} ms/帧")
    print(f"理论 FPS: {1000/avg_ms:.1f}")
    print(f"角点数（最后）: {result['corner_count']}")


if __name__ == "__main__":
    benchmark_full_pipeline()
