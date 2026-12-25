"""Exact-equivalence OpenCL Gabor/Harris accelerator.

This module re-implements the CPU reference semantics on the GPU instead of
approximating them:

- ``conv1d_reflect`` performs the same 1D correlation as
  ``scipy.ndimage.convolve1d(mode='reflect')`` (which is bit-close to the
  original ``scipy.signal.convolve2d(boundary='symm')`` path; see
  ``test_gabor_filterbank_equiv``).  The reflect index mapping is
  ``i<0 -> -i-1`` and ``i>=n -> 2n-1-i``.
- ``apply_basis`` shares the same six first-pass responses G0/G1/G2 across
  both axes and combines the five basis responses exactly like the CPU path.
- ``synthesize_orientation`` is kept in NumPy (same formulas and dtypes as
  the CPU implementation, so the direction responses are identical).
- ``harris_corners`` computes Ix/Iy via the same reflect convolution, smooths
  Ix2/Iy2/Ixy with the same G0 window, and applies the vectorized 3x3 maximum
  filter (interior suppression, border preserved) on the GPU; thresholding
  and top-k sorting run on the host like the CPU path.

The accelerator is only considered usable after ``probe_numeric`` confirms the
outputs match the CPU reference within float32 accumulation tolerance.
"""

from __future__ import annotations

import numpy as np

from gabor_filterbank import SeparableGaborBasis, harris_corners as cpu_harris


_CONV1D_REFLECT_KERNEL = r"""
__kernel void conv1d_reflect(
    __global const float* in,
    __global float* out,
    __global const float* kern,
    int w_dim,
    int h_dim,
    int l_dim,
    int ax_dir
) {
    int x_idx = get_global_id(0);
    int y_idx = get_global_id(1);
    int m_len;
    int t_idx;
    int s_idx;
    int m_val;
    int r_idx;
    int b_idx;
    double acc_val;
    if (x_idx >= w_dim || y_idx >= h_dim) return;

    m_len = l_dim / 2;
    acc_val = 0.0f;
    if (ax_dir == 1) {
        b_idx = y_idx * w_dim;
        for (t_idx = 0; t_idx < l_dim; t_idx++) {
            s_idx = x_idx + (t_idx - m_len);
            m_val = s_idx % (2 * w_dim);
            if (m_val < 0) m_val += 2 * w_dim;
            r_idx = (m_val < w_dim) ? m_val : (2 * w_dim - 1 - m_val);
            acc_val += (double)kern[l_dim - 1 - t_idx] * (double)in[b_idx + r_idx];
        }
    } else {
        for (t_idx = 0; t_idx < l_dim; t_idx++) {
            s_idx = y_idx + (t_idx - m_len);
            m_val = s_idx % (2 * h_dim);
            if (m_val < 0) m_val += 2 * h_dim;
            r_idx = (m_val < h_dim) ? m_val : (2 * h_dim - 1 - m_val);
            acc_val += (double)kern[l_dim - 1 - t_idx] * (double)in[r_idx * w_dim + x_idx];
        }
    }
    out[y_idx * w_dim + x_idx] = (float)acc_val;
}
"""

_NMS3_KERNEL = r"""
__kernel void nms3(
    __global const float* r_in,
    __global float* r_out,
    int w_dim,
    int h_dim
) {
    int x_idx = get_global_id(0);
    int y_idx = get_global_id(1);
    int i_pos;
    int dy_off;
    int dx_off;
    float v_val;
    float m_val;
    float n_val;
    if (x_idx >= w_dim || y_idx >= h_dim) return;
    i_pos = y_idx * w_dim + x_idx;

    if (y_idx == 0 || y_idx == h_dim - 1 || x_idx == 0 || x_idx == w_dim - 1) {
        r_out[i_pos] = r_in[i_pos];
        return;
    }

    v_val = r_in[i_pos];
    m_val = v_val;
    for (dy_off = -1; dy_off <= 1; dy_off++) {
        for (dx_off = -1; dx_off <= 1; dx_off++) {
            n_val = r_in[(y_idx + dy_off) * w_dim + (x_idx + dx_off)];
            if (n_val > m_val) m_val = n_val;
        }
    }
    r_out[i_pos] = (v_val == m_val && v_val > 0.0f) ? v_val : 0.0f;
}
"""


_STAGE1_KERNEL_SOURCE = r"""
__kernel void stage1_scale(
    __global const float* in,
    __global float* mid_g0x,
    __global float* mid_g0y,
    __global float* mid_g1x,
    __global float* mid_g1y,
    __global float* mid_g2x,
    __global float* mid_g2y,
    __global const float* g0,
    __global const float* g1,
    __global const float* g2,
    int w_dim,
    int h_dim,
    int l0, int l1, int l2
) {
    int x_idx = get_global_id(0);
    int y_idx = get_global_id(1);
    int ppos = y_idx * w_dim + x_idx;
    int t_idx, s_idx, m_val, r_idx, m_len;
    double acc_val;
    if (x_idx >= w_dim || y_idx >= h_dim) return;

    #define CONV_STAGE1(dst, kern, L, ax)                                 \
        m_len = (L) / 2; acc_val = 0.0;                                   \
        for (t_idx = 0; t_idx < (L); t_idx++) {                           \
            if ((ax) == 1) {                                              \
                s_idx = x_idx + (t_idx - m_len);                          \
                m_val = s_idx % (2 * w_dim);                              \
                if (m_val < 0) m_val += 2 * w_dim;                        \
                r_idx = (m_val < w_dim) ? m_val : (2 * w_dim - 1 - m_val);\
                acc_val += (double)(kern)[(L)-1-t_idx] * (double)in[ppos - x_idx + r_idx]; \
            } else {                                                      \
                s_idx = y_idx + (t_idx - m_len);                          \
                m_val = s_idx % (2 * h_dim);                              \
                if (m_val < 0) m_val += 2 * h_dim;                        \
                r_idx = (m_val < h_dim) ? m_val : (2 * h_dim - 1 - m_val);\
                acc_val += (double)(kern)[(L)-1-t_idx] * (double)in[r_idx * w_dim + x_idx]; \
            }                                                             \
        }                                                                 \
        dst[ppos] = (float)acc_val;

    CONV_STAGE1(mid_g0x, g0, l0, 1)
    CONV_STAGE1(mid_g0y, g0, l0, 0)
    CONV_STAGE1(mid_g1x, g1, l1, 1)
    CONV_STAGE1(mid_g1y, g1, l1, 0)
    CONV_STAGE1(mid_g2x, g2, l2, 1)
    CONV_STAGE1(mid_g2y, g2, l2, 0)
}
"""

_STAGE2_KERNEL_SOURCE = r"""
__kernel void stage2_scale(
    __global const float* mid_g0x,
    __global const float* mid_g0y,
    __global const float* mid_g1x,
    __global const float* mid_g1y,
    __global const float* mid_g2x,
    __global const float* mid_g2y,
    __global float* out_b1,
    __global float* out_b2,
    __global float* out_b3,
    __global float* out_b4,
    __global float* out_bc,
    __global const float* g1,
    __global const float* g2,
    int w_dim,
    int h_dim,
    int l1, int l2
) {
    int x_idx = get_global_id(0);
    int y_idx = get_global_id(1);
    int ppos = y_idx * w_dim + x_idx;
    int t_idx, s_idx, m_val, r_idx, m_len;
    double acc_val;
    if (x_idx >= w_dim || y_idx >= h_dim) return;

    // b1 = g0x 沿 y 用 g1
    m_len = l1 / 2; acc_val = 0.0;
    for (t_idx = 0; t_idx < l1; t_idx++) {
        s_idx = y_idx + (t_idx - m_len);
        m_val = s_idx % (2 * h_dim);
        if (m_val < 0) m_val += 2 * h_dim;
        r_idx = (m_val < h_dim) ? m_val : (2 * h_dim - 1 - m_val);
        acc_val += (double)g1[l1-1-t_idx] * (double)mid_g0x[r_idx * w_dim + x_idx];
    }
    out_b1[ppos] = (float)acc_val;

    // b2 = g0y 沿 x 用 g1
    m_len = l1 / 2; acc_val = 0.0;
    for (t_idx = 0; t_idx < l1; t_idx++) {
        s_idx = x_idx + (t_idx - m_len);
        m_val = s_idx % (2 * w_dim);
        if (m_val < 0) m_val += 2 * w_dim;
        r_idx = (m_val < w_dim) ? m_val : (2 * w_dim - 1 - m_val);
        acc_val += (double)g1[l1-1-t_idx] * (double)mid_g0y[ppos - x_idx + r_idx];
    }
    out_b2[ppos] = (float)acc_val;

    // b3 = g0x 沿 y 用 g2
    m_len = l2 / 2; acc_val = 0.0;
    for (t_idx = 0; t_idx < l2; t_idx++) {
        s_idx = y_idx + (t_idx - m_len);
        m_val = s_idx % (2 * h_dim);
        if (m_val < 0) m_val += 2 * h_dim;
        r_idx = (m_val < h_dim) ? m_val : (2 * h_dim - 1 - m_val);
        acc_val += (double)g2[l2-1-t_idx] * (double)mid_g0x[r_idx * w_dim + x_idx];
    }
    out_b3[ppos] = (float)acc_val;

    // b4 = g0y 沿 x 用 g2
    m_len = l2 / 2; acc_val = 0.0;
    for (t_idx = 0; t_idx < l2; t_idx++) {
        s_idx = x_idx + (t_idx - m_len);
        m_val = s_idx % (2 * w_dim);
        if (m_val < 0) m_val += 2 * w_dim;
        r_idx = (m_val < w_dim) ? m_val : (2 * w_dim - 1 - m_val);
        acc_val += (double)g2[l2-1-t_idx] * (double)mid_g0y[ppos - x_idx + r_idx];
    }
    out_b4[ppos] = (float)acc_val;

    // b_cross = g1x 沿 y 用 g1
    m_len = l1 / 2; acc_val = 0.0;
    for (t_idx = 0; t_idx < l1; t_idx++) {
        s_idx = y_idx + (t_idx - m_len);
        m_val = s_idx % (2 * h_dim);
        if (m_val < 0) m_val += 2 * h_dim;
        r_idx = (m_val < h_dim) ? m_val : (2 * h_dim - 1 - m_val);
        acc_val += (double)g1[l1-1-t_idx] * (double)mid_g1x[r_idx * w_dim + x_idx];
    }
    out_bc[ppos] = (float)acc_val;
}
"""


_BGRA_GRAY_KERNEL = r"""
__kernel void bgra_gray_exact(
    __global const uchar* in,
    __global float* out,
    int w_dim,
    int h_dim
) {
    int x_idx = get_global_id(0);
    int y_idx = get_global_id(1);
    int base;
    double b_val, g_val, r_val, sum_val, mean_val;
    float mean32;
    if (x_idx >= w_dim || y_idx >= h_dim) return;
    base = (y_idx * w_dim + x_idx) * 4;
    b_val = (double)in[base + 0];
    g_val = (double)in[base + 1];
    r_val = (double)in[base + 2];
    sum_val = r_val + g_val + b_val;
    mean_val = sum_val / 3.0;
    mean32 = (float)mean_val;
    // CPU 参考: np.mean(...) 是 float64；astype float32 截断后 /255.0
    // （numpy 标量除法按 double 提升），所以: float32(mean64) 再 double 除 255。
    out[y_idx * w_dim + x_idx] = (float)((double)mean32 / 255.0);
}
"""


_BGRA_GRAY_RESIZE_KERNEL = r"""
__kernel void bgra_gray_resize_exact(
    __global const uchar* in,
    __global const int* y_edges,
    __global const int* x_edges,
    __global float* out,
    int src_w,
    int src_h,
    int out_w,
    int out_h
) {
    int ox = get_global_id(0);
    int oy = get_global_id(1);
    int y0, y1, x0, x1, sy, sx, base;
    double acc_val;
    int cnt;
    double b_val, g_val, r_val, sum_val, mean_val;
    float mean32, gray_val;
    if (ox >= out_w || oy >= out_h) return;
    y0 = y_edges[oy]; y1 = y_edges[oy + 1];
    x0 = x_edges[ox]; x1 = x_edges[ox + 1];
    cnt = (y1 - y0) * (x1 - x0);
    acc_val = 0.0;
    for (sy = y0; sy < y1; sy++) {
        for (sx = x0; sx < x1; sx++) {
            base = (sy * src_w + sx) * 4;
            b_val = (double)in[base + 0];
            g_val = (double)in[base + 1];
            r_val = (double)in[base + 2];
            sum_val = r_val + g_val + b_val;
            mean_val = sum_val / 3.0;
            mean32 = (float)mean_val;
            gray_val = (float)((double)mean32 / 255.0);
            acc_val += (double)gray_val;
        }
    }
    out[oy * out_w + ox] = (float)(acc_val / (double)cnt);
}
"""


class ExactGaborProvider:
    """OpenCL implementation whose outputs match the CPU reference."""

    def __init__(self, ctx, queue, *, scales=None, sigma_d: float = 1.0):
        import pyopencl as cl
        self._cl = cl
        self.ctx = ctx
        self.queue = queue
        self.scales = list(scales or [1, 2, 4, 8])
        self.sigma_d = float(sigma_d)
        self.basis = SeparableGaborBasis(scales=self.scales)
        source = _CONV1D_REFLECT_KERNEL + _NMS3_KERNEL + _STAGE1_KERNEL_SOURCE + _STAGE2_KERNEL_SOURCE + _BGRA_GRAY_KERNEL + _BGRA_GRAY_RESIZE_KERNEL
        self.program = cl.Program(self.ctx, source).build()
        self.conv = self.program.conv1d_reflect
        self.nms = self.program.nms3
        self.stage1 = self.program.stage1_scale
        self.stage2 = self.program.stage2_scale
        self.gray_kernel = self.program.bgra_gray_exact
        self.gray_resize_kernel = self.program.bgra_gray_resize_exact
        self._buffers: dict = {}
        self._kern_cache: dict = {}
        self._pending = False

    # ------------------------------------------------------------------
    # buffer helpers
    # ------------------------------------------------------------------

    def _buf(self, key: str, nbytes: int):
        cl = self._cl
        buf = self._buffers.get(key)
        if buf is None or buf.size < nbytes:
            buf = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size=nbytes)
            self._buffers[key] = buf
        return buf

    def _upload(self, array: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(array, dtype=np.float32)

    def _kern_buffer(self, kern: np.ndarray):
        """Cache a kernel buffer keyed by its bytes (fixedsize kernels)."""
        added = False
        key = ("k", kern.tobytes())
        buf = self._kern_cache.get(key)
        if buf is None:
            buf = self._cl.Buffer(self.ctx, self._cl.mem_flags.READ_ONLY, size=kern.nbytes)
            self._cl.enqueue_copy(self.queue, buf, self._upload(kern))
            self._kern_cache[key] = buf
            added = True
        return buf, added

    def _sync(self):
        if self._pending:
            self.queue.finish()
            self._pending = False

    def _conv1d(self, img: np.ndarray, kern: np.ndarray, axis: int) -> np.ndarray:
        cl = self._cl
        h, w = img.shape
        kern = self._upload(kern)
        L = int(kern.size)
        in_buf = self._buf("in", img.nbytes)
        out_buf = self._buf("out", img.nbytes)
        kern_buf, added = self._kern_buffer(kern)
        cl.enqueue_copy(self.queue, in_buf, self._upload(img))
        self.conv(
            self.queue, (w, h), None,
            in_buf, out_buf, kern_buf,
            np.int32(w), np.int32(h), np.int32(L), np.int32(axis),
        )
        self._pending = True
        result = np.empty((h, w), dtype=np.float32)
        cl.enqueue_copy(self.queue, result, out_buf)
        self._sync()
        return result

    def gray_bgra(self, pixels: np.ndarray) -> np.ndarray:
        """BGRA uint8 (H,W,4) -> float32 gray, bit-equal to the CPU np.mean path."""
        cl = self._cl
        h, w = pixels.shape[:2]
        contiguous = np.ascontiguousarray(pixels, dtype=np.uint8)
        in_buf = self._buf("gray_in", contiguous.nbytes)
        out_buf = self._buf("gray_out", h * w * 4)
        cl.enqueue_copy(self.queue, in_buf, contiguous)
        self.gray_kernel(
            self.queue, (w, h), None,
            in_buf, out_buf,
            np.int32(w), np.int32(h),
        )
        self._pending = True
        result = np.empty((h, w), dtype=np.float32)
        cl.enqueue_copy(self.queue, result, out_buf)
        self._sync()
        return result

    def gray_resize_to(self, pixels: np.ndarray, max_side: int, color_order: str = "BGRA") -> tuple:
        """Bit-equal gray + block-mean resize to max_side, mirroring _to_gray/_resize."""
        if color_order.upper() != "BGRA":
            raise ValueError("ExactGaborProvider.gray_resize_to supports BGRA only")
        cl = self._cl
        h, w = pixels.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale >= 1.0:
            return self.gray_bgra(pixels), 1.0
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        y_edges = np.floor(np.arange(nh + 1) * h / nh).astype(np.int32)
        x_edges = np.floor(np.arange(nw + 1) * w / nw).astype(np.int32)
        contiguous = np.ascontiguousarray(pixels, dtype=np.uint8)
        in_buf = self._buf("gr_in", contiguous.nbytes)
        y_buf = self._buf("gr_y", y_edges.nbytes)
        x_buf = self._buf("gr_x", x_edges.nbytes)
        out_buf = self._buf("gr_out", nh * nw * 4)
        cl.enqueue_copy(self.queue, in_buf, contiguous)
        cl.enqueue_copy(self.queue, y_buf, np.ascontiguousarray(y_edges, dtype=np.int32))
        cl.enqueue_copy(self.queue, x_buf, np.ascontiguousarray(x_edges, dtype=np.int32))
        self.gray_resize_kernel(
            self.queue, (nw, nh), None,
            in_buf, y_buf, x_buf, out_buf,
            np.int32(w), np.int32(h), np.int32(nw), np.int32(nh),
        )
        self._pending = True
        result = np.empty((nh, nw), dtype=np.float32)
        cl.enqueue_copy(self.queue, result, out_buf)
        self._sync()
        return result, float(scale)

    def gray(self, frame: np.ndarray, color_order: str = "RGB") -> np.ndarray:
        """VisualComputeBackend-compatible gray for V2 (BGRA only)."""
        if color_order.upper() != "BGRA":
            raise ValueError("ExactGaborProvider.gray supports BGRA only")
        return self.gray_bgra(frame)

    # ------------------------------------------------------------------
    # gabor basis (same six shared responses, same combinations)
    # ------------------------------------------------------------------

    def apply_basis(self, img: np.ndarray) -> dict:
        cl = self._cl
        h, w = img.shape
        img32 = self._upload(img)
        in_buf = self._buf("scale_in", img.nbytes)
        cl.enqueue_copy(self.queue, in_buf, img32)
        nbytes = img.nbytes
        mid_names = ("g0x", "g0y", "g1x", "g1y", "g2x", "g2y")
        mid_bufs = {n: self._buf("mid_" + n, nbytes) for n in mid_names}
        out_names = ("b1", "b2", "b3", "b4", "bc")
        out_bufs = {n: self._buf("out_" + n, nbytes) for n in out_names}
        results = {}
        for sigma in self.scales:
            G0 = self.basis._kernels[sigma]['G0']
            G1 = self.basis._kernels[sigma]['G1']
            G2 = self.basis._kernels[sigma]['G2']
            g0b = self._kern_buffer(G0)[0]
            g1b = self._kern_buffer(G1)[0]
            g2b = self._kern_buffer(G2)[0]
            self.stage1(
                self.queue, (w, h), None,
                in_buf,
                mid_bufs["g0x"], mid_bufs["g0y"], mid_bufs["g1x"], mid_bufs["g1y"],
                mid_bufs["g2x"], mid_bufs["g2y"],
                g0b, g1b, g2b,
                np.int32(w), np.int32(h),
                np.int32(G0.size), np.int32(G1.size), np.int32(G2.size),
            )
            self.stage2(
                self.queue, (w, h), None,
                mid_bufs["g0x"], mid_bufs["g0y"], mid_bufs["g1x"], mid_bufs["g1y"],
                mid_bufs["g2x"], mid_bufs["g2y"],
                out_bufs["b1"], out_bufs["b2"], out_bufs["b3"], out_bufs["b4"], out_bufs["bc"],
                g1b, g2b,
                np.int32(w), np.int32(h),
                np.int32(G1.size), np.int32(G2.size),
            )
            self._pending = True
            loaded = {}
            for name in out_names:
                arr = np.empty((h, w), dtype=np.float32)
                cl.enqueue_copy(self.queue, arr, out_bufs[name])
                loaded[name] = arr
            self._sync()
            results[sigma] = {
                'B1': loaded["b1"], 'B2': loaded["b2"], 'B3': loaded["b3"],
                'B4': loaded["b4"], 'B_cross': loaded["bc"],
            }
        return results

    def synthesize_orientation(self, basis_responses: dict) -> dict:
        """Host-side synthesis, byte-for-byte the same formulas as the CPU."""
        thetas = SeparableGaborBasis.THETAS
        results = {}
        for sigma in self.scales:
            bases = basis_responses[sigma]
            B1, B2 = bases['B1'], bases['B2']
            B3, B4 = bases['B3'], bases['B4']
            B_cross = bases['B_cross']
            h, w = B1.shape
            odd = np.zeros((len(thetas), h, w), dtype=np.float32)
            even = np.zeros((len(thetas), h, w), dtype=np.float32)
            for i, theta in enumerate(thetas):
                ct, st = np.cos(theta), np.sin(theta)
                odd[i] = ct * B1 + st * B2
                even[i] = ct * ct * B3 + st * st * B4 + 2.0 * ct * st * B_cross
            odd_max = np.max(np.abs(odd), axis=0)
            even_max = np.max(np.abs(even), axis=0)
            energy = np.sqrt(odd_max ** 2 + even_max ** 2)
            theta_field = np.arctan2(B2, B1)
            results[sigma] = {'odd': odd, 'even': even, 'energy': energy, 'theta': theta_field}
        return results

    # ------------------------------------------------------------------
    # harris (same reflect convolutions, GPU 3x3 max, host thresholds)
    # ------------------------------------------------------------------

    def harris_map(self, img: np.ndarray, k: float = 0.04, sigma_d: float | None = None) -> np.ndarray:
        sigma_d = self.sigma_d if sigma_d is None else sigma_d
        Ix = self._conv1d(img, np.array([-1.0, 0.0, 1.0], dtype=np.float32), 1)
        Iy = self._conv1d(img, np.array([-1.0, 0.0, 1.0], dtype=np.float32), 0)
        gauss = self.basis._kernels[sigma_d]['G0']
        Ix2 = self._conv1d(self._conv1d(Ix * Ix, gauss, 1), gauss, 0)
        Iy2 = self._conv1d(self._conv1d(Iy * Iy, gauss, 1), gauss, 0)
        Ixy = self._conv1d(self._conv1d(Ix * Iy, gauss, 1), gauss, 0)
        det = Ix2 * Iy2 - Ixy ** 2
        trace = Ix2 + Iy2
        R = det - k * trace ** 2
        h, w = R.shape
        in_buf = self._buf("r_in", R.nbytes)
        out_buf = self._buf("r_out", R.nbytes)
        self._cl.enqueue_copy(self.queue, in_buf, self._upload(R))
        self.nms(self.queue, (w, h), None, in_buf, out_buf, np.int32(w), np.int32(h))
        R_nms = np.empty((h, w), dtype=np.float32)
        self._cl.enqueue_copy(self.queue, R_nms, out_buf)
        self._sync()
        return R_nms

    def harris_corners(self, img: np.ndarray, k: float = 0.04, max_corners: int = 200,
                       tau_h: float = 1e-6, sigma_d: float | None = None):
        R_nms = self.harris_map(img, k=k, sigma_d=sigma_d)
        r_max = float(R_nms.max())
        threshold = max(tau_h, 0.1 * r_max)
        y_idx, x_idx = np.where(R_nms > threshold)
        if len(y_idx) == 0:
            return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)
        scores = R_nms[y_idx, x_idx]
        order = np.argsort(scores)[::-1][:max_corners]
        corners = np.column_stack([x_idx[order], y_idx[order]]).astype(np.int32)
        return corners, scores[order]

    # ------------------------------------------------------------------
    # numeric equivalence probe
    # ------------------------------------------------------------------

    def probe_numeric(self, seed: int = 99) -> tuple[bool, float]:
        """Compare gabor responses and harris corners against the CPU reference."""
        rng = np.random.default_rng(seed)
        img = rng.random((48, 64)).astype(np.float32)

        cpu_bp = self.basis.apply_basis(img)
        gpu_bp = self.apply_basis(img)
        worst = 0.0
        for sigma in self.scales:
            for name in ('B1', 'B2', 'B3', 'B4', 'B_cross'):
                d = float(np.abs(cpu_bp[sigma][name] - gpu_bp[sigma][name]).max())
                worst = max(worst, d)

        cpu_synth = self.basis.synthesize_orientation(cpu_bp)
        gpu_synth = self.synthesize_orientation(gpu_bp)
        for sigma in self.scales:
            d = float(np.abs(cpu_synth[sigma]['energy'] - gpu_synth[sigma]['energy']).max())
            worst = max(worst, d)

        cpu_c, cpu_s = cpu_harris(img, max_corners=200)
        gpu_c, gpu_s = self.harris_corners(img, max_corners=200)
        d = float(np.abs(cpu_s - gpu_s).max()) if cpu_s.size else 0.0
        worst = max(worst, d)

        return worst < 1e-4, worst

    def close(self) -> None:
        pass


def create_default_provider() -> "ExactGaborProvider | None":
    """Build a provider on the default OpenCL device, or return None on failure."""
    try:
        import pyopencl as cl
        ctx = cl.create_some_context(interactive=False)
        queue = cl.CommandQueue(ctx)
        provider = ExactGaborProvider(ctx, queue)
        ok, worst = provider.probe_numeric()
        if not ok:
            provider.close()
            return None
        return provider
    except Exception:
        return None


__all__ = ["ExactGaborProvider", "create_default_provider"]