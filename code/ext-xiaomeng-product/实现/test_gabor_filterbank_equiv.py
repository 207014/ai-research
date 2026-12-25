"""Numeric-equivalence guards for the optimized gabor_filterbank path.

The optimized apply_basis uses separable 1D convolutions
(scipy.ndimage.convolve1d, mode='reflect') with shared intermediate results;
the optimized harris NMS uses a vectorized 3x3 maximum filter. Both must
match the original per-pixel / convolve2d(boundary='symm') implementations
numerically.  These tests keep the old implementations side by side as the
reference.
"""
import numpy as np
from scipy import signal as scipy_signal
from scipy import ndimage as ndi

from gabor_filterbank import SeparableGaborBasis, harris_corners


def _reference_apply_basis(basis, img):
    results = {}
    for sigma in basis.scales:
        k = basis._kernels[sigma]
        G0, G1, G2 = k['G0'], k['G1'], k['G2']
        b1 = scipy_signal.convolve2d(img, G0.reshape(1, -1), mode='same', boundary='symm')
        b1 = scipy_signal.convolve2d(b1, G1.reshape(-1, 1), mode='same', boundary='symm')
        b2 = scipy_signal.convolve2d(img, G0.reshape(-1, 1), mode='same', boundary='symm')
        b2 = scipy_signal.convolve2d(b2, G1.reshape(1, -1), mode='same', boundary='symm')
        b3 = scipy_signal.convolve2d(img, G0.reshape(1, -1), mode='same', boundary='symm')
        b3 = scipy_signal.convolve2d(b3, G2.reshape(-1, 1), mode='same', boundary='symm')
        b4 = scipy_signal.convolve2d(img, G0.reshape(-1, 1), mode='same', boundary='symm')
        b4 = scipy_signal.convolve2d(b4, G2.reshape(1, -1), mode='same', boundary='symm')
        bc = scipy_signal.convolve2d(img, G1.reshape(-1, 1), mode='same', boundary='symm')
        bc = scipy_signal.convolve2d(bc, G1.reshape(1, -1), mode='same', boundary='symm')
        results[sigma] = {'B1': b1, 'B2': b2, 'B3': b3, 'B4': b4, 'B_cross': bc}
    return results


def test_apply_basis_matches_reference():
    rng = np.random.default_rng(41)
    basis = SeparableGaborBasis(scales=[1, 2, 4, 8])
    for trial in range(4):
        img = rng.random((64, 80)).astype(np.float32)
        fast = basis.apply_basis(img)
        ref = _reference_apply_basis(basis, img)
        for sigma in basis.scales:
            for name in ('B1', 'B2', 'B3', 'B4', 'B_cross'):
                got, expected = fast[sigma][name], ref[sigma][name]
                assert got.shape == expected.shape
                assert np.abs(got - expected).max() < 1e-5, (
                    f"scale {sigma} {name} mismatch")


def test_harris_nms_matches_reference():
    rng = np.random.default_rng(42)
    for trial in range(4):
        img = rng.random((48, 60)).astype(np.float32)
        img[10:13, 12:16] = 0.5
        img[20, 30] = 0.9
        got, got_scores = harris_corners(img, max_corners=200)
        ref, ref_scores = _reference_harris(img, max_corners=200)
        assert np.array_equal(got, ref), "corner coordinates differ"
        assert np.allclose(got_scores, ref_scores, atol=1e-6), "corner scores differ"


def _reference_harris(img, k=0.04, max_corners=200, tau_h=1e-6):
    Ix = scipy_signal.convolve2d(img, np.array([[-1, 0, 1]], dtype=np.float32),
                                  mode='same', boundary='symm')
    Iy = scipy_signal.convolve2d(img, np.array([[-1], [0], [1]], dtype=np.float32),
                                  mode='same', boundary='symm')
    basis = SeparableGaborBasis(scales=[1.0])
    gauss_win = basis._kernels[1.0]['G0']
    Ix2 = scipy_signal.convolve2d(Ix ** 2, gauss_win.reshape(1, -1), mode='same', boundary='symm')
    Ix2 = scipy_signal.convolve2d(Ix2, gauss_win.reshape(-1, 1), mode='same', boundary='symm')
    Iy2 = scipy_signal.convolve2d(Iy ** 2, gauss_win.reshape(1, -1), mode='same', boundary='symm')
    Iy2 = scipy_signal.convolve2d(Iy2, gauss_win.reshape(-1, 1), mode='same', boundary='symm')
    Ixy = scipy_signal.convolve2d(Ix * Iy, gauss_win.reshape(1, -1), mode='same', boundary='symm')
    Ixy = scipy_signal.convolve2d(Ixy, gauss_win.reshape(-1, 1), mode='same', boundary='symm')
    det = Ix2 * Iy2 - Ixy ** 2
    trace = Ix2 + Iy2
    R = det - k * trace ** 2
    R_nms = R.copy()
    for y in range(1, R.shape[0] - 1):
        for x in range(1, R.shape[1] - 1):
            patch = R[y - 1:y + 2, x - 1:x + 2]
            if R[y, x] != patch.max() or R[y, x] <= 0:
                R_nms[y, x] = 0
    r_max = R_nms.max()
    threshold = max(tau_h, 0.1 * r_max)
    y_idx, x_idx = np.where(R_nms > threshold)
    if len(y_idx) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)
    scores = R_nms[y_idx, x_idx]
    order = np.argsort(scores)[::-1][:max_corners]
    corners = np.column_stack([x_idx[order], y_idx[order]]).astype(np.int32)
    return corners, scores[order]