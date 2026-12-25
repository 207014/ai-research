# -*- coding: utf-8 -*-
"""kernels_resident.cl 新内核对齐测试（numpy 参照，逐内核）。
运行：python -I -X utf8 -m pytest tests/test_gpu_resident.py -q
（在 D:\\研究\\life 下；需 OpenCL gfx1030）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not Path(r"C:\Windows\System32\OpenCL.dll").exists(), reason="无 OpenCL")

GPU_DIR = Path(__file__).resolve().parents[1] / "life" / "gpu"


@pytest.fixture(scope="module")
def dev():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from life.gpu import cl
    d = cl.Device()
    src = (GPU_DIR / "kernels.cl").read_bytes() + b"\n" \
        + (GPU_DIR / "kernels_ext.cl").read_bytes() + b"\n" \
        + (GPU_DIR / "kernels_resident.cl").read_bytes()
    d.prog = d.program(src)
    return d


def _run(dev, name, mems, ints, g, local=None, floats=(), outs=None, out_dtypes=None):
    k = dev.kernel(dev.prog, name)
    ob = []
    if outs:
        odt = out_dtypes or [np.float32] * len(outs)
        ob = [dev.empty(n * np.dtype(dt).itemsize) for n, dt in zip(outs, odt)]
    dev.run(k, list(mems) + ob, ints, g, local=local, floats=floats)
    dev.finish()
    res = []
    for b, n, dt in zip(ob, outs or [], out_dtypes or [np.float32] * len(outs or [])):
        a = np.empty(n, dt)
        dev.download(b, a)
        res.append(a)
    for b in ob:
        dev.free(b)
    return res


def _rel(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def test_gemv_i8(dev):
    rng = np.random.default_rng(0)
    for N, K in [(260, 8192), (12352, 2048), (256, 2048), (2048, 512)]:
        x = rng.standard_normal(K).astype(np.float32)
        Q = rng.integers(-127, 127, (N, K)).astype(np.int8)
        sc = (rng.random(N) * 0.01).astype(np.float32)
        xb = dev.upload(x); qb = dev.upload(Q); sb = dev.upload(sc)
        y = _run(dev, "gemv_i8", (xb, qb, sb), (N, K // 4), ((N + 7) // 8 * 64,),
                 local=(64,), outs=[N])[0]
        ref = (Q.astype(np.float32) @ x) * sc
        assert _rel(y, ref) < 1e-5, (N, K)
        for b in (xb, qb, sb):
            dev.free(b)


def test_gemm_i8(dev):
    rng = np.random.default_rng(1)
    T, N, K = 8, 260, 2048
    X = rng.standard_normal((T, K)).astype(np.float32)
    Q = rng.integers(-127, 127, (N, K)).astype(np.int8)
    sc = (rng.random(N) * 0.01).astype(np.float32)
    xb = dev.upload(X); qb = dev.upload(Q); sb = dev.upload(sc)
    Y = _run(dev, "gemm_i8", (xb, qb, sb), (T, N, K // 4), ((N + 7) // 8 * 64, T),
             local=(64, 1), outs=[T * N])[0].reshape(T, N)
    ref = (X @ Q.astype(np.float32).T) * sc
    assert _rel(Y, ref) < 1e-5
    for b in (xb, qb, sb):
        dev.free(b)


def test_hc_norm(dev):
    rng = np.random.default_rng(2)
    T = 4
    R = rng.standard_normal((T, 4, 2048)).astype(np.float32)
    gamma = rng.standard_normal((4, 2048)).astype(np.float32)
    rb = dev.upload(R); gb = dev.upload(gamma)
    xn = _run(dev, "hc_norm", (rb, gb), (T,), (T * 4 * 256,), local=(256,), outs=[T * 8192])[0].reshape(T, 4, 2048)
    ref = R / np.sqrt((R ** 2).mean(-1, keepdims=True) + 1e-6) * gamma
    assert _rel(xn, ref) < 1e-5
    dev.free(rb); dev.free(gb)


def test_hc_mix_fin(dev):
    rng = np.random.default_rng(3)
    xn = rng.standard_normal((4, 2048)).astype(np.float32)
    gate = rng.standard_normal((4, 2048)).astype(np.float32)
    li = rng.standard_normal(260).astype(np.float32)
    xb = dev.upload(xn); gb = dev.upload(gate); lb = dev.upload(li)
    mixed, inj = _run(dev, "hc_mix_fin", (xb, gb, lb), (), (256,), local=(256,), outs=[2048, 4])
    sig = 1 / (1 + np.exp(-gate.astype(np.float64)))
    ref = (xn * sig).mean(0)
    assert _rel(mixed, ref) < 1e-5
    assert _rel(inj, li[256:260] * 0.25) < 1e-6
    for b in (xb, gb, lb):
        dev.free(b)


def test_hc_combine(dev):
    rng = np.random.default_rng(4)
    T = 2
    R = rng.standard_normal((T, 4, 2048)).astype(np.float32)
    out = rng.standard_normal((T, 2048)).astype(np.float32)
    inj = rng.standard_normal((T, 4)).astype(np.float32)
    rb = dev.upload(R); ob = dev.upload(out); ib = dev.upload(inj)
    _run(dev, "hc_combine", (rb, ob, ib), (T,), ((T * 8192 + 255) // 256 * 256,))
    R2 = np.empty_like(R); dev.download(rb, R2)
    sig = 1 / (1 + np.exp(-inj.astype(np.float64)))
    ref = R + 2 * sig[:, :, None] * out[:, None, :]
    assert _rel(R2, ref) < 1e-5
    for b in (rb, ob, ib):
        dev.free(b)


def test_gdn_conv_and_hist(dev):
    rng = np.random.default_rng(5)
    hist = rng.standard_normal((3, 8192)).astype(np.float32)
    mix = rng.standard_normal(8192).astype(np.float32)
    convw = rng.standard_normal((8192, 4)).astype(np.float32)
    zall = np.zeros(12352, np.float32); zall[:8192] = mix
    hb = dev.upload(hist); zb = dev.upload(zall); cb = dev.upload(convw)
    cob = dev.empty(8192 * 4)
    k = dev.kernel(dev.prog, "gdn_conv")
    dev.run(k, (zb, cb, cob, hb), (0,), (32 * 256,), local=(256,))
    dev.finish()
    co = np.empty(8192, np.float32); dev.download(cob, co)
    dev.free(cob)
    h2 = np.empty_like(hist); dev.download(hb, h2)
    acc = hist[0] * convw[:, 0] + hist[1] * convw[:, 1] + hist[2] * convw[:, 2] + mix * convw[:, 3]
    ref = acc / (1 + np.exp(-acc.astype(np.float64)))
    assert _rel(co, ref) < 1e-5
    assert np.array_equal(h2[0], hist[1]) and np.array_equal(h2[1], hist[2]) and np.array_equal(h2[2], mix)
    for b in (hb, zb, cb):
        dev.free(b)


def test_gdn_step(dev):
    rng = np.random.default_rng(6)
    S = rng.standard_normal((32, 128, 128)).astype(np.float32) * 0.01
    qk = rng.standard_normal((32, 128)).astype(np.float32)
    v = rng.standard_normal((32, 128)).astype(np.float32)
    beta = rng.random(32).astype(np.float32)
    eg = (rng.random(32) * 0.5 + 0.5).astype(np.float32)
    sb = dev.upload(S); qb = dev.upload(qk); vb = dev.upload(v)
    bb = dev.upload(beta); eb = dev.upload(eg)
    outs = _run(dev, "gdn_step", (sb, qb, vb, bb, eb), (0,), (32 * 128,), local=(128,), outs=[32 * 128])[0].reshape(32, 128)
    S2 = np.empty_like(S); dev.download(sb, S2)
    Sref = S.copy()
    ref = np.zeros((32, 128), np.float32)
    for h in range(32):
        kh = h % 16
        k = qk[16 + kh]; q = qk[kh]
        Sref[h] *= eg[h]
        kv = Sref[h].T @ k
        delta = (v[h] - kv) * beta[h]
        Sref[h] += np.outer(k, delta)
        ref[h] = Sref[h].T @ q / np.sqrt(128)
    assert _rel(outs, ref) < 1e-5
    assert _rel(S2, Sref) < 1e-5
    for b in (sb, qb, vb, bb, eb):
        dev.free(b)


def test_gdn_normgate(dev):
    rng = np.random.default_rng(7)
    T = 2
    outs = rng.standard_normal((T, 32, 128)).astype(np.float32)
    z = rng.standard_normal((T, 32, 128)).astype(np.float32)
    gamma = rng.standard_normal(128).astype(np.float32)
    zall = np.zeros((T, 12352), np.float32); zall[:, 8192:12288] = z.reshape(T, 4096)
    ob = dev.upload(outs); zb = dev.upload(zall); gb = dev.upload(gamma)
    fin = _run(dev, "gdn_normgate", (ob, zb, gb), (T,), (32 * 128, T), local=(128, 1), outs=[T * 4096])[0].reshape(T, 32, 128)
    rms = outs / np.sqrt((outs.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-6)
    ref = rms * gamma * (1 / (1 + np.exp(-z.astype(np.float64))))
    assert _rel(fin, ref) < 1e-5
    for b in (ob, zb, gb):
        dev.free(b)


def test_attn_decode(dev):
    rng = np.random.default_rng(8)
    NK = 128; cap = 256
    q = rng.standard_normal((16, 256)).astype(np.float32)
    K = rng.standard_normal((NK, 2, 256)).astype(np.float32)
    V = rng.standard_normal((NK, 2, 256)).astype(np.float32)
    KT = np.zeros((2, 256, cap), np.float32); KT[:, :, :NK] = K.transpose(1, 2, 0)
    VT = np.zeros((2, 256, cap), np.float32); VT[:, :, :NK] = V.transpose(1, 2, 0)
    qb = dev.upload(q); kb = dev.upload(KT); vb = dev.upload(VT)
    sc = _run(dev, "attn_scores", (qb, kb), (0, NK, cap), (16 * 64, (NK + 63) // 64), local=(64, 1), outs=[16 * NK])[0].reshape(16, NK)
    scb = dev.upload(sc)
    pr = _run(dev, "attn_probs", (scb,), (NK,), (16 * 256,), local=(256,), outs=[16 * NK])[0].reshape(16, NK)
    pb = dev.upload(pr)
    out = _run(dev, "attn_av", (pb, vb), (0, NK, cap), (16 * 64, 256), local=(64, 1), outs=[16 * 256])[0].reshape(16, 256)
    ref = np.zeros((16, 256), np.float32)
    for h in range(16):
        s = (K[:, h // 8] @ q[h]) * 0.0625
        p = np.exp(s - s.max()); p /= p.sum()
        ref[h] = p @ V[:, h // 8]
    assert _rel(out, ref) < 1e-5
    for b in (qb, kb, vb, scb, pb):
        dev.free(b)


def test_moe_route(dev):
    rng = np.random.default_rng(9)
    scores = rng.standard_normal(256).astype(np.float32)
    sb = dev.upload(scores)
    idx, w = _run(dev, "moe_route", (sb,), (1,), (256,), local=(256,), outs=[8, 8], out_dtypes=[np.int32, np.float32])
    ref_idx = np.argsort(-scores)[:8]
    assert set(idx.tolist()) == set(ref_idx.tolist())
    p = np.exp(scores.astype(np.float64) - scores.max()); p /= p.sum()
    ref_w = p[ref_idx] / p[ref_idx].sum()
    assert _rel(np.sort(w), np.sort(ref_w)) < 1e-5
    dev.free(sb)


def test_moe_slot_kernels(dev):
    rng = np.random.default_rng(10)
    E = 4; NS = 8
    x = rng.standard_normal(2048).astype(np.float32)
    Qgu = rng.integers(-127, 127, (NS, 1024, 2048)).astype(np.int8)
    sgu = (rng.random((NS, 1024)) * 0.01).astype(np.float32)
    Qd = rng.integers(-127, 127, (NS, 2048, 512)).astype(np.int8)
    sd = (rng.random((NS, 2048)) * 0.01).astype(np.float32)
    slot_ids = np.array([3, 1, 7, 5], np.int32)
    w = rng.random(E).astype(np.float32); w /= w.sum()
    xb = dev.upload(x); gub = dev.upload(Qgu); sgb = dev.upload(sgu)
    qdb = dev.upload(Qd); sdb = dev.upload(sd); slb = dev.upload(slot_ids); wb = dev.upload(w)
    hout = _run(dev, "moe_gate_up", (xb, gub, sgb, slb), (E,), (128 * 64, E), local=(64, 1), outs=[E * 1024])[0].reshape(E, 1024)
    hb = dev.upload(hout.reshape(E, 1024))
    h = _run(dev, "silu_mul8", (hb,), (E,), (E * 512,), outs=[E * 512])[0].reshape(E, 512)
    hbin = dev.upload(h)
    out0 = dev.upload(np.zeros(2048, np.float32))
    _run(dev, "moe_down", (hbin, qdb, sdb, wb, slb, out0), (E,), (256 * 64, E), local=(64, 1))
    out = np.empty(2048, np.float32); dev.download(out0, out)
    ref = np.zeros(2048, np.float64)
    for e in range(E):
        slot = slot_ids[e]
        gu = (Qgu[slot].astype(np.float32) * sgu[slot][:, None]) @ x
        g = gu[:512].astype(np.float64)
        hh = g / (1 + np.exp(-g)) * gu[512:]
        ref += w[e] * ((Qd[slot].astype(np.float32) * sd[slot][:, None]) @ hh.astype(np.float32))
    assert _rel(out, ref) < 1e-4
    for b in (xb, gub, sgb, qdb, sdb, slb, wb, hb, hbin, out0):
        dev.free(b)


def test_ple_conv(dev):
    rng = np.random.default_rng(11)
    hist = rng.standard_normal((9, 8192)).astype(np.float32)
    normed = rng.standard_normal(8192).astype(np.float32)
    convw = rng.standard_normal((8192, 4)).astype(np.float32)
    gated = rng.standard_normal(8192).astype(np.float32)
    R = rng.standard_normal(8192).astype(np.float32)
    hb = dev.upload(hist); nb = dev.upload(normed); cb = dev.upload(convw)
    gb = dev.upload(gated); rb = dev.upload(R)
    _run(dev, "ple_conv", (nb, cb, gb, rb, hb), (0,), (32 * 256,), local=(256,))
    R2 = np.empty_like(R); dev.download(rb, R2)
    h2 = np.empty_like(hist); dev.download(hb, h2)
    acc = hist[0] * convw[:, 0] + hist[3] * convw[:, 1] + hist[6] * convw[:, 2] + normed * convw[:, 3]
    s = acc / (1 + np.exp(-acc.astype(np.float64)))
    ref = R + gated + s
    assert _rel(R2, ref) < 1e-5
    assert np.array_equal(h2[:8], hist[1:]) and np.array_equal(h2[8], normed)
    for b in (hb, nb, cb, gb, rb):
        dev.free(b)


def test_emb_i8_and_hc_init(dev):
    rng = np.random.default_rng(12)
    Q = rng.integers(-127, 127, (1000, 2048)).astype(np.int8)
    sc = (rng.random(1000) * 0.01).astype(np.float32)
    idx = np.array([3, 17, 42, 99], np.int32)
    qb = dev.upload(Q); sb = dev.upload(sc); ib = dev.upload(idx)
    emb = _run(dev, "emb_i8", (qb, sb, ib), (4,), (4 * 256,), local=(256,), outs=[4 * 2048])[0].reshape(4, 2048)
    ref = Q[idx].astype(np.float32) * sc[idx][:, None]
    assert _rel(emb, ref) < 1e-6
    eb = dev.upload(emb)
    R = _run(dev, "hc_init", (eb,), (4,), ((4 * 8192 + 255) // 256 * 256,), outs=[4 * 8192])[0].reshape(4, 4, 2048)
    assert np.array_equal(R, np.repeat(emb[:, None, :], 4, 1))
    for b in (qb, sb, ib, eb):
        dev.free(b)


def test_dot2048(dev):
    rng = np.random.default_rng(13)
    x = rng.standard_normal(2048).astype(np.float32)
    g = rng.standard_normal(2048).astype(np.float32)
    xb = dev.upload(x); gb = dev.upload(g)
    y = _run(dev, "dot2048", (xb, gb), (), (64,), local=(64,), outs=[1])[0]
    assert _rel(y, float(x.astype(np.float64) @ g.astype(np.float64))) < 1e-5
    dev.free(xb); dev.free(gb)