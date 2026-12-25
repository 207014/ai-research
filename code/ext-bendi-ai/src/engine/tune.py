# -*- coding: utf-8 -*-
"""S2 放置调优驱动（D1 A2 路线）。
核心是纯函数 predict_v（设计公式，可单测）；sweep 驱动跑 server 实测。
V = g*lb/vram_bw + ((n-g)*lb + kv)/ram_bw   （单位：秒，字节用 GB，带宽用 GB/s）
"""
import itertools
import json

try:
    from .server import start_server, stop_server
except ImportError:
    from server import start_server, stop_server


def predict_v(g, n_layers=64, layer_gb=0.31, vram_bw=512.0, ram_bw=40.0, kv_gb=0.0):
    """给定放显存的层数 g，预测每 token 秒数。纯函数。"""
    if not (0 <= g <= n_layers):
        raise ValueError("g 越界")
    return g * layer_gb / vram_bw + ((n_layers - g) * layer_gb + kv_gb) / ram_bw


def optimal_g(vram_cap_gb, reserve_gb=0.8, n_layers=64, layer_gb=0.31):
    """显存装得下的最多层数。纯函数。"""
    return max(0, min(n_layers, int((vram_cap_gb - reserve_gb) // layer_gb)))


def grid(ngls=(16, 20, 24), threads=(4,), ctxs=(8192,), ubs=(512, 1024, 2048)):
    cfgs = []
    for ngl, t, c, u in itertools.product(ngls, threads, ctxs, ubs):
        cfgs.append({"ngl": ngl, "threads": t, "ctx": c, "ub": u})
    return cfgs


def run_sweep(base_cfgs=None, prompt="用一句话说明什么是快速排序", repeats=2, out=None):
    """每个配置起 server → 测 V → 关 server。返回按 decode_tps 排序的报告。"""
    try:
        from tools import measure_speed as _ms
        from tools import measure_resources as _mr
    except ImportError:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
        import measure_speed as _ms
        import measure_resources as _mr
    rows = []
    for cfg in (base_cfgs or grid()):
        extra = ("-ub", str(cfg["ub"])) if cfg.get("ub") else ()
        proc, base = start_server(ngl=cfg.get("ngl"), threads=cfg.get("threads"),
                                  ctx=cfg.get("ctx"), extra=extra)
        try:
            m = _ms.measure(base, prompt, repeats=repeats, warmup=1, max_tokens=32)
            r = _mr.snapshot()
            rows.append({"cfg": cfg, "decode_tps_p50": m["decode_tps_p50"],
                         "prefill_tps_p50": m["prefill_tps_p50"],
                         "res": r})
        finally:
            stop_server(proc)
    rows.sort(key=lambda r: -r["decode_tps_p50"])
    rep = {"rows": rows,
           "predicted_best_g": optimal_g(13.4),
           "predicted_v_20k": predict_v(optimal_g(13.4), kv_gb=1.34)}
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep
