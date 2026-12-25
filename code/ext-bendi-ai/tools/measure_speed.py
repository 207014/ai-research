# -*- coding: utf-8 -*-
"""速度测量（D8 口径唯一实现）。
用 server 返回的 timings（prompt_ms/predicted_ms）计时，不用墙钟估算。
"""
import json
import statistics
import urllib.request


def _post(base_url, payload, timeout=600):
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def measure_once(base_url, prompt, max_tokens=64, temperature=0.0, model="local"):
    body = _post(base_url, {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    })
    t = body.get("timings", {}) or {}
    ch = body["choices"][0]
    return {
        "prompt_n": t.get("prompt_n", 0),
        "prompt_ms": t.get("prompt_ms", 0.0),
        "predicted_n": t.get("predicted_n", 0),
        "predicted_ms": t.get("predicted_ms", 0.0),
        "finish_reason": ch.get("finish_reason"),
        "decode_tps": (t.get("predicted_n", 0) * 1000.0 / t["predicted_ms"]
                       if t.get("predicted_ms") else 0.0),
        "prefill_tps": (t.get("prompt_n", 0) * 1000.0 / t["prompt_ms"]
                        if t.get("prompt_ms") else 0.0),
    }


def measure(base_url, prompt, repeats=3, warmup=1, **kw):
    """热身丢弃 warmup 次，报 p50/p95（D8 口径）。"""
    outs = [measure_once(base_url, prompt, **kw) for _ in range(warmup + repeats)]
    outs = outs[warmup:]
    dec = sorted(o["decode_tps"] for o in outs)
    pre = sorted(o["prefill_tps"] for o in outs)
    return {
        "n": repeats,
        "decode_tps_p50": statistics.median(dec),
        "decode_tps_p95": dec[min(len(dec) - 1, int(len(dec) * 0.95))],
        "prefill_tps_p50": statistics.median(pre),
        "finish_reasons": sorted({o["finish_reason"] for o in outs}),
        "samples": outs,
    }
