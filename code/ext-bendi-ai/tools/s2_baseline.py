# -*- coding: utf-8 -*-
"""S2 基线测量：2K 与 8K 上下文的真实 V（decode），判定当前离公式还有多远。
输出 reports/s2-baseline.json。设计点：20K（公式 V=236ms）。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import measure_speed
import measure_resources

BASE = "http://127.0.0.1:18080"


def make_prompt(kb_chars, seed="// 基线填充文本\n"):
    unit = ("function f%d(x){return x*%d+%d;} // 填充\n" % (0, 0, 0))
    n = max(1, int(kb_chars * 1024 / len(unit)))
    return ("// S2 baseline prompt\n" + ("function f(x){return x*x+1;} // 填充\n" * n))[: kb_chars * 1024]


def main():
    out = {"configs": [], "res_before": measure_resources.snapshot()}
    for label, kb in (("2K", 4), ("8K", 16)):
        prompt = make_prompt(kb)
        est_tok = len(prompt) // 2
        print("测 %s 上下文（约 %d token）..." % (label, est_tok), flush=True)
        m = measure_speed.measure(BASE, prompt, repeats=2, warmup=1,
                                  max_tokens=32, temperature=0.0)
        row = {"label": label, "est_tokens": est_tok,
               "decode_tps_p50": m["decode_tps_p50"],
               "prefill_tps_p50": m["prefill_tps_p50"],
               "finish_reasons": m["finish_reasons"]}
        print("  decode %.2f t/s | prefill %.1f t/s" % (row["decode_tps_p50"], row["prefill_tps_p50"]), flush=True)
        out["configs"].append(row)
    out["res_after"] = measure_resources.snapshot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "s2-baseline.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已写 reports/s2-baseline.json")


if __name__ == "__main__":
    main()
