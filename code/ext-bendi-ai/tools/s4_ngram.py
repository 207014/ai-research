# -*- coding: utf-8 -*-
"""S4 首阶段 harness：原生 ngram（simple/mod）的 A/B 测速，估真实 L。
原理：同 prompt 集，无 draft vs 有 draft 的速度比 ≈ L（V 相同）。
运行条件：server 带 --spec-type ngram-* 启动。
用法: python tools/s4_ngram.py [--prompts 0,2] [--repeats 1] [--max-tokens 48] [--out s4-ngram.json]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_speed

BASE = "http://127.0.0.1:18080"

CODE_PROMPTS = [
    "写一个 Python 函数 quicksort(arr)，返回排序后数组，只要代码",
    "写一个 TypeScript 函数 debounce(fn, ms)，返回防抖版本，只要代码",
    "用 Python 读取 CSV 并按第二列排序输出前 10 行，只要代码",
    "写一个 React 受控输入组件的完整代码，只要代码",
]


def run_suite(base_url=BASE, repeats=2, max_tokens=96, prompt_ids=None):
    rows = []
    items = [(i, CODE_PROMPTS[i]) for i in (prompt_ids if prompt_ids is not None else range(len(CODE_PROMPTS)))]
    for i, p in items:
        m = measure_speed.measure(base_url, p, repeats=repeats, warmup=1,
                                  max_tokens=max_tokens, temperature=0.0)
        rows.append({"prompt_id": i, "decode_tps_p50": m["decode_tps_p50"],
                     "finish_reasons": m["finish_reasons"]})
        print("prompt %d: decode %.2f t/s" % (i, m["decode_tps_p50"]), flush=True)
    return rows


def estimate_L(rows_with_draft, rows_without):
    """L ≈ 有 draft 速度 / 无 draft 速度（同 prompt 集均值比）。"""
    a = sum(r["decode_tps_p50"] for r in rows_with_draft) / len(rows_with_draft)
    b = sum(r["decode_tps_p50"] for r in rows_without) / len(rows_without)
    return {"mean_with": a, "mean_without": b, "L_est": a / b if b else 0.0}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="", help="prompt 下标逗号分隔，空=全部")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out", default="s4-ngram.json")
    a = ap.parse_args()
    ids = [int(x) for x in a.prompts.split(",") if x.strip() != ""] or None
    rows = run_suite(repeats=a.repeats, max_tokens=a.max_tokens, prompt_ids=ids)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", a.out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, ensure_ascii=False, indent=2)
    print("已写", out)
