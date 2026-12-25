# -*- coding: utf-8 -*-
"""Harness profile 体检：校验模型参数与压缩触发点，抓出静默坏配置。

用法：python tools/check_profile.py [--profile <path>]
"""
import argparse
import io
import os
import sys

try:
    import yaml
except ImportError:
    print("需要 pyyaml")
    raise SystemExit(2)

DEFAULT_PROFILE = "C:/Users/<user>/.dsh/profiles/desktop/cordis.patch.yml"
B = 65536  # 压缩公式里的余量（平台默认；实际以配置的 headroomTokens 为准）


def load(path):
    with io.open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect(cfg):
    providers = {}
    for e in cfg:
        if isinstance(e, dict) and e.get("id") == "llm-pi-ai":
            providers = (e.get("config") or {}).get("providers") or {}
    policies = []
    global_headroom = 65536
    for e in cfg:
        if isinstance(e, dict) and "dsh-compaction-basic" in str(e.get("name")):
            c = e.get("config") or {}
            policies = (c.get("modelPolicies") or [])
            global_headroom = c.get("headroomTokens") or 65536
    return providers, policies, global_headroom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.environ.get("BENDIAI_PROFILE", DEFAULT_PROFILE))
    a = ap.parse_args()
    cfg = load(a.profile)
    providers, policies, B = collect(cfg)
    idx = {}
    for pname, p in providers.items():
        for m in (p.get("models") or []):
            idx[(pname, m.get("id"))] = m

    problems = []
    # 守卫：带 config 但没有 id 的条目是"插入"语义，会与 base bundle 里的同名插件重复挂载
    for e in cfg:
        if isinstance(e, dict) and e.get("config") and not e.get("id"):
            problems.append("条目 %s 带 config 但没有 id（插入语义，可能与 base 重复挂载；应改用 id 覆盖）" % (e.get("name") or "?"))
    ids = [e.get("id") for e in cfg if isinstance(e, dict) and e.get("id")]
    for i in set(ids):
        if ids.count(i) > 1:
            problems.append("重复 id: %s" % i)
    print("%-22s %-30s %10s %10s %10s" % ("provider", "model", "window", "maxOut", "触发点"))
    for pol in policies:
        key = (pol.get("provider"), pol.get("model"))
        m = idx.get(key)
        if not m:
            problems.append("策略指向不存在的模型: %s/%s" % key)
            continue
        W = m.get("contextWindow") or 0
        O = m.get("maxTokens") or 0
        r = pol.get("thresholdRatio") or 0.8
        trig = int(min(W * r, W - O - B)) if W else 0
        print("%-22s %-30s %10d %10d %10d" % (key[0], key[1], W, O, trig))
        if W and O >= W:
            problems.append("%s/%s: 输出上限(%d) >= 上下文窗口(%d) → 触发点会算成负数，压缩会一直触发" % (key[0], key[1], O, W))
        elif trig <= 0:
            problems.append("%s/%s: 压缩触发点 <= 0" % key)
        # 触发点被输出上限拖低：只有"本可以避免"时才算问题（小窗口下 B 占比大，属平台固有）
        if W and O and trig < W * r * 0.95 and (O + B) < W * (1 - r):
            problems.append("%s/%s: 输出上限(%d)把触发点从 %.0f%% 拖到 %.0f%%，可调低 maxTokens 修正" % (
                key[0], key[1], O, r * 100, trig / W * 100))
        elif W and O and trig < W * r * 0.95:
            print("    提示：%s/%s 触发点 %.0f%% < 目标 %.0f%%（窗口小，平台余量 %d 占比高，不可再优化）" % (
                key[0], key[1], trig / W * 100, r * 100, B))
    # 没有策略的模型
    covered = set((p.get("provider"), p.get("model")) for p in policies)
    for key in idx:
        if key not in covered:
            problems.append("%s/%s: 没有压缩策略（走默认 0.8，等于不压）" % key)

    print("")
    if problems:
        print("发现 %d 个问题：" % len(problems))
        for p in problems:
            print("  - " + p)
        return 1
    print("配置体检通过：所有模型都有策略，触发点均为正且未被输出上限拖低")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
