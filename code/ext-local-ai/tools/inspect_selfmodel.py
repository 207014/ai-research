# -*- coding: utf-8 -*-
"""只读检查自研 checkpoint 的结构（mmap，不把权重读进内存）"""
import sys
try:
    import torch
except Exception as e:
    print("torch 未安装:", e); sys.exit(0)
print("torch", torch.__version__)

def inspect(path, label):
    print("=" * 64)
    print(label)
    print(path)
    try:
        sd = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception as e:
        print("  载入失败:", repr(e)[:200]); return
    if not hasattr(sd, "items"):
        print("  顶层类型:", type(sd)); return
    shapes = {}
    for k, v in sd.items():
        if hasattr(v, "numel"):
            shapes[k] = tuple(v.shape)
    tot = sum(1 for _ in [0])
    total = 0
    for k, v in sd.items():
        if hasattr(v, "numel"):
            total += v.numel()
    print("  非模型张量键:", [k for k in sd.keys() if k not in shapes][:8])
    print("  张量数: %d | 总元素: %s (%.1f M)" % (len(shapes), format(total, ","), total/1e6))
    tops = sorted({k.split('.')[0] for k in shapes})
    print("  顶层模块:", tops[:20])
    for k in list(shapes)[:16]:
        print("     %-42s %s" % (k, shapes[k]))
    # 层数推断
    import re
    idx = set()
    for k in shapes:
        m = re.match(r'^(?:layers|blocks|h|encoder\.layers|decoder\.layers)\.(\d+)\.', k)
        if m: idx.add(int(m.group(1)))
    if idx:
        print("  层索引: %d - %d，共 %d 层" % (min(idx), max(idx), len(idx)))

inspect(r"C:\AI\通用智能\models\lang_model\lm_ckpt_best.pt", "[小模型 MiniLM]")
