# -*- coding: utf-8 -*-
"""逐层线性探针：27B 的哪一层能线性读出"乘积"？"""
import json
from pathlib import Path
import numpy as np

Z = np.load(r"C:\本地AI\_diag\hidden27b_arith.npz")
feats = Z["feats"]; pairs = Z["pairs"]; tr_mask = Z["train_mask"]
n, layers, hidden = feats.shape
print("特征 %s | 层数 %d | 隐藏维 %d" % (feats.shape, layers, hidden))
y = np.array([float(a*b) for a, b in pairs])
prod_vals = sorted(set(int(v) for v in y[~tr_mask]))
it, ih = np.where(tr_mask)[0], np.where(~tr_mask)[0]
print("训练 %d / 留出 %d | 留出乘积值 %s" % (len(it), len(ih), prod_vals))

def macro(pred_int, yy):
    return 100.0 * float(np.mean([
        np.mean([pred_int[i] == v for i in range(len(yy)) if int(yy[i]) == v]) for v in prod_vals]))

def probe(X):
    Xtr, Xte = X[it], X[ih]
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Ztr = np.hstack([np.ones((len(it),1)), (Xtr-mu)/sd])
    Zte = np.hstack([np.ones((len(ih),1)), (Xte-mu)/sd])
    w, *_ = np.linalg.lstsq(Ztr, y[it], rcond=None)
    pred = Zte @ w
    return macro(np.rint(pred).astype(int), y[ih]), float(np.mean(np.abs(pred - y[ih])))

rows = []
for lid in range(layers):
    m, mae = probe(feats[:, lid, :].astype(np.float64))
    rows.append((lid, m, mae))
best = max(rows, key=lambda r: r[1])
print()
print("=== 逐层结果（宏平均，随机=20.0%）===")
for lid, m, mae in rows:
    bar = "#" * int(max(0, m) / 2)
    if lid % 4 == 0 or m > 30 or lid == best[0]:
        print("  L%-3d %6.1f%%  MAE %6.2f  %s" % (lid, m, mae, bar))
print()
print("★ 最好的一层: L%d 宏平均 %.1f%% (MAE %.2f)" % best)
# 阳性对照
Xpos = np.array([[1.0, a, b, float(a*b)] for a, b in pairs])
mp_, _ = probe(Xpos)
print("阳性对照 [1,a,b,a*b]: %.1f%%" % mp_)
out = {"layers": [{"layer": int(l), "macro_pct": float(m), "mae": float(ma)} for l, m, ma in rows],
       "best_layer": int(best[0]), "best_macro_pct": float(best[1]),
       "positive_control_pct": float(mp_), "random_pct": 20.0}
Path(r"C:\本地AI\_diag\probe27b_layers.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("已写 C:/本地AI/_diag/probe27b_layers.json")
