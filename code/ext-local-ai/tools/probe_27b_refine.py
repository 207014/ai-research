# -*- coding: utf-8 -*-
"""精修：53% 是"线性不可分"还是"样本太少撑不起 5120 维"？
对最好层 L11 与中层 L45：比较 最小范数 / PCA-k / 岭回归 三种读数器
"""
import json
import numpy as np
Z = np.load(r"C:\本地AI\_diag\hidden27b_arith.npz")
feats, pairs, tr = Z["feats"], Z["pairs"], Z["train_mask"]
y = np.array([float(a*b) for a, b in pairs])
pv = sorted(set(int(v) for v in y[~tr]))
it, ih = np.where(tr)[0], np.where(~tr)[0]

def macro(pr, yy):
    return 100.0*float(np.mean([np.mean([pr[i]==v for i in range(len(yy)) if int(yy[i])==v]) for v in pv]))

def ev(X):
    Xtr, Xte = X[it], X[ih]
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd==0]=1
    A = np.hstack([np.ones((len(it),1)), (Xtr-mu)/sd]); B = np.hstack([np.ones((len(ih),1)), (Xte-mu)/sd])
    out = {}
    w,*_ = np.linalg.lstsq(A, y[it], rcond=None)
    out["minnorm"] = macro(np.rint(B@w).astype(int), y[ih])
    for al in (1e-2,1e-1,1,10,100,1e3,1e4):
        w = np.linalg.solve(A.T@A + al*np.eye(A.shape[1]), A.T@y[it])
        out["ridge_%g"%al] = macro(np.rint(B@w).astype(int), y[ih])
    for k in (4,8,16,32,64,128):
        U,S,Vt = np.linalg.svd(A, full_matrices=False)
        P = Vt[:min(k,len(S))].T
        w,*_ = np.linalg.lstsq(A@P, y[it], rcond=None)
        out["pca%d"%k] = macro(np.rint(B@P@w).astype(int), y[ih])
    return out

res = {}
for lid in (11, 45, 37):
    res["L%d"%lid] = ev(feats[:, lid, :].astype(np.float64))
    r = res["L%d"%lid]
    print("=== L%d ===" % lid)
    print("  最小范数      %5.1f%%" % r["minnorm"])
    for k in ("ridge_0.01","ridge_1","ridge_100","ridge_10000"):
        if k in r: print("  %-13s %5.1f%%" % (k, r[k]))
    for k in ("pca4","pca8","pca16","pca32","pca64","pca128"):
        if k in r: print("  %-13s %5.1f%%" % (k, r[k]))
    print("  最好          %5.1f%% (%s)" % (max(r.values()), max(r, key=r.get)))
    print()
# 对照：手工坐标与阳性
Xh = np.array([[1.0,a,b] for a,b in pairs]); Xp = np.array([[1.0,a,b,float(a*b)] for a,b in pairs])
print("手工坐标:", {k: round(v,1) for k,v in ev(Xh).items() if k in ("minnorm","ridge_1")})
print("阳性对照:", {k: round(v,1) for k,v in ev(Xp).items() if k in ("minnorm","ridge_1")})
print("随机基线: 20.0%")
json.dump(res, open(r"C:\本地AI\_diag\probe27b_refine.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("已写 C:/本地AI/_diag/probe27b_refine.json")
