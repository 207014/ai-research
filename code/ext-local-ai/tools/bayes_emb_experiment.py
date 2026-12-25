# -*- coding: utf-8 -*-
"""外部验证：LLM 嵌入能否让小梦2 的乘法变成"可表示"的？
对照组：手工坐标 [1,a,b]（复刻他们的做法，预期 ~随机）
实验组：797M 的隐藏嵌入
阳性对照：[1,a,b,a*b]（验证管线本身有效）
全部同一套留出切分：训练乘积 {1,2,3,6,9} / 留出乘积 {0,4,5,7,8}
"""
import sys, json, math, itertools
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, r"C:\AI\xiaomeng成品\实现")
import lm_model

CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
TRAIN_P = {1, 2, 3, 6, 9}
HOLD_P  = {0, 4, 5, 7, 8}

pairs_train = [(a, b) for a in range(10) for b in range(10) if a * b in TRAIN_P]
pairs_hold  = [(a, b) for a in range(10) for b in range(10) if a * b in HOLD_P]
print("训练题 %d 道 | 留出题 %d 道" % (len(pairs_train), len(pairs_hold)))
print("  训练:", " ".join("%d*%d=%d" % (a, b, a*b) for a, b in pairs_train))
print("  留出乘积:", sorted({a*b for a, b in pairs_hold}))

# ---------- 载入模型 ----------
ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg, vocab, state = ck["cfg"], ck["vocab"], ck["state"]
tok = lm_model.CharTokenizer.from_dict(vocab, vocab_size=vocab.get("vocab_size", 24000))
# 选一个在词表里的乘号
for sym in ("*", "×", "x", "X", "·"):
    if sym in tok._stoi:
        MUL = sym; break
else:
    MUL = "*"
print("乘号用:", repr(MUL), "| 在词表内:", MUL in tok._stoi)
model = lm_model.B0LM(tok, cfg, device="cpu")
inc = model.load_state_dict(state, strict=False)
assert not [k for k in inc.missing_keys if "mtp" not in k.lower()]
model.eval()
print("模型就绪 %.1fM" % (sum(p.numel() for p in model.parameters())/1e6), flush=True)

@torch.no_grad()
def emb(prompt):
    ids = tok.encode(prompt)[-512:]
    o = model(torch.tensor([ids], dtype=torch.long), return_hidden=True)
    hid = o[1] if isinstance(o, tuple) and len(o) > 1 else None
    if hid is None:
        raise RuntimeError("return_hidden 未生效")
    return hid[0, -1].float().numpy()

def feats(pairs, kind):
    X = []
    for a, b in pairs:
        if kind == "hand":
            X.append([1.0, a, b])
        elif kind == "pos":
            X.append([1.0, a, b, float(a*b)])
        elif kind == "emb":
            X.append(emb("%d%s%d=" % (a, MUL, b)))
    return np.array(X, dtype=np.float64)

def ridge_fit_predict(Xtr, ytr, Xte, alphas=(0.01,0.1,1,10,100,1000)):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Ztr = (Xtr - mu) / sd; Zte = (Xte - mu) / sd
    best, besterr = None, 1e18
    n = len(ytr)
    for al in alphas:                                  # LOO 选 alpha
        A = Ztr.T @ Ztr + al * np.eye(Ztr.shape[1])
        w = np.linalg.solve(A, Ztr.T @ ytr)
        resid = ytr - Ztr @ w
        h = np.einsum("ij,jk,ik->i", Ztr, np.linalg.inv(A), Ztr)
        loo = np.mean((resid / (1 - h)) ** 2)          # LOO 误差
        if loo < besterr: besterr, best = loo, w
    return Zte @ best, best

y = np.array([float(a*b) for a, b in pairs_train])
yh = np.array([float(a*b) for a, b in pairs_hold])

res = {}
for kind, name in (("hand", "手工坐标[1,a,b]（他们的做法）"), ("pos", "阳性对照[1,a,b,a*b]"), ("emb", "797M 隐藏嵌入")):
    Xtr = feats(pairs_train, kind); Xte = feats(pairs_hold, kind)
    pred, w = ridge_fit_predict(Xtr, y, Xte)
    pr = np.rint(pred)
    exact = float(np.mean(pr == yh)) * 100
    mae = float(np.mean(np.abs(pred - yh)))
    res[kind] = {"name": name, "dim": int(Xtr.shape[1]), "exact_match_pct": exact, "mae": mae}
    print("%-28s dim=%4d  留出精确命中 %5.1f%%  MAE %6.2f" % (name, Xtr.shape[1], exact, mae), flush=True)
    if kind == "hand":
        print("     手工坐标预测:", " ".join("%d" % v for v in pr[:14]))
        print("     正确答案    :", " ".join("%d" % v for v in yh[:14]))
    if kind == "emb":
        best_lin = float(np.mean(np.rint(pred) == yh) * 100)
        print("     嵌入预测前14:", " ".join("%d" % v for v in pr[:14]))

print()
rand = 100.0 / len(sorted({a*b for a, b in pairs_hold}))
print("随机基线（按留出乘积值均匀猜）: %.2f%%" % rand)
Path(r"C:\本地AI\_diag\bayes_emb_experiment.json").write_text(
    json.dumps({"train_n": len(pairs_train), "holdout_n": len(pairs_hold),
                "mul_symbol": MUL, "random_baseline_pct": rand, "results": res},
               ensure_ascii=False, indent=2), encoding="utf-8")
print("已写 C:/本地AI/_diag/bayes_emb_experiment.json")
