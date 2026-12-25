# -*- coding: utf-8 -*-
"""外部验证 v2：修掉两个 bug
 ① 学习器改成最小范数最小二乘（lstsq），不再被 LOO 选 α 压平
 ② 指标改成【按留出乘积值等权的宏平均】，消除"总猜 0"的多数类红利
阳性对照必须接近 100%，否则管线不算跑通
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, r"C:\AI\xiaomeng成品\实现")
import lm_model

CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
TRAIN_P = {1, 2, 3, 6, 9}
HOLD_P  = {0, 4, 5, 7, 8}
pairs_train = [(a, b) for a in range(10) for b in range(10) if a*b in TRAIN_P]
pairs_hold  = [(a, b) for a in range(10) for b in range(10) if a*b in HOLD_P]

ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg, vocab, state = ck["cfg"], ck["vocab"], ck["state"]
tok = lm_model.CharTokenizer.from_dict(vocab, vocab_size=vocab.get("vocab_size", 24000))
model = lm_model.B0LM(tok, cfg, device="cpu")
inc = model.load_state_dict(state, strict=False)
assert not [k for k in inc.missing_keys if "mtp" not in k.lower()]
model.eval()
MUL = "*"
print("训练 %d 道 / 留出 %d 道（其中答案为 0 的有 %d 道）" %
      (len(pairs_train), len(pairs_hold), sum(1 for a,b in pairs_hold if a*b==0)), flush=True)

@torch.no_grad()
def emb(prompt):
    ids = tok.encode(prompt)[-512:]
    o = model(torch.tensor([ids], dtype=torch.long), return_hidden=True)
    return o[1][0, -1].float().numpy()

def build(kind):
    X = []
    for a, b in pairs_train + pairs_hold:
        if kind == "hand": X.append([1.0, a, b])
        elif kind == "pos": X.append([1.0, a, b, float(a*b)])
        elif kind == "emb": X.append(emb("%d%s%d=" % (a, MUL, b)))
    X = np.array(X, dtype=np.float64)
    n = len(pairs_train)
    return X[:n], X[n:]

ytr = np.array([float(a*b) for a, b in pairs_train]); yho = np.array([float(a*b) for a, b in pairs_hold])
prod_vals = sorted(set(int(v) for v in yho))

def macro_acc(pred_int, y):
    accs = []
    for v in prod_vals:
        idx = [i for i, t in enumerate(y) if int(t) == v]
        if idx: accs.append(np.mean([pred_int[i] == v for i in idx]))
    return 100.0 * float(np.mean(accs)), 100.0 * float(np.mean(pred_int == y))

res = {}
for kind, name in (("hand","手工坐标 [1,a,b]（复刻他们）"), ("pos","阳性对照 [1,a,b,a*b]"), ("emb","797M 隐藏嵌入 1920 维")):
    Xtr, Xte = build(kind)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Ztr, Zte = (Xtr-mu)/sd, (Xte-mu)/sd
    Ztr = np.hstack([np.ones((len(Ztr),1)), Ztr]); Zte = np.hstack([np.ones((len(Zte),1)), Zte])
    w, *_ = np.linalg.lstsq(Ztr, ytr, rcond=None)        # 最小范数最小二乘
    pred = Zte @ w
    pr = np.rint(pred).astype(int)
    mac, ovr = macro_acc(pr, yho)
    res[kind] = {"name": name, "dim": int(Xtr.shape[1]), "macro_pct": mac, "overall_pct": ovr,
                 "mae": float(np.mean(np.abs(pred - yho)))}
    print("%-26s dim=%4d  宏平均 %5.1f%%  整体 %5.1f%%  MAE %6.2f" % (name, Xtr.shape[1], mac, ovr, res[kind]["mae"]), flush=True)
    if kind in ("hand","emb"):
        print("     预测:", " ".join("%2d" % v for v in pr))
        print("     真值:", " ".join("%2d" % v for v in yho.astype(int)))

# 基线
maj = np.zeros_like(yho, dtype=int)
print()
print("基线：永远猜0  宏平均 %.1f%%  整体 %.1f%%" % (macro_acc(maj, yho)[0], macro_acc(maj, yho)[1]))
print("基线：均匀随机 宏平均 %.1f%%" % (100.0/len(prod_vals)))
res["baseline_always0"] = {"macro_pct": macro_acc(maj, yho)[0], "overall_pct": macro_acc(maj, yho)[1]}
res["baseline_uniform"] = {"macro_pct": 100.0/len(prod_vals)}
Path(r"C:\本地AI\_diag\bayes_emb_experiment_v2.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("已写 C:/本地AI/_diag/bayes_emb_experiment_v2.json")
