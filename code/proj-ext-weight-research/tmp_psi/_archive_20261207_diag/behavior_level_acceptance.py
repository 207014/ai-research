"""行为级验收：残差 cos ~0.8 到底能不能答对词。

判据（负责人定案改行为级）：不看残差 cos，看**词表 top1/top5 是否命中原版真词**。
理由：残差保真 0.8 不代表答错词——logits 排序可能仍对。

数据：7 份有四流残差(l_last) + 真值输出(result_output) 的 dump，6 类任务共 39 个位置。
输出头：复用 tmp_psi/reconstruct_output_head.py 的已验证路径（rel L2 5.8e-8/1.08e-7）。

对照三档：
  A 原版四流残差 → 输出头 → top1（应等于真值，验证量具）
  B 一套512基投影重建后的残差 → 输出头 → top1（这就是 ~0.8 保真的行为后果）
  C 逐层换基（前一条已证末层 0.09）→ 输出头 → top1（对照，看行为是否也崩）
"""
import sys, json, re, glob
from pathlib import Path
import numpy as np
import torch
import torch_directml

ROOT = Path(r"C:\权重研究")
WT = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
OUT = ROOT / "reverse_35b" / "behavior_level_acceptance.json"
DEV = torch_directml.device()
sys.path.insert(0, str(ROOT / "tools"))
from psi_lang_program import PsiProgram

gamma = np.load(WT / "output_hc_norm_weight.npy").astype(np.float64).reshape(4, 2048)
w_down = np.load(WT / "output_hc_down_weight.npy").astype(np.float64)
w_up = np.load(WT / "output_hc_up_weight.npy").astype(np.float64)
out = np.load(WT / "output_weight.npy").astype(np.float64)     # [248320,2048]


def head_logits(R):
    """R [4,2048] 四流残差 → logits（已验证路径）。"""
    xn = R / np.sqrt((R ** 2).mean(-1, keepdims=True) + 1e-6) * gamma
    lo = (xn.reshape(1, -1) @ w_down.T) / 4.0
    lo = lo / (1 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(4, 2048)
    mixed = (xn / (1 + np.exp(-gate))).mean(0)
    return mixed @ out.T


def load_dump(d):
    rows = [json.loads(l) for l in (Path(d) / "manifest.jsonl").open(encoding="utf-8")]
    def get(name):
        m = [r for r in rows if r["name"] == name]
        if not m: return None
        r = m[0]
        a = np.fromfile(Path(d) / r["file"], dtype=np.float32).astype(np.float64)
        return a.reshape(tuple(reversed(r["ne"])))
    return get, rows


DUMPS = [ROOT / "reverse_35b" / "activations"] + [d for d in sorted((ROOT / "reverse_35b" / "multitask").glob("*")) if (d / "manifest.jsonl").exists()]

# 求一套 512 基：用各 dump 的 L39 四流均值（拟合），留出按 dump 划分
res = {"design": "行为级验收：残差→已验证输出头→词表top1/top5，对照原版真词"}

# 留一 dump 法：每次留一份出来，用其余求基，覆盖全部位置（样本小必须交叉）
def collect(ds):
    X = []
    for d in ds:
        get, _ = load_dump(d)
        R = get("l_last-39")
        if R is None:
            continue
        R = R.reshape(-1, 4, 2048)
        for t in range(len(R)):
            X.append(R[t].mean(0))
    return np.stack(X) if X else np.zeros((0, 2048))


rowsout = []
hitA = hitB = hit5 = n = 0
for hold in DUMPS:
    fits = [d for d in DUMPS if d != hold]
    Xf = collect(fits)
    if len(Xf) < 2:
        continue
    U, s, Vt = np.linalg.svd(Xf, full_matrices=False)
    k = min(512, len(Vt))
    P = Vt[:k]
    get, _ = load_dump(hold)
    R = get("l_last-39")
    truth = get("result_output")
    if R is None or truth is None:
        continue
    R = R.reshape(-1, 4, 2048)
    tw = int(np.argmax(truth.reshape(-1)))
    for t in range(len(R)):
        Rt = R[t]
        la = head_logits(Rt)
        a1 = int(np.argmax(la))
        Rb = (Rt @ P.T) @ P
        lb = head_logits(Rb)
        b1 = int(np.argmax(lb))
        b5 = set(np.argsort(-lb)[:5].tolist())
        hitA += (a1 == tw)
        hitB += (b1 == tw)
        hit5 += (tw in b5)
        n += 1
        rowsout.append(dict(dump=hold.name, pos=t, truth=tw, orig_top1=a1, proj_top1=b1,
                            orig_ok=a1 == tw, proj_ok=b1 == tw, proj_top5_ok=tw in b5,
                            basis_rank=k, n_fit=len(Xf)))
res["design"] += "；留一dump交叉，覆盖全部位置"
res["n_total"] = n
res["orig_top1"] = f"{hitA}/{n}"
res["proj_top1"] = f"{hitB}/{n}"
res["proj_top5"] = f"{hit5}/{n}"
res["note"] = "拟合位置数远小于512，基秩受样本封顶(basis_rank)，结论须按此限定"
print(f"留一交叉 总位置{n}: 原版top1 {hitA}/{n}  投影top1 {hitB}/{n}  投影top5 {hit5}/{n}", flush=True)

res["rows"] = rowsout
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)