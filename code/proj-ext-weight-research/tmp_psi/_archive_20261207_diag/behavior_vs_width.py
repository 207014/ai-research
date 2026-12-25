"""扩维的行为级验收：512 / 1024 / 1536 三档，看词表 top1 命中是否随宽度上升。

判据（负责人定案）：不看残差 cos，看**是否答对原版真词**。
量具：已验证输出头（reconstruct_output_head.py，rel L2 5.8e-8/1.08e-7、top5 一致）。
数据：7 份含四流 l_last-39 + 真值 result_output 的 dump，留一 dump 交叉。
样本边界：每 dump 只落末位真值 ⇒ 仅 7 个位置；拟合位置数远小于基维数 ⇒ 基秩受样本封顶。
        故本测是**方向性对比**（宽度↑命中是否↑），不是精确能力估计。
"""
import sys, json, re
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究")
WT = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
OUT = ROOT / "reverse_35b" / "behavior_vs_width.json"

gamma = np.load(WT / "output_hc_norm_weight.npy").astype(np.float64).reshape(4, 2048)
w_down = np.load(WT / "output_hc_down_weight.npy").astype(np.float64)
w_up = np.load(WT / "output_hc_up_weight.npy").astype(np.float64)
out = np.load(WT / "output_weight.npy").astype(np.float64)


def head_logits(R):
    xn = R / np.sqrt((R ** 2).mean(-1, keepdims=True) + 1e-6) * gamma
    lo = (xn.reshape(1, -1) @ w_down.T) / 4.0
    lo = lo / (1 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(4, 2048)
    return (xn / (1 + np.exp(-gate))).mean(0) @ out.T


def load_dump(d):
    rows = [json.loads(l) for l in (Path(d) / "manifest.jsonl").open(encoding="utf-8")]
    def get(name):
        m = [r for r in rows if r["name"] == name]
        if not m:
            return None
        r = m[0]
        return np.fromfile(Path(d) / r["file"], dtype=np.float32).astype(np.float64).reshape(tuple(reversed(r["ne"])))
    return get


DUMPS = [ROOT / "reverse_35b" / "activations"] + [
    d for d in sorted((ROOT / "reverse_35b" / "multitask").glob("*")) if (d / "manifest.jsonl").exists()]

# 另外用大样本求基（long3 全40层，4440 样本），避免 7 位置样本封顶
def load_hm(d):
    rows = [json.loads(l) for l in (ROOT / "reverse_35b" / d / "manifest.jsonl").open(encoding="utf-8")]
    o = {}
    for r in rows:
        m = re.fullmatch(r"hc_mixed-(\d+)", r["name"])
        if m and int(m.group(1)) not in o:
            o[int(m.group(1))] = np.fromfile(ROOT / "reverse_35b" / d / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
    return o


A = load_hm("activations_long3")
Xbig = np.vstack([A[l] for l in sorted(A)])
U, s, Vt = np.linalg.svd(Xbig, full_matrices=False)
print("求基样本", len(Xbig), flush=True)

res = {"design": "扩维行为验收：512/1024/1536 三档 top1/top5 命中",
       "basis_samples": len(Xbig), "n_positions": 0,
       "note": "基由 long3 全40层 4440 样本求得（远超维数，无封顶）；验收位置仅7个（每dump末位真值）"}

for k in (512, 1024, 1536):
    P = Vt[:k]
    hit1 = hit5 = hitO = n = 0
    detail = []
    for d in DUMPS:
        get = load_dump(d)
        R = get("l_last-39")
        truth = get("result_output")
        if R is None or truth is None:
            continue
        R = R.reshape(-1, 4, 2048)
        tw = int(np.argmax(truth.reshape(-1)))
        for t in range(len(R)):
            Rt = R[t]
            a1 = int(np.argmax(head_logits(Rt)))
            Rb = (Rt @ P.T) @ P
            lb = head_logits(Rb)
            b1 = int(np.argmax(lb))
            b5 = set(np.argsort(-lb)[:5].tolist())
            hitO += (a1 == tw); hit1 += (b1 == tw); hit5 += (tw in b5); n += 1
            detail.append(dict(dump=d.name, pos=t, truth=tw, proj_top1=b1,
                               ok=b1 == tw, top5_ok=tw in b5))
    res[f"d{k}_top1"] = f"{hit1}/{n}"
    res[f"d{k}_top5"] = f"{hit5}/{n}"
    res[f"d{k}_orig_top1"] = f"{hitO}/{n}"
    res[f"d{k}_detail"] = detail
    res["n_positions"] = n
    print(f"d={k}: 原版top1 {hitO}/{n}  投影top1 {hit1}/{n}  投影top5 {hit5}/{n}", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)