# Audit-only recomputation of preference_shift_dimensionality.json claims.
# Reads existing dumps; no model runs, no writes to project data.
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\权重研究\reverse_35b")
BASE = ROOT / "preference_probe"
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
STREAMS, WIDTH = 4, 2048

tok = json.loads(Path(r"C:\权重研究\tmp_psi\audit_pref_tokens.json").read_text(encoding="utf-8"))
mapping = [tuple(m) for m in tok["map_line_rep"]]
OFF = tok["identity_offset"]
assert OFF == 17


def load(name):
    d = BASE / name
    rows = [json.loads(l) for l in (d / "manifest.jsonl").open(encoding="utf-8")]
    parts = []
    for row in rows:
        p = d / row["file"]
        raw_bytes = p.read_bytes()
        expect = 4 * int(np.prod(row["ne"]))
        assert len(raw_bytes) == expect, (p, len(raw_bytes), expect)
        data = np.frombuffer(raw_bytes, dtype=np.float32).astype(np.float64)
        arr = data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS, WIDTH)
        h = hashlib.sha256(raw_bytes).hexdigest()[:16]
        print(f"{name}: ne={row['ne']} bytes={len(raw_bytes)} sha256[:16]={h} "
              f"nan={np.isnan(arr).sum()} inf={np.isinf(arr).sum()} "
              f"absmax={np.abs(arr).max():.3f} rms={np.sqrt((arr**2).mean()):.3f}", flush=True)
        parts.append(arr)
    return np.concatenate(parts, axis=0)


raw = load("raw")
ins = load("instructed")
assert len(raw) == 470 and len(ins) == 487

# 1) offset search replication (script line 101-105)
scores = {}
for o in range(0, min(400, len(ins) - len(raw)) + 1):
    w = ins[o:o + len(raw)]
    scores[o] = float(np.linalg.norm(w - raw) / np.linalg.norm(raw))
order = sorted(scores, key=scores.get)
print("offset scores:", {o: round(scores[o], 6) for o in order}, flush=True)

shift = ins[OFF:OFF + len(raw)] - raw
flat = shift.reshape(len(shift), -1)
rawflat = raw.reshape(len(raw), -1)
constant = flat.mean(0, keepdims=True)
const_share = float((constant ** 2).sum() * len(flat) / (flat ** 2).sum())
rel = float(np.linalg.norm(flat) / np.linalg.norm(rawflat))
print(f"relative_l2={rel:.10f} constant_share={const_share:.10f}", flush=True)


def spectrum(m, label):
    s = np.linalg.svd(m, compute_uv=False)
    e = s ** 2
    tot = e.sum()
    cum = np.cumsum(e) / tot
    r = {lv: int(np.searchsorted(cum, lv) + 1) for lv in (0.99, 0.999, 0.9999)}
    shares = {k: float(e[:k].sum() / tot) for k in (1, 10, 50, 100)}
    print(label, "n=", m.shape[0], "rank:", r, "shares:", {k: round(v, 6) for k, v in shares.items()}, flush=True)
    return r, shares, e / tot


spectrum(flat, "residual_shift(all 470)")

# 2) repetition structure: per-line grouping
per = {}
for idx, (li, rep) in enumerate(mapping):
    per.setdefault((li, rep), []).append(idx)

# per-rep total shift energy
for rep in range(3):
    idx = [i for i, (li, r) in enumerate(mapping) if r == rep]
    e = (flat[idx] ** 2).sum()
    print(f"rep{rep}: positions={len(idx)} shift_energy={e:.4e} "
          f"share={e / (flat**2).sum():.4f}", flush=True)

# within-line repetition deviation: for each line use min token count across reps
tot_e = 0.0
within_e = 0.0
mean_rows = []
for li in range(22):
    lists = [per[(li, r)] for r in range(3)]
    n = min(len(x) for x in lists)
    stacks = np.stack([flat[x[:n]] for x in lists], axis=0)  # (3,n,8192)
    mean = stacks.mean(0)
    mean_rows.append(mean)
    tot_e += (stacks ** 2).sum()
    within_e += ((stacks - mean) ** 2).sum()
print(f"within-line repetition deviation energy share: {within_e / tot_e:.4f} "
      f"(line-consistent share {1 - within_e / tot_e:.4f})", flush=True)

mean_flat = np.concatenate(mean_rows, axis=0)  # 157 line-mean token shifts
spectrum(mean_flat, "line-mean shifts (157)")
rep0 = [i for i, (li, r) in enumerate(mapping) if r == 0]
spectrum(flat[rep0], "rep0 only (157)")

# cross-rep cosine of per-line mean shift patterns
m0 = np.concatenate([flat[per[(li, 0)][:min(len(per[(li, r)]) for r in range(3))]] for li in range(22)])
m1 = np.concatenate([flat[per[(li, 1)][:min(len(per[(li, r)]) for r in range(3))]] for li in range(22)])
m2 = np.concatenate([flat[per[(li, 2)][:min(len(per[(li, r)]) for r in range(3))]] for li in range(22)])
def cos(a, b):
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
print(f"global shift cos rep0-rep1={cos(m0, m1):.4f} rep0-rep2={cos(m0, m2):.4f} rep1-rep2={cos(m1, m2):.4f}", flush=True)

# 3) norm vs direction decomposition (per stream)
rn = np.sqrt((raw ** 2).mean(-1))          # (470,4)
sn = np.sqrt((ins[OFF:OFF + len(raw)] ** 2).mean(-1))
ratio = sn / rn
cosine = (raw * ins[OFF:OFF + len(raw)]).sum(-1) / (
    np.sqrt((raw ** 2).sum(-1)) * np.sqrt((ins[OFF:OFF + len(raw)] ** 2).sum(-1)))
print(f"per-stream norm ratio instructed/raw: mean={ratio.mean():.4f} p5={np.percentile(ratio,5):.4f} p95={np.percentile(ratio,95):.4f}", flush=True)
print(f"per-stream cosine instructed vs raw: mean={cosine.mean():.4f} min={cosine.min():.4f}", flush=True)
# energy of shift after removing pure per-stream scaling component
scale_proj = ((shift * raw).sum(-1, keepdims=True) / (raw ** 2).sum(-1, keepdims=True)) * raw
orth = shift - scale_proj
print(f"shift energy that is pure per-stream scaling: {1 - (orth**2).sum() / (shift**2).sum():.4f}", flush=True)

# 4) logit shift replication (256 linspace samples), same math as script
def weight(name):
    return np.load(WT / f"{name}.npy").astype(np.float64)

gamma = weight("output_hc_norm_weight").reshape(STREAMS, WIDTH)
w_down = weight("output_hc_down_weight")
w_up = weight("output_hc_up_weight")
out = weight("output_weight")

def logits(residual):
    normed = residual / np.sqrt((residual ** 2).mean(-1, keepdims=True) + 1e-6)
    xn = normed * gamma
    lo = (xn.reshape(len(residual), -1) @ w_down.T) / STREAMS
    lo = lo / (1.0 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(len(residual), STREAMS, WIDTH)
    return (xn / (1.0 + np.exp(-gate))).mean(1) @ out.T

sample = np.linspace(0, len(flat) - 1, 256).astype(int)
li_shift = logits(ins[OFF:OFF + len(raw)][sample]) - logits(raw[sample])
spectrum(li_shift, "logit_shift(256, L38 lens)")
rep_counts = [int(sum(1 for i in sample if mapping[i][1] == r)) for r in range(3)]
print("logit sample rep composition:", rep_counts, flush=True)
print("done", flush=True)