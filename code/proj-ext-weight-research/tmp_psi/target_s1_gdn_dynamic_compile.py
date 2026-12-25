import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.gdn import gdn_recurrent

DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
def _dd(name):  # 旧转储已移D(49号§5.3)
    d = ROOT / name
    return d if (d / "manifest.jsonl").exists() else Path(r"D:\权重研究_dump\old_activations_archive") / name
P = np.load(_dd("activations_long") / "P_weight_gdn.npy").astype(np.float64)


def load(directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / "manifest.jsonl").open(encoding="utf-8")]
    def get(name):
        row = next(row for row in rows if row["name"] == f"{name}-0")
        data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
        return data.reshape(tuple(reversed(row["ne"])))
    q = get("q_conv_predelta")[0]
    k = get("k_conv_predelta")[0]
    v = get("v_conv_predelta")[0]
    gate = get("gate")[0, 0]
    beta = get("beta_sigmoid")[0, :, :, 0]
    la = get("linear_attn_out")[0, 0]
    hc = get("hc_mixed")[0, 0]
    return {"x": hc @ P.T, "q": q, "k": k, "v": v, "gate": gate, "beta": beta, "la": la}

train = [load(_dd("activations_long3")), load(_dd("activations_long4"))]
hold = load(_dd("activations_long2"))
x_train = np.concatenate([row["x"] for row in train])


def pca_basis(rows):
    rows = np.concatenate(rows, axis=0)
    _, _, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[:64]


def fit(x, y):
    return y.T @ np.linalg.pinv(x.T)

q_bases, v_bases = [], []
Wq_parts, Wk_parts, Wv_parts = [], [], []
for target_head in range(8):
    source_head = 2 * target_head
    qk_basis = pca_basis([np.concatenate((row["q"][:, source_head], row["k"][:, source_head]), axis=0).reshape(-1, 128) for row in train])
    v_basis = pca_basis([row["v"][:, source_head] for row in train])
    q_bases.append(qk_basis)
    v_bases.append(v_basis)
    q_stack = np.concatenate([row["q"][:, source_head] @ qk_basis.T for row in train])
    k_stack = np.concatenate([row["k"][:, source_head] @ qk_basis.T for row in train])
    v_stack = np.concatenate([row["v"][:, source_head] @ v_basis.T for row in train])
    Wq_parts.append(fit(x_train, q_stack))
    Wk_parts.append(fit(x_train, k_stack))
    Wv_parts.append(fit(x_train, v_stack))
Wq = np.concatenate(Wq_parts, axis=0)
Wk = np.concatenate(Wk_parts, axis=0)
Wv = np.concatenate(Wv_parts, axis=0)

# The source uses 32 dynamic gates/betas; the target uses eight composite heads.
gate_target = np.concatenate([row["gate"].reshape(-1, 8, 4).mean(-1) for row in train])
beta_target = np.concatenate([row["beta"].reshape(-1, 8, 4).mean(-1) for row in train])
Wg = fit(x_train, gate_target)
Wb = fit(x_train, beta_target)


def project(row):
    q = np.stack([row["q"][:, 2 * h] @ q_bases[h].T for h in range(8)], axis=1)
    k = np.stack([row["k"][:, 2 * h] @ q_bases[h].T for h in range(8)], axis=1)
    v = np.stack([row["v"][:, 2 * h] @ v_bases[h].T for h in range(8)], axis=1)
    return q, k, v, row["gate"].reshape(-1, 8, 4).mean(-1), row["beta"].reshape(-1, 8, 4).mean(-1)


def predicted(row):
    return (row["x"] @ Wq.T).reshape(-1, 8, 64), (row["x"] @ Wk.T).reshape(-1, 8, 64), (row["x"] @ Wv.T).reshape(-1, 8, 64), row["x"] @ Wg.T, row["x"] @ Wb.T


def gpu(data):
    return torch.tensor(data, dtype=torch.float32, device=DEVICE)


def run(row, use_fit):
    q, k, v, gate, beta = predicted(row) if use_fit else project(row)
    t = len(q)
    qt = gpu(q.transpose(1, 0, 2)[None])
    kt = gpu(k.transpose(1, 0, 2)[None])
    vt = gpu(v.transpose(1, 0, 2)[None])
    gt = gpu(gate.T[None])
    bt = gpu(beta.T[None])
    state = torch.zeros(1, 8, 64, 64, dtype=torch.float32, device=DEVICE)
    out, _ = gdn_recurrent(qt, kt, vt, gt, bt, state)
    return out[0].transpose(0, 1).reshape(t, 512).cpu().numpy().astype(np.float64)

raw_train = run({"x": x_train, **{key: np.concatenate([row[key] for row in train]) for key in ("q", "k", "v", "gate", "beta")}}, True)
raw_hold = run(hold, True)
# The output read is compiled from the training trajectory, then held out.
source_la_train = np.concatenate([row["la"] for row in train])
out_read = fit(raw_train, source_la_train)
pred_hold = raw_hold @ out_read.T
# Oracle path uses the true projected source activations, so it needs its own read.
source_q, source_k, source_v, source_gate, source_beta = project(hold)
raw_oracle_train = run({"x": x_train, **{key: np.concatenate([row[key] for row in train]) for key in ("q", "k", "v", "gate", "beta")}}, False)
raw_oracle_hold = run(hold, False)
oracle_read = fit(raw_oracle_train, source_la_train)
pred_oracle = raw_oracle_hold @ oracle_read.T

def cosine(a, b):
    return float(np.mean(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))

q_fit, k_fit, v_fit, g_fit, b_fit = predicted(hold)
summary = {
    "device": str(DEVICE),
    "target": "life S1 GDN dynamic activation-matched compile, H=8 dk=dv=64",
    "train_tokens": int(len(x_train)),
    "heldout_tokens": int(len(hold["x"])),
    "q_cos": cosine(q_fit, source_q),
    "k_cos": cosine(k_fit, source_k),
    "v_cos": cosine(v_fit, source_v),
    "compiled_gdn_output_cos": cosine(pred_hold, hold["la"]),
    "oracle_compressed_gdn_output_cos": cosine(pred_oracle, hold["la"]),
    "note": "Dynamic activation trajectories from long3/long4 fit the target life state; output read is fit on train and held out on long2. This is a compressed source-space primitive test, not a life checkpoint or capability result.",
}
out = ROOT / "evidence_repair_20261206" / "target_s1_gdn_dynamic_compile_gpu.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
