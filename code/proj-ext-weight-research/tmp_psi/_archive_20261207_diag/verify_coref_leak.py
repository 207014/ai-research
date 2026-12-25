# 只读核算：指代律 rank-1 无门槛投影的泄漏（验证 intelligence_skeleton.py:263-265  docstring 数字）
# 不跑模型前向，只用现成 emb + vocab 复算 pinv 方向在全体词上的投影分布。
import sys, json
import numpy as np

sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb35 = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E_A = emb35[:, :128]  # 骨架 A 区 = emb35 前 128 维（intelligence_skeleton.py:59）

subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
sw = [lv.encode(s)[0] for s in subjects if lv.encode(s) and len(lv.encode(s)) == 1]
pw = [lv.encode(p)[0] for p in pronouns if lv.encode(p) and len(lv.encode(p)) == 1]
sE = np.stack([E_A[i] for i in sw])
pE = np.stack([E_A[i] for i in pw])
# 与 install_coreference 完全一致（intelligence_skeleton.py:282-283）
k_dir = (np.linalg.pinv(sE) @ np.ones((len(sw), 1)))[:, 0]
q_dir = (np.linalg.pinv(pE) @ np.ones((len(pw), 1)))[:, 0]

n = lv.size
En = E_A[:n] / (np.linalg.norm(E_A[:n], axis=1, keepdims=True) + 1e-9)
kn = k_dir / (np.linalg.norm(k_dir) + 1e-9)
qn = q_dir / (np.linalg.norm(q_dir) + 1e-9)

raw_k = E_A[:n] @ k_dir
raw_q = E_A[:n] @ q_dir
cos_k = En @ kn
cos_q = En @ qn

out = {
    "n_vocab": n, "n_subjects": len(sw), "n_pronouns": len(pw),
    "subject_signal_raw": [round(float(E_A[i] @ k_dir), 4) for i in sw],
    "pronoun_signal_raw": [round(float(E_A[i] @ q_dir), 4) for i in pw],
    "k_nonzero_frac": float((np.abs(raw_k) > 1e-12).mean()),
    "q_nonzero_frac": float((np.abs(raw_q) > 1e-12).mean()),
    "k_abs_median_raw": float(np.median(np.abs(raw_k))),
    "q_abs_median_raw": float(np.median(np.abs(raw_q))),
    "k_median_signed_raw": float(np.median(raw_k)),
    "q_median_signed_raw": float(np.median(raw_q)),
    "k_abs_median_cos": float(np.median(np.abs(cos_k))),
    "q_abs_median_cos": float(np.median(np.abs(cos_q))),
    "k_median_signed_cos": float(np.median(cos_k)),
    "q_median_signed_cos": float(np.median(cos_q)),
}
print(json.dumps(out, ensure_ascii=False, indent=1))
with open(r"C:\权重研究\tmp_psi\verify_coref_leak.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)