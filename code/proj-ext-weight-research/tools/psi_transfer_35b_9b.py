# Psi-lang: REAL 35B->9B additive semantic transfer (owner: keep original + add big understanding).
# Extract Qwen4-35B (dim2048) + Qwen3.5-9B (dim4096) embeddings, align, additive alpha=0.1.
# Save modified 9B embeddings for GGUF rewrite. Same vocab 248320 (match by ID).
import os, sys, json
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

OUT = r"C:\权重研究\transfer_35b_9b"; os.makedirs(OUT, exist_ok=True)
BIG = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SMALL = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf"
ALPHA = 0.1


def read_emb(path):
    r = GGUFReader(path)
    t = [x for x in r.tensors if x.name == "token_embd.weight"][0]
    E = dequantize(t.data, t.tensor_type).astype(np.float32)
    dim = t.shape[0]
    return E.reshape(t.shape[1], dim)   # [vocab, dim]


def main():
    print("reading 35B embeddings...", flush=True)
    B = read_emb(BIG)    # [248320, 2048]
    print("reading 9B embeddings...", flush=True)
    S = read_emb(SMALL)  # [248320, 4096]
    print(f"35B {B.shape}, 9B {S.shape}", flush=True)
    V = min(B.shape[0], S.shape[0])
    # use a subset of IDs for alignment (skip very high ids = special/byte)
    ids = np.arange(0, min(V, 150000))
    Bs = B[ids]; Ss = S[ids]
    Bn = Bs / (np.linalg.norm(Bs, axis=1, keepdims=True) + 1e-9)
    Sn = Ss / (np.linalg.norm(Ss, axis=1, keepdims=True) + 1e-9)
    # Procrustes align 35B(2048) -> 9B(4096)
    M = Bn.T @ Sn                      # [2048, 4096]
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt                         # [2048, 4096]
    big_aligned = Bn @ W               # [N, 4096] in 9B space
    big_aligned = big_aligned * (np.linalg.norm(Ss, axis=1, keepdims=True) + 1e-9)
    # additive: only on shared subset, rest keep original
    delta = np.zeros_like(S)
    delta[ids] = big_aligned - Ss
    S_new = S + ALPHA * delta
    # correlation check (semantic structure gain)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ids), size=1500, replace=False)
    def cosmat(E):
        En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9); return En @ En.T
    # reference: 35B structure mapped
    ref = cosmat(big_aligned[idx])
    iu = np.triu_indices(len(idx), k=1)
    c_orig = float(np.corrcoef(cosmat(S[ids][idx])[iu], ref[iu])[0, 1])
    c_new = float(np.corrcoef(cosmat(S_new[ids][idx])[iu], ref[iu])[0, 1])
    print(f"semantic corr with 35B: original={c_orig:.3f} transferred={c_new:.3f}", flush=True)
    np.save(os.path.join(OUT, "S_new.npy"), S_new)
    np.save(os.path.join(OUT, "S_orig.npy"), S)
    json.dump(dict(alpha=ALPHA, corr_orig=c_orig, corr_new=c_new, vocab=V),
              open(f"{OUT}/transfer.json", "w"), indent=1)
    print(f"saved modified 9B embeddings -> {OUT}/S_new.npy", flush=True)
    print("TRANSFER COMPUTED")


if __name__ == "__main__":
    main()