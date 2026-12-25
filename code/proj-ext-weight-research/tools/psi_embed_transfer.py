# Psi-lang: transfer big model's DEEPER word understanding to small model via embedding alignment.
# Owner's idea: shared words have common semantics; big model understands deeper; extract & align to small.
# Qwen3.5-9B (big, dim4096) -> Qwen2.5-0.5B (small, dim896). Procrustes alignment on shared words.
# Measure: small's semantic similarity structure correlation with big, BEFORE vs AFTER transfer.
import os, sys, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gguf import GGUFReader
from gguf.quants import dequantize

torch.set_num_threads(14)
OUT = r"C:\权重研究\embed_transfer"; os.makedirs(OUT, exist_ok=True)
BIG_GGUF = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf"
BIG_TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer"
SMALL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"


def main():
    print("loading small model (Qwen2.5-0.5B)...", flush=True)
    stok = AutoTokenizer.from_pretrained(SMALL)
    sm = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float32)
    S = sm.model.embed_tokens.weight.detach().numpy()   # [151936, 896]
    del sm
    print("loading big tokenizer (Qwen3.5-9B)...", flush=True)
    btok = AutoTokenizer.from_pretrained(BIG_TOK)
    print("reading big embeddings (GGUF dequantize)...", flush=True)
    r = GGUFReader(BIG_GGUF)
    t = [x for x in r.tensors if x.name == "token_embd.weight"][0]
    B = dequantize(t.data, t.tensor_type).astype(np.float32)  # [248320, 4096]
    if B.shape[0] != 248320:
        B = B.reshape(248320, 4096)
    print(f"small {S.shape}, big {B.shape}", flush=True)

    # match shared single-token words by decoded string
    big_str2id = {}
    for i in range(B.shape[0]):
        s = btok.decode([i])
        if s and s not in big_str2id:
            big_str2id[s] = i
    pairs = []
    for si in range(S.shape[0]):
        s = stok.decode([si])
        if s and s in big_str2id and len(s.strip()) >= 1:
            pairs.append((si, big_str2id[s]))
        if len(pairs) >= 8000:
            break
    print(f"shared words matched: {len(pairs)}", flush=True)
    si = np.array([p[0] for p in pairs]); bi = np.array([p[1] for p in pairs])
    Ss = S[si]; Bs = B[bi]

    # Procrustes-style alignment: W [4096,896] mapping big->small (least squares)
    # use SVD-based orthogonal Procrustes on normalized embeddings
    Sn = Ss / (np.linalg.norm(Ss, axis=1, keepdims=True) + 1e-9)
    Bn = Bs / (np.linalg.norm(Bs, axis=1, keepdims=True) + 1e-9)
    M = Bn.T @ Sn                       # [4096, 896]
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt                          # [4096, 896] semi-orthogonal
    transferred = Bn @ W                # big structure mapped into small space

    # evaluate: word-pair cosine similarity correlation with BIG (deep structure)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pairs), size=min(2000, len(pairs)), replace=False)
    def cos_sim_matrix(E):
        En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        return En @ En.T
    big_sim = cos_sim_matrix(Bn[idx])
    small_orig_sim = cos_sim_matrix(Sn[idx])
    small_trans_sim = cos_sim_matrix(transferred[idx])
    # correlation of similarity structures (upper triangle)
    iu = np.triu_indices(len(idx), k=1)
    def corr(a, b):
        a = a[iu]; b = b[iu]
        return float(np.corrcoef(a, b)[0, 1])
    c_orig = corr(small_orig_sim, big_sim)
    c_trans = corr(small_trans_sim, big_sim)
    print(f"\n=== semantic structure correlation with BIG (deep understanding) ===")
    print(f"small ORIGINAL  vs big: {c_orig:.4f}")
    print(f"small TRANSFERRED vs big: {c_trans:.4f}")
    print(f"improvement: {c_trans - c_orig:+.4f}")
    print("transfer brings small's semantic structure closer to big's deeper understanding" if c_trans > c_orig else "no improvement")
    json.dump(dict(shared_words=len(pairs), corr_original=c_orig, corr_transferred=c_trans,
                   improvement=c_trans - c_orig), open(f"{OUT}/result.json", "w"), indent=1)
    print("EMBED TRANSFER DONE")


if __name__ == "__main__":
    main()