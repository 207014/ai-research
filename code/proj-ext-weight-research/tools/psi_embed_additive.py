# Psi-lang: ADDITIVE embedding transfer (owner: keep original, add big model's extra understanding).
# E_new = E_orig + alpha*(E_big_aligned - E_orig). Residual = only the NEW understanding (dedup common).
# Actually load modified embeddings into the model, test CAPABILITY preservation + semantic gain vs alpha.
import os, sys, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from gguf import GGUFReader
from gguf.quants import dequantize

torch.set_num_threads(14)
OUT = r"C:\权重研究\embed_additive"; os.makedirs(OUT, exist_ok=True)
BIG_GGUF = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf"
BIG_TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer"
SMALL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
TEXT = "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。北京是中国的首都，上海是中国的经济中心。猫是一种哺乳动物，狗也是人类的好朋友。"


def main():
    stok = AutoTokenizer.from_pretrained(SMALL)
    sm = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float32)
    S_orig = sm.model.embed_tokens.weight.detach().numpy().copy()
    btok = AutoTokenizer.from_pretrained(BIG_TOK)
    r = GGUFReader(BIG_GGUF)
    t = [x for x in r.tensors if x.name == "token_embd.weight"][0]
    B = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(248320, 4096)
    # match shared words
    big_str2id = {}
    for i in range(B.shape[0]):
        s = btok.decode([i])
        if s and s not in big_str2id:
            big_str2id[s] = i
    pairs = []
    for si in range(S_orig.shape[0]):
        s = stok.decode([si])
        if s and s in big_str2id:
            pairs.append((si, big_str2id[s]))
        if len(pairs) >= 8000:
            break
    si = np.array([p[0] for p in pairs]); bi = np.array([p[1] for p in pairs])
    Ss = S_orig[si]; Bs = B[bi]
    Sn = Ss / (np.linalg.norm(Ss, axis=1, keepdims=True) + 1e-9)
    Bn = Bs / (np.linalg.norm(Bs, axis=1, keepdims=True) + 1e-9)
    M = Bn.T @ Sn
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt
    # aligned big embeddings in small space, scaled to small norm
    big_aligned = Bn @ W
    big_aligned = big_aligned * (np.linalg.norm(Ss, axis=1, keepdims=True) + 1e-9)
    # build full aligned-big array (only shared words; others keep original)
    delta_full = np.zeros_like(S_orig)
    delta_full[si] = big_aligned - Ss   # residual = new understanding only

    # capability test: perplexity on TEXT
    ids = stok(TEXT, return_tensors="pt").input_ids
    def perplexity():
        with torch.no_grad():
            out = sm(ids, labels=ids)
        return float(torch.exp(out.loss))
    # semantic correlation with big
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pairs), size=1500, replace=False)
    def cosmat(E):
        En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9); return En @ En.T
    big_sim = cosmat(Bn[idx]); iu = np.triu_indices(len(idx), k=1)
    def corr_with_big(E):
        sm_sim = cosmat(E[si][idx])
        return float(np.corrcoef(sm_sim[iu], big_sim[iu])[0, 1])

    print("=== ADDITIVE transfer: capability (perplexity, lower=better) + semantic gain ===")
    results = []
    base_ppl = perplexity()
    base_corr = corr_with_big(S_orig)
    print(f"alpha=0.0 (original): ppl={base_ppl:.2f} corr={base_corr:.3f}")
    results.append(dict(alpha=0.0, ppl=base_ppl, corr=base_corr))
    for alpha in [0.1, 0.2, 0.3, 0.5]:
        E_new = S_orig + alpha * delta_full
        sm.model.embed_tokens.weight.data.copy_(torch.from_numpy(E_new))
        ppl = perplexity()
        corr = corr_with_big(E_new)
        print(f"alpha={alpha}: ppl={ppl:.2f} corr={corr:.3f}")
        results.append(dict(alpha=alpha, ppl=ppl, corr=corr))
    # restore original
    sm.model.embed_tokens.weight.data.copy_(torch.from_numpy(S_orig))
    json.dump(results, open(f"{OUT}/result.json", "w"), indent=1)
    print("\nfind alpha where ppl stays near original (capability preserved) but corr rises (understanding added)")
    print("ADDITIVE TRANSFER DONE")


if __name__ == "__main__":
    main()