# Psi-lang UNIVERSAL VOCABULARY: classify/tag all Qwen2.5-0.5B tokens into a structured foundation.
# Layers: surface-form + script/language (rule-based, all tokens) + semantic clustering (content words).
# Output: tagged vocab + taxonomy = foundation for hand-writing general-language models (extensible).
import os, json, re
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.cluster import MiniBatchKMeans
from collections import Counter

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\universal_vocab"; os.makedirs(OUT, exist_ok=True)
CONTROL = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>",
           "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<|vision_pad|>"}


def surface_tag(t):
    if t in CONTROL:
        return "control"
    if "\ufffd" in t:
        return "byte_fallback"
    if re.fullmatch(r"\s+", t):
        return "whitespace"
    if re.fullmatch(r"[0-9]+", t):
        return "digit"
    if re.fullmatch(r"[0-9\.\,\+\-\*/=%]+", t):
        return "numeric_expr"
    if re.fullmatch(r"[\u4e00-\u9fff]+", t):
        return "chinese"
    if re.fullmatch(r"[a-zA-Z]+", t):
        return "english_alpha"
    if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", t):
        return "identifier"
    if re.fullmatch(r"[\W_]+", t, re.UNICODE):
        return "punct_symbol"
    if any('\u4e00' <= c <= '\u9fff' for c in t):
        return "chinese_mixed"
    if any(c.isalpha() for c in t):
        return "alpha_mixed"
    return "other"


def script_tag(t):
    scripts = Counter()
    for c in t:
        o = ord(c)
        if 0x4e00 <= o <= 0x9fff: scripts["cjk"] += 1
        elif 0x0e00 <= o <= 0x0e7f: scripts["thai"] += 1
        elif 0xac00 <= o <= 0xd7af: scripts["hangul"] += 1
        elif 0x0400 <= o <= 0x04ff: scripts["cyrillic"] += 1
        elif 0x0600 <= o <= 0x06ff: scripts["arabic"] += 1
        elif 0x0590 <= o <= 0x05ff: scripts["hebrew"] += 1
        elif 0x3040 <= o <= 0x30ff: scripts["japanese"] += 1
        elif (0x41 <= o <= 0x5a) or (0x61 <= o <= 0x7a): scripts["latin"] += 1
    if not scripts:
        return "none"
    return scripts.most_common(1)[0][0]


def main():
    print("loading model + tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    emb = model.model.embed_tokens.weight.detach().numpy()
    V = emb.shape[0]
    tokens = [tok.decode([i]) for i in range(V)]
    print(f"vocab size {V}", flush=True)

    surface = [surface_tag(t) for t in tokens]
    script = [script_tag(t) for t in tokens]
    print("\n=== surface-form distribution ===")
    for k, n in Counter(surface).most_common():
        print(f"  {k:16s} {n}")
    print("\n=== script/language distribution ===")
    for k, n in Counter(script).most_common():
        print(f"  {k:12s} {n}")

    # semantic clustering on CONTENT words with meaningful embedding norm (filter rare noisy fragments)
    norms = np.linalg.norm(emb, axis=1)
    content_idx = [i for i in range(V) if surface[i] in ("chinese", "english_alpha", "identifier", "digit")
                   and norms[i] > 0.35]
    print(f"\nclustering {len(content_idx)} quality content words (k=100)...", flush=True)
    en = emb / (norms[:, None] + 1e-9)
    sub = en[content_idx].astype(np.float32)
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=100, random_state=0, n_init=5, max_iter=200)
    sub_labels = km.fit_predict(sub)
    labels = np.full(V, -1, dtype=int)
    for j, i in enumerate(content_idx):
        labels[i] = int(sub_labels[j])

    clusters = {}
    for c in range(100):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        cen = km.cluster_centers_[c]
        sims = en[idx] @ cen
        rep_idx = idx[np.argsort(-sims)[:10]]
        reps = [tokens[i] for i in rep_idx]
        surf_dist = Counter(surface[i] for i in idx)
        clusters[c] = dict(size=int(len(idx)), dominant_surface=surf_dist.most_common(1)[0][0],
                           surface_dist=dict(surf_dist.most_common(4)), representatives=reps)
    print("\n=== semantic clusters (content words, auto-representatives) ===")
    for c in sorted(clusters, key=lambda c: -clusters[c]["size"])[:24]:
        info = clusters[c]
        print(f"  c{c:2d} [{info['dominant_surface']:13s}] n={info['size']:5d}  {info['representatives'][:8]}")

    vocab_out = {tokens[i]: dict(id=i, surface=surface[i], script=script[i], cluster=int(labels[i])) for i in range(V)}
    with open(f"{OUT}/universal_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab_out, f, ensure_ascii=False)
    with open(f"{OUT}/clusters.json", "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=1)
    with open(f"{OUT}/stats.json", "w", encoding="utf-8") as f:
        json.dump(dict(vocab_size=V, surface_counts=dict(Counter(surface)), script_counts=dict(Counter(script)),
                       n_content=len(content_idx), n_clusters=len(clusters)), f, ensure_ascii=False, indent=1)
    print(f"\n=== UNIVERSAL VOCABULARY FOUNDATION -> {OUT} ===")
    print(f"universal_vocab.json ({V} tokens: surface+script+cluster), clusters.json (64 semantic), stats.json")
    print("UNIVERSAL VOCAB DONE")


if __name__ == "__main__":
    main()