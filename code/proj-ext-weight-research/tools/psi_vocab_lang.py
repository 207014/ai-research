# Psi-lang: universal vocab + category-level circuit rules = CONVENIENT writing of general language.
# Key: one hand-written rule over a vocab SEMANTIC CLUSTER covers thousands of tokens at once.
# Write category-level rules, not token-level -> massive coverage with few rules.
import os, json
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
UV = r"C:\权重研究\universal_vocab"
OUT = r"C:\权重研究\vocab_lang"; os.makedirs(OUT, exist_ok=True)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    emb = model.model.embed_tokens.weight.detach()
    en = F.normalize(emb, dim=1)
    clusters = json.load(open(f"{UV}/clusters.json", encoding="utf-8"))
    vocab = json.load(open(f"{UV}/universal_vocab.json", encoding="utf-8"))

    # find interpretable semantic clusters by representatives
    print("=== candidate semantic clusters (from universal vocab) ===")
    probe_clusters = {}
    for c, info in clusters.items():
        reps = info["representatives"]
        probe_clusters[c] = reps
    # pick a few clusters and show their members
    # build token->id map
    tok2id = {t: v["id"] for t, v in vocab.items()}

    # CATEGORY RULE: a hand-written prototype vector (cluster centroid) defines a category.
    # One rule = one prototype; classifies ANY token by similarity -> covers whole cluster.
    print("\n=== category-level rule coverage (one rule -> many tokens) ===")
    # use embedding geometry to define category prototypes from seed words
    categories = {
        "city": ["北京", "上海", "广州", "深圳", "Paris", "London", "Tokyo", "Berlin"],
        "animal": ["猫", "狗", "鸟", "鱼", "cat", "dog", "bird", "fish"],
        "number": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
        "code_kw": ["def", "import", "return", "class", "function", "var", "const"],
    }
    rules = {}
    for cat, seeds in categories.items():
        ids = [tok2id[s] for s in seeds if s in tok2id]
        if not ids:
            continue
        proto = F.normalize(en[ids].mean(0), dim=0)   # ONE hand-written rule = prototype
        sims = en @ proto
        # sweep thresholds to find category coverage
        sweep = {}
        for th in [0.30, 0.35, 0.40, 0.45]:
            covered = (sims > th).nonzero().flatten()
            sweep[th] = int(len(covered))
        th = 0.35
        covered = (sims > th).nonzero().flatten()
        # show top covered (most similar) beyond seeds
        order = covered[sims[covered].argsort(descending=True)]
        cov_tokens = [tok.decode([int(i)]) for i in order[:18]]
        rules[cat] = dict(seed_count=len(ids), covered=int(len(covered)), sweep=sweep, examples=cov_tokens)
        print(f"\n  rule '{cat}' ({len(ids)} seeds) coverage by threshold: {sweep}")
        print(f"    @0.35 covers {len(covered)}: {cov_tokens}")

    total_covered = sum(r["covered"] for r in rules.values())
    total_seeds = sum(r["seed_count"] for r in rules.values())
    print(f"\n=== CONVENIENT WRITING RESULT ===")
    print(f"{len(rules)} hand-written category rules ({total_seeds} seed words total)")
    print(f"cover {total_covered} tokens -> leverage {total_covered/max(total_seeds,1):.0f}x")
    print("one rule per semantic category covers thousands of tokens (write category, not token)")
    json.dump(rules, open(f"{OUT}/category_rules.json", "w"), ensure_ascii=False, indent=1)
    print("VOCAB+CATEGORY-RULE PROTOTYPE DONE")


if __name__ == "__main__":
    main()