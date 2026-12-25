"""Build a forward-only mixed language/math world in a NEW directory only.

Train, selection (visible to growth/telemetry), and final-test are distinct pools.
Language near-copies are excluded across pools by normalized character shingles;
arithmetic uses canonical question identities, including operand-swap aliases.
Roles and natural boundaries are data, not pre-installed abilities. Domain ratios
and ordering are disclosed teaching choices, not universal correctness rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("D:/语料/手写语料")
OUT = ROOT / "work/world"
SEED = 20261117
SHINGLE = 5
LEAK_OVERLAP = 0.6
MATH_PER_LANG = 1
SPLITS = ("train", "selection", "test")
CN_DIGITS = "零一二三四五六七八九"
OP_CN = {"+": "加", "-": "减", "*": "乘"}
PLACEHOLDER = re.compile(r"\{\{[^}]+\}\}|<PLACEHOLDER>|\[PLACEHOLDER\]|TODO|TEMPLATE|变量占位|待填")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    # Preserve speaker labels, typos, long items and natural paragraph boundaries.
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def shingles(text):
    key = re.sub(r"\W+", "", text.casefold())
    if len(key) < SHINGLE:
        return {key} if key else {text}
    return {key[i:i + SHINGLE] for i in range(len(key) - SHINGLE + 1)}


def admit_text(split, text, index, signatures):
    """Exclude cross-pool near-copies; this is data preparation, not a judge.

    Overlap is intersection/min(signature sizes), so containment is symmetric.
    Very short items use exact normalized identity. Same-pool variants may stay.
    """
    signature = shingles(text)
    candidates = set()
    for token in signature:
        candidates.update(index.get(token, ()))
    for key in candidates:
        if key[0] == split:
            continue
        other = signatures[key]
        if len(signature & other) / min(len(signature), len(other)) >= LEAK_OVERLAP:
            return False
    key = (split, digest(text.encode("utf-8")))
    signatures[key] = signature
    for token in signature:
        index.setdefault(token, set()).add(key)
    return True


def split_language(items, rng, selection_fraction=0.05, test_fraction=0.05):
    if not (0 < selection_fraction < 1 and 0 < test_fraction < 1
            and selection_fraction + test_fraction < 1):
        raise ValueError("invalid pool fractions")
    items = list(items)
    rng.shuffle(items)
    n_selection = max(1, int(len(items) * selection_fraction))
    n_test = max(1, int(len(items) * test_fraction))
    pools = {split: [] for split in SPLITS}
    index, signatures, seen = {}, {}, set()
    dropped = 0
    for i, item in enumerate(items):
        split = "selection" if i < n_selection else (
            "test" if i < n_selection + n_test else "train")
        text = item[1]
        key = digest(text.encode("utf-8"))
        if key in seen or not admit_text(split, text, index, signatures):
            dropped += 1
            continue
        seen.add(key)
        pools[split].append(item)
    pools["train"].sort(key=lambda item: len(item[1]) // 60)
    return pools, dropped


def math_identity(a, b, op):
    if op not in OP_CN or type(a) is not int or type(b) is not int or min(a, b) < 1:
        raise ValueError("invalid arithmetic operands/operator")
    # Generated subtraction is nonnegative; commutative aliases share identity.
    a, b = max(a, b), min(a, b)
    return f"{a}{op}{b}="


def math_split(identity):
    bucket = int(digest(identity.encode("ascii"))[:8], 16) % 100
    return "train" if bucket < 90 else ("selection" if bucket < 95 else "test")


def arithmetic_case(index):
    """Enumerate unique operand pairs in widening diagonals, without a range cap."""
    if type(index) is not int or index < 0:
        raise ValueError("arithmetic cursor must be nonnegative")
    rank, op_index = divmod(index, 3)
    row = (math.isqrt(8 * rank + 1) - 1) // 2
    a, b = row + 1, rank - row * (row + 1) // 2 + 1
    op = ("+", "-", "*")[op_index]
    answer = a + b if op == "+" else (a - b if op == "-" else a * b)
    identity = math_identity(a, b, op)
    return {"id": identity, "a": a, "b": b, "op": op,
            "prefix": identity, "answer": str(answer), "level": a,
            "split": math_split(identity)}


def next_arithmetic(cursor, split):
    if split not in SPLITS:
        raise ValueError("unknown arithmetic split")
    while True:
        case = arithmetic_case(cursor)
        cursor += 1
        if case["split"] == split:
            return case, cursor


def cn_num(n):
    if n < 10:
        return CN_DIGITS[n]
    if n < 20:
        return "十" + (CN_DIGITS[n % 10] if n % 10 else "")
    if n < 100:
        tens, ones = divmod(n, 10)
        return CN_DIGITS[tens] + "十" + (CN_DIGITS[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return CN_DIGITS[hundreds] + "百" + (
            "" if not rest else ("零" if rest < 10 else "") + cn_num(rest))
    # Decimal digits remain valid data; no fixed capacity disguised as pedagogy.
    return str(n)


def render_case(case):
    arabic = case["prefix"] + case["answer"] + "\n"
    chinese = (f"{cn_num(case['a'])}{OP_CN[case['op']]}{cn_num(case['b'])}"
               f"等于{cn_num(int(case['answer']))}\n")
    return arabic + chinese


def load_items(source=SRC):
    source = Path(source)
    items, domains, seen, files = [], {}, set(), {}
    for path in sorted(source.glob("*.jsonl")):
        raw = path.read_bytes()
        files[str(path.resolve())] = digest(raw)
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            text = normalize(record.get("text", ""))
            if not text or PLACEHOLDER.search(text):
                continue
            key = digest(text.encode("utf-8"))
            if key in seen:
                continue
            seen.add(key)
            domain = record.get("domain", path.name)
            domains[domain] = domains.get(domain, 0) + 1
            items.append((domain, text))
    if not items:
        raise ValueError("no usable source items")
    return items, domains, files


def build_pools(items, *, seed=SEED, math_per_lang=MATH_PER_LANG):
    if type(math_per_lang) is not int or math_per_lang < 1:
        raise ValueError("mixed-world construction requires language and mathematics")
    pools, dropped = split_language(items, random.Random(seed))
    index, signatures = {}, {}
    for split in SPLITS:
        for _, text in pools[split]:
            admit_text(split, text, index, signatures)
    products = {}
    for split in SPLITS:
        chunks, cases, cursor = [], [], 0
        for _, text in pools[split]:
            chunks.append(text + "\n")
            for _ in range(math_per_lang):
                while True:
                    case, cursor = next_arithmetic(cursor, split)
                    rendered = render_case(case)
                    if admit_text(split, rendered, index, signatures):
                        break
                cases.append(case)
                chunks.append(rendered)
        products[split] = {"data": "".join(chunks).encode("utf-8"),
                           "language": ("\n".join(t for _, t in pools[split]) + "\n").encode("utf-8"),
                           "items": pools[split], "math": cases}
    return products, dropped


def main(source=SRC, out=OUT, *, seed=SEED, math_per_lang=MATH_PER_LANG):
    out = Path(out).resolve()
    # Refuse even a partially populated build: never overwrite a living world,
    # its subject, old val pool, or evidence. Choose an explicit new directory.
    if out.exists():
        raise FileExistsError(f"world directory already exists: {out}; choose a new directory")
    items, domains, sources = load_items(source)
    products, dropped = build_pools(items, seed=seed, math_per_lang=math_per_lang)
    if any(not products[split]["items"] for split in SPLITS):
        raise ValueError("not enough independent items for three nonempty pools")
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, product in products.items():
        payloads = {f"{split}.txt": product["data"],
                    f"{split}_lang.txt": product["language"],
                    f"{split}_math.jsonl": "".join(
                        json.dumps(case, ensure_ascii=False) + "\n"
                        for case in product["math"]).encode("utf-8")}
        for name, payload in payloads.items():
            (out / name).write_bytes(payload)
            files[name] = {"sha256": digest(payload), "bytes": len(payload), "role": split}
    stats = {"schema": 2, "source": str(Path(source).resolve()), "source_sha256": sources,
             "builder_sha256": digest(Path(__file__).read_bytes()), "seed": seed,
             "domains": domains, "math_per_lang": math_per_lang,
             "speaker_markers": "preserved", "length_cap": None,
             "language_leakage_rule": "normalized 5-gram intersection/min >= 0.6 excluded across pools; short items exact",
             "arithmetic_leakage_rule": "canonical question identity hashed into one pool; aliases stay together",
             "near_copy_dropped": dropped, "files": files,
             "pools": {split: {"items": len(p["items"]), "math_questions": len(p["math"]),
                                "item_sha256": [digest(t.encode("utf-8")) for _, t in p["items"]],
                                "math_ids": [c["id"] for c in p["math"]]}
                       for split, p in products.items()},
             "roles": {"train": "learning", "selection": "growth and repeated telemetry; NOT final-test",
                       "test": "final-test; never fed to training or growth"}}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"built three independent pools in {out}", flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SRC)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--math-per-lang", type=int, default=MATH_PER_LANG)
    args = parser.parse_args()
    main(args.source, args.out, seed=args.seed, math_per_lang=args.math_per_lang)
