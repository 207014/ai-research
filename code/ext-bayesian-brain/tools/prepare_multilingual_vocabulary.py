"""Prepare append-only vocabulary candidates; never promote a checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain3.vocabulary import extend_byte_bpe


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--multilingual-eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64000, 96000, 128000])
    parser.add_argument("--sample-blocks", type=int, default=64)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    parent = json.loads(args.parent.read_text(encoding="utf-8"))
    donor = json.loads(args.donor.read_text(encoding="utf-8"))
    original = Tokenizer.from_file(str(args.parent))
    meta = json.loads((args.corpus / "tok_meta.json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.parent.read_bytes()).hexdigest() != meta["tokenizer_sha256"]:
        raise ValueError("sample corpus tokenizer identity mismatch")
    train = np.load(args.corpus / "train_blocks.npy", mmap_mode="r")
    names = meta["val_blocks_interleaved_across"]
    if not meta["train_layout"].startswith("contiguous domain ranges"):
        raise ValueError("unsupported corpus layout")
    texts = {}
    start = 0
    random = np.random.default_rng(20261016)
    for name in names:
        count = meta["quota_train_blocks"][name]
        indices = random.choice(count, min(args.sample_blocks, count), replace=False)
        texts[name] = [original.decode(train[start + int(i)].tolist(), skip_special_tokens=False) for i in indices]
        start += count
    multilingual = json.loads(args.multilingual_eval.read_text(encoding="utf-8"))
    for record in multilingual["records"]:
        texts["language/" + record["language"]] = [record["text"]]
    write_json(args.out / "evaluation_sources.json", {
        "corpus_id": meta["corpus_id"], "seed": 20261016,
        "blocks_per_domain": args.sample_blocks, "multilingual": multilingual["provenance"],
        "role": "tokenization-only diagnostic; no parameter training or capability benchmark"})
    report = {"schema": "brain3-vocabulary-comparison/v1", "candidates": {},
              "active_tokenizer_changed": False, "active_checkpoint_changed": False,
              "limitations": ["Single multilingual document genre; expand before final language coverage claims",
                              "Token-count and head-MAC proxies are not measured training speed or model quality",
                              "Appending merges preserves IDs but changes segmentation and output softmax"]}
    baseline = {}
    variants = [(len(parent["model"]["vocab"]), parent)]
    for size in args.sizes:
        candidate, receipt = extend_byte_bpe(parent, donor, size)
        directory = args.out / str(size)
        directory.mkdir()
        write_json(directory / "tokenizer.json", candidate)
        receipt.update(parent_file_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
                       donor_file_sha256=hashlib.sha256(args.donor.read_bytes()).hexdigest())
        # External file identities are part of the same immutable receipt.
        from brain3.vocabulary import _identity
        receipt["identity"] = _identity({k: v for k, v in receipt.items() if k != "identity"})
        write_json(directory / "expansion.json", receipt)
        variants.append((size, candidate))
        print("BUILT", size, "new_rows", len(receipt["rows"]), flush=True)
    for size, config in variants:
        tok = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        metrics = {}
        for name, samples in texts.items():
            encoded = tok.encode_batch(samples, add_special_tokens=False)
            tokens = sum(len(item.ids) for item in encoded)
            unk = sum(item.ids.count(1) for item in encoded)
            mismatches = sum(tok.decode(item.ids, skip_special_tokens=False) != text
                             for text, item in zip(samples, encoded))
            if size == len(parent["model"]["vocab"]):
                baseline[name] = tokens
            ratio = tokens / baseline[name]
            metrics[name] = {"samples": len(samples), "characters": sum(map(len, samples)),
                             "tokens": tokens, "unknown_tokens": unk,
                             "roundtrip_failures": mismatches, "relative_tokens": ratio,
                             "dense_head_work_ratio_same_text": ratio * size / len(parent["model"]["vocab"])}
        report["candidates"][str(size)] = metrics
        print("EVALUATED", size, "groups", len(metrics), "roundtrip_failures",
              sum(m["roundtrip_failures"] for m in metrics.values()), flush=True)
    write_json(args.out / "comparison.json", report)
    print("COMPARISON_READY", args.out / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
