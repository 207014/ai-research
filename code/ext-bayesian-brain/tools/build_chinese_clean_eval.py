"""Build the one frozen clean-Chinese held-out diagnostic for Brain3.

This builder never changes training data. It reserves whole novel sources for
held-out evaluation, reconstructs each source in original sentence order, and
selects deterministic non-overlapping 4096-token blocks.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"D:\语料\中文\complete_knowledge.json")
# The blocks are DEFINED in the 32k vocabulary they were originally cut with,
# so the builder names that file explicitly instead of the mutable
# `tokenizer.json` alias.
TOKENIZER = ROOT / "eval" / "chinese_clean" / "block_tokenizer.json"
# The model later moved to a 128k vocabulary.  The eval tool used to die on a
# tokenizer-hash mismatch and this ruler then went unused for 590k updates.
# The 128k vocabulary is a strict append-only superset -- every one of the 32k
# pieces keeps its id and its meaning -- so the frozen blocks are still the
# same text and remain valid.  That is now a verified precondition recorded in
# the manifest rather than an accident nobody noticed.
MODEL_TOKENIZER = ROOT / "tools" / "tokenizer_128k.json"
OUT = ROOT / "eval" / "chinese_clean"
BLOCK = 4096
BLOCKS_PER_SOURCE = 8
EXPECTED_SOURCE_SHA256 = "ce350906f5088cd81a8e6f2f7c8c2508fd061213f54c1d5b9128cc15274907ba"
EXPECTED_TOKENIZER_SHA256 = "22707eecb39977d117452ab20710fe6d17cb4c2fdf13066d4b69f569ef25ee6c"
EXPECTED_MODEL_TOKENIZER_SHA256 = "e2a9ac67158c020a30e07fd889f37255f1238366a7acd88aa4c34cf04aa3da7d"
EXPECTED_BLOCKS_SHA256 = "32c73c46eaeb7150dd2a3c12d864781d4289b51b0b62e575c56659cb761e439a"

SELECTED_BY_AUTHOR = {
    "张君宝": "《住进你心房》 作者：张君宝.txt",
    "八面妖狐": "《萌神恋爱学院》 作者：八面妖狐.txt",
    "刘阿八": "《香风不止》 作者：刘阿八.txt",
    "我本疯狂": "《极品狂少 》作者：我本疯狂.txt",
}
SELECTED_BLOCK_INDICES = {
    "《住进你心房》 作者：张君宝.txt": [0, 2, 59, 81, 82, 90, 103, 106],
    "《萌神恋爱学院》 作者：八面妖狐.txt": [23, 30, 46, 165, 186, 252, 254, 331],
    "《香风不止》 作者：刘阿八.txt": [1, 51, 81, 93, 177, 304, 306, 311],
    "《极品狂少 》作者：我本疯狂.txt": [7, 72, 277, 280, 348, 397, 481, 484],
}


from brain3.hashing import sha256_file


def load_selected_texts(selected: set[str]) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = defaultdict(list)
    with SOURCE.open("rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        marker = b'"sentences": ['
        start = mm.find(marker)
        if start < 0:
            raise RuntimeError("sentences array not found")
        mm.seek(start + len(marker))
        pending_text = None
        while True:
            raw = mm.readline()
            if not raw:
                break
            stripped = raw.lstrip()
            if stripped.startswith(b'"text": '):
                value = stripped[len(b'"text": '):].rstrip(b"\r\n")
                if value.endswith(b","):
                    value = value[:-1]
                pending_text = json.loads(value.decode("utf-8"))
            elif stripped.startswith(b'"source": '):
                value = stripped[len(b'"source": '):].rstrip(b"\r\n")
                if value.endswith(b","):
                    value = value[:-1]
                source = json.loads(value.decode("utf-8"))
                if pending_text is not None and source in selected:
                    texts[source].append(pending_text)
                pending_text = None
            elif stripped.startswith(b"]"):
                break
        mm.close()
    missing = selected.difference(texts)
    if missing:
        raise RuntimeError(f"selected sources missing from sentence archive: {sorted(missing)}")
    return texts


def text_quality(text: str) -> dict[str, float]:
    chars = [char for char in text if not char.isspace()]
    denominator = max(1, len(chars))
    cjk = sum("\u3400" <= c <= "\u4dbf" or "\u4e00" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" for c in chars)
    digits = sum(c.isdigit() for c in chars)
    latin = sum(bool(re.match(r"[A-Za-z]", c)) for c in chars)
    return {
        "cjk_fraction": cjk / denominator,
        "digit_fraction": digits / denominator,
        "latin_fraction": latin / denominator,
        "characters": len(chars),
    }


def verify_append_only_superset(block_tokenizer: Tokenizer, model_tokenizer: Tokenizer) -> dict:
    """Prove the model vocabulary can read the frozen blocks unchanged.

    The blocks are frozen token ids.  They only stay meaningful under a larger
    vocabulary if every original piece kept its id; otherwise the same ids mean
    different text and the held-out set would silently become a different set.
    So this is checked over the whole vocabulary, not sampled, and fails loudly.
    """
    block_vocab = block_tokenizer.get_vocab()
    model_vocab = model_tokenizer.get_vocab()
    if len(model_vocab) < len(block_vocab):
        raise RuntimeError("model vocabulary is smaller than the block vocabulary")
    moved = [
        (piece, index, model_vocab.get(piece))
        for piece, index in block_vocab.items()
        if model_vocab.get(piece) != index
    ]
    if moved:
        raise RuntimeError(
            f"model vocabulary is not append-only: {len(moved)} pieces changed id, "
            f"first={moved[0]}"
        )
    return {
        "block_vocab_size": len(block_vocab),
        "model_vocab_size": len(model_vocab),
        "pieces_checked": len(block_vocab),
        "pieces_with_changed_id": 0,
    }


def main() -> None:
    source_sha = sha256_file(SOURCE)
    tokenizer_sha = sha256_file(TOKENIZER)
    model_tokenizer_sha = sha256_file(MODEL_TOKENIZER)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("frozen Chinese-clean source changed")
    if tokenizer_sha != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError("frozen Chinese-clean tokenizer changed")
    if model_tokenizer_sha != EXPECTED_MODEL_TOKENIZER_SHA256:
        raise RuntimeError("model tokenizer changed")

    selected_by_author = dict(SELECTED_BY_AUTHOR)
    selected = set(selected_by_author.values())
    source_texts = load_selected_texts(selected)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    superset = verify_append_only_superset(
        tokenizer, Tokenizer.from_file(str(MODEL_TOKENIZER))
    )

    chosen_blocks = []
    block_sources = []
    source_receipts = {}
    for author, source in selected_by_author.items():
        # Newlines preserve sentence/paragraph boundaries while keeping the original order.
        text = "\n".join(source_texts[source])
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        selected_indices = SELECTED_BLOCK_INDICES[source]
        if len(selected_indices) != BLOCKS_PER_SOURCE or len(set(selected_indices)) != BLOCKS_PER_SOURCE:
            raise RuntimeError(f"invalid frozen block indices for {source}")
        picks = []
        for block_index in selected_indices:
            start = block_index * BLOCK
            if start + BLOCK > len(ids):
                raise RuntimeError(f"frozen block outside source: {source} #{block_index}")
            block_ids = ids[start : start + BLOCK]
            decoded = tokenizer.decode(block_ids, skip_special_tokens=False)
            quality = text_quality(decoded)
            if not (
                quality["cjk_fraction"] >= 0.80
                and quality["digit_fraction"] <= 0.02
                and quality["latin_fraction"] <= 0.02
                and "�" not in decoded
            ):
                raise RuntimeError(f"frozen block no longer satisfies clean-text contract: {source} #{block_index}")
            picks.append((block_index, start, block_ids, quality))
        source_receipts[source] = {
            "author": author,
            "sentence_count": len(source_texts[source]),
            "token_count": len(ids),
            "candidate_blocks": len(ids) // BLOCK,
            "selected_block_indices": [int(row[0]) for row in picks],
            "selected_quality": [row[3] for row in picks],
        }
        chosen_blocks.extend(np.asarray(row[2], dtype=np.int32) for row in picks)
        block_sources.extend([source] * len(picks))

    array = np.stack(chosen_blocks, axis=0)
    if array.shape != (len(selected_by_author) * BLOCKS_PER_SOURCE, BLOCK):
        raise RuntimeError(f"unexpected held-out shape: {array.shape}")

    OUT.mkdir(parents=True, exist_ok=True)
    blocks_path = OUT / "blocks.npy"
    np.save(blocks_path, array, allow_pickle=False)
    blocks_sha = sha256_file(blocks_path)
    if blocks_sha != EXPECTED_BLOCKS_SHA256:
        raise RuntimeError("frozen Chinese-clean blocks changed")
    manifest = {
        "schema": "brain3-chinese-clean-eval",
        "role": "frozen_heldout_diagnostic_never_train",
        "block_tokens": BLOCK,
        "blocks_per_source": BLOCKS_PER_SOURCE,
        "blocks": int(array.shape[0]),
        "tokens": int(array.size),
        "selection": "one frozen whole-novel source per author; exact non-overlapping source-local block indices; cjk>=0.80,digit<=0.02,latin<=0.02",
        "selected_by_author": selected_by_author,
        "block_sources": block_sources,
        "source_receipts": source_receipts,
        "source_file": str(SOURCE),
        "source_file_bytes": SOURCE.stat().st_size,
        "source_file_sha256": source_sha,
        "block_tokenizer": str(TOKENIZER),
        "tokenizer": str(TOKENIZER),
        "tokenizer_sha256": tokenizer_sha,
        "model_tokenizer": str(MODEL_TOKENIZER),
        "model_tokenizer_sha256": model_tokenizer_sha,
        "model_vocabulary_superset_proof": superset,
        "blocks_sha256": blocks_sha,
        "training_source_audit": "Current/historical Foundation corpus metadata uses UltraFineWeb/11-way sources; selected novel titles were absent from corpus metadata search.",
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
