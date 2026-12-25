"""Evaluate the frozen clean-Chinese held-out set on the one current Brain3 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "chinese_clean"
BLOCKS = EVAL_DIR / "blocks.npy"
MANIFEST = EVAL_DIR / "manifest.json"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"


from brain3.hashing import sha256_file


def exp_safe(value: float) -> float:
    return math.exp(value) if value < 700 else float("inf")


def resolve_recorded(recorded: str, in_repo: Path) -> Path:
    """Prefer the tokenizer this repository ships; fall back to the recorded path.

    A manifest records where a file lived when the set was frozen.  That path is
    documentation, not a lookup key: the machine that trains is not the machine
    that built the set.  Identity is always settled by sha afterwards.
    """
    return in_repo if in_repo.is_file() else Path(recorded)


def frozen_eval_inputs(*, tokenizer_path, checkpoint=None,
                       manifest_path=MANIFEST, blocks_path=BLOCKS):
    """Open the frozen clean-Chinese held-out set, or refuse.

    One gate, shared by every reader of this set, because the failure this
    instrument already lived through was a *silent* one: the blocks were cut in
    the 32k vocabulary and the model moved to 128k, the old equality check said
    no, and the ruler sat unused for 590k updates instead of saying "the blocks
    still are the same text".  Anything that reports a number measured on
    `eval/chinese_clean` has to come through here first, or it is reporting a
    number about some other set.

    `checkpoint` is optional so a caller that only wants to prove the set's
    identity does not have to hold 18 GB of weights; pass it when the checkpoint
    being measured must also be proven to speak this vocabulary.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest["schema"] != "brain3-chinese-clean-eval":
        raise RuntimeError("unexpected Chinese-clean manifest")
    if sha256_file(blocks_path) != manifest["blocks_sha256"]:
        raise RuntimeError("Chinese-clean blocks changed")

    blocks = np.load(blocks_path, mmap_mode="r", allow_pickle=False)
    if tuple(blocks.shape) != (manifest["blocks"], manifest["block_tokens"]):
        raise RuntimeError("Chinese-clean block shape changed")
    if len(manifest["block_sources"]) != len(blocks):
        raise RuntimeError("block/source mapping changed")

    # The blocks are frozen token ids cut in the 32k vocabulary; the model now
    # runs on a larger one.  Equality of the two tokenizer hashes was the old
    # gate, and it is why this ruler sat unused for 590k updates: the model
    # changed vocabulary, the blocks did not need to.  What actually has to hold
    # is that the model vocabulary reads those exact ids as the same text, which
    # the builder proves over the whole vocabulary and which is re-checked here
    # on the blocks themselves before any number is reported.
    tokenizer_path = Path(tokenizer_path)
    if sha256_file(tokenizer_path) != manifest["model_tokenizer_sha256"]:
        raise RuntimeError("model tokenizer differs from the manifest's model tokenizer")
    if (checkpoint is not None
            and checkpoint["tokenizer_hash"] != manifest["model_tokenizer_sha256"]):
        raise RuntimeError("checkpoint tokenizer differs from the model tokenizer")

    # The manifest records the path each tokenizer had on the machine that built
    # it, which is a Windows absolute path and does not exist on the training
    # box.  Recorded paths stay as documentation; the file actually opened is
    # resolved inside this repository and identified by sha, so the check works
    # wherever the repo is checked out.
    block_tokenizer_path = resolve_recorded(
        manifest.get("block_tokenizer") or manifest["tokenizer"],
        EVAL_DIR / "block_tokenizer.json",
    )
    if sha256_file(block_tokenizer_path) != manifest["tokenizer_sha256"]:
        raise RuntimeError("block tokenizer differs from the manifest's block tokenizer")

    block_tokenizer = Tokenizer.from_file(str(block_tokenizer_path))
    model_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if int(blocks.max()) >= model_tokenizer.get_vocab_size():
        raise RuntimeError("frozen block id is outside the model vocabulary")
    for index in range(len(blocks)):
        ids = blocks[index].tolist()
        if block_tokenizer.decode(ids, skip_special_tokens=False) != model_tokenizer.decode(
            ids, skip_special_tokens=False
        ):
            raise RuntimeError(
                f"frozen block {index} no longer decodes to the same text under the "
                "model vocabulary; the held-out set would be a different set"
            )
    return {"manifest": manifest, "blocks": blocks, "tokenizer": model_tokenizer,
            "blocks_sha256": manifest["blocks_sha256"],
            "model_tokenizer_sha256": manifest["model_tokenizer_sha256"],
            "block_tokenizer_sha256": manifest["tokenizer_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default=str(EVAL_DIR / "latest.json"))
    parser.add_argument(
        "--tokenizer",
        default=str(ROOT / "tools" / "tokenizer_128k.json"),
        help="the MODEL vocabulary, which must cover the frozen block ids",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    opened = frozen_eval_inputs(tokenizer_path=args.tokenizer, checkpoint=checkpoint)
    manifest = opened["manifest"]
    blocks = opened["blocks"]

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.train_block import _to_device

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        import torch_directml

        device = torch_directml.device(0)

    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    tokenizer = opened["tokenizer"]
    piece_has_digit = np.zeros(model.config.vocab_size, dtype=bool)
    for start in range(0, model.config.vocab_size, 4096):
        ids = list(range(start, min(start + 4096, model.config.vocab_size)))
        for token_id, piece in zip(
            ids, tokenizer.decode_batch([[token_id] for token_id in ids], skip_special_tokens=False)
        ):
            piece_has_digit[token_id] = any(char.isdigit() for char in piece)

    overall_nll = 0.0
    overall_tokens = 0
    no_digit_nll = 0.0
    no_digit_tokens = 0
    digit_nll = 0.0
    digit_tokens = 0
    source_stats = defaultdict(lambda: {"nll": 0.0, "tokens": 0, "no_digit_nll": 0.0, "no_digit_tokens": 0})
    per_block = []

    with torch.no_grad():
        for index in range(len(blocks)):
            x = _to_device(blocks[index : index + 1], device)
            states = model.encode_causal_sequence(x)
            features = states[:, :-1, :].reshape(-1, states.shape[-1])
            targets = x[:, 1:].reshape(-1)
            target_ids = np.asarray(blocks[index, 1:], dtype=np.int64)
            values = []
            for start in range(0, len(target_ids), 2048):
                end = min(start + 2048, len(target_ids))
                logits = model.lm_head(features[start:end])
                ce = torch.nn.functional.cross_entropy(
                    logits, targets[start:end], reduction="none"
                )
                values.extend(ce.detach().float().cpu().numpy().astype(float).tolist())
            values = np.asarray(values, dtype=np.float64)
            digit_mask = piece_has_digit[target_ids]
            no_digit_mask = ~digit_mask
            nll = float(values.sum())
            count = int(values.size)
            nd_nll = float(values[no_digit_mask].sum())
            nd_count = int(no_digit_mask.sum())
            d_nll = float(values[digit_mask].sum())
            d_count = int(digit_mask.sum())
            source = manifest["block_sources"][index]

            overall_nll += nll
            overall_tokens += count
            no_digit_nll += nd_nll
            no_digit_tokens += nd_count
            digit_nll += d_nll
            digit_tokens += d_count
            source_stats[source]["nll"] += nll
            source_stats[source]["tokens"] += count
            source_stats[source]["no_digit_nll"] += nd_nll
            source_stats[source]["no_digit_tokens"] += nd_count
            per_block.append(
                {
                    "index": index,
                    "source": source,
                    "ce": nll / count,
                    "ppl": exp_safe(nll / count),
                    "no_digit_ce": nd_nll / nd_count,
                    "no_digit_ppl": exp_safe(nd_nll / nd_count),
                    "digit_target_fraction": d_count / count,
                }
            )
            print(
                f"block {index + 1:02d}/{len(blocks)} ppl={per_block[-1]['ppl']:.3f} "
                f"no_digit={per_block[-1]['no_digit_ppl']:.3f}"
            )

    per_source = {}
    for source, stat in source_stats.items():
        ce = stat["nll"] / stat["tokens"]
        nd_ce = stat["no_digit_nll"] / stat["no_digit_tokens"]
        per_source[source] = {
            "blocks": sum(item == source for item in manifest["block_sources"]),
            "ce": ce,
            "ppl": exp_safe(ce),
            "no_digit_ce": nd_ce,
            "no_digit_ppl": exp_safe(nd_ce),
        }

    overall_ce = overall_nll / overall_tokens
    no_digit_ce = no_digit_nll / no_digit_tokens
    digit_ce = digit_nll / digit_tokens if digit_tokens else 0.0
    result = {
        "schema": "brain3-chinese-clean-result",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": int(checkpoint["global_step"]),
        "checkpoint_cursor": int(checkpoint["block_offset"]),
        "eval_blocks_sha256": manifest["blocks_sha256"],
        "block_tokenizer_sha256": manifest["tokenizer_sha256"],
        "model_tokenizer_sha256": manifest["model_tokenizer_sha256"],
        "model_vocabulary_superset_proof": manifest.get("model_vocabulary_superset_proof"),
        "blocks_decoded_identically_under_model_vocabulary": True,
        "device": str(device),
        "blocks": len(blocks),
        "targets": overall_tokens,
        "ce": overall_ce,
        "ppl": exp_safe(overall_ce),
        "no_digit_targets": no_digit_tokens,
        "no_digit_ce": no_digit_ce,
        "no_digit_ppl": exp_safe(no_digit_ce),
        "digit_targets": digit_tokens,
        "digit_target_fraction": digit_tokens / overall_tokens,
        "digit_ce": digit_ce,
        "digit_ppl": exp_safe(digit_ce) if digit_tokens else None,
        "per_source": per_source,
        "per_block": per_block,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_block"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
