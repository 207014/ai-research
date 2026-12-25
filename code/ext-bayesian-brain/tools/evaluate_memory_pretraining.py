"""Measure Brain3 Memory on held-out Evidence: off / normal / shuffled."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from brain3.block_lm import BlockLMConfig, Brain3BlockLM  # noqa: E402
from brain3.checkpoint import tokenizer_hash_matches  # noqa: E402
from brain3.learning_stages import LearningStage, validate_checkpoint_contract  # noqa: E402
from brain3.memory_corpus import iter_evidence, verify_memory_corpus  # noqa: E402
from brain3.memory_evaluation import (  # noqa: E402
    evaluate_memory_conditions,
    prepare_ephemeral_eval_store,
    probes_from_evidence,
    shadow_stage_for_prestage_probe,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument(
        "--shadow-prestage",
        action="store_true",
        help="explicit research-only Foundation probe; checkpoint is never modified",
    )
    args = parser.parse_args()

    corpus = verify_memory_corpus(args.corpus, tokenizer_path=args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if not tokenizer_hash_matches(checkpoint.get("tokenizer_hash"), corpus["tokenizer_sha256"]):
        raise RuntimeError("checkpoint tokenizer identity does not match the Memory corpus")
    official_stage = validate_checkpoint_contract(checkpoint.get("extra"))
    if official_stage is LearningStage.FOUNDATION_PRETRAINING and not args.shadow_prestage:
        raise RuntimeError("Foundation checkpoint cannot read Memory; use --shadow-prestage for a non-persistent probe")
    if official_stage not in (LearningStage.FOUNDATION_PRETRAINING, LearningStage.MEMORY_PRETRAINING):
        raise RuntimeError(f"Memory evaluator does not apply to stage {official_stage.value}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().to(device)
    probes = probes_from_evidence(
        iter_evidence(args.corpus, args.split),
        prompt_tokens=args.prompt_tokens,
        limit=args.limit,
    )

    with tempfile.TemporaryDirectory(prefix="brain3_memory_eval_") as directory:
        store = prepare_ephemeral_eval_store(
            args.corpus, args.split, Path(directory) / "heldout-memory.db")
        try:
            shadow_extra = None
            if args.shadow_prestage:
                shadow_extra = shadow_stage_for_prestage_probe(
                    checkpoint.get("extra") or {}, store.checkpoint_reference())
                validate_checkpoint_contract(shadow_extra)
            result = evaluate_memory_conditions(
                model, store, probes, stage=LearningStage.MEMORY_PRETRAINING)
        finally:
            store.close()

    result.update({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": int(checkpoint["global_step"]),
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "official_learning_stage": official_stage.value,
        "shadow_prestage": bool(args.shadow_prestage),
        "official_checkpoint_modified": False,
        "eligible_as_memory_stage_evidence": not bool(args.shadow_prestage),
        "corpus_id": corpus["corpus_id"],
        "split": args.split,
        "device": device,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_probe"},
                     ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
