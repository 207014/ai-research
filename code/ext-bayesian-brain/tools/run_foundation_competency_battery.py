"""Score one Brain3 checkpoint on the frozen §7.0 controlled-competency battery.

Read-only with respect to training: it loads the checkpoint with mmap and never
writes it, never touches the plan, never calls into `brain3.pretraining`, and does
not use the GPU unless explicitly asked.

Every number it prints comes with the number of items behind it and with the blind
baselines that item set admits. An accuracy without a floor next to it is not a result.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3 import foundation_competency as fc  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"


def load_model(checkpoint_path: Path, device: str):
    import torch

    # mmap keeps the 18 GB file from being copied into RAM.  Saves are tmp+rename,
    # so this reads a consistent snapshot of the inode it opened, even while a
    # training job is replacing the file underneath.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig

    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model.to(device), checkpoint


def append_history(result: dict, path: Path) -> None:
    """Append only, never rewrite.  A malformed existing line is skipped rather than
    fatal: history is evidence, not a key, and one bad write must not hide the
    readings on both sides of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = (
        "measured_at", "checkpoint", "checkpoint_step", "seen_tokens",
        "scoring_mode", "device", "battery_sha256", "scored_items",
        "overall_accuracy", "overall_chance", "per_ability", "baselines",
        "minimal_pairs", "order_invariance",
    )
    line = {key: result[key] for key in keep if key in result}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default=str(fc.BATTERY_DIR / "latest.json"))
    parser.add_argument("--history", default=str(fc.BATTERY_DIR / "history.jsonl"))
    parser.add_argument("--device", default="cpu", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--item-batch",
        type=int,
        default=6,
        help="items scored per forward; each item contributes its candidates as rows",
    )
    parser.add_argument("--limit", type=int, default=0, help="smoke test: first N items")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads")
    parser.add_argument("--no-history", action="store_true")
    args = parser.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    items, manifest = fc.load_battery()
    if args.limit:
        items = items[: args.limit]

    checkpoint_path = Path(args.checkpoint)
    started = time.time()
    model, checkpoint = load_model(checkpoint_path, device)
    load_seconds = time.time() - started
    print(
        f"loaded step={int(checkpoint['global_step'])} "
        f"seen_tokens={int(checkpoint['seen_tokens'])} in {load_seconds:.1f}s on {device}",
        flush=True,
    )
    print(
        f"battery {manifest['battery_sha256'][:16]}  "
        f"{len(items)} scored items over "
        f"{len({item.prompt_id for item in items})} prompts",
        flush=True,
    )

    def progress(done: int, total: int) -> None:
        print(f"  scored {done}/{total}", flush=True)

    started = time.time()
    scores = fc.score_items(
        model, items, device=device, item_batch=args.item_batch, progress=progress
    )
    score_seconds = time.time() - started

    result = {
        "schema": fc.RESULT_SCHEMA,
        "measured_at": datetime.datetime.now().astimezone().isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": int(checkpoint["global_step"]),
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "scoring_mode": "dense_language_path_argmax_sum_logprob",
        "device": device,
        "item_batch": args.item_batch,
        "load_seconds": round(load_seconds, 2),
        "score_seconds": round(score_seconds, 2),
        "battery_sha256": manifest["battery_sha256"],
        "battery_inputs": manifest["inputs"],
        "scored_items": len(items),
        "prompts": len({item.prompt_id for item in items}),
        "overall_accuracy": sum(1 for row in scores if row["correct"]) / len(scores),
        "overall_chance": sum(1.0 / len(item.candidates) for item in items) / len(items),
        "per_ability": fc.summarize(items, scores),
        "baselines": fc.baselines(items),
        "minimal_pairs": fc.minimal_pair_report(items, scores),
        "order_invariance": fc.order_invariance(items, scores),
        "constant_answer_ceiling": fc.constant_answer_ceiling(items, scores),
        "per_item_rows": scores,
    }
    print()
    print(fc.render_report(result))
    print()
    print(f"scoring took {score_seconds:.1f}s for {len(items)} scored items")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.history and not args.no_history:
        append_history(result, Path(args.history))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
