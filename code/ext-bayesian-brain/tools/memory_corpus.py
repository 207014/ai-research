"""Prepare, verify and pre-ingest a Brain3 Memory Evidence corpus."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.memory_corpus import (  # noqa: E402
    build_memory_corpus,
    ingest_training_evidence,
    preflight_sources,
    verify_memory_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "build", "verify", "ingest"))
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--span-tokens", type=int, default=256)
    parser.add_argument("--development-percent", type=int, default=5)
    parser.add_argument("--confirmation-percent", type=int, default=5)
    parser.add_argument("--create-store", action="store_true")
    args = parser.parse_args()

    if args.action == "preflight":
        if args.source_manifest is None or args.source_root is None:
            raise ValueError("preflight requires --source-manifest and --source-root")
        result = preflight_sources(args.source_manifest, args.source_root)
    elif args.action == "build":
        if any(value is None for value in (args.source_manifest, args.source_root, args.tokenizer, args.output)):
            raise ValueError("build requires --source-manifest --source-root --tokenizer --output")
        result = build_memory_corpus(
            args.source_manifest,
            args.source_root,
            args.tokenizer,
            args.output,
            span_tokens=args.span_tokens,
            development_percent=args.development_percent,
            confirmation_percent=args.confirmation_percent,
        )
    elif args.action == "verify":
        if args.corpus is None:
            raise ValueError("verify requires --corpus")
        result = verify_memory_corpus(args.corpus, tokenizer_path=args.tokenizer)
    else:
        if args.corpus is None or args.store is None or args.tokenizer is None:
            raise ValueError("ingest requires --corpus --store and --tokenizer")
        result = ingest_training_evidence(
            args.corpus, args.store, tokenizer_path=args.tokenizer,
            create_store=args.create_store)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
