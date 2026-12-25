"""Entity-level acceptance for the ONE continuous runtime (A16/A17).

The store starts EMPTY and is filled only by the entity's own turns, exactly
like a live session: no future fact can be recalled before it happens.  After
the timeline, ONE snapshot of the runtime and ONE store version is taken before
the first probe, and every question is probed in four conditions derived from
that same origin:

  normal        same carry and clock, own store copy
  memory-off    same carry, header, session and event clock; no readable store
  wrong-memory  same carry and clock; another project's store
  fresh-state   same store version and clock; the carried thought is empty

Each condition gets its own SQLite copy of the store at the origin version, so
a question/answer written by one condition cannot pollute another.  The old
"run six probes, copy the state once, reset per probe" path is gone.  A
sequential dialogue run is reported separately as a diagnostic.

The six questions are a development diagnostic only.  A frozen holdout is
loaded from ``eval/entity_holdout.json`` (or ``--holdout``); when it is absent
the report says ``holdout_missing: true`` and no holdout data is invented.
This tool grades a fixed checkpoint; it never selects one from the six-question
score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parent
for extra in (str(REPO), str(TOOLS_DIR)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from brain3.learning_stages import LearningStage  # noqa: E402
from eval_structured import (  # noqa: E402
    CHECKPOINT_POLICY, DEFAULT_HOLDOUT, DEV_PROBES, DEV_TIMELINE,
    build_report, build_wrong_memory_template, load_holdout, run_timeline,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path,
                        default=REPO / "tools" / "tokenizer_128k.json")
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT,
                        help="frozen holdout JSON; absent means holdout_missing")
    parser.add_argument("--holdout-manifest", type=Path,
                        help="independent frozen manifest; defaults beside the holdout")
    parser.add_argument("--ticks", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=80,
                        help="overlong threshold; diagnostic only")
    parser.add_argument("--probe-session", default="probe")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    holdout_status, holdout_definition = load_holdout(
        args.holdout, manifest_path=args.holdout_manifest)

    import torch
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.continuous import Brain3Runtime
    from brain3.dialogue_preference import load_dialogue_checkpoint
    from brain3.persistent_memory import PersistentMemoryStore

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    state, _stage = load_dialogue_checkpoint(args.checkpoint)
    from brain3.checkpoint import tokenizer_hash_matches
    if not state.get("tokenizer_hash") or not tokenizer_hash_matches(state["tokenizer_hash"], tokenizer_sha):
        raise ValueError("evaluation checkpoint/tokenizer identity mismatch")
    if not holdout_status["holdout_missing"]:
        manifest = json.loads((args.holdout_manifest or
            args.holdout.with_suffix(".manifest.json")).read_text(encoding="utf-8"))
        if manifest["tokenizer_sha256"] != tokenizer_sha:
            raise ValueError("frozen holdout belongs to another tokenizer")
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    stage = _stage
    partition = "entity_eval"

    def make_runtime() -> Brain3Runtime:
        return Brain3Runtime(
            model, tokenizer, None, learning_stage=stage, sensory_trained=False,
            ticks=int(args.ticks), max_new_tokens=int(args.max_new),
            user_id="entity", started_at="2027-03-01T20:00:00",
            tokenizer_sha256=tokenizer_sha).eval()

    def open_store(path: Path) -> PersistentMemoryStore:
        if path.exists():
            path.unlink()
        return PersistentMemoryStore(path, create=True)

    with tempfile.TemporaryDirectory(prefix="entity_eval_") as directory:
        workdir = Path(directory)
        wrong_template_path = build_wrong_memory_template(
            workdir / "wrong_memory_template.db", tokenizer,
            partition=partition, tokenizer_sha256=tokenizer_sha)
        wrong_template = PersistentMemoryStore(wrong_template_path, create=False)
        try:
            own_store = open_store(workdir / "own.db")
            runtime = make_runtime()
            runtime.bind_memory(own_store, partition=partition)
            try:
                dev_result = run_timeline(
                    runtime, timeline=DEV_TIMELINE, probes=DEV_PROBES,
                    workdir=workdir, wrong_template=wrong_template,
                    name="dev", purpose="development_diagnostic_only",
                    max_chars=int(args.max_chars),
                    probe_session=str(args.probe_session))
            finally:
                own_store.close()

            holdout_result = None
            if holdout_definition is not None:
                holdout_store = open_store(workdir / "holdout.db")
                holdout_runtime = make_runtime()
                holdout_runtime.bind_memory(holdout_store, partition=partition)
                try:
                    holdout_result = run_timeline(
                        holdout_runtime,
                        timeline=holdout_definition["timeline"],
                        probes=holdout_definition["probes"],
                        workdir=workdir, wrong_template=wrong_template,
                        name="holdout", purpose="frozen_holdout",
                        max_chars=int(args.max_chars),
                        probe_session=str(args.probe_session))
                finally:
                    holdout_store.close()
        finally:
            wrong_template.close()

    report = build_report(
        checkpoint=args.checkpoint, dev_result=dev_result,
        holdout_status=holdout_status, holdout_result=holdout_result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps({
        "rule_version": report["rule_version"],
        "checkpoint": report["checkpoint"],
        "checkpoint_policy": CHECKPOINT_POLICY,
        "holdout_missing": report["holdout_missing"],
        "pass_scope": report["pass_scope"],
        "semantic_verified": report["semantic_verified"],
        "holdout_status": report["holdout_status"],
        "dev_passes": report["dev_diagnostic"]["passes"],
        "dev_is_diagnostic_only": report["dev_is_diagnostic_only"],
        "holdout_passes": (None if report["holdout"] is None
                           else report["holdout"]["passes"]),
        "holdout_semantic_review_pending": (None if report["holdout"] is None
                           else report["holdout"]["semantic_review_pending"]),
        "used_for_checkpoint_selection": report[
            "used_for_checkpoint_selection"],
        "overlong_count": report["dev_diagnostic"][
            "condition_diagnostics"]["normal"]["overlong_count"],
        "looped_count": report["dev_diagnostic"][
            "condition_diagnostics"]["normal"]["looped_count"],
    }, ensure_ascii=False))
    print("written", args.output)


if __name__ == "__main__":
    main()
