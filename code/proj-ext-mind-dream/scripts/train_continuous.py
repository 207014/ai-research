"""Minimal continuous training closed loop (post-incident rebuild).

Real content + prediction + scored feedback + growth, on one continuous
subject. Strips the course scaffolding (authorize_course / future / posterior /
certificate). Single learning line: the owner supplies learning pressure.
Empirical loop: train -> observe -> fix. Not an experiment harness; this is the
continuous training path itself.

Usage: python scripts/train_continuous.py ROOT CORPUS [EPOCHS] [BUDGET]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mind_seed import CharacterOrgan, GoalSpec, SeedCore, SeedRuntime
from mind_seed.runtime import DEFAULT_TRIAL_FEEDBACKS


def byte_match_score(observations, actions):
    target = sum(1 << i for i in range(8) if observations[f"read.bit.{i}"] > 0)
    output = (sum(1 << i for i in range(8) if actions[f"write.bit.{i}"] > 0)
              if actions["write.present"] > 0 else None)
    bits = 8 - (target ^ output).bit_count() if output is not None else 0
    return bits / 4 - 1 if output is not None else -1.0


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/continuous_train_001")
    corpus = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "corpus.txt"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    grant = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    data = corpus.read_bytes()
    organ = CharacterOrgan()
    runtime = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=root)
    if runtime.checkpoints.latest() is not None:
        if not runtime.restore_latest():
            raise RuntimeError("restore failed")
        if runtime.halted is not None or runtime.pending_effect is not None:
            raise RuntimeError("subject needs reconciliation before training")
    if runtime.goal != GoalSpec.feedback():
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    if grant > 0:
        runtime.grant_resources(f"train/{root.name}/grant", grant, {}, authority="owner")
    log_path = root / "train_continuous.jsonl"
    log = log_path.open("a", encoding="utf-8")
    start_step = runtime.core.step_index
    print(json.dumps({"kind": "start", "step": start_step,
                      "nodes": runtime.core.node_count, "edges": runtime.core.edge_count,
                      "budget": str(runtime.remaining_budget), "epochs": epochs,
                      "corpus_bytes": len(data)}), flush=True)
    step_in_run = 0
    try:
        for epoch in range(epochs):
            for byte in data:
                lesson = f"lesson.{runtime.core.step_index + 1}"
                runtime.receive(payload=[byte], lesson_id=lesson, authority="owner")
                record = runtime.tick()
                if record.get("status") == "WAITING_AUTHORIZATION":
                    raise RuntimeError("waiting authorization mid-training")
                stored = runtime.records[record["command_id"]]
                score = byte_match_score(stored["context"]["observations"],
                                         stored["context"]["actions"])
                runtime.feedback(evaluation_id=f"evaluation.{record['step']}",
                                 command_id=record["command_id"], value=score,
                                 authority="owner", search=True,
                                 trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS)
                step_in_run += 1
                if step_in_run % 32 == 0:
                    runtime.develop()
                if step_in_run % 16 == 0:
                    row = {"kind": "progress", "epoch": epoch, "step": record["step"],
                           "prediction_error": record["error"], "score": score,
                           "nodes": runtime.core.node_count, "edges": runtime.core.edge_count,
                           "rewrites": runtime.core.rewrite_count,
                           "rewrite_status": (runtime.rewrite_status or {}).get("status"),
                           "budget": str(runtime.remaining_budget)}
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
            runtime.save_checkpoint()
    finally:
        runtime.save_checkpoint()
        log.close()
    print(json.dumps({"kind": "done", "start_step": start_step,
                      "end_step": runtime.core.step_index,
                      "nodes": runtime.core.node_count, "edges": runtime.core.edge_count,
                      "rewrites": runtime.core.rewrite_count,
                      "budget": str(runtime.remaining_budget)}), flush=True)


if __name__ == "__main__":
    main()