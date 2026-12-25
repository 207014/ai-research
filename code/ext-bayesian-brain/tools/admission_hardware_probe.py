"""Probe resource extrema with the real unified trainer on disposable weights.

Never writes the active checkpoint. CUDA is mandatory; no local CPU result can
produce PASS. Selected real rows, a bounded deterministic schedule, real Adam
updates and an exact-resume invocation are recorded. This is a measured sample,
not a proof that every future sequence or learned state fits.
Run from the repository root with python -m tools.admission_hardware_probe.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

from tools.unified_training_readiness import (
    HARDWARE_SCHEMA, current_hardware_identity, hardware_contract, sha256,
    validate_hardware_probe,
)


def memory_resources(tokenizer, row: dict) -> dict[str, int]:
    from brain3.continuous import Brain3Runtime
    from brain3.dialogue_training import HEADER_TEMPLATE
    from brain3.reasoning_training import memory_credit_spans, memory_event_stream

    events = memory_event_stream(row)
    spans, _ = memory_credit_spans(events, row)
    # Reuse the actual serializer; no model/tensor/forward is constructed here.
    stream = SimpleNamespace(tokenizer=tokenizer, _header_sent=False,
                             _last_session=None, started_at="", user_id="live")
    stream._dialogue_header_ids = lambda: list(tokenizer.encode(
        HEADER_TEMPLATE.format(started_at="时间未提供", user_id="live")).ids)
    lengths, targets, source_tokens, annotation_tokens = [], 0, 0, 0
    for event in events:
        ids = Brain3Runtime._dialogue_event_ids(
            stream, event.role, event.content, session_id=event.session_id,
            observed_time=event.observed_time)
        lengths.append(len(ids) - int(event.role == "assistant"))
        body = len(tokenizer.encode(event.content).ids)
        if event.role == "assistant" and event.train_target:
            targets += body + 1
        if event.role == "user":
            source_tokens += body
        if event.fact_annotations:
            annotation_tokens += len(tokenizer.encode(json.dumps(
                event.fact_annotations, ensure_ascii=False, sort_keys=True)).ids)
    return {"timeline_tokens": sum(lengths), "supervised_tokens": targets,
            "events": len(events), "source_tokens": source_tokens,
            "annotation_tokens": annotation_tokens,
            "credit_span_tokens": max(sum(lengths[s.start_index:s.end_index + 1])
                                       for s in spans)}


def select_resource_cases(tokenizer, memory_rows: list[dict], tasks: list[dict]):
    from brain3.reasoning_training import reasoning_example

    profiles = [memory_resources(tokenizer, row) for row in memory_rows]
    if not profiles or not tasks:
        raise ValueError("the unified probe requires both memory rows and reasoning tasks")
    memory_indices = sorted({max(range(len(profiles)), key=lambda i: profiles[i][key])
                             for key in profiles[0]})
    task_profiles = []
    for task in tasks:
        ids, anchors = reasoning_example(tokenizer, task)
        task_profiles.append({"tokens": len(ids), "anchors": len(anchors),
                              "attention_work": len(ids) * len(anchors)})
    task_indices = sorted({max(range(len(tasks)), key=lambda i: task_profiles[i][key])
                           for key in task_profiles[0]})
    cases = ([{"kind": "memory", "index": i, "id": memory_rows[i]["sample_id"],
               "resources": profiles[i]} for i in memory_indices]
             + [{"kind": "reasoning", "index": i, "id": tasks[i]["task_id"],
                 "resources": task_profiles[i]} for i in task_indices])
    return [memory_rows[i] for i in memory_indices], [tasks[i] for i in task_indices], cases


def probe_schedule(tasks: list[dict], memory_count: int, replay_count: int,
                   max_ticks: int) -> tuple[int, int]:
    """Choose a seed covering each selected task at the maximum real depth.

    Simulates the trainer's Python RNG only; rows and depth policy stay intact.
    Actual logs must confirm coverage before the receipt can pass.
    """
    if not tasks or memory_count < 1 or replay_count < 1 or max_ticks < 2:
        raise ValueError("probe schedule needs nonempty inputs and at least two ticks")
    minimum = max(memory_count, len(tasks))
    for cycles in range(minimum, minimum + 4):
        for seed in range(10000):
            rng, covered = random.Random(seed), set()
            for _ in range(cycles):
                index = rng.randrange(len(tasks))
                floor = max(2, min(max_ticks, int(tasks[index].get("depth_hint") or 2)))
                ticks = floor if rng.random() < 0.5 else rng.randint(floor, max_ticks)
                if ticks == max_ticks:
                    covered.add(index)
                rng.randrange(replay_count)
            if len(covered) == len(tasks):
                return seed, 2 * cycles
    raise RuntimeError("could not construct a bounded resource probe schedule")


def run_probe(args) -> dict:
    import torch
    from tokenizers import Tokenizer
    from brain3 import reasoning_training as training

    device = current_hardware_identity()
    if args.max_ticks < 2 or args.memory_ticks != 1:
        raise ValueError("invalid probe depth")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tasks = training.load_tasks(args.tasks)
    memory_rows = [json.loads(line) for line in args.memory_rows.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    memory, tasks, cases = select_resource_cases(tokenizer, memory_rows, tasks)
    replay = training._load_replay_blocks(args.replay_blocks)
    if not len(replay):
        raise ValueError("hardware probe requires nonempty language replay")
    seed, updates = probe_schedule(tasks, len(memory), len(replay), args.max_ticks)
    input_hashes = {name: sha256(getattr(args, name))
                    for name in ("tasks", "memory_rows", "replay_blocks")}
    source_checkpoint_sha = sha256(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    contract = hardware_contract(
        model_config=state["config"], tokenizer_sha256=sha256(args.tokenizer),
        training_data_sha256=input_hashes, amp=args.amp,
        memory_ticks=args.memory_ticks, max_ticks=args.max_ticks)
    # A disposable derivative inherits weights only, never the formal course.
    state = dict(state)
    state.pop("training_state", None)
    with tempfile.TemporaryDirectory(prefix="brain3_hardware_", dir=args.scratch_dir) as directory:
        root = Path(directory)
        checkpoint = root / "probe.pt"
        torch.save(state, checkpoint)
        del state
        for name, rows in (("memory", memory), ("tasks", tasks)):
            (root / f"{name}.jsonl").write_text("".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        log = root / "updates.jsonl"
        kwargs = dict(checkpoint_path=checkpoint, tasks_path=root / "tasks.jsonl",
                      memory_rows_path=root / "memory.jsonl", tokenizer_path=args.tokenizer,
                      replay_blocks=args.replay_blocks, memory_every=2, memory_ticks=args.memory_ticks,
                      max_ticks=args.max_ticks, replay_every=0, reward_every=0,
                      save_every=0, validate_every=0, lr=2e-7, amp=args.amp,
                      seed=seed, log_path=log, formal=False)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        first = training.train_reasoning_loop({}, **kwargs, updates=updates,
                                              max_attempts=updates, recovery_mode="fresh_optimizer")
        gc.collect()
        torch.cuda.empty_cache()
        resumed = training.train_reasoning_loop({}, **kwargs, updates=1,
                                                max_attempts=1, recovery_mode="exact_resume")
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        steps = [row for row in rows if row.get("event") == "step"]
        memory_seen = {row.get("sample_id") for row in steps if row["kind"] == "memory"}
        reasoning_seen = {row.get("task_id") for row in steps
                          if row["kind"] == "reasoning" and row["ticks"] == args.max_ticks}
        checks = {
            "real_updates": first["updates"] + resumed["updates"],
            "saved_and_exact_resumed": (resumed["recovery_mode"] == "exact_resume"
                and resumed["global_update"] == first["global_update"] + 1),
            "finite_gradients": all(row["update"]["applied"] and math.isfinite(
                float(row["update"]["grad_norm"])) for row in steps),
            "language_replay_in_memory_updates": all(row.get("replay_tokens", 0) > 0
                for row in steps if row["kind"] == "memory"),
            "resource_extrema_covered": all(row["sample_id"] in memory_seen for row in memory),
            "all_reasoning_cases_at_max_ticks": all(row["task_id"] in reasoning_seen for row in tasks),
        }
        report = {"schema": HARDWARE_SCHEMA, "status": "PASS", "contract": contract,
                  "device": device, "cases": cases, "checks": checks, "updates": steps,
                  "source_checkpoint_sha256": source_checkpoint_sha,
                  "active_checkpoint_modified": False, "formal_training_started": False,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "created_at": datetime.now().astimezone().isoformat(),
                  "scope": "measured_resource_extrema_not_all_future_states",
                  "probe_seed": seed}
        candidate = root / "receipt.json"
        candidate.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        validate_hardware_probe(candidate, expected_contract=contract, expected_device=device)
        if len(steps) != updates + 1:
            raise RuntimeError("probe update log is incomplete")
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "tasks", "memory-rows", "replay-blocks", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--amp", choices=("off", "bf16"), default="bf16")
    parser.add_argument("--memory-ticks", type=int, choices=(1,), default=1)
    parser.add_argument("--max-ticks", type=int, default=6)
    parser.add_argument("--scratch-dir", type=Path)
    args = parser.parse_args()
    protected = [args.checkpoint, args.tokenizer, args.tasks, args.memory_rows, args.replay_blocks]
    if args.output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("probe output must not overwrite an input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema": HARDWARE_SCHEMA, "status": "RUNNING"}), encoding="utf-8")
    try:
        report = run_probe(args)
    except BaseException as error:
        args.output.write_text(json.dumps({"schema": HARDWARE_SCHEMA, "status": "FAILED",
            "error": str(error)}, ensure_ascii=False), encoding="utf-8")
        raise
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": report["checks"],
                      "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
