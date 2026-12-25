"""Memory-mode evaluation of the ONE continuous runtime.

For each evaluation row:
  1. the user turns from earlier sessions are written into a private fact store;
  2. the runtime starts a fresh timeline and observes only the question turn
     (the past lives in the external store, exactly like the training stream);
  3. the SAME ``Brain3Runtime.step_turn`` loop that training uses speaks;
  4. three conditions: memory (own store) / off (no store) / shuffled (another
     row's store).  Grading reuses ``tools/run_dialogue_eval.py``.

There is no separate prompt builder, bank builder or decoder here: evaluation
runs the runtime, it does not re-implement it.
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
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TOOLS_DIR))

from brain3.learning_stages import LearningStage  # noqa: E402
from run_dialogue_eval import grade_response, normalise_eval_row  # noqa: E402

DEFAULT_SETS = ("cross_session", "temporal_order", "correction_update",
                "identity_return")


def earlier_user_texts(row: dict, last_session_id: str) -> list[str]:
    """Original user turns from every session before the last one."""
    texts: list[str] = []
    for event in row.get("events") or []:
        if str(event.get("session_id")) == str(last_session_id):
            continue
        if str(event.get("role")) != "user":
            continue
        content = str(event.get("content") or "").strip()
        if content:
            texts.append(content)
    return texts


def last_session_row(row: dict) -> dict:
    sessions = list(row.get("sessions") or [])
    if not sessions:
        raise ValueError("eval row has no sessions")
    last = str(sessions[-1].get("session_id"))
    events = [event for event in row.get("events") or []
              if str(event.get("session_id")) == last]
    while events and str(events[-1].get("role")) == "assistant":
        events.pop()
    if not events:
        raise ValueError("last session has no prompt event")
    return {"user_id": row.get("user_id", "eval"), "sessions": [sessions[-1]],
            "events": events}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path,
                        default=REPO / "tools" / "tokenizer_128k.json")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sets", default=",".join(DEFAULT_SETS))
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--ticks", type=int, default=2)
    parser.add_argument("--continuity", action="store_true",
                        help="also observe the earlier turns on the timeline")
    args = parser.parse_args()

    import torch
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.continuous import Brain3Runtime
    from brain3.dialogue_memory import write_dialogue_facts
    from brain3.dialogue_preference import load_dialogue_checkpoint
    from brain3.persistent_memory import PersistentMemoryStore

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    state, _stage = load_dialogue_checkpoint(args.checkpoint)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    stage = LearningStage.DIALOGUE_POSTTRAINING
    runtime = Brain3Runtime(
        model, tokenizer, None, learning_stage=stage, sensory_trained=False,
        ticks=int(args.ticks), max_new_tokens=48, user_id="eval",
        started_at="2027-03-02T10:00:00")

    def build_store(path: Path, texts: list[str]) -> PersistentMemoryStore:
        if path.exists():
            path.unlink()
        store = PersistentMemoryStore(path, create=True)
        events = [{"event_id": f"e{index}", "session_id": "s1", "role": "user",
                   "content": text} for index, text in enumerate(texts)]
        write_dialogue_facts(store, [{"sample_id": path.stem, "events": events}],
                             tokenizer, tokenizer_sha256=tokenizer_sha,
                             partition="eval_memory", batch=50)
        return store

    def ask(store, question: str, *, observe_earlier: list[str] = ()) -> str:
        runtime.reset_thought()
        if store is None:
            runtime.unbind_memory()
        else:
            runtime.bind_memory(store, partition="eval_memory")
        for index, text in enumerate(observe_earlier):
            runtime.observe_message(text, session_id="earlier",
                                    observed_time=f"2027-03-01T10:{index:02d}:00")
        result = runtime.step_turn(question, session_id="last",
                                   observed_time="2027-03-02T11:00:00")
        return result.reply

    report: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="eval_memory_") as directory:
        workdir = Path(directory)
        for set_name in [name.strip() for name in args.sets.split(",") if name.strip()]:
            path = args.eval_dir / f"eval_{set_name}.jsonl"
            if not path.is_file():
                continue
            raw_rows = [json.loads(line) for line in
                        path.read_text(encoding="utf-8").splitlines()
                        if line.strip()][: int(args.limit)]
            rows = []
            for raw in raw_rows:
                normalised = normalise_eval_row(raw)
                for key in ("expected_facts", "expected", "forbidden", "order_check"):
                    if key in raw and key not in normalised:
                        normalised[key] = raw[key]
                rows.append(normalised)
            cleaned = [last_session_row(row) for row in rows]
            facts = [earlier_user_texts(row, str((row.get("sessions") or [{}])[-1]
                                                  .get("session_id")))
                     for row in rows]
            passed = {"memory": 0, "off": 0, "shuffled": 0, "continuity": 0}
            samples: list[dict] = []
            for index, row in enumerate(rows):
                events = list(cleaned[index].get("events") or [])
                question = ""
                for event in reversed(events):
                    if str(event.get("role")) == "user":
                        question = str(event.get("content") or "")
                        break
                other_index = (index + 1) % len(rows)
                own_store = build_store(workdir / f"{set_name}_{index}_own.db",
                                        facts[index])
                other_store = build_store(workdir / f"{set_name}_{index}_other.db",
                                          facts[other_index])
                try:
                    if args.continuity:
                        reply = ask(own_store, question,
                                    observe_earlier=facts[index])
                        graded = grade_response(set_name, row, reply)
                        passed["continuity"] += int(bool(graded.get("passed")))
                        if index < 3:
                            samples.append({"condition": "continuity",
                                            "expected": row.get("expected_facts")
                                            or row.get("expected") or [],
                                            "reply": reply[:80],
                                            "checks": graded.get("checks")})
                        continue
                    for condition, store in (("memory", own_store),
                                             ("off", None),
                                             ("shuffled", other_store)):
                        reply = ask(store, question)
                        graded = grade_response(set_name, row, reply)
                        passed[condition] += int(bool(graded.get("passed")))
                        if index < 3:
                            samples.append({"condition": condition,
                                            "expected": row.get("expected_facts")
                                            or row.get("expected") or [],
                                            "reply": reply[:80],
                                            "checks": graded.get("checks")})
                finally:
                    own_store.close()
                    other_store.close()
            total = len(rows)
            report[set_name] = {
                "total": total,
                "samples": samples,
                **{f"{key}_passed": value for key, value in passed.items()
                   if key != "continuity" or args.continuity},
                **{f"{key}_rate": round(value / max(1, total), 4)
                   for key, value in passed.items()},
            }
            print(json.dumps({set_name: report[set_name]}, ensure_ascii=False),
                  flush=True)

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print("written", args.output)


if __name__ == "__main__":
    main()
